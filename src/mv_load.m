// Runs matrix-vector products laid out like llama3.2:1b (Q8_0) and reports the GPU time.
//
//   mv_load SOURCE.metal          read one command per line, answer each with one JSON line:
//     sweep ROWS COLS WORK ORDER SYNC MS     equal matrices covering all the weights
//     model SMALL DOWN_COLS WORK ORDER SYNC MS   16 layers and the output matrix
//       WORK light|dot|heavy|compute   ORDER pairs|scatter|whole   SYNC each|group|none
//   mv_load SOURCE.metal --check  compare every variant with the same product on the CPU
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

enum { LAYERS = 16, WIDTH = 2048, HIDDEN = 8192, KV_WIDTH = 512, VOCABULARY = 128256 };
enum { TINY_THREADS = 2048, WARM_UP_MS = 30 };

typedef struct {
  _Float16 scale;
  int8_t q[32];
} block;
_Static_assert(sizeof(block) == 34, "Q8_0 blocks are 34 bytes");

typedef struct {
  uint32_t blocks, groups, step;
} mv_args;

typedef struct {
  size_t offset;  // bytes into the weights
  uint32_t rows, cols;  // rows == 0: a small step without weights
  int group;  // steps with the same number do not depend on each other
} step;

typedef struct {
  step items[1 << 13];
  int count;
  size_t bytes;
} plan;

static const char *const kWorks[] = {"light", "dot", "heavy", "compute", NULL};
static const char *const kOrders[] = {"pairs", "scatter", "whole", NULL};
static const char *const kSyncs[] = {"each", "group", "none", NULL};
enum { SYNC_EACH, SYNC_GROUP, SYNC_NONE };
enum { ORDER_PAIRS, ORDER_SCATTER, ORDER_WHOLE };

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> products[4][2], tiny;
static id<MTLBuffer> weights, input, output;

static size_t matrix_bytes(uint32_t rows, uint32_t cols) {
  return (size_t)rows * (cols / 32) * sizeof(block);
}

static size_t model_bytes(void) {
  return matrix_bytes(VOCABULARY, WIDTH) +
         LAYERS * (3 * matrix_bytes(HIDDEN, WIDTH) + 2 * matrix_bytes(WIDTH, WIDTH) +
                   2 * matrix_bytes(KV_WIDTH, WIDTH));
}

static void add(plan *p, size_t offset, uint32_t rows, uint32_t cols, int group) {
  if (p->count == sizeof p->items / sizeof *p->items) {
    fprintf(stderr, "mv_load: plan too long\n");
    exit(1);
  }
  p->items[p->count++] = (step){offset, rows, cols, group};
  p->bytes += matrix_bytes(rows, cols);
}

static void plan_sweep(plan *p, uint32_t rows, uint32_t cols) {
  const size_t size = matrix_bytes(rows, cols);
  for (size_t at = 0; at + size <= weights.length; at += size) add(p, at, rows, cols, p->count);
}

// The file keeps the output matrix first, then for each layer: down, gate, up, k, out, q, v.
static void plan_model(plan *p, bool small, uint32_t down_cols) {
  const size_t large = matrix_bytes(HIDDEN, WIDTH), square = matrix_bytes(WIDTH, WIDTH),
               narrow = matrix_bytes(KV_WIDTH, WIDTH);
  size_t at = matrix_bytes(VOCABULARY, WIDTH);
  int g = 0;
  for (int layer = 0; layer < LAYERS; layer++) {
    const size_t down = at, gate = down + large, up = gate + large, k = up + large,
                 out = k + narrow, q = out + square, v = q + square;
    at = v + narrow;
    if (small) add(p, 0, 0, 0, g++);  // norm
    add(p, q, WIDTH, WIDTH, g);
    add(p, k, KV_WIDTH, WIDTH, g);
    add(p, v, KV_WIDTH, WIDTH, g++);
    if (small) {
      add(p, 0, 0, 0, g);  // rotate q and k
      add(p, 0, 0, 0, g++);
      add(p, 0, 0, 0, g);  // store k and v
      add(p, 0, 0, 0, g++);
      add(p, 0, 0, 0, g++);  // attention
    }
    add(p, out, WIDTH, WIDTH, g++);
    if (small) {
      add(p, 0, 0, 0, g++);  // add
      add(p, 0, 0, 0, g++);  // norm
    }
    add(p, gate, HIDDEN, WIDTH, g);
    add(p, up, HIDDEN, WIDTH, g++);
    if (small) add(p, 0, 0, 0, g++);  // activation
    add(p, down, (uint32_t)((size_t)HIDDEN * WIDTH / down_cols), down_cols, g++);
    if (small) add(p, 0, 0, 0, g++);  // add
  }
  if (small) add(p, 0, 0, 0, g++);  // norm
  add(p, 0, VOCABULARY, WIDTH, g);
}

static uint32_t gcd(uint32_t a, uint32_t b) { return b == 0 ? a : gcd(b, a % b); }

static uint32_t scatter_step(uint32_t groups) {
  uint32_t s = (uint32_t)(groups * 0.618) | 1;
  while (gcd(s, groups) != 1) s += 2;
  return s;
}

static void encode(id<MTLComputeCommandEncoder> encoder, const step *s, int work, int order) {
  if (s->rows == 0) {
    [encoder setComputePipelineState:tiny];
    [encoder dispatchThreads:MTLSizeMake(TINY_THREADS, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return;
  }
  const uint32_t groups = s->rows / 2;
  const mv_args args = {s->cols / 32, groups, order == ORDER_SCATTER ? scatter_step(groups) : 1};
  [encoder setComputePipelineState:products[work][order == ORDER_WHOLE]];
  [encoder setBuffer:weights offset:s->offset atIndex:0];
  [encoder setBytes:&args length:sizeof args atIndex:3];
  if (order == ORDER_WHOLE) {
    [encoder dispatchThreads:MTLSizeMake(s->rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  } else {
    [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  }
}

static id<MTLCommandBuffer> submit(const plan *p, int work, int order, int sync, long passes) {
  id<MTLCommandBuffer> commands = [queue commandBuffer];
  id<MTLComputeCommandEncoder> encoder =
      [commands computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
  [encoder setBuffer:input offset:0 atIndex:1];
  [encoder setBuffer:output offset:0 atIndex:2];
  [encoder setThreadgroupMemoryLength:32 atIndex:0];
  [encoder setThreadgroupMemoryLength:32 atIndex:1];
  int previous = -1;
  for (long pass = 0; pass < passes; pass++) {
    for (int i = 0; i < p->count; i++) {
      const step *s = &p->items[i];
      if (sync == SYNC_EACH || (sync == SYNC_GROUP && s->group != previous)) {
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
      }
      previous = s->group;
      encode(encoder, s, work, order);
    }
  }
  [encoder endEncoding];
  [commands commit];
  return commands;
}

static void finish(id<MTLCommandBuffer> commands) {
  [commands waitUntilCompleted];
  if (commands.status != MTLCommandBufferStatusCompleted) {
    fprintf(stderr, "mv_load: GPU run failed: %s\n",
            commands.error.localizedDescription.UTF8String);
    exit(1);
  }
}

static int find(const char *word, const char *const *words) {
  for (int i = 0; words[i] != NULL; i++) {
    if (strcmp(word, words[i]) == 0) return i;
  }
  return -1;
}

static int serve(void) {
  static plan p;
  char line[256];
  while (fgets(line, sizeof line, stdin) != NULL) {
    @autoreleasepool {
      char kind[16], work_name[16], order_name[16], sync_name[16];
      unsigned a, b;
      double ms;
      if (sscanf(line, "%15s %u %u %15s %15s %15s %lf", kind, &a, &b, work_name, order_name,
                 sync_name, &ms) != 7) {
        fprintf(stderr, "mv_load: cannot parse: %s", line);
        return 2;
      }
      const int work = find(work_name, kWorks), order = find(order_name, kOrders),
                sync = find(sync_name, kSyncs);
      const bool sweep = strcmp(kind, "sweep") == 0, model = strcmp(kind, "model") == 0;
      const bool sizes_ok = sweep ? a >= 2 && a % 2 == 0 && a <= VOCABULARY &&
                                        (b == WIDTH || b == HIDDEN) &&
                                        matrix_bytes(a, b) <= weights.length
                                  : model && a <= 1 && (b == WIDTH || b == HIDDEN);
      if (work < 0 || order < 0 || sync < 0 || !sizes_ok || !(ms > 0 && ms <= 1000)) {
        fprintf(stderr, "mv_load: bad command: %s", line);
        return 2;
      }
      p.count = 0;
      p.bytes = 0;
      if (sweep) plan_sweep(&p, a, b);
      else plan_model(&p, a == 1, b);

      id<MTLCommandBuffer> trial = submit(&p, work, order, sync, 1);
      finish(trial);
      const double pass_ms = (trial.GPUEndTime - trial.GPUStartTime) * 1e3;
      // Queue both at once: the GPU keeps running, so the timed part starts at full clock speed.
      id<MTLCommandBuffer> warm =
          submit(&p, work, order, sync, MAX(1, lround(WARM_UP_MS / pass_ms)));
      const long passes = MAX(1, lround(ms / pass_ms));
      id<MTLCommandBuffer> timed = submit(&p, work, order, sync, passes);
      finish(warm);
      finish(timed);
      printf("{\"bytes\":%zu,\"steps\":%d,\"passes\":%ld,\"t0_ns\":%.0f,\"t1_ns\":%.0f}\n",
             p.bytes * (size_t)passes, p.count, passes, timed.GPUStartTime * 1e9,
             timed.GPUEndTime * 1e9);
      fflush(stdout);
    }
  }
  return 0;
}

static int check(void) {
  const uint32_t shapes[][2] = {{512, WIDTH}, {512, HIDDEN}};
  const float *x = input.contents;
  float *y = output.contents;
  int failures = 0;
  for (int shape = 0; shape < 2; shape++) {
    const uint32_t rows = shapes[shape][0], cols = shapes[shape][1];
    const step s = {matrix_bytes(VOCABULARY, WIDTH), rows, cols, 0};
    const block *w = (const block *)((const char *)weights.contents + s.offset);
    for (int work = 0; work < 4; work++) {
      for (int order = 0; order < 3; order++) {
        memset(y, 0xFF, rows * sizeof *y);  // NaN: a row that is never written fails
        static plan p;
        p.count = 0;
        p.bytes = 0;
        add(&p, s.offset, rows, cols, 0);
        finish(submit(&p, work, order, SYNC_EACH, 1));
        double worst = 0;
        for (uint32_t r = 0; r < rows; r++) {
          double want = 0, scale = 0;
          uint32_t bits = 0;
          for (uint32_t b = 0; b < cols / 32; b++) {
            const block *at = &w[(size_t)r * (cols / 32) + b];
            uint16_t halves[17];
            memcpy(halves, at, sizeof halves);
            for (int i = 0; i < 17; i++) bits ^= halves[i];
            for (int i = 0; i < 32; i++) {
              const double product = (double)at->q[i] * (double)at->scale * x[b * 32 + i];
              want += product;
              scale += fabs(product);
            }
          }
          const double error =
              work == 0 ? fabs(y[r] - (double)bits) : fabs(y[r] - want) / scale;
          if (!(error <= worst)) worst = error;  // also catches NaN
        }
        const bool ok = worst <= (work == 0 ? 0 : 1e-5);
        failures += !ok;
        printf("{\"cols\":%u,\"work\":\"%s\",\"order\":\"%s\",\"error\":%.2e,\"ok\":%s}\n", cols,
               kWorks[work], kOrders[order], worst, ok ? "true" : "false");
      }
    }
  }
  return failures == 0 ? 0 : 1;
}

static id<MTLComputePipelineState> pipeline(id<MTLLibrary> library, NSString *name, int work) {
  MTLFunctionConstantValues *constants = [MTLFunctionConstantValues new];
  [constants setConstantValue:&work type:MTLDataTypeInt atIndex:0];
  NSError *error = nil;
  id<MTLFunction> function = [library newFunctionWithName:name
                                           constantValues:constants
                                                    error:&error];
  id<MTLComputePipelineState> state =
      function == nil ? nil : [device newComputePipelineStateWithFunction:function error:&error];
  if (state == nil || state.maxTotalThreadsPerThreadgroup < 128 ||
      state.threadExecutionWidth != 32) {
    fprintf(stderr, "mv_load: cannot build %s: %s\n", name.UTF8String,
            error.localizedDescription.UTF8String);
    exit(1);
  }
  return state;
}

static void fill(void) {
  block *b = weights.contents;
  uint64_t state = 0x9E3779B97F4A7C15ull;
  for (size_t i = 0; i < weights.length / sizeof *b; i++) {
    uint64_t q[4];
    for (int k = 0; k < 4; k++) {
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;
      q[k] = state;
    }
    memcpy(b[i].q, q, sizeof q);
    b[i].scale = (_Float16)(0.001f + (float)(state >> 56) * 1e-5f);
  }
  float *x = input.contents;
  for (int i = 0; i < HIDDEN; i++) x[i] = sinf((float)i);
}

int main(int argc, char **argv) {
  @autoreleasepool {
    const bool checking = argc == 3 && strcmp(argv[2], "--check") == 0;
    if (argc != 2 && !checking) {
      fprintf(stderr, "usage: mv_load SOURCE.metal [--check]\n");
      return 2;
    }
    NSError *error = nil;
    NSString *source = [NSString stringWithContentsOfFile:@(argv[1])
                                                 encoding:NSUTF8StringEncoding
                                                    error:&error];
    device = MTLCreateSystemDefaultDevice();
    queue = [device newCommandQueue];
    id<MTLLibrary> library =
        source == nil ? nil : [device newLibraryWithSource:source options:nil error:&error];
    if (library == nil || queue == nil) {
      fprintf(stderr, "mv_load: setup failed: %s\n", error.localizedDescription.UTF8String);
      return 1;
    }
    for (int work = 0; work < 4; work++) {
      products[work][0] = pipeline(library, @"mv_pairs", work);
      products[work][1] = pipeline(library, @"mv_whole", work);
    }
    tiny = pipeline(library, @"tiny", 0);
    const MTLResourceOptions shared = MTLResourceStorageModeShared;
    weights = [device newBufferWithLength:model_bytes() options:shared];
    input = [device newBufferWithLength:HIDDEN * sizeof(float) options:shared];
    output = [device newBufferWithLength:VOCABULARY * sizeof(float) options:shared];
    if (weights == nil || input == nil || output == nil) {
      fprintf(stderr, "mv_load: not enough memory\n");
      return 1;
    }
    fill();
    return checking ? check() : serve();
  }
}
