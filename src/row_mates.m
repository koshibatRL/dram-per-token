// Finds the blocks of 256 bytes that lie in the same row of DRAM, and reads blocks in a given order.
//
//   row_mates SEED     read one command per line, answer each with one JSON line:
//     random           pair the pages at random and find the blocks that collide
//     apart K          the same, but page p is paired with p ^ K
//     order N FILE     what "read N" reads: the numbers of blocks, 32 bits each
//     read N MS        read these blocks on the GPU, those that follow each other together
//     sum N            the same once; the XOR of all that was read, for tests
//     fill             write other data to every block, for tests
//     idle MS
//
// Two pages are compared by letting block a of one meet block g a of the other, a product in
// GF(64). So each of the 64 XORs of two block numbers occurs once for each half of a block.
#include "pairs.h"

enum { PAGES = LINES / (PAGE / LINE), PER_PAGE = PAGE / BLOCK, SWEEPS = 8, ORDERS = 4 };
enum { WARM_UP_MS = 30, HALVES = BLOCK / LINE };
static const double kCollideNs = 35;

static NSString *const kSource = @R"(
#include <metal_stdlib>
using namespace metal;

constant bool kCheck [[function_constant(0)]];

kernel void read_blocks(device const uchar *data [[buffer(0)]],
                        device atomic_uint *out [[buffer(1)]],
                        device const uint *blocks [[buffer(2)]],
                        uint id [[thread_position_in_grid]]) {
  device const ulong4 *p =
      (device const ulong4 *)(data + ulong(blocks[id >> 1]) * 256 + (id & 1) * 128);
  const ulong4 bits = p[0] ^ p[1] ^ p[2] ^ p[3];
  const ulong folded = bits.x ^ bits.y ^ bits.z ^ bits.w;
  if (kCheck) {
    atomic_fetch_xor_explicit(&out[0], uint(folded), memory_order_relaxed);
    atomic_fetch_xor_explicit(&out[1], uint(folded >> 32), memory_order_relaxed);
  } else if (all(bits == ulong4(0x123456789ABCDEFul))) {
    // Practically never true, but the compiler has to read everything to find out.
    atomic_store_explicit(&out[0], id, memory_order_relaxed);
  }
}
)";

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> reading, checking;
static id<MTLBuffer> data, output, orders[ORDERS];

static uint32_t times_g(uint32_t a) { return ((a << 1) ^ (a & 32 ? 0x43 : 0)) & 63; }

static void compare_pages(const uint32_t *pages) {
  uint32_t *pairs = malloc(LINES * sizeof *pairs);
  float *ns = malloc(PAIRS * sizeof *ns);
  size_t used = 0;
  for (uint32_t i = 0; i < PAGES / 2; i++) {
    for (uint32_t a = 0; a < PER_PAGE; a++) {
      for (uint32_t half = 0; half < HALVES; half++) {
        pairs[used++] = (pages[2 * i] * PER_PAGE + a) * HALVES + half;
        pairs[used++] = (pages[2 * i + 1] * PER_PAGE + times_g(a)) * HALVES + half;
      }
    }
  }
  measure(pairs, SWEEPS, ns);
  const float usual = middle(ns, PAIRS);
  printf("{\"pages\":[");
  for (uint32_t i = 0; i < PAGES / 2; i++) {
    printf("%s[%u,%u", i > 0 ? "," : "", pages[2 * i], pages[2 * i + 1]);
    for (uint32_t a = 0; a < PER_PAGE; a++) {
      const float *both = ns + (i * PER_PAGE + a) * HALVES;
      if ((both[0] + both[1]) / 2 - usual > kCollideNs) printf(",%u", a ^ times_g(a));
    }
    printf("]");
  }
  printf("]}\n");
  free(pairs);
  free(ns);
}

static id<MTLCommandBuffer> submit(id<MTLComputePipelineState> state, id<MTLBuffer> blocks,
                                   long passes) {
  id<MTLCommandBuffer> commands = [queue commandBuffer];
  id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
  [encoder setComputePipelineState:state];
  [encoder setBuffer:data offset:0 atIndex:0];
  [encoder setBuffer:output offset:0 atIndex:1];
  [encoder setBuffer:blocks offset:0 atIndex:2];
  for (long pass = 0; pass < passes; pass++) {
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [encoder dispatchThreads:MTLSizeMake(blocks.length / sizeof(uint32_t) * HALVES, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
  [encoder endEncoding];
  [commands commit];
  return commands;
}

static void finish(id<MTLCommandBuffer> commands) {
  [commands waitUntilCompleted];
  if (commands.status == MTLCommandBufferStatusCompleted) return;
  fprintf(stderr, "row_mates: GPU run failed: %s\n",
          commands.error.localizedDescription.UTF8String);
  exit(1);
}

static void read_for(id<MTLBuffer> blocks, double ms) {
  id<MTLCommandBuffer> trial = submit(reading, blocks, 1);
  finish(trial);
  const double pass_ms = (trial.GPUEndTime - trial.GPUStartTime) * 1e3;
  // Queue both at once: the GPU keeps running, so the timed part starts at full clock speed.
  id<MTLCommandBuffer> warm = submit(reading, blocks, MAX(1, lround(WARM_UP_MS / pass_ms)));
  const long passes = MAX(1, lround(ms / pass_ms));
  id<MTLCommandBuffer> timed = submit(reading, blocks, passes);
  finish(warm);
  finish(timed);
  const size_t bytes = blocks.length / sizeof(uint32_t) * (BLOCK + sizeof(uint32_t));
  printf("{\"bytes\":%zu,\"passes\":%ld,\"warm\":true,\"t0_ns\":%.0f,\"t1_ns\":%.0f}\n",
         bytes * (size_t)passes, passes, timed.GPUStartTime * 1e9, timed.GPUEndTime * 1e9);
}

static bool load_order(unsigned n, const char *path) {
  NSData *file = [NSData dataWithContentsOfFile:@(path)];
  const size_t count = file.length / sizeof(uint32_t);
  const uint32_t *blocks = file.bytes;
  if (count == 0) return false;
  for (size_t i = 0; i < count; i++) {
    if (blocks[i] >= PAGES * PER_PAGE) return false;
  }
  orders[n] = [device newBufferWithBytes:blocks
                                  length:count * sizeof(uint32_t)
                                 options:MTLResourceStorageModeShared];
  return orders[n] != nil;
}

static int serve(void) {
  uint32_t *pages = malloc(PAGES * sizeof *pages);
  char line[1024], path[1000];
  while (fgets(line, sizeof line, stdin) != NULL) {
    @autoreleasepool {
      unsigned n;
      double ms;
      line[strcspn(line, "\n")] = 0;
      if (strcmp(line, "random") == 0) {
        for (uint32_t i = 0; i < PAGES; i++) pages[i] = i;
        shuffle(pages, PAGES);
        compare_pages(pages);
      } else if (sscanf(line, "apart %u", &n) == 1 && n > 0 && n < PAGES) {
        size_t used = 0;
        for (uint32_t p = 0; p < PAGES; p++) {
          if (p > (p ^ n)) continue;
          pages[used++] = p;
          pages[used++] = p ^ n;
        }
        compare_pages(pages);
      } else if (sscanf(line, "order %u %999[^\n]", &n, path) == 2 && n < ORDERS &&
                 load_order(n, path)) {
        printf("{\"blocks\":%zu}\n", orders[n].length / sizeof(uint32_t));
      } else if (sscanf(line, "read %u %lf", &n, &ms) == 2 && n < ORDERS && orders[n] != nil &&
                 ms > 0 && ms <= 1000) {
        read_for(orders[n], ms);
      } else if (sscanf(line, "sum %u", &n) == 1 && n < ORDERS && orders[n] != nil) {
        memset(output.contents, 0, output.length);
        finish(submit(checking, orders[n], 1));
        const uint32_t *out = output.contents;
        printf("{\"xor\":%llu}\n", ((uint64_t)out[1] << 32) | out[0]);
      } else if (strcmp(line, "fill") == 0) {
        // The XOR of a block is then its number plus one.
        memset(memory, 0, data.length);
        for (size_t b = 0; b < data.length / BLOCK; b++) {
          *(uint64_t *)(memory + b * BLOCK + (b % 32) * 8) = b + 1;
        }
        printf("{}\n");
      } else if (sscanf(line, "idle %lf", &ms) == 1 && ms > 0 && ms <= 1000) {
        const uint64_t start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        [NSThread sleepForTimeInterval:ms / 1e3];
        printf("{\"bytes\":0,\"t0_ns\":%llu,\"t1_ns\":%llu}\n", start,
               clock_gettime_nsec_np(CLOCK_UPTIME_RAW));
      } else {
        fprintf(stderr, "row_mates: bad command: %s\n", line);
        return 2;
      }
      fflush(stdout);
    }
  }
  return 0;
}

int main(int argc, char **argv) {
  @autoreleasepool {
    const uint64_t chosen = argc == 2 ? strtoull(argv[1], NULL, 10) : 0;
    if (chosen == 0) {
      fprintf(stderr, "usage: row_mates SEED, from 1\n");
      return 2;
    }
    NSError *error = nil;
    device = MTLCreateSystemDefaultDevice();
    queue = [device newCommandQueue];
    data = map_memory(device, chosen);
    output = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
    id<MTLLibrary> library = [device newLibraryWithSource:kSource options:nil error:&error];
    for (int check = 0; check < 2; check++) {
      const bool value = check == 1;
      MTLFunctionConstantValues *constants = [MTLFunctionConstantValues new];
      [constants setConstantValue:&value type:MTLDataTypeBool atIndex:0];
      id<MTLFunction> function = [library newFunctionWithName:@"read_blocks"
                                               constantValues:constants
                                                        error:&error];
      id<MTLComputePipelineState> state = nil;
      if (function != nil) {
        state = [device newComputePipelineStateWithFunction:function error:&error];
      }
      if (state == nil || queue == nil || output == nil) {
        fprintf(stderr, "row_mates: setup failed: %s\n",
                error.localizedDescription.UTF8String);
        return 1;
      }
      if (check) checking = state;
      else reading = state;
    }
    return serve();
  }
}
