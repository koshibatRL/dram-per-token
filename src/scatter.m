// Reads a gigabyte piece by piece, in order or shuffled within ranges of a given size.
//
//   scatter           read one command per line, answer each with one JSON line:
//     read PIECE RANGE PART WORK MS
//       PIECE  bytes that one thread reads, from start to end
//       RANGE  pieces are shuffled within every RANGE bytes of memory; 0 keeps the order
//       PART   only 1/PART of every 16 KB page is read, at a different place in each page
//       WORK   rounds of arithmetic per 32 bytes, to ask for less bandwidth
//     units UNIT RANGE WORK MS
//       like read, but UNIT bytes that follow each other stay together; 128 bytes per thread
//     pieces PIECE UNIT RANGE MS
//       like units, but PIECE bytes per thread
//     woven PIECE TOGETHER MS
//       in order, PIECE bytes per thread, but 32 threads take turns: each reads TOGETHER bytes that
//       follow those of the thread before it, then all go on behind the last one
//     moved SHIFT UNIT RANGE MS
//       like units, but all addresses are SHIFT bytes higher
//     sparse EVERY RANGE MS
//       like read with 128 bytes per thread, but only one page of every EVERY is read
//     idle MS
//   scatter --check   compare what the kernel reads with the same reads on the CPU
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

enum { BUFFER_BITS = 30, PAGE_BITS = 14, WARM_UP_MS = 30, MAX_SHIFT = 1 << PAGE_BITS };

typedef struct {
  uint32_t vectors;     // of 32 bytes in a piece
  uint32_t unit_bits;   // 2^unit_bits pieces stay together, in order
  uint32_t range_bits;  // 2^range_bits units are shuffled among each other
  uint32_t kept_bits;   // 2^kept_bits bytes are read in every page
  uint32_t work;
  uint32_t pieces;
  uint32_t skip_bits;  // one page of every 2^skip_bits is read
  uint32_t woven;      // vectors of 32 bytes that a thread reads before the next one's follow
} scatter_args;

static NSString *const kSource = @R"(
#include <metal_stdlib>
using namespace metal;

constant bool kCheck [[function_constant(0)]];
constant bool kWoven [[function_constant(1)]];

struct scatter_args {
  uint vectors, unit_bits, range_bits, kept_bits, work, pieces, skip_bits, woven;
};

// A fixed, random-looking order of 2^bits numbers. It needs no table, so it reads no memory.
static inline uint shuffled(uint x, uint bits) {
  const uint mask = (1u << bits) - 1, shift = (bits + 1) / 2;
  for (uint round = 1; round <= 4; round++) {
    x = (x * 0x9E3779B1u + 0x7F4A7C15u * round) & mask;
    x ^= x >> shift;
  }
  return x;
}

kernel void scatter(device const uchar *data [[buffer(0)]], device atomic_uint *out [[buffer(1)]],
                    constant scatter_args &a [[buffer(2)]], uint id [[thread_position_in_grid]]) {
  const uint unit = id >> a.unit_bits, inside = unit & ((1u << a.range_bits) - 1);
  const uint moved = (unit - inside) + (a.range_bits == 0 ? 0 : shuffled(inside, a.range_bits));
  const uint piece = (moved << a.unit_bits) | (id & ((1u << a.unit_bits) - 1));
  const ulong at = ulong(piece) * a.vectors * 32;  // if the parts that are read were contiguous
  const ulong page = at >> a.kept_bits;
  const uint slot = (uint(page) * 0x9E3779B1u >> 16) & ((1u << (14 - a.kept_bits)) - 1);
  device const ulong4 *p = (device const ulong4 *)(
      data + (page << (14 + a.skip_bits)) + (ulong(slot) << a.kept_bits) + (at & ((1ul << a.kept_bits) - 1)));
  device const ulong4 *together =
      (device const ulong4 *)data + ulong(id / 32) * 32 * a.vectors + (id % 32) * a.woven;
  ulong4 bits = 0;
  float extra = 0;
  for (uint i = 0; i < a.vectors; i++) {
    const ulong4 v = kWoven ? together[(i / a.woven) * (32 * a.woven) + i % a.woven] : p[i];
    bits ^= v;
    for (uint k = 0; k < a.work; k++) extra = fma(extra, 0.75f, float(uint(v.x) & 0xFFFF));
  }
  const ulong folded = bits.x ^ bits.y ^ bits.z ^ bits.w;
  if (kCheck) {
    atomic_fetch_xor_explicit(&out[0], uint(folded), memory_order_relaxed);
    atomic_fetch_xor_explicit(&out[1], uint(folded >> 32), memory_order_relaxed);
  } else if (all(bits == ulong4(0x123456789ABCDEFul)) || extra == 12345.678f) {
    // Practically never true, but the compiler has to read and compute everything to find out.
    atomic_store_explicit(&out[0], id, memory_order_relaxed);
  }
}
)";

static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> state, woven_state;
static id<MTLBuffer> data, output;

static bool power_of_two(unsigned x) { return x != 0 && (x & (x - 1)) == 0; }

static bool plan(unsigned piece, unsigned unit, unsigned range, unsigned part, unsigned every,
                 unsigned work, scatter_args *a) {
  const unsigned page = 1u << PAGE_BITS;
  if (!power_of_two(piece) || !power_of_two(part) || (range != 0 && !power_of_two(range))) {
    return false;
  }
  if (!power_of_two(unit) || unit < piece || (part > 1 && unit != piece)) return false;
  if (piece < 32 || part > page / 128 || range > 1u << BUFFER_BITS || work > 1000) return false;
  if (part > 1 && (piece > page / part || (range != 0 && range < page))) return false;
  if (!power_of_two(every) || every > 64 || (every > 1 && range / every < page)) return false;
  const unsigned together = range / part / every / unit;
  a->vectors = piece / 32;
  a->unit_bits = (uint32_t)__builtin_ctz(unit / piece);
  a->range_bits = together > 1 ? (uint32_t)__builtin_ctz(together) : 0;
  a->kept_bits = (uint32_t)(PAGE_BITS - __builtin_ctz(part));
  a->work = work;
  a->pieces = (1u << BUFFER_BITS) / part / every / piece;
  a->skip_bits = (uint32_t)__builtin_ctz(every);
  a->woven = 0;
  return true;
}

static bool plan_woven(unsigned piece, unsigned together, scatter_args *a) {
  if (!power_of_two(together) || together < 32 || together > piece || piece > 1u << PAGE_BITS) return false;
  if (!plan(piece, piece, 0, 1, 1, 0, a)) return false;
  a->woven = together / 32;
  return true;
}

static id<MTLCommandBuffer> submit(const scatter_args *a, size_t shift, long passes) {
  id<MTLCommandBuffer> commands = [queue commandBuffer];
  id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
  [encoder setComputePipelineState:a->woven != 0 ? woven_state : state];
  [encoder setBuffer:data offset:shift atIndex:0];
  [encoder setBuffer:output offset:0 atIndex:1];
  [encoder setBytes:a length:sizeof *a atIndex:2];
  for (long pass = 0; pass < passes; pass++) {
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [encoder dispatchThreads:MTLSizeMake(a->pieces, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
  [encoder endEncoding];
  [commands commit];
  return commands;
}

static void finish(id<MTLCommandBuffer> commands) {
  [commands waitUntilCompleted];
  if (commands.status != MTLCommandBufferStatusCompleted) {
    fprintf(stderr, "scatter: GPU run failed: %s\n",
            commands.error.localizedDescription.UTF8String);
    exit(1);
  }
}

static int serve(void) {
  char line[256];
  while (fgets(line, sizeof line, stdin) != NULL) {
    @autoreleasepool {
      unsigned piece, unit, range, part, work, shift = 0, every = 1, together;
      double ms;
      if (strncmp(line, "idle", 4) == 0 && sscanf(strrchr(line, ' '), "%lf", &ms) == 1) {
        const uint64_t start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        [NSThread sleepForTimeInterval:ms / 1e3];
        printf("{\"bytes\":0,\"t0_ns\":%llu,\"t1_ns\":%llu}\n", start,
               clock_gettime_nsec_np(CLOCK_UPTIME_RAW));
        fflush(stdout);
        continue;
      }
      scatter_args a;
      bool known = sscanf(line, "read %u %u %u %u %lf", &piece, &range, &part, &work, &ms) == 5;
      if (known) {
        unit = piece;
      } else {
        piece = 128;
        known = sscanf(line, "units %u %u %u %lf", &unit, &range, &work, &ms) == 4;
        if (!known) {
          work = 0;
          known = sscanf(line, "pieces %u %u %u %lf", &piece, &unit, &range, &ms) == 4;
        }
        if (!known) {
          known = sscanf(line, "moved %u %u %u %lf", &shift, &unit, &range, &ms) == 4 &&
                  shift <= MAX_SHIFT && shift % 32 == 0;
        }
        if (!known) {
          shift = 0;
          unit = 128;
          known = sscanf(line, "sparse %u %u %lf", &every, &range, &ms) == 3;
        }
        part = 1;
      }
      known = known && plan(piece, unit, range, part, every, work, &a);
      if (!known && sscanf(line, "woven %u %u %lf", &piece, &together, &ms) == 3) {
        known = plan_woven(piece, together, &a);
      }
      if (!known || !(ms > 0 && ms <= 1000)) {
        fprintf(stderr, "scatter: bad command: %s", line);
        return 2;
      }
      id<MTLCommandBuffer> trial = submit(&a, shift, 1);
      finish(trial);
      const double pass_ms = (trial.GPUEndTime - trial.GPUStartTime) * 1e3;
      // Queue both at once: the GPU keeps running, so the timed part starts at full clock speed.
      id<MTLCommandBuffer> warm = submit(&a, shift, MAX(1, lround(WARM_UP_MS / pass_ms)));
      const long passes = MAX(1, lround(ms / pass_ms));
      id<MTLCommandBuffer> timed = submit(&a, shift, passes);
      finish(warm);
      finish(timed);
      printf("{\"bytes\":%zu,\"passes\":%ld,\"warm\":true,\"t0_ns\":%.0f,\"t1_ns\":%.0f}\n",
             (size_t)a.pieces * piece * (size_t)passes, passes, timed.GPUStartTime * 1e9,
             timed.GPUEndTime * 1e9);
      fflush(stdout);
    }
  }
  return 0;
}

static int check(void) {
  // the last number: bytes that a thread reads before the next one's follow, or 0
  const unsigned kinds[][6] = {
      {128, 128, 0, 1, 1, 0},
      {128, 128, 1 << 14, 1, 1, 0},
      {128, 128, 1 << 26, 1, 1, 0},
      {4096, 4096, 1 << 30, 1, 1, 0},
      {128, 128, 1 << 14, 16, 1, 0},
      {128, 128, 1 << 30, 16, 1, 0},
      {1024, 1024, 0, 16, 1, 0},
      {128, 2048, 1 << 26, 1, 1, 0},
      {128, 1 << 20, 1 << 26, 1, 1, 0},
      {128, 128, 1 << 30, 1, 16, 0},
      {128, 128, 1 << 26, 1, 4, 0},
      {32, 32, 0, 1, 1, 0},
      {32, 128, 1 << 26, 1, 1, 0},
      {2048, 2048, 0, 1, 1, 0},
      {128, 128, 0, 1, 1, 32},
      {512, 512, 0, 1, 1, 32},
      {512, 512, 0, 1, 1, 128}};
  int failures = 0;
  for (size_t k = 0; k < sizeof kinds / sizeof *kinds; k++) {
    const unsigned part = kinds[k][3], every = kinds[k][4];
    scatter_args a;
    if (!plan(kinds[k][0], kinds[k][1], kinds[k][2], part, every, 0, &a)) return 1;
    if (kinds[k][5] != 0 && !plan_woven(kinds[k][0], kinds[k][5], &a)) return 1;
    // The order does not change the result, so this finds pieces that are read twice or never.
    const size_t kept = (1u << PAGE_BITS) / part;
    uint64_t want = 0;
    for (size_t page = 0; page < ((1u << BUFFER_BITS) >> PAGE_BITS) / every; page++) {
      const size_t slot = ((uint32_t)page * 0x9E3779B1u >> 16) & (part - 1);
      const uint64_t *p = (const uint64_t *)((const char *)data.contents +
                                             (page * every << PAGE_BITS) + slot * kept);
      for (size_t i = 0; i < kept / sizeof *p; i++) want ^= p[i];
    }
    memset(output.contents, 0, output.length);
    finish(submit(&a, 0, 1));
    const uint32_t *out = output.contents;
    const bool ok = (((uint64_t)out[1] << 32) | out[0]) == want;
    failures += !ok;
    printf("{\"piece\":%u,\"unit\":%u,\"range\":%u,\"part\":%u,\"every\":%u,\"woven\":%u,\"ok\":%s}\n",
           kinds[k][0], kinds[k][1], kinds[k][2], part, every, kinds[k][5], ok ? "true" : "false");
  }
  return failures == 0 ? 0 : 1;
}

int main(int argc, char **argv) {
  @autoreleasepool {
    const bool checking = argc == 2 && strcmp(argv[1], "--check") == 0;
    if (argc != 1 && !checking) {
      fprintf(stderr, "usage: scatter [--check]\n");
      return 2;
    }
    NSError *error = nil;
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    queue = [device newCommandQueue];
    id<MTLLibrary> library = [device newLibraryWithSource:kSource options:nil error:&error];
    for (int k = 0; library != nil && k < 2; k++) {
      const bool woven = k == 1;
      MTLFunctionConstantValues *constants = [MTLFunctionConstantValues new];
      [constants setConstantValue:&checking type:MTLDataTypeBool atIndex:0];
      [constants setConstantValue:&woven type:MTLDataTypeBool atIndex:1];
      id<MTLFunction> function = [library newFunctionWithName:@"scatter"
                                               constantValues:constants
                                                        error:&error];
      if (function == nil) break;
      *(woven ? &woven_state : &state) = [device newComputePipelineStateWithFunction:function
                                                                               error:&error];
    }
    data = [device newBufferWithLength:(1ul << BUFFER_BITS) + MAX_SHIFT
                               options:MTLResourceStorageModeShared];
    output = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
    const bool ready = state != nil && woven_state.threadExecutionWidth == 32;
    if (!ready || queue == nil || data == nil || output == nil) {
      fprintf(stderr, "scatter: setup failed: %s\n", error.localizedDescription.UTF8String);
      return 1;
    }
    uint64_t *words = data.contents, seed = 88172645463325252ull;
    for (size_t i = 0; i < data.length / sizeof *words; i++) {
      seed ^= seed << 13;
      seed ^= seed >> 7;
      seed ^= seed << 17;
      words[i] = seed;
    }
    return checking ? check() : serve();
  }
}
