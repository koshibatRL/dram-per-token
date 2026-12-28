// Finds the blocks of 256 bytes that lie in the same row of DRAM, and reads blocks in a given order.
//
//   row_mates SEED     read one command per line, answer each with one JSON line:
//     random           pair the pages at random and find the blocks that collide
//     apart K          the same, but page p is paired with p ^ K
//     within FILE      compare all pages that share their banks and find those that share rows.
//                      FILE has 32 bits for every page: 64 times its group, plus the XOR that turns
//                      its block numbers into numbers of banks; or -1
//     order N FILE     what "read N" reads: the numbers of blocks, 32 bits each
//     read N MS        read these blocks on the GPU, those that follow each other together
//     sum N            the same once; the XOR of all that was read, for tests
//     cold N RUNS      read them once, RUNS times, each time after 128 MB of other data
//     fill             write other data to every block, for tests
//     idle MS
//
// Two pages are compared by letting block a of one meet block g a of the other, a product in
// GF(64). So each of the 64 XORs of two block numbers occurs once for each half of a block.
#include "pairs.h"

enum { PAGES = LINES / (PAGE / LINE), PER_PAGE = PAGE / BLOCK, SWEEPS = 8, ORDERS = 5 };
enum { WARM_UP_MS = 30, HALVES = BLOCK / LINE };
static const double kCollideNs = 35;
// Two blocks in one row are back 58 ns sooner than two in different rows of a bank.
static const double kMaybeNs = 25, kSameRowNs = 29;
// A single look misses about 1 of 20 pairs of near pages that share a row and 1 of 7 of others.
enum { PER_PAGE_LINES = PAGE / LINE, LOOKS = 4, AGAIN = 16, HISTOGRAM = 40, HISTOGRAM_NS = 4 };
// A row has room for 8 blocks, so a page shares its rows with a few others.
enum { MOST_MATES = PAGES * 16 };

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

typedef struct {
  uint32_t a, b;
  float sooner;  // than two rows of a bank, ns
} mates;

// The line of a page in a bank. A slot is a bank, in the numbering of the group, and half a block.
static uint32_t line_of(uint32_t page, uint32_t where, uint32_t slot) {
  return (page * PER_PAGE + ((slot / HALVES) ^ (where % PER_PAGE))) * HALVES + slot % HALVES;
}

// Every line has to be in one pair. Those that are left over are paired with each other.
static void measure_some(uint32_t *pairs, size_t used, float *ns) {
  bool *taken = calloc(LINES, sizeof *taken);
  for (size_t i = 0; i < 2 * used; i++) taken[pairs[i]] = true;
  size_t next = 2 * used;
  for (uint32_t i = 0; i < LINES; i++) {
    if (!taken[i]) pairs[next++] = i;
  }
  free(taken);
  measure(pairs, SWEEPS, ns);
}

static void print_histogram(const char *name, const size_t *counts) {
  printf("\"%s\":[", name);
  for (int i = 0; i < HISTOGRAM; i++) printf("%s%zu", i > 0 ? "," : "", counts[i]);
  printf("]");
}

static int by_pages(const void *one, const void *other) {
  const mates *x = one, *y = other;
  if (x->a != y->a) return x->a < y->a ? -1 : 1;
  return (x->b > y->b) - (x->b < y->b);
}

static size_t *bin(size_t *counts, double sooner) {
  const long i = lround(sooner / HISTOGRAM_NS) + HISTOGRAM / 2;
  return &counts[MAX(0, MIN(HISTOGRAM - 1, i))];
}

static bool compare_within(const char *path) {
  NSData *file = [NSData dataWithContentsOfFile:@(path)];
  if (file.length != PAGES * sizeof(uint32_t)) return false;
  const uint32_t *where = file.bytes;
  uint32_t *groups[4], sizes[4] = {0}, largest = 0;
  for (int g = 0; g < 4; g++) groups[g] = malloc(PAGES * sizeof(uint32_t));
  for (uint32_t p = 0; p < PAGES; p++) {
    const uint32_t g = where[p] / PER_PAGE;
    if (g < 4) groups[g][sizes[g]++] = p;
  }
  for (int g = 0; g < 4; g++) largest = MAX(largest, sizes[g]);

  uint32_t *pairs = malloc(LINES * sizeof *pairs);
  float *ns = malloc(PAIRS * sizeof *ns);
  size_t first[HISTOGRAM] = {0}, second[HISTOGRAM] = {0}, tested = 0, found = 0, room = 1 << 20;
  mates *maybe = malloc(room * sizeof *maybe);
  double usual = 0;
  int measured = 0;
  // In round r, page i of a group meets page r - i. So every two pages meet once, in some slot.
  for (uint32_t turn = 0; turn / LOOKS * PER_PAGE_LINES < largest; turn++) {
    const uint32_t start = turn / LOOKS * PER_PAGE_LINES;
    const uint32_t look = turn % LOOKS * (PER_PAGE_LINES / LOOKS);
    size_t used = 0;
    for (int g = 0; g < 4; g++) {
      for (uint32_t slot = 0; slot < PER_PAGE_LINES && start + slot < sizes[g]; slot++) {
        for (uint32_t i = 0; i < sizes[g]; i++) {
          const uint32_t j = (start + slot + sizes[g] - i) % sizes[g];
          if (i >= j) continue;
          const uint32_t a = groups[g][i], b = groups[g][j];
          pairs[2 * used] = line_of(a, where[a], slot ^ look);
          pairs[2 * used++ + 1] = line_of(b, where[b], slot ^ look);
        }
      }
    }
    measure_some(pairs, used, ns);
    const float two_rows = middle(ns, used);
    usual += two_rows;
    measured++;
    if (look == 0) tested += used;
    for (size_t i = 0; i < used; i++) {
      const float sooner = two_rows - ns[i];
      ++*bin(first, sooner);
      if (sooner < kMaybeNs) continue;
      if (found == room) maybe = realloc(maybe, (room *= 2) * sizeof *maybe);
      maybe[found++] = (mates){pairs[2 * i] / PER_PAGE_LINES, pairs[2 * i + 1] / PER_PAGE_LINES, 0};
    }
  }
  usual /= measured;
  qsort(maybe, found, sizeof *maybe, by_pages);
  size_t different = 0;
  for (size_t i = 0; i < found; i++) {
    if (i == 0 || by_pages(&maybe[i], &maybe[i - 1]) != 0) maybe[different++] = maybe[i];
  }
  found = different;
  if (found > MOST_MATES) {  // looking at all of them again would take days
    fprintf(stderr, "row_mates: %zu pairs seem to share a row. Does something else use the memory?\n",
            found);
    exit(1);
  }

  // Look at those again, in other slots. Their number does not tell much about the usual time.
  uint32_t *next = calloc(PAGES, sizeof *next), *owner = malloc(PAIRS * sizeof *owner);
  const size_t wanted = found * AGAIN;
  size_t used = 0;
  for (size_t i = 0; i <= wanted; i++) {
    const mates m = i < wanted ? maybe[i % found] : (mates){0, 0, 0};
    const uint32_t slot = MAX(next[m.a], next[m.b]);
    if (i == wanted || slot == PER_PAGE_LINES) {
      if (used > 0) measure_some(pairs, used, ns);
      for (size_t k = 0; k < used; k++) maybe[owner[k]].sooner += (float)(usual - ns[k]) / AGAIN;
      memset(next, 0, PAGES * sizeof *next);
      used = 0;
      if (i == wanted) break;
      i--;
      continue;
    }
    next[m.a] = next[m.b] = slot + 1;
    pairs[2 * used] = line_of(m.a, where[m.a], slot);
    pairs[2 * used + 1] = line_of(m.b, where[m.b], slot);
    owner[used++] = (uint32_t)(i % found);
  }
  printf("{\"tested\":%zu,\"two_rows_ns\":%.1f,\"looked_again\":%zu,", tested, usual, found);
  print_histogram("sooner_first", first);
  printf(",\"mates\":[");
  bool any = false;
  for (size_t i = 0; i < found; i++) {
    ++*bin(second, maybe[i].sooner);
    if (maybe[i].sooner < kSameRowNs) continue;
    printf("%s[%u,%u]", any ? "," : "", maybe[i].a, maybe[i].b);
    any = true;
  }
  printf("],");
  print_histogram("sooner_again", second);
  printf("}\n");
  for (int g = 0; g < 4; g++) free(groups[g]);
  free(pairs), free(ns), free(maybe), free(next), free(owner);
  return true;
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

// No block may be left in a cache, or its bank has nothing to do. The other data also keeps the GPU
// at full clock speed.
static void read_cold(id<MTLBuffer> blocks, int runs) {
  enum { OTHER = 128 << 20 };
  static id<MTLBuffer> other, all;
  if (other == nil) {
    other = [device newBufferWithLength:OTHER options:MTLResourceStorageModeShared];
    all = [device newBufferWithLength:OTHER / BLOCK * sizeof(uint32_t)
                              options:MTLResourceStorageModeShared];
    if (other == nil || all == nil) {
      fprintf(stderr, "row_mates: not enough memory\n");
      exit(1);
    }
    memset(other.contents, 1, OTHER);
    for (uint32_t i = 0; i < OTHER / BLOCK; i++) ((uint32_t *)all.contents)[i] = i;
  }
  const id<MTLBuffer> mine = data;
  printf("{\"us\":[");
  for (int run = 0; run < runs; run++) {
    @autoreleasepool {
      data = other;
      id<MTLCommandBuffer> before = submit(reading, all, 1);
      data = mine;
      id<MTLCommandBuffer> timed = submit(reading, blocks, 1);
      finish(before);
      finish(timed);
      printf("%s%.1f", run > 0 ? "," : "", (timed.GPUEndTime - timed.GPUStartTime) * 1e6);
    }
  }
  printf("]}\n");
}

static int serve(void) {
  uint32_t *pages = malloc(PAGES * sizeof *pages);
  char line[1024], path[1000];
  int runs;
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
      } else if (sscanf(line, "within %999[^\n]", path) == 1 && compare_within(path)) {
        // printed there
      } else if (sscanf(line, "order %u %999[^\n]", &n, path) == 2 && n < ORDERS &&
                 load_order(n, path)) {
        printf("{\"blocks\":%zu}\n", orders[n].length / sizeof(uint32_t));
      } else if (sscanf(line, "read %u %lf", &n, &ms) == 2 && n < ORDERS && orders[n] != nil &&
                 ms > 0 && ms <= 1000) {
        read_for(orders[n], ms);
      } else if (sscanf(line, "cold %u %d", &n, &runs) == 2 && n < ORDERS && orders[n] != nil &&
                 runs > 0) {
        read_cold(orders[n], runs);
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
