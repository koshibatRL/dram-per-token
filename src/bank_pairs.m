// Times pairs of reads that are sent to DRAM together, and finds the pairs that need the same bank.
// A bank has one open row, so a second row has to wait until the first one is closed.
//
//   bank_pairs SEED     prints one JSON line
//
// The memory is mapped uncached for the CPU. Every line is read once per sweep over 256 MB, more
// than the cache in front of DRAM holds. So the reads reach DRAM, and no row is opened repeatedly.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <pthread.h>

enum { LINE = 128, BLOCK = 256, PAGE = 16384, LINES = 1 << 21, PAIRS = LINES / 2, ROUNDS = 8, SWEEPS = 32 };
enum { BIN_NS = 4, BINS = 100, MAX_TICKS = 12 };  // beyond 500 ns, something else ran
static const double kTickNs = 1e3 / 24, kSlowNs = 40;

static char *memory;
static uint64_t seed;
static uint32_t *order;  // in which the pairs are read; new for every sweep

static uint64_t next_random(void) {
  seed ^= seed << 13;
  seed ^= seed >> 7;
  seed ^= seed << 17;
  return seed;
}

static void shuffle(uint32_t *x, size_t n) {
  for (size_t i = n - 1; i > 0; i--) {
    const size_t j = next_random() % (i + 1);
    const uint32_t t = x[i];
    x[i] = x[j];
    x[j] = t;
  }
}

static inline uint64_t ticks(void) {
  uint64_t t;
  __asm__ volatile("isb\n mrs %0, cntvct_el0\n isb" : "=r"(t)::"memory");
  return t;
}

// pairs[2 i] and pairs[2 i + 1] are read together; ns[i] gets the mean time until both are there.
static void measure(const uint32_t *pairs, float *ns) {
  uint32_t *sum = calloc(PAIRS, sizeof *sum), *kept = calloc(PAIRS, sizeof *kept);
  for (int sweep = -1; sweep < SWEEPS; sweep++) {
    shuffle(order, PAIRS);
    for (size_t k = 0; k < PAIRS; k++) {
      const uint32_t i = order[k];
      const char *a = memory + (size_t)pairs[2 * i] * LINE;
      const char *b = memory + (size_t)pairs[2 * i + 1] * LINE;
      const uint64_t start = ticks();
      __asm__ volatile("ldr xzr, [%0]\n ldr xzr, [%1]\n dsb sy" ::"r"(a), "r"(b) : "memory");
      const uint64_t took = ticks() - start;
      if (sweep < 0 || took > MAX_TICKS) continue;
      sum[i] += (uint32_t)took;
      kept[i]++;
    }
  }
  for (size_t i = 0; i < PAIRS; i++) ns[i] = (float)(sum[i] * kTickNs / MAX(1, kept[i]));
  free(sum);
  free(kept);
}

static int by_value(const void *a, const void *b) {
  const float x = *(const float *)a, y = *(const float *)b;
  return (x > y) - (x < y);
}

static float middle(const float *ns, size_t n) {
  float *copy = malloc(n * sizeof *copy);
  memcpy(copy, ns, n * sizeof *copy);
  qsort(copy, n, sizeof *copy, by_value);
  const float found = copy[n / 2];
  free(copy);
  return found;
}

typedef struct {
  size_t pairs, slow;
  double slow_sum;  // nanoseconds beyond the usual pair
} tally;

static void count(tally *t, float beyond) {
  t->pairs++;
  if (beyond > kSlowNs) {
    t->slow++;
    t->slow_sum += beyond;
  }
}

static void print_tally(const char *name, tally t) {
  printf("\"%s\":{\"pairs\":%zu,\"slow\":%zu,\"extra_ns\":%.1f},", name, t.pairs, t.slow,
         t.slow > 0 ? t.slow_sum / t.slow : 0);
}

int main(int argc, char **argv) {
  @autoreleasepool {
    seed = argc == 2 ? strtoull(argv[1], NULL, 10) * 0x9E3779B97F4A7C15ull : 0;
    if (seed == 0) {
      fprintf(stderr, "usage: bank_pairs SEED, from 1\n");
      return 2;
    }
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    id<MTLBuffer> buffer = [MTLCreateSystemDefaultDevice()
        newBufferWithLength:(size_t)LINES * LINE
                    options:MTLResourceStorageModeShared | MTLResourceCPUCacheModeWriteCombined];
    memory = buffer.contents;
    if (memory == NULL) return 1;
    memset(memory, 1, (size_t)LINES * LINE);
    order = malloc(PAIRS * sizeof *order);
    for (uint32_t i = 0; i < PAIRS; i++) order[i] = i;
    uint32_t *pairs = malloc(LINES * sizeof *pairs);
    float *ns = malloc(PAIRS * sizeof *ns);
    size_t histogram[BINS] = {0};
    tally random = {0}, related = {0}, unrelated = {0}, page = {0}, neighbours = {0};

    // Every line gets a random partner, several times over. Remember the first two slow partners.
    uint32_t(*slow)[2] = malloc(LINES * sizeof *slow);
    memset(slow, 0xFF, LINES * sizeof *slow);
    for (uint32_t i = 0; i < LINES; i++) pairs[i] = i;
    float usual = 0;
    for (int round = 0; round < ROUNDS; round++) {
      shuffle(pairs, LINES);
      measure(pairs, ns);
      usual = middle(ns, PAIRS);
      for (size_t i = 0; i < PAIRS; i++) {
        count(&random, ns[i] - usual);
        histogram[MIN(BINS - 1, (int)(ns[i] / BIN_NS))]++;
        if (ns[i] - usual <= kSlowNs) continue;
        for (int side = 0; side < 2; side++) {
          uint32_t *mine = slow[pairs[2 * i + side]];
          mine[mine[0] == UINT32_MAX ? 0 : 1] = pairs[2 * i + 1 - side];
        }
      }
    }

    // If slow means "same bank", then two lines that were slow with a third are slow together.
    bool *taken = calloc(LINES, sizeof *taken);
    size_t used = 0;
    for (size_t i = 0; i < LINES; i++) {
      const uint32_t a = slow[i][0], b = slow[i][1];
      if (b == UINT32_MAX || a == b || taken[a] || taken[b]) continue;
      taken[a] = taken[b] = true;
      pairs[used++] = a;
      pairs[used++] = b;
    }
    const size_t chosen = used / 2;
    for (uint32_t i = 0; i < LINES; i++) {
      if (!taken[i]) pairs[used++] = i;
    }
    shuffle(pairs + 2 * chosen, LINES - 2 * chosen);
    measure(pairs, ns);
    usual = middle(ns, PAIRS);
    for (size_t i = 0; i < PAIRS; i++) count(i < chosen ? &related : &unrelated, ns[i] - usual);

    // Partners from the same 16 KB page, which is contiguous in physical memory.
    const uint32_t per_page = PAGE / LINE;
    for (uint32_t i = 0; i < LINES; i++) pairs[i] = i;
    for (uint32_t p = 0; p < LINES / per_page; p++) shuffle(pairs + p * per_page, per_page);
    measure(pairs, ns);
    usual = middle(ns, PAIRS);
    double block_sum = 0, other_sum = 0, apart_sum[PAGE / BLOCK] = {0};
    size_t apart_pairs[PAGE / BLOCK] = {0};
    for (size_t i = 0; i < PAIRS; i++) {
      const bool same_block = (pairs[2 * i] ^ pairs[2 * i + 1]) == 1;
      count(same_block ? &neighbours : &page, ns[i] - usual);
      *(same_block ? &block_sum : &other_sum) += ns[i] - usual;
      // Address bits are combined by XOR, so what two blocks share depends on the XOR of their numbers.
      const uint32_t apart = (pairs[2 * i] ^ pairs[2 * i + 1]) * LINE / BLOCK;
      apart_sum[apart] += ns[i] - usual;
      apart_pairs[apart]++;
    }

    printf("{\"usual_ns\":%.1f,", usual);
    print_tally("random", random);
    print_tally("related", related);
    print_tally("unrelated", unrelated);
    print_tally("page", page);
    printf("\"same_256_bytes\":{\"pairs\":%zu,\"mean_extra_ns\":%.1f},\"page_mean_extra_ns\":%.1f,",
           neighbours.pairs, block_sum / neighbours.pairs, other_sum / page.pairs);
    printf("\"extra_ns_by_xor_of_blocks\":[");
    for (int i = 0; i < PAGE / BLOCK; i++) {
      printf("%s%.2f", i > 0 ? "," : "", apart_sum[i] / apart_pairs[i]);
    }
    printf("],\"bin_ns\":%d,\"histogram\":[", BIN_NS);
    for (int i = 0; i < BINS; i++) printf("%s%zu", i > 0 ? "," : "", histogram[i]);
    printf("]}\n");
  }
  return 0;
}
