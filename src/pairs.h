// Times pairs of reads that are sent to DRAM together. Shared by bank_pairs.m and row_mates.m.
//
// The memory is mapped uncached for the CPU. Every line is read once per sweep over 256 MB, more
// than the cache in front of DRAM holds. So the reads reach DRAM, and no row is opened repeatedly.
#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <pthread.h>

enum { LINE = 128, BLOCK = 256, PAGE = 16384, LINES = 1 << 21, PAIRS = LINES / 2 };
enum { MAX_TICKS = 12 };  // beyond 500 ns, something else ran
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
static void measure(const uint32_t *pairs, int sweeps, float *ns) {
  uint32_t *sum = calloc(PAIRS, sizeof *sum), *kept = calloc(PAIRS, sizeof *kept);
  for (int sweep = -1; sweep < sweeps; sweep++) {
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

static id<MTLBuffer> map_memory(id<MTLDevice> device, uint64_t chosen) {
  seed = chosen * 0x9E3779B97F4A7C15ull;
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
  id<MTLBuffer> buffer =
      [device newBufferWithLength:(size_t)LINES * LINE
                          options:MTLResourceStorageModeShared | MTLResourceCPUCacheModeWriteCombined];
  memory = buffer.contents;
  order = malloc(PAIRS * sizeof *order);
  if (memory == NULL || order == NULL) {
    fprintf(stderr, "no memory\n");
    exit(1);
  }
  memset(memory, 1, (size_t)LINES * LINE);
  for (uint32_t i = 0; i < PAIRS; i++) order[i] = i;
  return buffer;
}
