// Keeps four CPU cores busy, either taking DRAM bandwidth or not, so that the two can be compared.
//
// Each line on stdin is the number of bytes per thread to read over and over: a large buffer comes
// from DRAM, a small one from the cache, and the instructions are the same. 0 lets the threads
// sleep. Every line is answered with "{}".
#include <arm_neon.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum { THREADS = 4 };
#define SLICE ((size_t)256 << 20)

static uint64_t *buffer;
static _Atomic size_t active;
static _Atomic uint64_t sink;
static pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t changed = PTHREAD_COND_INITIALIZER;

static void *run(void *argument) {
  const uint64_t *own = buffer + (size_t)(uintptr_t)argument * (SLICE / sizeof *buffer);
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
  for (;;) {
    pthread_mutex_lock(&mutex);
    while (active == 0) pthread_cond_wait(&changed, &mutex);
    pthread_mutex_unlock(&mutex);
    uint64x2_t mixed = vdupq_n_u64(0);
    for (size_t bytes; (bytes = active) != 0;) {
      // At most 1 MB between looks at `active`, so that a new line takes effect at once.
      static _Thread_local size_t at;
      if (at >= bytes) at = 0;
      const size_t end = at + ((size_t)1 << 20) < bytes ? at + ((size_t)1 << 20) : bytes;
      for (; at < end; at += 64) {
        const uint64_t *p = own + at / sizeof *own;
        mixed = veorq_u64(mixed, veorq_u64(veorq_u64(vld1q_u64(p), vld1q_u64(p + 2)),
                                           veorq_u64(vld1q_u64(p + 4), vld1q_u64(p + 6))));
      }
    }
    atomic_fetch_xor(&sink, vgetq_lane_u64(mixed, 0) ^ vgetq_lane_u64(mixed, 1));
  }
  return NULL;
}

int main(void) {
  if (posix_memalign((void **)&buffer, 16384, SLICE * THREADS) != 0) {
    fprintf(stderr, "rival: out of memory\n");
    return 1;
  }
  // Every line gets a different value, so that no page or line is a copy of another.
  for (size_t i = 0; i < SLICE * THREADS / sizeof *buffer; i++) buffer[i] = i * 0x9E3779B97F4A7C15u;
  for (uintptr_t i = 0; i < THREADS; i++) {
    pthread_t thread;
    if (pthread_create(&thread, NULL, run, (void *)i) != 0) {
      fprintf(stderr, "rival: cannot start a thread\n");
      return 1;
    }
  }
  char line[64];
  while (fgets(line, sizeof line, stdin) != NULL) {
    char *rest;
    const unsigned long long bytes = strtoull(line, &rest, 10);
    if (rest == line || bytes > SLICE || bytes % 64 != 0) {
      fprintf(stderr, "rival: bad size: %s", line);
      return 2;
    }
    pthread_mutex_lock(&mutex);
    active = (size_t)bytes;
    pthread_cond_broadcast(&changed);
    pthread_mutex_unlock(&mutex);
    puts("{}");
    fflush(stdout);
  }
  return 0;
}
