// Moves a known number of bytes through a buffer and reports when, as one JSON line.
#include <arm_neon.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t now_ns(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

static uint64_t read_pass(const uint64_t *buf, size_t words) {
  uint64x2_t acc = vdupq_n_u64(0);
  for (size_t i = 0; i < words; i += 8) {
    acc = veorq_u64(acc, veorq_u64(veorq_u64(vld1q_u64(buf + i), vld1q_u64(buf + i + 2)),
                                   veorq_u64(vld1q_u64(buf + i + 4), vld1q_u64(buf + i + 6))));
  }
  return vgetq_lane_u64(acc, 0) ^ vgetq_lane_u64(acc, 1);
}

// Every line gets a different non-zero value, so no zero-fill shortcut applies.
static void write_pass(uint64_t *buf, size_t words, uint64_t seed) {
  for (size_t i = 0; i < words; i += 8) {
    uint64x2_t v = vdupq_n_u64((i + seed) * 0x9E3779B97F4A7C15ull | 1);
    vst1q_u64(buf + i, v);
    vst1q_u64(buf + i + 2, v);
    vst1q_u64(buf + i + 4, v);
    vst1q_u64(buf + i + 6, v);
  }
}

typedef enum { MODE_READ, MODE_WRITE, MODE_ZERO } load_mode;

typedef struct {
  load_mode mode;
  uint64_t *buf;
  size_t words;
  uint64_t stop_ns;
  uint64_t passes;
  uint64_t sink;
} worker;

// Each worker repeats whole passes over its own slice until the time is up.
static void *run_worker(void *argument) {
  worker *w = argument;
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
  do {
    if (w->mode == MODE_READ) {
      w->sink ^= read_pass(w->buf, w->words);
    } else if (w->mode == MODE_WRITE) {
      write_pass(w->buf, w->words, w->passes + 2);
    } else {
      memset(w->buf, 0, w->words * sizeof(uint64_t));
      __asm__ volatile("" : : "r"(w->buf) : "memory");
    }
    w->passes++;
  } while (now_ns() < w->stop_ns);
  return NULL;
}

enum { THREADS = 4 };

int main(int argc, char **argv) {
  if (argc != 4) {
    fprintf(stderr, "usage: known_load read|write|zero MEGABYTES SECONDS\n");
    return 2;
  }
  const char *name = argv[1];
  const long megabytes = strtol(argv[2], NULL, 10);
  const double seconds = strtod(argv[3], NULL);
  load_mode mode;
  if (strcmp(name, "read") == 0) {
    mode = MODE_READ;
  } else if (strcmp(name, "write") == 0) {
    mode = MODE_WRITE;
  } else if (strcmp(name, "zero") == 0) {
    mode = MODE_ZERO;
  } else {
    fprintf(stderr, "known_load: unknown mode %s\n", name);
    return 2;
  }
  if (megabytes < THREADS || megabytes > 4096 || !(seconds > 0 && seconds <= 60)) {
    fprintf(stderr, "known_load: bad size or duration\n");
    return 2;
  }
  const size_t slice_words = ((size_t)megabytes << 20) / sizeof(uint64_t) / THREADS;
  const size_t slice_bytes = slice_words * sizeof(uint64_t);
  uint64_t *buf = NULL;
  if (posix_memalign((void **)&buf, 16384, slice_bytes * THREADS) != 0) {
    fprintf(stderr, "known_load: out of memory\n");
    return 1;
  }
  write_pass(buf, slice_words * THREADS, 1);  // commit every page before timing

  worker workers[THREADS];
  pthread_t threads[THREADS];
  const uint64_t t0 = now_ns();
  for (int i = 0; i < THREADS; i++) {
    workers[i] = (worker){.mode = mode,
                          .buf = buf + slice_words * (size_t)i,
                          .words = slice_words,
                          .stop_ns = t0 + (uint64_t)(seconds * 1e9)};
    if (pthread_create(&threads[i], NULL, run_worker, &workers[i]) != 0) {
      fprintf(stderr, "known_load: cannot start a thread\n");
      return 1;
    }
  }
  uint64_t passes = 0;
  volatile uint64_t sink = 0;
  for (int i = 0; i < THREADS; i++) {
    pthread_join(threads[i], NULL);
    passes += workers[i].passes;
    sink ^= workers[i].sink;
  }
  const uint64_t t1 = now_ns();
  printf("{\"mode\":\"%s\",\"megabytes\":%ld,\"bytes\":%llu,\"t0_ns\":%llu,\"t1_ns\":%llu}\n", name,
         megabytes, passes * slice_bytes, t0, t1);
  free(buf);
  return 0;
}
