// Prints cumulative DRAM traffic as CSV at a fixed interval until stopped.
#include <errno.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>

#include "dcs.h"

static volatile sig_atomic_t stop_requested = 0;

static void on_signal(int signal_number) {
  (void)signal_number;
  stop_requested = 1;
}

static int usage(void) {
  fprintf(stderr, "usage: sampler [--interval-ms N] [--duration-s N] | --list\n");
  return 2;
}

static int parse_positive(const char *text, double min, double *out) {
  char *end = NULL;
  errno = 0;
  double value = strtod(text, &end);
  if (errno != 0 || end == text || *end != '\0' || !(value >= min) || value > 1e6) return -1;
  *out = value;
  return 0;
}

int main(int argc, char **argv) {
  double interval_ms = 5, duration_s = 0;
  int list = 0;
  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "--list") == 0) {
      list = 1;
    } else if (strcmp(argv[i], "--interval-ms") == 0 && i + 1 < argc) {
      if (parse_positive(argv[++i], 0.25, &interval_ms) != 0) return usage();
    } else if (strcmp(argv[i], "--duration-s") == 0 && i + 1 < argc) {
      if (parse_positive(argv[++i], 0.001, &duration_s) != 0) return usage();
    } else {
      return usage();
    }
  }

  char err[256] = "";
  if (list) {
    if (dcs_list(stdout, err, sizeof err) == 0) return 0;
    fprintf(stderr, "sampler: %s\n", err);
    return 1;
  }
  dcs_reader *reader = dcs_open(err, sizeof err);
  if (reader == NULL) {
    fprintf(stderr, "sampler: %s\n", err);
    return 1;
  }

  struct sigaction action = {.sa_handler = on_signal};
  sigaction(SIGINT, &action, NULL);
  sigaction(SIGTERM, &action, NULL);
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);

  printf("t_ns,call_ns");
  for (int i = 0; i < DCS_COLUMNS; i++) printf(",%s", dcs_column_name(i));
  printf("\n");

  mach_timebase_info_data_t timebase;
  mach_timebase_info(&timebase);
  const double ticks_per_ms = 1e6 * timebase.denom / timebase.numer;
  const uint64_t step = (uint64_t)(interval_ms * ticks_per_ms);
  const uint64_t begin = mach_absolute_time();
  const uint64_t finish = duration_s > 0 ? begin + (uint64_t)(duration_s * 1e3 * ticks_per_ms) : 0;
  uint64_t deadline = begin;
  unsigned long samples = 0, skipped = 0;
  int status = 0;

  for (;;) {
    // Read the flag first: a stop request is always followed by one more sample, so the output
    // covers everything up to the moment the caller asked to stop.
    const int last = stop_requested;
    dcs_sample sample;
    if (dcs_read(reader, &sample) != 0) {
      fprintf(stderr, "sampler: a counter disappeared while reading\n");
      status = 1;
      break;
    }
    printf("%llu,%llu", sample.t_ns, sample.call_ns);
    for (int i = 0; i < DCS_COLUMNS; i++) printf(",%lld", sample.bytes[i]);
    printf("\n");
    if (fflush(stdout) != 0) {
      status = 1;
      break;
    }
    samples++;
    if (last) break;

    uint64_t now = mach_absolute_time();
    if (finish != 0 && now >= finish) break;
    deadline += step;
    while (deadline <= now) {  // keep the grid instead of bunching late samples
      deadline += step;
      skipped++;
    }
    if (!stop_requested) mach_wait_until(deadline);
  }
  fprintf(stderr, "sampler: %lu samples, %lu skipped\n", samples, skipped);
  dcs_close(reader);
  return status;
}
