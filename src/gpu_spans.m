// Records when the GPU ran each Metal command buffer of the process that loads this library.
//
// It changes nothing about that work except for one more completion handler per buffer.
#import "commits.h"
#import <os/lock.h>
#include <time.h>

enum { kCapacity = 1 << 16 };

typedef struct {
  int64_t committed_ns, start_ns, end_ns;  // the clock of time.monotonic_ns()
} Span;

static Span spans[kCapacity];
static int64_t seen;
static os_unfair_lock lock = OS_UNFAIR_LOCK_INIT;

static void before_commit(id<MTLCommandBuffer> buffer) {
  const int64_t now = (int64_t)clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
  [buffer addCompletedHandler:^(id<MTLCommandBuffer> done) {
    const Span span = {now, (int64_t)(done.GPUStartTime * 1e9), (int64_t)(done.GPUEndTime * 1e9)};
    os_unfair_lock_lock(&lock);
    if (seen < kCapacity) spans[seen] = span;
    seen++;
    os_unfair_lock_unlock(&lock);
  }];
}

// Returns 0, or 1 when there is no Metal device or the method is missing.
int gpu_spans_install(void) { return watch_commits(); }

// Copies the finished buffers since the last call and forgets them. Returns how many there were,
// which is more than `capacity` or 65536 when some did not fit.
int64_t gpu_spans_take(int64_t *out, int64_t capacity) {
  os_unfair_lock_lock(&lock);
  const int64_t found = seen, kept = MIN(MIN(found, capacity), (int64_t)kCapacity);
  memcpy(out, spans, (size_t)kept * sizeof(Span));
  seen = 0;
  os_unfair_lock_unlock(&lock);
  return found;
}
