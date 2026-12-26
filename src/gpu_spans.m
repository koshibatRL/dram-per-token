// Records when the GPU ran each Metal command buffer of the process that loads this library.
//
// The library wraps -commit on the driver's command buffer class, so it sees the work of any
// framework in the process. It changes nothing about that work except for one more completion
// handler per buffer.
#import <Metal/Metal.h>
#import <objc/runtime.h>
#import <os/lock.h>
#include <time.h>

enum { kCapacity = 1 << 16 };

typedef struct {
  int64_t committed_ns, start_ns, end_ns;  // the clock of time.monotonic_ns()
} Span;

static Span spans[kCapacity];
static int64_t seen;
static os_unfair_lock lock = OS_UNFAIR_LOCK_INIT;
static void (*original_commit)(id, SEL);

static void commit(id<MTLCommandBuffer> self, SEL selector) {
  const int64_t now = (int64_t)clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
  [self addCompletedHandler:^(id<MTLCommandBuffer> done) {
    const Span span = {now, (int64_t)(done.GPUStartTime * 1e9), (int64_t)(done.GPUEndTime * 1e9)};
    os_unfair_lock_lock(&lock);
    if (seen < kCapacity) spans[seen] = span;
    seen++;
    os_unfair_lock_unlock(&lock);
  }];
  original_commit(self, selector);
}

// Returns 0, or 1 when there is no Metal device or the method is missing.
int gpu_spans_install(void) {
  if (original_commit != NULL) return 0;
  @autoreleasepool {
    id<MTLCommandBuffer> sample = [[MTLCreateSystemDefaultDevice() newCommandQueue] commandBuffer];
    Method method = class_getInstanceMethod(object_getClass(sample), @selector(commit));
    if (method == NULL) return 1;
    original_commit = (void (*)(id, SEL))method_getImplementation(method);
    method_setImplementation(method, (IMP)commit);
  }
  return 0;
}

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
