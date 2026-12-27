// Calls before_commit() for every Metal command buffer that this process sends to the GPU.
#import <Metal/Metal.h>
#import <objc/runtime.h>

static void before_commit(id<MTLCommandBuffer> buffer);  // defined by whoever includes this
static void (*original_commit)(id, SEL);

static void commit(id<MTLCommandBuffer> self, SEL selector) {
  before_commit(self);
  original_commit(self, selector);
}

// Wraps -commit on the driver's command buffer class, so it sees the work of any framework.
// Returns 0, or 1 when there is no Metal device or the method is missing.
static int watch_commits(void) {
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
