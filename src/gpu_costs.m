// gpu_costs FILE.metal: runs one kernel per line of the input and answers with its time in clocks.
//   FUNCTION THREADGROUPS THREADS REPEATS SPAN [NAME=VALUE ...]
// SPAN are the bytes that the kernel may read, the names become macros. The memory holds zeros.
// Answers in JSON: the shortest GPU time of a command buffer in microseconds, and the clock of the
// GPU in GHz before and after, from a kernel with a known number of clocks.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

enum { METER_LOOPS = 1000, MEMORY = 512 << 20 };
static const double WARM_UP = 80e-3;  // seconds until the clock of the GPU has settled

static double run(id<MTLCommandQueue> queue, id<MTLComputePipelineState> pipeline, NSArray<id<MTLBuffer>> *buffers,
                  int groups, int threads, uint32_t bytes) {
  id<MTLCommandBuffer> commands = [queue commandBuffer];
  id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
  [encoder setComputePipelineState:pipeline];
  [encoder setBuffer:buffers[0] offset:0 atIndex:0];
  [encoder setBuffer:buffers[1] offset:0 atIndex:1];
  const uint32_t values[4] = {1, 3, 5, 7}, span[2] = {bytes, (uint32_t)(groups * threads / 32)};
  [encoder setBytes:values length:sizeof values atIndex:2];
  [encoder setBytes:span length:sizeof span atIndex:3];
  [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
  [encoder endEncoding];
  [commands commit];
  [commands waitUntilCompleted];
  if (commands.error) {
    fprintf(stderr, "%s\n", commands.error.localizedDescription.UTF8String);
    exit(1);
  }
  return commands.GPUEndTime - commands.GPUStartTime;
}

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 2) return 2;
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    NSString *source = [NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:nil];
    NSArray<id<MTLBuffer>> *buffers = @[
      [device newBufferWithLength:MEMORY options:MTLResourceStorageModeShared],
      [device newBufferWithLength:1 << 20 options:MTLResourceStorageModeShared]
    ];
    memset(buffers[0].contents, 0, MEMORY);  // written pages, not the shared empty one
    const int cores = [NSProcessInfo.processInfo.environment[@"GPU_CORES"] intValue];
    id<MTLComputePipelineState> (^build)(NSString *, NSDictionary *) = ^(NSString *name, NSDictionary *macros) {
      MTLCompileOptions *options = [MTLCompileOptions new];
      options.preprocessorMacros = macros;
      options.mathMode = MTLMathModeSafe;  // as written
      NSError *error = nil;
      id<MTLLibrary> library = [device newLibraryWithSource:source options:options error:&error];
      id<MTLFunction> function = [library newFunctionWithName:name];
      id<MTLComputePipelineState> found =
          function ? [device newComputePipelineStateWithFunction:function error:&error] : nil;
      if (!found) {
        fprintf(stderr, "%s: %s\n", name.UTF8String, error.localizedDescription.UTF8String);
        exit(1);
      }
      return found;
    };
    id<MTLComputePipelineState> meter = build(@"steps", @{@"LOOPS" : @(METER_LOOPS)});
    double (^ghz)(double) = ^(double seconds) {
      double all = 0, last = 0;
      do all += last = run(queue, meter, buffers, 16 * cores, 256, 16);
      while (all < seconds);
      return 8.0 * METER_LOOPS * 16 * 16 / last / 1e9;  // simdgroups per threadgroup, loops, fma / 4, groups per core
    };
    char line[1024];
    while (fgets(line, sizeof line, stdin)) {
      @autoreleasepool {
        NSArray<NSString *> *parts = [[@(line) stringByTrimmingCharactersInSet:NSCharacterSet.newlineCharacterSet]
            componentsSeparatedByString:@" "];
        NSMutableDictionary *macros = [NSMutableDictionary new];
        for (NSUInteger i = 5; i < parts.count; i++) {
          const NSUInteger at = [parts[i] rangeOfString:@"="].location;
          macros[[parts[i] substringToIndex:at]] = [parts[i] substringFromIndex:at + 1];
        }
        id<MTLComputePipelineState> pipeline = build(parts[0], macros);
        const double before = ghz(WARM_UP);
        double least = INFINITY;
        for (int i = 0; i < parts[3].intValue; i++)
          least = MIN(least, run(queue, pipeline, buffers, parts[1].intValue, parts[2].intValue,
                                 (uint32_t)parts[4].longLongValue));
        printf("{\"us\": %.3f, \"ghz\": [%.4f, %.4f]}\n", least * 1e6, before, ghz(0));
        fflush(stdout);
      }
    }
  }
}
