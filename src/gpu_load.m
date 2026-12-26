// Reads a known number of bytes on the GPU with several access shapes, one JSON line each.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

static NSString *const kSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void read_chunks(device const uint4 *data [[buffer(0)]],\n"
     "                        device atomic_uint *sink [[buffer(1)]],\n"
     "                        constant uint &chunk [[buffer(2)]],\n"
     "                        uint id [[thread_position_in_grid]]) {\n"
     "  device const uint4 *p = data + ulong(id) * chunk;\n"
     "  uint4 acc = 0;\n"
     "  for (uint i = 0; i < chunk; i++) acc ^= p[i];\n"
     // The result decides a write, so the reads cannot be optimised away.
     "  if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x9E3779B9u)\n"
     "    atomic_fetch_add_explicit(sink, 1u, memory_order_relaxed);\n"
     "}\n";

static const uint32_t kChunkBytes[] = {64, 256, 1024, 4096, 16384};

static id<MTLCommandBuffer> run(id<MTLCommandQueue> queue, id<MTLComputePipelineState> pipeline,
                                id<MTLBuffer> data, id<MTLBuffer> sink, uint32_t chunk_bytes,
                                NSUInteger passes) {
  id<MTLCommandBuffer> commands = [queue commandBuffer];
  id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
  const uint32_t chunk = chunk_bytes / 16;
  [encoder setComputePipelineState:pipeline];
  [encoder setBuffer:data offset:0 atIndex:0];
  [encoder setBuffer:sink offset:0 atIndex:1];
  [encoder setBytes:&chunk length:sizeof chunk atIndex:2];
  for (NSUInteger i = 0; i < passes; i++) {
    [encoder dispatchThreads:MTLSizeMake(data.length / chunk_bytes, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(pipeline.maxTotalThreadsPerThreadgroup, 1, 1)];
  }
  [encoder endEncoding];
  [commands commit];
  [commands waitUntilCompleted];
  return commands;
}

int main(int argc, char **argv) {
  @autoreleasepool {
    const long megabytes = argc == 3 ? strtol(argv[1], NULL, 10) : 0;
    const double seconds = argc == 3 ? strtod(argv[2], NULL) : 0;
    if (megabytes < 64 || megabytes > 4096 || !(seconds > 0 && seconds <= 2)) {
      fprintf(stderr, "usage: gpu_load MEGABYTES(64-4096) SECONDS(0-2]\n");
      return 2;
    }
    NSError *error = nil;
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLLibrary> library = [device newLibraryWithSource:kSource options:nil error:&error];
    id<MTLFunction> function = [library newFunctionWithName:@"read_chunks"];
    id<MTLComputePipelineState> pipeline =
        function == nil ? nil : [device newComputePipelineStateWithFunction:function error:&error];
    const NSUInteger size = (NSUInteger)megabytes << 20;
    id<MTLBuffer> data = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
    id<MTLBuffer> sink = [device newBufferWithLength:16 options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> queue = [device newCommandQueue];
    if (pipeline == nil || data == nil || sink == nil || queue == nil) {
      fprintf(stderr, "gpu_load: Metal setup failed: %s\n", error.localizedDescription.UTF8String);
      return 1;
    }
    uint64_t *words = data.contents;
    for (NSUInteger i = 0; i < size / 8; i++) words[i] = i * 0x9E3779B97F4A7C15ull | 1;

    for (size_t i = 0; i < sizeof kChunkBytes / sizeof *kChunkBytes; i++) {
      // The first pass also wakes the GPU; its time only sets the number of measured passes.
      id<MTLCommandBuffer> trial = run(queue, pipeline, data, sink, kChunkBytes[i], 4);
      const double pass_s = (trial.GPUEndTime - trial.GPUStartTime) / 4;
      const NSUInteger passes = MAX((NSUInteger)(seconds / pass_s), 1u);
      id<MTLCommandBuffer> timed = run(queue, pipeline, data, sink, kChunkBytes[i], passes);
      if (trial.status != MTLCommandBufferStatusCompleted ||
          timed.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "gpu_load: GPU run failed\n");
        return 1;
      }
      printf("{\"chunk_bytes\":%u,\"megabytes\":%ld,\"bytes\":%llu,\"t0_ns\":%.0f,\"t1_ns\":%.0f}\n",
             kChunkBytes[i], megabytes, (unsigned long long)passes * size,
             timed.GPUStartTime * 1e9, timed.GPUEndTime * 1e9);
      fflush(stdout);
    }
  }
  return 0;
}
