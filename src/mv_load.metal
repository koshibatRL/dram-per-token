// Matrix-vector products over Q8_0 weights, with the amount of arithmetic and the read order as
// separate knobs. The default order follows kernel_mul_mv_q8_0_f32 in llama.cpp (MIT licence):
// a threadgroup of 4 SIMD groups x 32 threads takes two rows, and each thread takes 8 of the 32
// values in a block, then jumps 32 blocks ahead.
#include <metal_stdlib>
using namespace metal;

struct block {
  half scale;
  char q[32];
};
static_assert(sizeof(block) == 34, "Q8_0 blocks are 34 bytes");

struct mv_args {
  uint blocks;  // per row
  uint groups;  // row pairs in the matrix
  uint step;    // 1 reads the row pairs in order; a step coprime to `groups` scatters them
};

enum { WORK_LIGHT, WORK_DOT, WORK_HEAVY, WORK_COMPUTE };
constant int kWork [[function_constant(0)]];
constant int kExtraOps = kWork == WORK_COMPUTE ? 48 : 4;  // 48 leave most of DRAM unused

struct tally {
  float sum = 0;
  float extra = 0;
  uint bits = 0;
};

// Every variant reads all 34 bytes of the block, and its result depends on each of them.
static inline void take(thread tally &t, device const block &b, device const float *x, uint part) {
  device const char *q = b.q + part * 8;
  if (kWork == WORK_LIGHT) {
    const ushort4 v = ushort4(*(device const packed_ushort4 *)q);
    t.bits ^= v.x ^ v.y ^ v.z ^ v.w;
    if (part == 0) t.bits ^= as_type<ushort>(b.scale);
    return;
  }
  float s = 0;
  for (uint i = 0; i < 8; i++) {
    const float product = q[i] * x[part * 8 + i];
    s += product;
    if (kWork >= WORK_HEAVY) {
      for (int k = 0; k < kExtraOps; k++) t.extra = fma(t.extra, 0.75f, product);
    }
  }
  t.sum += s * b.scale;
}

static inline float result(float sum, float extra, uint bits) {
  if (kWork == WORK_LIGHT) return float(bits);
  // `extra` practically never equals this value, but the compiler has to compute it to find out.
  if (kWork >= WORK_HEAVY && extra == 12345.678f) return 0;
  return sum;
}

kernel void mv_pairs(device const block *w [[buffer(0)]], device const float *x [[buffer(1)]],
                     device float *y [[buffer(2)]], constant mv_args &a [[buffer(3)]],
                     uint group [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint simd [[simdgroup_index_in_threadgroup]],
                     threadgroup float *sums [[threadgroup(0)]],
                     threadgroup uint *bits [[threadgroup(1)]]) {
  const uint first_row = 2 * uint(ulong(group) * a.step % a.groups);
  device const block *row0 = w + ulong(first_row) * a.blocks;
  device const block *row1 = row0 + a.blocks;
  const uint part = lane % 4;
  tally t0, t1;
  for (uint b = simd * 8 + lane / 4; b < a.blocks; b += 32) {
    take(t0, row0[b], x + b * 32, part);
    take(t1, row1[b], x + b * 32, part);
  }
  const float s0 = simd_sum(result(t0.sum, t0.extra, 0)), s1 = simd_sum(result(t1.sum, t1.extra, 0));
  const uint b0 = simd_xor(t0.bits), b1 = simd_xor(t1.bits);
  if (lane == 0) {
    sums[simd] = s0;
    sums[4 + simd] = s1;
    bits[simd] = b0;
    bits[4 + simd] = b1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0 && simd < 2) {
    threadgroup const float *s = sums + 4 * simd;
    threadgroup const uint *v = bits + 4 * simd;
    y[first_row + simd] = kWork == WORK_LIGHT ? float(v[0] ^ v[1] ^ v[2] ^ v[3])
                                              : s[0] + s[1] + s[2] + s[3];
  }
}

// One thread reads one whole row from start to end.
kernel void mv_whole(device const block *w [[buffer(0)]], device const float *x [[buffer(1)]],
                     device float *y [[buffer(2)]], constant mv_args &a [[buffer(3)]],
                     uint row [[thread_position_in_grid]]) {
  device const block *r = w + ulong(row) * a.blocks;
  tally t;
  for (uint b = 0; b < a.blocks; b++) {
    for (uint part = 0; part < 4; part++) take(t, r[b], x + b * 32, part);
  }
  y[row] = result(t.sum, t.extra, t.bits);
}

// Stands in for the normalisation, addition and other small steps between the matrices.
kernel void tiny(device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                 uint i [[thread_position_in_grid]]) {
  y[i] = x[i] * 0.5f + 1.0f;
}
