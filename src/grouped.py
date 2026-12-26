"""Expert layers for a few tokens: read and unpack an expert once for all tokens that chose it.

mlx-lm multiplies every (token, expert) pair by itself. This version sorts the pairs by expert and
multiplies up to eight tokens with an expert at once. It exists to change the arithmetic of a pass
without changing what it computes. For use in mlx-lm, see its pull request 2044, which had the same
idea earlier and handles far more cases.
"""

import mlx.core as mx
import mlx.nn as nn

HEADER = """
#define UNROLL _Pragma("clang loop unroll(full)")
struct Rows {
  const device uint32_t* order;    // slots sorted by expert; a slot is one (token, expert) pair
  uint used;                       // slots that share one row of x: a token's experts, or 1
  uint input(uint r) const { return order[r] / used; }
  uint output(uint r) const { return order[r]; }
};

// One token: a plain matrix-vector product, four rows of the matrix at a time.
template <typename T, int BITS, int IN, int OUT>
void one_token(const device uint32_t* w, const device T* scales, const device T* biases,
               const device T* x, device T* y, Rows rows, uint first, uint lane) {
  constexpr int VALUES = IN % (2048 / BITS) == 0 ? 64 / BITS : 32 / BITS;  // per lane and step
  constexpr int STEP = 32 * VALUES;
  constexpr uint MASK = (1 << BITS) - 1;
  constexpr int WORDS = IN * BITS / 32, GROUPS = IN / 64;
  float acc[4] = {0};
  w += first * WORDS + lane * VALUES * BITS / 32;
  scales += first * GROUPS + lane * VALUES / 64;
  biases += first * GROUPS + lane * VALUES / 64;
  x += rows.input(0) * IN + lane * VALUES;
  for (int k = 0; k < IN; k += STEP) {
    float4 v[VALUES / 4];
    float4 total = 0;
    UNROLL
    for (int i = 0; i < VALUES / 4; i++) {
      v[i] = float4(*(const device vec<T, 4>*)(x + k + 4 * i));
      total += v[i];
    }
    const float sum = total.x + total.y + total.z + total.w;
    UNROLL
    for (int o = 0; o < 4; o++) {
      float part = 0;
      const device uint32_t* q = w + o * WORDS + k * BITS / 32;
      UNROLL
      for (int i = 0; i < VALUES / 4; i++) {
        const uint word = q[i * BITS / 8] >> ((i * 4 * BITS) % 32);
        part += dot(float4((uint4(word) >> (uint4(0, 1, 2, 3) * BITS)) & MASK), v[i]);
      }
      acc[o] += scales[o * GROUPS + k / 64] * part + biases[o * GROUPS + k / 64] * sum;
    }
  }
  UNROLL
  for (int o = 0; o < 4; o++) {
    const float total = simd_sum(acc[o]);
    if (lane == 0) y[rows.output(0) * OUT + first + o] = T(total);
  }
}

// acc += left * right for 8x8 blocks, of which each lane holds two values.
inline void add_product(thread float2& acc, float2 left, float2 right) {
  typedef simdgroup_matrix<float, 8, 8> matrix;
  matrix a, b, c, sum;
  reinterpret_cast<thread float2&>(a.thread_elements()) = left;
  reinterpret_cast<thread float2&>(b.thread_elements()) = right;
  reinterpret_cast<thread float2&>(c.thread_elements()) = acc;
  simdgroup_multiply_accumulate(sum, a, b, c);
  acc = reinterpret_cast<thread float2&>(sum.thread_elements());
}

// Two to eight tokens: 8x8 blocks of the matrix times 8x8 blocks of x, so that every weight is
// read and unpacked once. The spread of a block over the lanes follows MLX's qmv_mma (MIT).
template <typename T, int BITS, int IN, int OUT, int BLOCKS, int SPLIT>
void few_tokens(const device uint32_t* w, const device T* scales, const device T* biases,
                const device T* x, device T* y, Rows rows, uint count, uint first, uint lane,
                uint part, threadgroup float2* parts) {
  const uint quad = lane / 4;
  const uint line = (quad & 4) + ((lane / 2) % 4);     // this lane's line of a block
  const uint column = (quad & 2) * 2 + (lane % 2) * 2; // and the first of its two columns
  constexpr uint MASK = (1 << BITS) - 1;
  constexpr int WORDS = IN * BITS / 32, GROUPS = IN / 64;
  float2 acc[BLOCKS];
  UNROLL
  for (int t = 0; t < BLOCKS; t++) acc[t] = 0;
  const bool2 used = bool2(column < count, column + 1 < count);
  const device T* x0 = x + (used.x ? rows.input(column) : 0) * IN + 16 * line;
  const device T* x1 = x + (used.y ? rows.input(column + 1) : 0) * IN + 16 * line;
  w += (first + line) * WORDS + column / 2 * BITS;     // 32 values in a row per lane
  scales += (first + line) * GROUPS + column / 4;
  biases += (first + line) * GROUPS + column / 4;
  for (int k = part * 128; k < IN; k += 128 * SPLIT) {
    vec<T, 4> v[2][4];
    UNROLL
    for (int i = 0; i < 4; i++) {
      v[0][i] = used.x ? *(const device vec<T, 4>*)(x0 + k + 4 * i) : vec<T, 4>(0);
      v[1][i] = used.y ? *(const device vec<T, 4>*)(x1 + k + 4 * i) : vec<T, 4>(0);
    }
    uint q[BLOCKS][BITS];
    float s[BLOCKS], b[BLOCKS];
    UNROLL
    for (int t = 0; t < BLOCKS; t++) {
      const device uint32_t* from = w + 8 * t * WORDS + k * BITS / 32;
      UNROLL
      for (int i = 0; i < BITS; i += 4) {
        const uint4 four = *(const device uint4*)(from + i);
        q[t][i] = four.x; q[t][i + 1] = four.y; q[t][i + 2] = four.z; q[t][i + 3] = four.w;
      }
      s[t] = scales[8 * t * GROUPS + k / 64];
      b[t] = biases[8 * t * GROUPS + k / 64];
    }
    UNROLL
    for (int j = 0; j < 16; j++) {
      float2 right = float2(v[0][j / 4][j % 4], v[1][j / 4][j % 4]);
      UNROLL
      for (int t = 0; t < BLOCKS; t++) {
        const uint shift = (j * BITS) % 32;
        const uint a = (q[t][j * BITS / 32] >> shift) & MASK;
        const uint c = (q[t][(j + 16) * BITS / 32] >> shift) & MASK;
        // The bits of 1024 + n as a half are 0x6400 + n, which saves a conversion.
        const half2 both = as_type<half2>((a | (c << 16)) | 0x64006400) - 1024.0h;
        const float2 left = fma(float2(both), s[t], b[t]);
        add_product(acc[t], left, right);
      }
    }
  }
  if (SPLIT > 1) {
    if (part > 0) {
      for (int t = 0; t < BLOCKS; t++) parts[((part - 1) * BLOCKS + t) * 32 + lane] = acc[t];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part > 0) return;
    for (int i = 0; i < (SPLIT - 1) * BLOCKS; i++) acc[i % BLOCKS] += parts[i * 32 + lane];
  }
  UNROLL
  for (int t = 0; t < BLOCKS; t++) {
    if (used.x) y[rows.output(column) * OUT + first + 8 * t + line] = T(acc[t].x);
    if (used.y) y[rows.output(column + 1) * OUT + first + 8 * t + line] = T(acc[t].y);
  }
}
"""
SOURCE = """
  const uint slot = threadgroup_position_in_grid.x;
  const uint expert = ids[slot];
  uint before = 0;
  while (before < slot && ids[slot - before - 1] == expert) before++;
  if (before % 8 != 0) return;  // an earlier threadgroup computes this slot as well
  uint count = 1;
  while (count < 8 && slot + count < SLOTS && ids[slot + count] == expert) count++;
  const size_t at = size_t(expert) * OUT * IN;
  const device uint32_t* we = w + at / 32 * BITS;
  const device T* se = scales + at / 64;
  const device T* be = biases + at / 64;
  const Rows rows{order + slot, USED};
  const uint tile = threadgroup_position_in_grid.y * 8 * BLOCKS;
  const uint group = simdgroup_index_in_threadgroup;
  threadgroup float2 parts[SIMDS * BLOCKS * 32];
  const uint lane = thread_index_in_simdgroup;
  if (count == 1) {  // four rows of the matrix per SIMD group
    for (int o = group * 4; o < 8 * BLOCKS; o += 4 * SIMDS) {
      one_token<T, BITS, IN, OUT>(we, se, be, x, y, rows, tile + o, lane);
    }
  } else {
    few_tokens<T, BITS, IN, OUT, BLOCKS, SIMDS>(we, se, be, x, y, rows, count, tile, lane, group,
                                               parts);
  }
"""
BLOCKS, SIMDS = 4, 2  # rows per threadgroup / 8, and SIMD groups that share a row; the fastest
multiply = mx.fast.metal_kernel(
    name="grouped_experts",
    input_names=["x", "w", "scales", "biases", "ids", "order"],
    output_names=["y"],
    header=HEADER,
    source=SOURCE,
)


def grouped(x: mx.array, part: nn.Module, ids: mx.array, order: mx.array, used: int) -> mx.array:
    """Rows of x times the experts in `ids`, which is sorted; `order` says whose result it is."""
    outputs, inputs, slots = part.weight.shape[1], part.scales.shape[2] * 64, ids.size
    template = {"T": x.dtype, "BITS": part.bits, "IN": inputs, "OUT": outputs}
    template |= {"SLOTS": slots, "USED": used, "BLOCKS": BLOCKS, "SIMDS": SIMDS}
    return multiply(
        inputs=[x, part.weight, part.scales, part.biases, ids, order],
        template=list(template.items()),
        grid=(slots * 32 * SIMDS, outputs // (8 * BLOCKS), 1),
        threadgroup=(32 * SIMDS, 1, 1),
        output_shapes=[(slots, outputs)],
        output_dtypes=[x.dtype],
    )[0]


def switch_glu(layer: nn.Module, x: mx.array, indices: mx.array) -> mx.array:
    """The result of mlx-lm's SwitchGLU for one sequence, 4 or 8 bits and groups of 64."""
    tokens, used = indices.shape[-2:]
    if tokens < 3:
        return layer(x, indices)  # too few to share an expert often; sorting would cost more
    flat = indices.reshape(-1)
    order = mx.argsort(flat)
    ids = flat[order]
    x = x.reshape(tokens, -1)
    up = grouped(x, layer.up_proj, ids, order, used)
    gate = grouped(x, layer.gate_proj, ids, order, used)
    down = grouped(layer.activation(up, gate), layer.down_proj, ids, order, 1)
    return down.reshape(*indices.shape, -1)
