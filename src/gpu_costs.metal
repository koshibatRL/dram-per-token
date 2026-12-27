// Small kernels whose number of instructions or loads is known, for gpu_costs.py.
// v is {1, 3, 5, 7}. The compiler cannot know that, so it can neither fold nor drop the work.
#include <metal_stdlib>
using namespace metal;

#define UNROLL(N) _Pragma("clang loop unroll(full)") for (int u = 0; u < N; ++u)

#ifndef LOOPS
#define LOOPS 1000
#endif
#ifndef PER
#define PER 16
#endif
#ifndef TYPE
#define TYPE float
#endif
#ifndef STEP
#define STEP a = fma(a, b, c)
#endif
#ifndef UNIT
#define UNIT uint4
#endif
#ifndef SHARE
#define SHARE 1
#endif
#ifndef GAP
#define GAP 1
#endif
#ifndef JUMP
#define JUMP 16u
#endif

// Arithmetic: 4 chains per thread, PER steps of each chain per round. As it is, it is also the
// clock of gpu_costs.m: 4 fma are done per clock and core.
kernel void steps(device TYPE * out [[buffer(1)]], constant uint4 & v [[buffer(2)]],
                  uint t [[thread_position_in_grid]]) {
    TYPE x[4];
    for (int k = 0; k < 4; ++k) x[k] = TYPE(t % 7 + k + v.x);
    const TYPE b = TYPE(v.y), c = TYPE(v.z);
    for (int i = 0; i < LOOPS; ++i) {
        UNROLL(PER) {
            { thread TYPE & a = x[0]; STEP; }
            { thread TYPE & a = x[1]; STEP; }
            { thread TYPE & a = x[2]; STEP; }
            { thread TYPE & a = x[3]; STEP; }
        }
    }
    if (v.w == 99) out[t % 1024] = x[0] + x[1] + x[2] + x[3];
}

// Loads of one element per thread. SHARE neighbours load the same one, the next ones GAP elements on.
kernel void loads(device const UNIT * in [[buffer(0)]], device UNIT * out [[buffer(1)]],
                  constant uint4 & v [[buffer(2)]], constant uint2 & span [[buffer(3)]],
                  uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint mask = span.x / sizeof(UNIT) - 1;  // a power of two
    UNIT s = UNIT(0);
    uint at = t / 32 * 32 + lane / SHARE * GAP;
    for (int i = 0; i < LOOPS; ++i) {
        UNROLL(PER) {
            s ^= in[at & mask];
            at += 32;
        }
    }
    if (v.w == 99) out[t % 1024] = s;
}

// All simdgroups go around the same range, spread evenly, so that a place is read again only after
// the whole range was read. span.x: bytes, span.y: simdgroups.
kernel void around(device const uint4 * in [[buffer(0)]], device uint4 * out [[buffer(1)]],
                   constant uint4 & v [[buffer(2)]], constant uint2 & span [[buffer(3)]],
                   uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint n = span.x / 16;
    uint4 s = 0;
    uint at = uint(ulong(t / 32) * (n / 32) / span.y) * 32;
    for (int i = 0; i < LOOPS; ++i) {
        UNROLL(PER) {
            s ^= in[at + lane];
            at += 32;
            at = at < n ? at : at - n;
        }
    }
    if (v.w == 99) out[t % 1024] = s;
}

// The place of every load depends on the value of the last one, which is zero. A run goes on where
// the one before stopped.
kernel void chase(device const uint * in [[buffer(0)]], device uint * out [[buffer(1)]],
                  constant uint2 & span [[buffer(3)]], uint t [[thread_position_in_grid]]) {
    const uint n = span.x / 4;
    uint at = out[2048 + t];
    at = at < n ? (at & ~31u) + t : t;
    for (int i = 0; i < LOOPS; ++i) {
        UNROLL(PER) {
            at += JUMP;
#ifndef NO_LOAD
            at += in[at < n ? at : at - n];
#endif
            at = at < n ? at : at - n;
        }
    }
    out[2048 + t] = at;
}
