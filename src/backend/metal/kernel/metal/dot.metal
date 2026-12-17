/*******************************************************
 * Copyright (c) 2026, ArrayFire
 * All rights reserved.
 *
 * This file is distributed under 3-clause BSD license.
 * The complete license agreement can be obtained at:
 * http://arrayfire.com/licenses/BSD-3-Clause
 ********************************************************/

#include <metal_stdlib>
using namespace metal;

struct DotParams {
    ulong length, lhsStride, rhsStride;
    uint conjugateLhs, conjugateRhs;
};

inline float2 dotConjugate(float2 value) { return float2(value.x,-value.y); }
inline float2 dotMultiply(float2 a,float2 b) {
    return float2(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x);
}

kernel void dot_float_partial(const device float* lhs [[buffer(0)]],
                              const device float* rhs [[buffer(1)]],
                              device float* partials [[buffer(2)]],
                              constant DotParams& p [[buffer(3)]],
                              uint group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float values[256];
    const ulong i = ulong(group) * 256 + lane;
    values[lane] = i < p.length
                       ? lhs[i * p.lhsStride] * rhs[i * p.rhsStride]
                       : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (lane < stride) values[lane] += values[lane + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) partials[group] = values[0];
}

kernel void dot_float_final(const device float* partials [[buffer(0)]],
                            device float* output [[buffer(1)]],
                            constant DotParams& p [[buffer(2)]],
                            uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float values[256];
    const ulong chunks = (p.length + 255) / 256;
    float value = 0.0f;
    for (ulong i = lane; i < chunks; i += 256) value += partials[i];
    values[lane] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (lane < stride) values[lane] += values[lane + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) output[0] = values[0];
}

kernel void dot_cfloat_partial(const device float2* lhs [[buffer(0)]],
                               const device float2* rhs [[buffer(1)]],
                               device float2* partials [[buffer(2)]],
                               constant DotParams& p [[buffer(3)]],
                               uint group [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float2 values[256];
    const ulong i = ulong(group) * 256 + lane;
    float2 value = float2(0.0f);
    if (i < p.length) {
        float2 a = lhs[i * p.lhsStride], b = rhs[i * p.rhsStride];
        if (p.conjugateLhs) a = dotConjugate(a);
        if (p.conjugateRhs) b = dotConjugate(b);
        value = dotMultiply(a, b);
    }
    values[lane] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (lane < stride) values[lane] += values[lane + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) partials[group] = values[0];
}

kernel void dot_cfloat_final(const device float2* partials [[buffer(0)]],
                             device float2* output [[buffer(1)]],
                             constant DotParams& p [[buffer(2)]],
                             uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float2 values[256];
    const ulong chunks = (p.length + 255) / 256;
    float2 value = float2(0.0f);
    for (ulong i = lane; i < chunks; i += 256) value += partials[i];
    values[lane] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (lane < stride) values[lane] += values[lane + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) output[0] = values[0];
}

struct GemmParams {
    ulong outputDims[4];
    long outputStrides[4];
    ulong lhsDims[4];
    long lhsStrides[4];
    ulong rhsDims[4];
    long rhsStrides[4];
    uint transposeLhs;
    uint conjugateLhs;
    uint transposeRhs;
    uint conjugateRhs;
    uint m;
    uint n;
    uint k;
    float alphaReal;
    float alphaImag;
    float betaReal;
    float betaImag;
};

template<typename T>
inline T gemmConjugate(const T value, const bool) { return value; }
inline float2 gemmConjugate(const float2 value, const bool conjugate) {
    return conjugate ? dotConjugate(value) : value;
}

template<typename T>
inline T gemmMultiply(const T lhs, const T rhs) {
    return lhs * rhs;
}
inline float2 gemmMultiply(const float2 lhs, const float2 rhs) {
    return dotMultiply(lhs, rhs);
}

template<typename T>
inline T gemmScale(const T accum, const T oldValue, const float alphaReal,
                  const float, const float betaReal, const float) {
    return alphaReal * accum + betaReal * oldValue;
}
inline float2 gemmScale(const float2 accum, const float2 oldValue,
                        const float alphaReal, const float alphaImag,
                        const float betaReal, const float betaImag) {
    return dotMultiply(float2(alphaReal, alphaImag), accum) +
           dotMultiply(float2(betaReal, betaImag), oldValue);
}

#if __METAL_VERSION__ >= 230
#include <metal_simdgroup_matrix>

// ArrayFire stores matrices in column-major order. Compute C^T = B^T A^T
// using row-major SIMD-group loads and stores, with one group per output tile.
template<uint Blocks>
inline void gemmSimd(const device float* lhs, const device float* rhs,
                     device float* output, constant GemmParams& p, uint2 group) {
    const ulong row = ulong(group.x) * Blocks * 8;
    const ulong col = ulong(group.y) * Blocks * 8;
    // Named fragments keep the accumulators in registers on Apple GPUs.
    // Indexing an array of fragments was slower even with unrolled loops.
    const auto zero = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c00 = zero, c01 = zero, c02 = zero, c03 = zero;
    simdgroup_float8x8 c10 = zero, c11 = zero, c12 = zero, c13 = zero;
    simdgroup_float8x8 c20 = zero, c21 = zero, c22 = zero, c23 = zero;
    simdgroup_float8x8 c30 = zero, c31 = zero, c32 = zero, c33 = zero;

    for (ulong k = 0; k < p.k; k += 8) {
        simdgroup_float8x8 a0, a1, a2, a3, b0, b1, b2, b3;
        const device float* a = lhs + k * p.m + row;
        const device float* b = rhs + col * p.k + k;
        simdgroup_load(a0, a, p.m);
        simdgroup_load(b0, b, p.k);
        if (Blocks >= 2) {
            simdgroup_load(a1, a + 8, p.m);
            simdgroup_load(b1, b + 8ul * p.k, p.k);
        }
        if (Blocks == 4) {
            simdgroup_load(a2, a + 16, p.m);
            simdgroup_load(a3, a + 24, p.m);
            simdgroup_load(b2, b + 16ul * p.k, p.k);
            simdgroup_load(b3, b + 24ul * p.k, p.k);
        }

        simdgroup_multiply_accumulate(c00, b0, a0, c00);
        if (Blocks >= 2) {
            simdgroup_multiply_accumulate(c01, b0, a1, c01);
            simdgroup_multiply_accumulate(c10, b1, a0, c10);
            simdgroup_multiply_accumulate(c11, b1, a1, c11);
        }
        if (Blocks >= 4) {
            simdgroup_multiply_accumulate(c02, b0, a2, c02);
            simdgroup_multiply_accumulate(c03, b0, a3, c03);
            simdgroup_multiply_accumulate(c12, b1, a2, c12);
            simdgroup_multiply_accumulate(c13, b1, a3, c13);
            simdgroup_multiply_accumulate(c20, b2, a0, c20);
            simdgroup_multiply_accumulate(c21, b2, a1, c21);
            simdgroup_multiply_accumulate(c22, b2, a2, c22);
            simdgroup_multiply_accumulate(c23, b2, a3, c23);
            simdgroup_multiply_accumulate(c30, b3, a0, c30);
            simdgroup_multiply_accumulate(c31, b3, a1, c31);
            simdgroup_multiply_accumulate(c32, b3, a2, c32);
            simdgroup_multiply_accumulate(c33, b3, a3, c33);
        }
    }

    device float* c = output + col * p.m + row;
    simdgroup_store(c00, c, p.m);
    if (Blocks >= 2) {
        simdgroup_store(c01, c + 8, p.m);
        simdgroup_store(c10, c + 8ul * p.m, p.m);
        simdgroup_store(c11, c + 8ul * p.m + 8, p.m);
    }
    if (Blocks >= 4) {
        simdgroup_store(c02, c + 16, p.m);
        simdgroup_store(c03, c + 24, p.m);
        simdgroup_store(c12, c + 8ul * p.m + 16, p.m);
        simdgroup_store(c13, c + 8ul * p.m + 24, p.m);
        simdgroup_store(c20, c + 16ul * p.m, p.m);
        simdgroup_store(c21, c + 16ul * p.m + 8, p.m);
        simdgroup_store(c22, c + 16ul * p.m + 16, p.m);
        simdgroup_store(c23, c + 16ul * p.m + 24, p.m);
        simdgroup_store(c30, c + 24ul * p.m, p.m);
        simdgroup_store(c31, c + 24ul * p.m + 8, p.m);
        simdgroup_store(c32, c + 24ul * p.m + 16, p.m);
        simdgroup_store(c33, c + 24ul * p.m + 24, p.m);
    }
}

#define DEFINE_SIMD_GEMM(TILE)                                              \
kernel void gemm_float_simd_##TILE(const device float* lhs [[buffer(0)]],    \
                                   const device float* rhs [[buffer(1)]],    \
                                   device float* output [[buffer(2)]],       \
                                   constant GemmParams& p [[buffer(3)]],     \
                                   uint2 group [[threadgroup_position_in_grid]]) { \
    gemmSimd<TILE / 8>(lhs, rhs, output, p, group);                         \
}

DEFINE_SIMD_GEMM(8)
DEFINE_SIMD_GEMM(16)
DEFINE_SIMD_GEMM(32)
#undef DEFINE_SIMD_GEMM
#endif

constant uint GEMM_TILE_M = 16;
constant uint GEMM_TILE_N = 16;
constant uint GEMM_TILE_K = 16;

template<typename T>
inline void gemmTiledImpl(
    const device T* lhs, const device T* rhs, device T* output,
    constant GemmParams& p, threadgroup T* lhsTile, threadgroup T* rhsTile,
    const uint3 tid, const uint3 group) {
    const ulong row = ulong(group.x) * GEMM_TILE_M + tid.x;
    const ulong col = ulong(group.y) * GEMM_TILE_N + tid.y;
    const ulong batch = group.z;
    const ulong batch2 = batch % p.outputDims[2];
    const ulong batch3 = batch / p.outputDims[2];
    const ulong lhsB2 = p.lhsDims[2] == 1 ? 0 : batch2;
    const ulong lhsB3 = p.lhsDims[3] == 1 ? 0 : batch3;
    const ulong rhsB2 = p.rhsDims[2] == 1 ? 0 : batch2;
    const ulong rhsB3 = p.rhsDims[3] == 1 ? 0 : batch3;
    const long lhsBatch = long(lhsB2) * p.lhsStrides[2] +
                          long(lhsB3) * p.lhsStrides[3];
    const long rhsBatch = long(rhsB2) * p.rhsStrides[2] +
                          long(rhsB3) * p.rhsStrides[3];
    const uint linearThread = tid.y * GEMM_TILE_M + tid.x;
    T accum = T(0);

    for (uint kBase = 0; kBase < p.k; kBase += GEMM_TILE_K) {
        const uint lhsRow = p.transposeLhs
                                ? linearThread / GEMM_TILE_K
                                : linearThread % GEMM_TILE_M;
        const uint lhsK = p.transposeLhs
                              ? linearThread % GEMM_TILE_K
                              : linearThread / GEMM_TILE_M;
        const ulong globalLhsRow = ulong(group.x) * GEMM_TILE_M + lhsRow;
        const uint globalLhsK = kBase + lhsK;
        T lhsValue = T(0);
        if (globalLhsRow < p.m && globalLhsK < p.k) {
            const long lhsIndex =
                lhsBatch + (p.transposeLhs
                                ? long(globalLhsK) * p.lhsStrides[0] +
                                      long(globalLhsRow) * p.lhsStrides[1]
                                : long(globalLhsRow) * p.lhsStrides[0] +
                                      long(globalLhsK) * p.lhsStrides[1]);
            lhsValue = gemmConjugate(lhs[lhsIndex], p.conjugateLhs);
        }
        lhsTile[lhsRow * GEMM_TILE_K + lhsK] = lhsValue;

        const uint rhsK = p.transposeRhs
                              ? linearThread / GEMM_TILE_N
                              : linearThread % GEMM_TILE_K;
        const uint rhsCol = p.transposeRhs
                                ? linearThread % GEMM_TILE_N
                                : linearThread / GEMM_TILE_K;
        const uint globalRhsK = kBase + rhsK;
        const ulong globalRhsCol = ulong(group.y) * GEMM_TILE_N + rhsCol;
        T rhsValue = T(0);
        if (globalRhsK < p.k && globalRhsCol < p.n) {
            const long rhsIndex =
                rhsBatch + (p.transposeRhs
                                ? long(globalRhsCol) * p.rhsStrides[0] +
                                      long(globalRhsK) * p.rhsStrides[1]
                                : long(globalRhsK) * p.rhsStrides[0] +
                                      long(globalRhsCol) * p.rhsStrides[1]);
            rhsValue = gemmConjugate(rhs[rhsIndex], p.conjugateRhs);
        }
        rhsTile[rhsK * GEMM_TILE_N + rhsCol] = rhsValue;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row < p.m && col < p.n) {
            for (uint k = 0; k < GEMM_TILE_K; ++k) {
                accum += gemmMultiply(lhsTile[tid.x * GEMM_TILE_K + k],
                                      rhsTile[k * GEMM_TILE_N + tid.y]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < p.m && col < p.n) {
        const long outputIndex = long(row) * p.outputStrides[0] +
                                 long(col) * p.outputStrides[1] +
                                 long(batch2) * p.outputStrides[2] +
                                 long(batch3) * p.outputStrides[3];
        output[outputIndex] = gemmScale(
            accum, output[outputIndex], p.alphaReal, p.alphaImag, p.betaReal,
            p.betaImag);
    }
}

#define DEFINE_GEMM_TILED_KERNEL(NAME, TYPE)                                \
kernel void NAME(const device TYPE* lhs [[buffer(0)]],                      \
                 const device TYPE* rhs [[buffer(1)]],                      \
                 device TYPE* output [[buffer(2)]],                         \
                 constant GemmParams& p [[buffer(3)]],                      \
                 threadgroup TYPE* lhsTile [[threadgroup(0)]],              \
                 threadgroup TYPE* rhsTile [[threadgroup(1)]],              \
                 uint3 tid [[thread_position_in_threadgroup]],              \
                 uint3 group [[threadgroup_position_in_grid]]) {            \
    gemmTiledImpl(lhs, rhs, output, p, lhsTile, rhsTile, tid, group);       \
}

DEFINE_GEMM_TILED_KERNEL(gemm_float, float)
DEFINE_GEMM_TILED_KERNEL(gemm_cfloat, float2)

#undef DEFINE_GEMM_TILED_KERNEL
