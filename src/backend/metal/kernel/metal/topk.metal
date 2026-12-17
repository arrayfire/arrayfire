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

struct TopKParams {
    ulong inputDims[4];
    ulong inputStrides[4];
    ulong outputStrides[4];
    ulong k;
    uint ascending;
};

// Each lane owns a stripe. After emitting a winner, only its owner needs
// to search again. Break ties by original index for stable min and max.
template<typename T>
inline bool topKBefore(T a, uint ai, T b, uint bi, bool ascending) {
    if (ai == UINT_MAX) return false;
    if (bi == UINT_MAX) return true;
    // Place NaNs after numeric values and preserve their input order.
    if (a != a) return b != b && ai < bi;
    if (b != b) return true;
    if (a == b) return ai < bi;
    return ascending ? a < b : a > b;
}

template<typename T>
inline void selectTopK(const device T* input, device T* values,
                       device uint* indices, constant TopKParams& p,
                       uint vector, uint lane, uint width,
                       threadgroup T* best, threadgroup uint* positions) {
    ulong y = vector % p.inputDims[1];
    ulong q = vector / p.inputDims[1];
    ulong z = q % p.inputDims[2], w = q / p.inputDims[2];
    ulong base = y * p.inputStrides[1] + z * p.inputStrides[2] +
                 w * p.inputStrides[3];
    ulong out = y * p.outputStrides[1] + z * p.outputStrides[2] +
                w * p.outputStrides[3];
    T candidate = T(0);
    uint index = UINT_MAX;
    for (uint rank = 0; rank < p.k; ++rank) {
        if (rank == 0 || index == positions[0]) {
            const T previous = candidate;
            const uint previousIndex = index;
            index = UINT_MAX;
            for (ulong i = lane; i < p.inputDims[0]; i += width) {
                T v = input[base + i * p.inputStrides[0]];
                if (rank && !topKBefore(previous, previousIndex, v, uint(i),
                                        p.ascending)) continue;
                if (topKBefore(v, uint(i), candidate, index, p.ascending)) {
                    candidate = v;
                    index = uint(i);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        best[lane] = candidate;
        positions[lane] = index;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint step = width / 2; step; step /= 2) {
            uint other = lane + step;
            if (lane < step && topKBefore(best[other], positions[other],
                                          best[lane], positions[lane], p.ascending)) {
                best[lane] = best[other];
                positions[lane] = positions[other];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0) {
            values[out + rank * p.outputStrides[0]] = best[0];
            indices[out + rank * p.outputStrides[0]] = positions[0];
        }
    }
}

#define DEFINE_TOPK(NAME, TYPE)                                              \
kernel void NAME(const device TYPE* input [[buffer(0)]],                     \
                 device TYPE* values [[buffer(1)]],                          \
                 device uint* indices [[buffer(2)]],                         \
                 constant TopKParams& p [[buffer(3)]],                       \
                 uint3 group [[threadgroup_position_in_grid]],               \
                 uint lane [[thread_index_in_threadgroup]],                  \
                 uint3 size [[threads_per_threadgroup]]) {                   \
    threadgroup TYPE best[256];                                              \
    threadgroup uint positions[256];                                         \
    selectTopK(input, values, indices, p, group.x, lane, size.x, best, positions); \
}

DEFINE_TOPK(topk_float, float)
DEFINE_TOPK(topk_int, int)
DEFINE_TOPK(topk_uint, uint)
DEFINE_TOPK(topk_long, long)
DEFINE_TOPK(topk_ulong, ulong)
DEFINE_TOPK(topk_half, half)
