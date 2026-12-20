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
    uint runs;
};

// Inspect the bits because fast math can fold floating-point NaN comparisons.
template<typename T>
inline bool topKIsNan(T) { return false; }
inline bool topKIsNan(float v) {
    return (as_type<uint>(v) & 0x7fffffffu) > 0x7f800000u;
}
inline bool topKIsNan(half v) {
    return (as_type<ushort>(v) & 0x7fffu) > 0x7c00u;
}

template<typename T>
inline bool topKBefore(T a, uint ai, T b, uint bi, bool ascending) {
    // Place NaNs after numeric values and preserve their input order.
    const bool aNan = topKIsNan(a), bNan = topKIsNan(b);
    const bool ordered = ascending ? a < b : a > b;
    const bool before = (a == b || (aNan && bNan)) ? ai < bi : ordered;
    return ai != UINT_MAX && (bi == UINT_MAX ||
                              (aNan != bNan ? bNan : before));
}

// A short vector fits in shared memory. Sort once for large K instead of
// performing a separate reduction for every requested output.
template<typename T>
inline void topKSort(threadgroup T* best, threadgroup uint* positions,
                     uint lane, uint width, bool ascending) {
    for (uint size = 2; size <= width; size *= 2) {
        for (uint step = size / 2; step; step /= 2) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane >= width / 2) continue;
            uint a = lane + (lane & ~(step - 1)), b = a + step;
            if (a & size) {
                uint tmp = a;
                a = b;
                b = tmp;
            }
            if (topKBefore(best[b], positions[b], best[a], positions[a],
                           ascending)) {
                T v = best[a];
                uint i = positions[a];
                best[a] = best[b];
                positions[a] = positions[b];
                best[b] = v;
                positions[b] = i;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

enum class TopKPass { Select, Sort, Split, Merge };

template<typename T, TopKPass Pass>
inline void selectTopK(const device T* input, device T* values,
                       device uint* indices, constant TopKParams& p,
                       uint3 group, uint lane, uint width,
                       threadgroup T* best, threadgroup uint* positions,
                       const device uint* runs) {
    constexpr bool merge = Pass == TopKPass::Merge;
    constexpr bool split = Pass == TopKPass::Split;
    const uint vector = group.x;
    ulong y = vector % p.inputDims[1];
    ulong q = vector / p.inputDims[1];
    ulong z = q % p.inputDims[2], w = q / p.inputDims[2];
    ulong base = y * p.inputStrides[1] + z * p.inputStrides[2] +
                 w * p.inputStrides[3];
    ulong out = y * p.outputStrides[1] + z * p.outputStrides[2] +
                w * p.outputStrides[3];
    if (Pass == TopKPass::Sort) {
        positions[lane] = lane < p.inputDims[0] ? lane : UINT_MAX;
        best[lane] = lane < p.inputDims[0] ? input[base + lane * p.inputStrides[0]] : T(0);
        topKSort(best, positions, lane, width, p.ascending);
        if (lane < p.k) {
            values[out + lane * p.outputStrides[0]] = best[lane];
            indices[out + lane * p.outputStrides[0]] = positions[lane];
        }
        return;
    }
    const ulong start = split ? p.inputDims[0] * group.y / p.runs : 0;
    const ulong end = split ? p.inputDims[0] * (group.y + 1) / p.runs
                            : p.inputDims[0];
    const ulong runBase = ulong(vector) * p.runs * p.k;
    // Each lane owns a stripe. Only the winning lane has to search again.
    T candidate = T(0);
    uint index = UINT_MAX, cursor = 0;
    for (uint rank = 0; rank < p.k; ++rank) {
        if (rank == 0 || index == positions[0]) {
            if (merge) {
                // A run can contribute at most K winners. Advance only the
                // run that produced the previous winner.
                if (lane < p.runs) {
                    index = runs[runBase + lane * p.k + cursor++];
                    candidate = input[base + ulong(index) * p.inputStrides[0]];
                }
            } else {
                const T previous = candidate;
                const uint previousIndex = index;
                index = UINT_MAX;
                for (ulong i = start + lane; i < end; i += width) {
                    T v = input[base + i * p.inputStrides[0]];
                    if (rank && !topKBefore(previous, previousIndex, v, uint(i),
                                            p.ascending)) continue;
                    if (topKBefore(v, uint(i), candidate, index, p.ascending)) {
                        candidate = v;
                        index = uint(i);
                    }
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
        if (lane == 0 && split) {
            indices[runBase + group.y * p.k + rank] = positions[0];
        } else if (lane == 0) {
            values[out + rank * p.outputStrides[0]] = best[0];
            indices[out + rank * p.outputStrides[0]] = positions[0];
        }
    }
}

#define DEFINE_TOPK_PASS(NAME, TYPE, PASS)                                   \
kernel void NAME(const device TYPE* input [[buffer(0)]],                     \
                 device TYPE* values [[buffer(1)]],                          \
                 device uint* indices [[buffer(2)]],                         \
                 constant TopKParams& p [[buffer(3)]],                       \
                 const device uint* runs [[buffer(4)]],                      \
                 uint3 group [[threadgroup_position_in_grid]],               \
                 uint lane [[thread_index_in_threadgroup]],                  \
                 uint3 size [[threads_per_threadgroup]]) {                   \
    threadgroup TYPE best[256];                                              \
    threadgroup uint positions[256];                                         \
    selectTopK<TYPE, TopKPass::PASS>(input, values, indices, p, group, lane, \
                                    size.x, best, positions, runs);          \
}

#define DEFINE_TOPK(NAME, TYPE)                                              \
    DEFINE_TOPK_PASS(NAME, TYPE, Select)                                     \
    DEFINE_TOPK_PASS(NAME##_sort, TYPE, Sort)                                \
    DEFINE_TOPK_PASS(NAME##_split, TYPE, Split)                              \
    DEFINE_TOPK_PASS(NAME##_merge, TYPE, Merge)

DEFINE_TOPK(topk_float, float)
DEFINE_TOPK(topk_int, int)
DEFINE_TOPK(topk_uint, uint)
DEFINE_TOPK(topk_long, long)
DEFINE_TOPK(topk_ulong, ulong)
DEFINE_TOPK(topk_half, half)
