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

struct ParallelSortParams {
    ulong dims[4];
    ulong keyStrides[4];
    ulong valueStrides[4];
    ulong width;
    uint ascending;
    uint dimension;
    uint valueSize;
    uint inputPacked;
    uint outputPacked;
    uint tile;
};

// Packed scratch is arranged as contiguous vectors along the sorted axis.
inline ulong sortOffset(ulong vector, ulong x, constant ParallelSortParams& p,
                        bool packed, bool value) {
    if (packed) return vector * p.dims[p.dimension] + x;
    ulong base = x * (value ? p.valueStrides[p.dimension] : p.keyStrides[p.dimension]);
    for (uint d = 0; d < 4; ++d) {
        if (d == p.dimension) continue;
        ulong coordinate = vector % p.dims[d];
        vector /= p.dims[d];
        base += coordinate * (value ? p.valueStrides[d] : p.keyStrides[d]);
    }
    return base;
}

template<typename T>
inline bool sortBefore(T a, T b, uint ascending) {
    return ascending ? a < b : a > b;
}

// NaNs are placed after numeric keys in either direction. Equal keys retain
// their input order throughout the tile sort and merge passes.
template<typename T>
inline bool sortLess(T a, T b, uint ascending) {
    return sortBefore(a, b, ascending);
}
inline bool sortLess(float a, float b, uint ascending) {
    if (isnan(a)) return false;
    if (isnan(b)) return true;
    return sortBefore(a, b, ascending);
}

template<typename T>
inline void parallelSort(const device T* input, const device uchar* values,
                         device T* output, device uchar* outValues,
                         constant ParallelSortParams& p, uint group,
                         uint lane, threadgroup T* keys, threadgroup uint* order,
                         threadgroup uchar* payload) {
    const ulong length = p.dims[p.dimension];
    const ulong vectors = p.dims[0] * p.dims[1] * p.dims[2] * p.dims[3] / length;
    if (p.tile) {
        const ulong tiles = (length + 127) / 128;
        const ulong vector = group / tiles;
        const ulong start = (group % tiles) * 128;
        if (vector >= vectors) return;
        // Carry the original lane through the network to gather payloads once.
        ulong x = start + lane;
        bool valid = x < length;
        if (valid) {
            keys[lane] = input[sortOffset(vector, x, p, p.inputPacked, false)];
            ulong v = sortOffset(vector, x, p, p.inputPacked, true) * p.valueSize;
            for (uint b = 0; b < p.valueSize; ++b) payload[lane * 16 + b] = values[v + b];
        } else {
            keys[lane] = T(0);
        }
        order[lane] = valid ? lane : 0xffffffffu;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Bitonic network. Original position breaks ties and marks padding.
        for (uint k = 2; k <= 128; k <<= 1) {
            for (uint j = k >> 1; j > 0; j >>= 1) {
                uint other = lane ^ j;
                if (other > lane) {
                    T a = keys[lane], b = keys[other];
                    uint ia = order[lane], ib = order[other];
                    bool less = ia == 0xffffffffu ? false :
                        ib == 0xffffffffu ? true :
                        sortLess(a, b, p.ascending) ? true :
                        sortLess(b, a, p.ascending) ? false : ia < ib;
                    bool greater = ib == 0xffffffffu ? false :
                        ia == 0xffffffffu ? true :
                        sortLess(b, a, p.ascending) ? true :
                        sortLess(a, b, p.ascending) ? false : ib < ia;
                    bool swap = (lane & k) == 0 ? greater : less;
                    if (swap) {
                        keys[lane] = b; keys[other] = a;
                        order[lane] = ib; order[other] = ia;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (valid) {
            output[sortOffset(vector, x, p, p.outputPacked, false)] = keys[lane];
            ulong v = sortOffset(vector, x, p, p.outputPacked, true) * p.valueSize;
            for (uint b = 0; b < p.valueSize; ++b) outValues[v + b] = payload[order[lane] * 16 + b];
        }
        return;
    }
    // Each lane finds its stable destination in the adjacent sorted run.
    // Width zero is a copy from packed scratch back to the output.
    ulong linear = ulong(group) * 128 + lane;
    if (linear >= vectors * length) return;
    ulong vector = linear / length, x = linear % length;
    ulong dest = x;
    T key = input[sortOffset(vector, x, p, p.inputPacked, false)];
    if (p.width != 0) {
        ulong start = (x / (2 * p.width)) * (2 * p.width);
        ulong mid = min(start + p.width, length);
        ulong end = min(mid + p.width, length);
        bool left = x < mid;
        ulong lo = left ? mid : start;
        ulong hi = left ? end : mid;
        ulong initial = lo;
        while (lo < hi) {
            ulong m = lo + (hi - lo) / 2;
            T candidate = input[sortOffset(vector, m, p, p.inputPacked, false)];
            bool before = left ? sortLess(candidate, key, p.ascending)
                               : !sortLess(key, candidate, p.ascending);
            if (before) lo = m + 1; else hi = m;
        }
        dest = start + (left ? x - start : x - mid) + (lo - initial);
    }
    output[sortOffset(vector, dest, p, p.outputPacked, false)] = key;
    ulong src = sortOffset(vector, x, p, p.inputPacked, true) * p.valueSize;
    ulong dst = sortOffset(vector, dest, p, p.outputPacked, true) * p.valueSize;
    for (uint b = 0; b < p.valueSize; ++b) outValues[dst + b] = values[src + b];
}

#define DEFINE_PARALLEL_SORT(NAME, TYPE) \
kernel void NAME(const device TYPE* input [[buffer(0)]], \
                 const device uchar* values [[buffer(1)]], \
                 device TYPE* output [[buffer(2)]], \
                 device uchar* outValues [[buffer(3)]], \
                 constant ParallelSortParams& p [[buffer(4)]], \
                 uint3 group [[threadgroup_position_in_grid]], \
                 uint lane [[thread_index_in_threadgroup]]) { \
    threadgroup TYPE keys[128]; \
    threadgroup uint order[128]; \
    threadgroup uchar payload[128 * 16]; \
    parallelSort(input, values, output, outValues, p, group.x, lane, keys, order, payload); \
}

DEFINE_PARALLEL_SORT(sort_float, float)
DEFINE_PARALLEL_SORT(sort_int, int)
DEFINE_PARALLEL_SORT(sort_uint, uint)
DEFINE_PARALLEL_SORT(sort_long, long)
DEFINE_PARALLEL_SORT(sort_ulong, ulong)
DEFINE_PARALLEL_SORT(sort_char, char)
DEFINE_PARALLEL_SORT(sort_uchar, uchar)
DEFINE_PARALLEL_SORT(sort_short, short)
DEFINE_PARALLEL_SORT(sort_ushort, ushort)
