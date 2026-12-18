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

struct ReduceParams {
    ulong outputDims[4];
    long outputStrides[4];
    ulong inputDims[4];
    long inputStrides[4];
    uint dimension;
    uint operation;
    uint reduceAll;
    uint changeNan;
    float nanValue;
};

struct ReduceByKeyCompactParams {
    ulong length;
    long inputStride;
};

struct ReduceByKeyParams {
    ulong outputDims[4];
    long outputStrides[4];
    ulong inputDims[4];
    long inputStrides[4];
    uint parallel;
    uint dimension;
    uint operation;
    uint nReduced;
    uint changeNan;
    float nanValue;
};

constant uint REDUCE_ADD = 0;
constant uint REDUCE_MUL = 1;
constant uint REDUCE_MIN = 2;
constant uint REDUCE_MAX = 3;
constant uint REDUCE_NOTZERO = 4;
constant uint REDUCE_OR = 5;
constant uint REDUCE_AND = 6;

template<typename T>
bool reduceIsNan(const T) {
    return false;
}

bool reduceIsNan(const half value) { return isnan(float(value)); }
bool reduceIsNan(const float value) { return isnan(value); }
bool reduceIsNan(const float2 value) { return any(isnan(value)); }

template<typename T>
bool reduceNonzero(const T value) {
    return value != T(0);
}

bool reduceNonzero(const float2 value) {
    return any(value != float2(0.0f));
}

template<typename Ti, typename To>
void reduceAssign(thread To& output, const Ti input) {
    output = To(input);
}

template<typename To>
void reduceAssign(thread To& output, const float2 input) {
    output = To(input.x);
}

void reduceAssign(thread float2& output, const float2 input) {
    output = input;
}

template<typename T>
void reduceSetNan(thread T& output, const float value) {
    output = T(value);
}

void reduceSetNan(thread float2& output, const float value) {
    output = float2(value, 0.0f);
}

template<typename T>
T reduceCombine(const T lhs, const T rhs, const uint operation) {
    if (operation == REDUCE_MUL) return lhs * rhs;
    if (operation == REDUCE_MIN) return min(lhs, rhs);
    if (operation == REDUCE_MAX) return max(lhs, rhs);
    if (operation == REDUCE_OR) return T(lhs != T(0) || rhs != T(0));
    if (operation == REDUCE_AND) return T(lhs != T(0) && rhs != T(0));
    return lhs + rhs;
}

float2 reduceCombine(const float2 lhs, const float2 rhs,
                     const uint operation) {
    if (operation == REDUCE_MUL) {
        return float2(lhs.x * rhs.x - lhs.y * rhs.y,
                      lhs.x * rhs.y + lhs.y * rhs.x);
    }
    if (operation == REDUCE_MIN)
        return dot(lhs, lhs) < dot(rhs, rhs) ? lhs : rhs;
    if (operation == REDUCE_MAX)
        return dot(lhs, lhs) > dot(rhs, rhs) ? lhs : rhs;
    return lhs + rhs;
}

// Retain the tree for types and operations without a SIMD reduction.
template<typename T>
void reduceGroup(threadgroup T* values, const T result, const uint lane,
                 const uint simdLane, const uint simdGroup,
                 const uint simdWidth, const uint operation, const T identity) {
    values[lane] = result;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (lane < stride)
            values[lane] = reduceCombine(values[lane], values[lane + stride],
                                         operation);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

float reduceFloatSIMD(const float value, const uint operation) {
    if (operation == REDUCE_MIN) return simd_min(value);
    if (operation == REDUCE_MAX) return simd_max(value);
    return simd_sum(value);
}

// Reduce each SIMD group, then combine the subtotals in the first group.
void reduceGroup(threadgroup float* values, const float result, const uint lane,
                 const uint simdLane, const uint simdGroup,
                 const uint simdWidth, const uint operation, const float identity) {
    if (simdWidth < 16 || (operation != REDUCE_ADD &&
                           operation != REDUCE_MIN && operation != REDUCE_MAX)) {
        reduceGroup<float>(values, result, lane, simdLane, simdGroup,
                           simdWidth, operation, identity);
        return;
    }
    const float subtotal = reduceFloatSIMD(result, operation);
    if (simdLane == 0) values[simdGroup] = subtotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdGroup == 0) {
        float value = simdLane < 256 / simdWidth ? values[simdLane] : identity;
        value = reduceFloatSIMD(value, operation);
        if (simdLane == 0) values[0] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

#define REDUCE_VALUE(INPUT_TYPE, COMPUTE_TYPE, INPUT_INDEX, MINIMUM, MAXIMUM) \
    const INPUT_TYPE inputValue = input[INPUT_INDEX];                        \
    COMPUTE_TYPE value = COMPUTE_TYPE(0);                                    \
    reduceAssign(value, inputValue);                                         \
    if (p.operation == REDUCE_NOTZERO || p.operation == REDUCE_OR ||         \
        p.operation == REDUCE_AND)                                           \
        value = COMPUTE_TYPE(reduceNonzero(inputValue));                     \
    if ((p.operation == REDUCE_MIN || p.operation == REDUCE_MAX) &&          \
        reduceIsNan(inputValue))                                             \
        value = p.operation == REDUCE_MIN ? (MINIMUM) : (MAXIMUM);           \
    if (p.changeNan && reduceIsNan(value)) reduceSetNan(value, p.nanValue);

// The full reduction path uses one threadgroup per output slice and reduction
// chunk. Each lane reads at most one input value before the threadgroup tree
// combine, so long reductions expose work across the reduction dimension.
#define DEFINE_REDUCE_ALL(NAME, INPUT_TYPE, OUTPUT_TYPE, COMPUTE_TYPE, ONE,   \
                          MINIMUM, MAXIMUM)                                  \
kernel void NAME##_partial(                                                  \
    const device INPUT_TYPE* input [[buffer(0)]],                            \
    device COMPUTE_TYPE* partials [[buffer(1)]],                             \
    constant ReduceParams& p [[buffer(2)]],                                  \
    uint3 group [[threadgroup_position_in_grid]],                            \
    uint lane [[thread_index_in_threadgroup]],                               \
    uint simdLane [[thread_index_in_simdgroup]],                             \
    uint simdGroup [[simdgroup_index_in_threadgroup]],                       \
    uint simdWidth [[threads_per_simdgroup]]) {                              \
    threadgroup COMPUTE_TYPE values[256];                                    \
    const ulong outputTotal = p.outputDims[0] * p.outputDims[1] *            \
                              p.outputDims[2] * p.outputDims[3];              \
    const ulong inputTotal = p.inputDims[0] * p.inputDims[1] *               \
                             p.inputDims[2] * p.inputDims[3];                 \
    const ulong length = p.reduceAll ? inputTotal : p.inputDims[p.dimension];\
    const ulong chunks = max((length + 255) / 256, 1UL);                     \
    const ulong outputIndex = group.y;                                       \
    const ulong chunk = group.x;                                             \
    if (outputIndex >= outputTotal) return;                                  \
    COMPUTE_TYPE result = COMPUTE_TYPE(0);                                   \
    if (p.operation == REDUCE_MUL || p.operation == REDUCE_AND)              \
        result = (ONE);                                                       \
    if (p.operation == REDUCE_MIN) result = (MINIMUM);                       \
    if (p.operation == REDUCE_MAX) result = (MAXIMUM);                       \
    const COMPUTE_TYPE identity = result;                                    \
    const ulong i = chunk * 256 + lane;                                      \
    if (i < length) {                                                        \
        long inputIndex = 0;                                                 \
        if (!p.reduceAll && p.dimension < 2 &&                               \
            p.inputDims[2] == 1 && p.inputDims[3] == 1) {                    \
            inputIndex = long(outputIndex) * p.inputStrides[1 - p.dimension] +\
                         long(i) * p.inputStrides[p.dimension];              \
        } else if (p.reduceAll && p.inputStrides[0] == 1 &&                  \
                   p.inputStrides[1] == long(p.inputDims[0]) &&              \
                   p.inputStrides[2] == long(p.inputDims[0] * p.inputDims[1]) &&\
                   p.inputStrides[3] == p.inputStrides[2] * long(p.inputDims[2])) {\
            inputIndex = long(i);                                            \
        } else if (p.reduceAll) {                                            \
            ulong q = i;                                                     \
            for (uint d = 0; d < 4; ++d) {                                  \
                const ulong coordinate = q % p.inputDims[d];                 \
                q /= p.inputDims[d];                                         \
                inputIndex += long(coordinate) * p.inputStrides[d];          \
            }                                                                \
        } else {                                                             \
            ulong q = outputIndex;                                           \
            for (uint d = 0; d < 4; ++d) {                                  \
                const ulong coordinate = q % p.outputDims[d];                \
                q /= p.outputDims[d];                                         \
                inputIndex += long(coordinate) * p.inputStrides[d];          \
            }                                                                \
            inputIndex += long(i) * p.inputStrides[p.dimension];             \
        }                                                                    \
        REDUCE_VALUE(INPUT_TYPE, COMPUTE_TYPE, inputIndex, MINIMUM, MAXIMUM) \
        result = value;                                                      \
    }                                                                        \
    reduceGroup(values, result, lane, simdLane, simdGroup, simdWidth,        \
                p.operation, identity);                                      \
    if (lane == 0) partials[outputIndex * chunks + chunk] = values[0];       \
}                                                                            \
kernel void NAME##_final(                                                   \
    const device COMPUTE_TYPE* partials [[buffer(0)]],                      \
    device OUTPUT_TYPE* output [[buffer(1)]],                                \
    constant ReduceParams& p [[buffer(2)]],                                  \
    uint outputLinear [[threadgroup_position_in_grid]],                      \
    uint lane [[thread_index_in_threadgroup]],                               \
    uint simdLane [[thread_index_in_simdgroup]],                             \
    uint simdGroup [[simdgroup_index_in_threadgroup]],                       \
    uint simdWidth [[threads_per_simdgroup]]) {                              \
    threadgroup COMPUTE_TYPE values[256];                                    \
    const ulong outputTotal = p.outputDims[0] * p.outputDims[1] *            \
                              p.outputDims[2] * p.outputDims[3];              \
    const ulong inputTotal = p.inputDims[0] * p.inputDims[1] *               \
                             p.inputDims[2] * p.inputDims[3];                 \
    const ulong length = p.reduceAll ? inputTotal : p.inputDims[p.dimension];\
    const ulong chunks = max((length + 255) / 256, 1UL);                     \
    if (ulong(outputLinear) >= outputTotal) return;                         \
    COMPUTE_TYPE result = COMPUTE_TYPE(0);                                   \
    if (p.operation == REDUCE_MUL || p.operation == REDUCE_AND)              \
        result = (ONE);                                                       \
    if (p.operation == REDUCE_MIN) result = (MINIMUM);                       \
    if (p.operation == REDUCE_MAX) result = (MAXIMUM);                       \
    const COMPUTE_TYPE identity = result;                                    \
    for (ulong i = lane; i < chunks; i += 256)                               \
        result = reduceCombine(result,                                       \
                               partials[ulong(outputLinear) * chunks + i],   \
                               p.operation);                                 \
    reduceGroup(values, result, lane, simdLane, simdGroup, simdWidth,        \
                p.operation, identity);                                      \
    if (lane == 0) {                                                         \
        ulong q = outputLinear;                                              \
        long outputOffset = 0;                                               \
        if (!p.reduceAll) {                                                  \
            for (uint d = 0; d < 4; ++d) {                                  \
                const ulong coordinate = q % p.outputDims[d];                \
                q /= p.outputDims[d];                                         \
                outputOffset += long(coordinate) * p.outputStrides[d];       \
            }                                                                \
        }                                                                    \
        output[outputOffset] = OUTPUT_TYPE(values[0]);                       \
    }                                                                        \
}

// A SIMD group cooperates on contiguous FP32 slices.
kernel void reduce_float_simd(const device float* input [[buffer(0)]],
                             device float* output [[buffer(1)]],
                             constant ReduceParams& p [[buffer(2)]],
                             uint tid [[thread_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const uint slice = tid / 32;
    const long base = long(slice) * p.inputStrides[1];
    float result = p.operation == REDUCE_MIN ? INFINITY :
                   p.operation == REDUCE_MAX ? -INFINITY : 0.0f;
    for (ulong i = lane; i < p.inputDims[0]; i += 32) {
        REDUCE_VALUE(float, float, base + long(i), INFINITY, -INFINITY)
        result = reduceCombine(result, value, p.operation);
    }
    result = reduceFloatSIMD(result, p.operation);
    if (!lane) output[long(slice) * p.outputStrides[1]] = result;
}

// A single lane owns each short slice, with no intermediate buffers.
#define DEFINE_REDUCE_SHORT(NAME, INPUT_TYPE, OUTPUT_TYPE, COMPUTE_TYPE, ONE,\
                            MINIMUM, MAXIMUM)                                \
kernel void NAME##_short(const device INPUT_TYPE* input [[buffer(0)]],       \
                         device OUTPUT_TYPE* output [[buffer(1)]],           \
                         constant ReduceParams& p [[buffer(2)]],             \
                         uint gid [[thread_position_in_grid]]) {             \
    long base = 0, dest = 0;                                                 \
    if (p.dimension < 2 && p.inputDims[2] == 1 && p.inputDims[3] == 1) {     \
        base = long(gid) * p.inputStrides[1 - p.dimension];                  \
        dest = long(gid) * p.outputStrides[1 - p.dimension];                 \
    } else {                                                                 \
        ulong q = gid;                                                       \
        for (uint d = 0; d < 4; ++d) {                                       \
            const long coord = long(q % p.outputDims[d]);                    \
            q /= p.outputDims[d];                                            \
            base += coord * p.inputStrides[d];                               \
            dest += coord * p.outputStrides[d];                              \
        }                                                                    \
    }                                                                        \
    COMPUTE_TYPE result = COMPUTE_TYPE(0);                                   \
    if (p.operation == REDUCE_MUL || p.operation == REDUCE_AND) result = (ONE);\
    if (p.operation == REDUCE_MIN) result = (MINIMUM);                       \
    if (p.operation == REDUCE_MAX) result = (MAXIMUM);                       \
    for (ulong i = 0; i < p.inputDims[p.dimension]; ++i) {                   \
        const long idx = base + long(i) * p.inputStrides[p.dimension];       \
        REDUCE_VALUE(INPUT_TYPE, COMPUTE_TYPE, idx, MINIMUM, MAXIMUM)        \
        result = reduceCombine(result, value, p.operation);                  \
    }                                                                        \
    output[dest] = OUTPUT_TYPE(result);                                      \
}

#define DEFINE_REDUCE(NAME, INPUT_TYPE, OUTPUT_TYPE, COMPUTE_TYPE, ONE,      \
                      MINIMUM, MAXIMUM)                                      \
    DEFINE_REDUCE_SHORT(NAME, INPUT_TYPE, OUTPUT_TYPE, COMPUTE_TYPE, ONE,    \
                        MINIMUM, MAXIMUM)                                    \
    DEFINE_REDUCE_ALL(NAME, INPUT_TYPE, OUTPUT_TYPE, COMPUTE_TYPE, ONE,      \
                      MINIMUM, MAXIMUM)

#define REDUCE_FLOAT(NAME, INPUT, OUTPUT)                                    \
    DEFINE_REDUCE(NAME, INPUT, OUTPUT, float, 1.0f, INFINITY, -INFINITY)
#define REDUCE_INT(NAME, INPUT, OUTPUT)                                      \
    DEFINE_REDUCE(NAME, INPUT, OUTPUT, int, 1, 0x7fffffff,                   \
                  (-0x7fffffff - 1))
#define REDUCE_UINT(NAME, INPUT, OUTPUT)                                     \
    DEFINE_REDUCE(NAME, INPUT, OUTPUT, uint, 1u, 0xffffffffu, 0u)
#define REDUCE_BOOL(NAME, INPUT)                                             \
    DEFINE_REDUCE(NAME, INPUT, char, char, char(1), char(1), char(0))

REDUCE_FLOAT(reduce_float_float, float, float)
DEFINE_REDUCE(reduce_cfloat_cfloat, float2, float2, float2,
              (float2(1.0f, 0.0f)), (float2(INFINITY, 0.0f)),
              (float2(0.0f)))
REDUCE_INT(reduce_int_int, int, int)
REDUCE_UINT(reduce_uint_uint, uint, uint)
DEFINE_REDUCE(reduce_long_long, long, long, long, 1L, 0x7fffffffffffffffL,
              (-0x7fffffffffffffffL - 1L))
DEFINE_REDUCE(reduce_ulong_ulong, ulong, ulong, ulong, 1UL,
              0xffffffffffffffffUL, 0UL)
DEFINE_REDUCE(reduce_bool_bool, char, char, char, char(1), char(1), char(0))
DEFINE_REDUCE(reduce_char_char, char, char, char, char(1), char(127),
              char(-128))
DEFINE_REDUCE(reduce_uchar_uchar, uchar, uchar, uchar, uchar(1), uchar(255),
              uchar(0))
DEFINE_REDUCE(reduce_short_short, short, short, short, short(1), short(32767),
              short(-32768))
DEFINE_REDUCE(reduce_ushort_ushort, ushort, ushort, ushort, ushort(1),
              ushort(65535), ushort(0))
DEFINE_REDUCE(reduce_half_half, half, half, float, 1.0f, INFINITY, -INFINITY)

REDUCE_INT(reduce_bool_int, char, int)
REDUCE_INT(reduce_char_int, char, int)
REDUCE_UINT(reduce_uchar_uint, uchar, uint)
REDUCE_INT(reduce_short_int, short, int)
REDUCE_UINT(reduce_ushort_uint, ushort, uint)

REDUCE_FLOAT(reduce_int_float, int, float)
REDUCE_FLOAT(reduce_uint_float, uint, float)
REDUCE_FLOAT(reduce_bool_float, char, float)
REDUCE_FLOAT(reduce_char_float, char, float)
REDUCE_FLOAT(reduce_uchar_float, uchar, float)
REDUCE_FLOAT(reduce_short_float, short, float)
REDUCE_FLOAT(reduce_ushort_float, ushort, float)
REDUCE_FLOAT(reduce_half_float, half, float)

REDUCE_UINT(reduce_float_uint, float, uint)
REDUCE_UINT(reduce_cfloat_uint, float2, uint)
REDUCE_UINT(reduce_int_uint, int, uint)
REDUCE_UINT(reduce_long_uint, long, uint)
REDUCE_UINT(reduce_ulong_uint, ulong, uint)
REDUCE_UINT(reduce_bool_uint, char, uint)
REDUCE_UINT(reduce_char_uint, char, uint)
REDUCE_UINT(reduce_short_uint, short, uint)
REDUCE_UINT(reduce_half_uint, half, uint)

REDUCE_BOOL(reduce_float_bool, float)
REDUCE_BOOL(reduce_cfloat_bool, float2)
REDUCE_BOOL(reduce_int_bool, int)
REDUCE_BOOL(reduce_uint_bool, uint)
REDUCE_BOOL(reduce_long_bool, long)
REDUCE_BOOL(reduce_ulong_bool, ulong)
REDUCE_BOOL(reduce_char_bool, char)
REDUCE_BOOL(reduce_uchar_bool, uchar)
REDUCE_BOOL(reduce_short_bool, short)
REDUCE_BOOL(reduce_ushort_bool, ushort)
REDUCE_BOOL(reduce_half_bool, half)

// Mark run starts independently. A prefix scan assigns each run its output index.
#define DEFINE_REDUCE_BY_KEY_COMPACT(NAME, KEY_TYPE)                          \
kernel void NAME(const device KEY_TYPE* input [[buffer(0)]],          \
                         device KEY_TYPE* output [[buffer(1)]],               \
                         device uint* offsets [[buffer(2)]],                  \
                         constant ReduceByKeyCompactParams& p [[buffer(3)]]) {\
    uint count = 0;                                                           \
    for (uint i = 0; i < p.length; ++i) {                                     \
        const KEY_TYPE key = input[long(i) * p.inputStride];                  \
        if (!i || key != input[long(i - 1) * p.inputStride]) {                \
            output[count] = key;                                              \
            offsets[count++] = i;                                             \
        }                                                                     \
    }                                                                         \
    offsets[p.length] = count;                                                \
}

DEFINE_REDUCE_BY_KEY_COMPACT(reduce_by_key_compact_int, int)
DEFINE_REDUCE_BY_KEY_COMPACT(reduce_by_key_compact_uint, uint)

struct CompactParams {
    ulong length;
    long stride;
    uint mode;  // 0: nonzero indices, 1: unique values, 2: keys and offsets
    uint scatter;
};

template<typename T>
inline bool compactChanged(T a, T b) { return a != b; }
inline bool compactChanged(float2 a, float2 b) { return any(a != b); }

// Consecutive groups of four items per thread preserve input order.
// Only the per-block counts cross the GPU/CPU synchronization boundary.
template<typename T>
inline void compactBlockImpl(const device T* input, device uint* counts,
    device uchar* output, device uint* offsets, constant CompactParams& p,
    uint block, uint lane, uint simdLane, uint simdGroup, uint width,
    threadgroup uint* totals) {
    const ulong start = ulong(block) * 1024 + lane * 4;
    uint mask = 0;
    for (uint j = 0; j < 4 && start + j < p.length; ++j) {
        const long i = long(start + j);
        const T x = input[i * p.stride];
        const bool keep = p.mode == 0 ? reduceNonzero(x) :
            (i == 0 || compactChanged(x, input[(i - 1) * p.stride]));
        if (keep) mask |= 1u << j;
    }
    const uint count = popcount(mask);
    const uint subtotal = simd_sum(count);
    if (!simdLane) totals[simdGroup] = subtotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!lane) {
        uint sum = 0;
        for (uint i = 0; i < 256 / width; ++i) {
            uint n = totals[i];
            totals[i] = sum;
            sum += n;
        }
        if (!p.scatter) counts[block] = sum;
    }
    if (!p.scatter) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pos = counts[block] + totals[simdGroup] + simd_prefix_exclusive_sum(count);
    for (uint j = 0; j < 4; ++j) {
        if (!(mask & (1u << j))) continue;
        const uint i = uint(start + j);
        if (p.mode == 0) {
            reinterpret_cast<device uint*>(output)[pos] = i;
        } else {
            reinterpret_cast<device T*>(output)[pos] = input[long(i) * p.stride];
            if (p.mode == 2) offsets[pos] = i;
        }
        ++pos;
    }
}

#define DEFINE_COMPACT(NAME, TYPE)                                           \
kernel void NAME(const device TYPE* input [[buffer(0)]],                     \
                 device uint* counts [[buffer(1)]],                          \
                 device uchar* output [[buffer(2)]],                         \
                 device uint* offsets [[buffer(3)]],                         \
                 constant CompactParams& p [[buffer(4)]],                    \
                 uint block [[threadgroup_position_in_grid]],                \
                 uint lane [[thread_index_in_threadgroup]],                  \
                 uint simdLane [[thread_index_in_simdgroup]],                \
                 uint simdGroup [[simdgroup_index_in_threadgroup]],          \
                 uint width [[threads_per_simdgroup]]) {                     \
    threadgroup uint totals[32];                                             \
    compactBlockImpl(input, counts, output, offsets, p, block, lane,         \
                     simdLane, simdGroup, width, totals);                    \
}

DEFINE_COMPACT(compact_float, float)
DEFINE_COMPACT(compact_cfloat, float2)
DEFINE_COMPACT(compact_int, int)
DEFINE_COMPACT(compact_uint, uint)
DEFINE_COMPACT(compact_long, long)
DEFINE_COMPACT(compact_ulong, ulong)
DEFINE_COMPACT(compact_short, short)
DEFINE_COMPACT(compact_ushort, ushort)
DEFINE_COMPACT(compact_char, char)
DEFINE_COMPACT(compact_uchar, uchar)
#undef DEFINE_COMPACT

// Each group reduces one run in one value slice. Lanes cooperate even when
// the entire key vector belongs to a single run.
#define DEFINE_REDUCE_BY_KEY(NAME, KEY_TYPE, INPUT_TYPE, OUTPUT_TYPE,         \
                             COMPUTE_TYPE, ONE, MINIMUM, MAXIMUM)             \
kernel void NAME(const device uint* offsets [[buffer(0)]],                    \
                 const device INPUT_TYPE* input [[buffer(1)]],                \
                 device OUTPUT_TYPE* output [[buffer(2)]],                    \
                 constant ReduceByKeyParams& p [[buffer(3)]],                 \
                 uint group [[threadgroup_position_in_grid]],                \
                 uint gid [[thread_position_in_grid]],                        \
                 uint tid [[thread_index_in_threadgroup]],                   \
                 uint simdLane [[thread_index_in_simdgroup]],                \
                 uint simdGroup [[simdgroup_index_in_threadgroup]],          \
                 uint simdWidth [[threads_per_simdgroup]]) {                 \
    threadgroup COMPUTE_TYPE values[256];                                     \
    const uint run = p.parallel ? group : gid;                              \
    const uint segment = run % p.nReduced;                                    \
    const uint lane = p.parallel ? tid : 0;                                   \
    ulong q = run / p.nReduced;                                               \
    long inputBase = 0, outputBase = 0;                                       \
    for (uint d = 0; d < 4; ++d) {                                            \
        if (d == p.dimension) continue;                                       \
        const ulong coordinate = q % p.inputDims[d];                          \
        q /= p.inputDims[d];                                                  \
        inputBase += long(coordinate) * p.inputStrides[d];                    \
        outputBase += long(coordinate) * p.outputStrides[d];                  \
    }                                                                         \
    COMPUTE_TYPE result = COMPUTE_TYPE(0);                                    \
    if (p.operation == REDUCE_MUL || p.operation == REDUCE_AND)               \
        result = (ONE);                                                       \
    if (p.operation == REDUCE_MIN) result = (MINIMUM);                        \
    if (p.operation == REDUCE_MAX) result = (MAXIMUM);                        \
    const COMPUTE_TYPE identity = result;                                    \
    const ulong start = offsets[segment];                                     \
    const ulong end = segment + 1 < p.nReduced ? offsets[segment + 1] :       \
                      p.inputDims[p.dimension];                               \
    for (ulong i = start + lane; i < end; i += (p.parallel ? 256 : 1)) {      \
        const long inputIndex = inputBase + long(i) *                         \
                                p.inputStrides[p.dimension];                  \
        REDUCE_VALUE(INPUT_TYPE, COMPUTE_TYPE, inputIndex, MINIMUM, MAXIMUM)  \
        result = reduceCombine(result, value, p.operation);                   \
    }                                                                         \
    if (!p.parallel) {                                                        \
        output[outputBase + long(segment) * p.outputStrides[p.dimension]] =   \
            OUTPUT_TYPE(result);                                              \
        return;                                                               \
    }                                                                         \
    reduceGroup(values, result, lane, simdLane, simdGroup, simdWidth,        \
                p.operation, identity);                                      \
    if (lane == 0)                                                            \
        output[outputBase + long(segment) * p.outputStrides[p.dimension]] =   \
            OUTPUT_TYPE(values[0]);                                           \
}

#define REDUCE_BY_KEY_PAIR(INPUT_NAME, OUTPUT_NAME, INPUT_TYPE, OUTPUT_TYPE,  \
                           COMPUTE_TYPE, ONE, MINIMUM, MAXIMUM)               \
    DEFINE_REDUCE_BY_KEY(reduce_by_key_int_##INPUT_NAME##_##OUTPUT_NAME,      \
                         int, INPUT_TYPE, OUTPUT_TYPE, COMPUTE_TYPE, ONE,     \
                         MINIMUM, MAXIMUM)                                    \
    DEFINE_REDUCE_BY_KEY(reduce_by_key_uint_##INPUT_NAME##_##OUTPUT_NAME,     \
                         uint, INPUT_TYPE, OUTPUT_TYPE, COMPUTE_TYPE, ONE,    \
                         MINIMUM, MAXIMUM)

#define RBK_FLOAT(INPUT_NAME, OUTPUT_NAME, INPUT, OUTPUT)                    \
    REDUCE_BY_KEY_PAIR(INPUT_NAME, OUTPUT_NAME, INPUT, OUTPUT, float, 1.0f,  \
                       INFINITY, -INFINITY)
#define RBK_INT(INPUT_NAME, OUTPUT_NAME, INPUT, OUTPUT)                      \
    REDUCE_BY_KEY_PAIR(INPUT_NAME, OUTPUT_NAME, INPUT, OUTPUT, int, 1,       \
                       0x7fffffff, (-0x7fffffff - 1))
#define RBK_UINT(INPUT_NAME, OUTPUT_NAME, INPUT, OUTPUT)                     \
    REDUCE_BY_KEY_PAIR(INPUT_NAME, OUTPUT_NAME, INPUT, OUTPUT, uint, 1u,     \
                       0xffffffffu, 0u)
#define RBK_BOOL(INPUT_NAME, INPUT)                                          \
    REDUCE_BY_KEY_PAIR(INPUT_NAME, bool, INPUT, char, char, char(1),         \
                       char(1), char(0))

RBK_FLOAT(float, float, float, float)
REDUCE_BY_KEY_PAIR(cfloat, cfloat, float2, float2, float2,
                   (float2(1.0f, 0.0f)), (float2(INFINITY, 0.0f)),
                   (float2(0.0f)))
RBK_INT(int, int, int, int)
RBK_UINT(uint, uint, uint, uint)
REDUCE_BY_KEY_PAIR(long, long, long, long, long, 1L, 0x7fffffffffffffffL,
                   (-0x7fffffffffffffffL - 1L))
REDUCE_BY_KEY_PAIR(ulong, ulong, ulong, ulong, ulong, 1UL,
                   0xffffffffffffffffUL, 0UL)
REDUCE_BY_KEY_PAIR(bool, bool, char, char, char, char(1), char(1), char(0))
REDUCE_BY_KEY_PAIR(char, char, char, char, char, char(1), char(127),
                   char(-128))
REDUCE_BY_KEY_PAIR(uchar, uchar, uchar, uchar, uchar, uchar(1), uchar(255),
                   uchar(0))
REDUCE_BY_KEY_PAIR(short, short, short, short, short, short(1), short(32767),
                   short(-32768))
REDUCE_BY_KEY_PAIR(ushort, ushort, ushort, ushort, ushort, ushort(1),
                   ushort(65535), ushort(0))
REDUCE_BY_KEY_PAIR(half, half, half, half, float, 1.0f, INFINITY, -INFINITY)

RBK_INT(bool, int, char, int)
RBK_INT(char, int, char, int)
RBK_UINT(uchar, uint, uchar, uint)
RBK_INT(short, int, short, int)
RBK_UINT(ushort, uint, ushort, uint)

RBK_FLOAT(int, float, int, float)
RBK_FLOAT(uint, float, uint, float)
RBK_FLOAT(bool, float, char, float)
RBK_FLOAT(char, float, char, float)
RBK_FLOAT(uchar, float, uchar, float)
RBK_FLOAT(short, float, short, float)
RBK_FLOAT(ushort, float, ushort, float)
RBK_FLOAT(half, float, half, float)

RBK_UINT(float, uint, float, uint)
RBK_UINT(cfloat, uint, float2, uint)
RBK_UINT(int, uint, int, uint)
RBK_UINT(long, uint, long, uint)
RBK_UINT(ulong, uint, ulong, uint)
RBK_UINT(bool, uint, char, uint)
RBK_UINT(char, uint, char, uint)
RBK_UINT(short, uint, short, uint)
RBK_UINT(half, uint, half, uint)

RBK_BOOL(float, float)
RBK_BOOL(cfloat, float2)
RBK_BOOL(int, int)
RBK_BOOL(uint, uint)
RBK_BOOL(long, long)
RBK_BOOL(ulong, ulong)
RBK_BOOL(char, char)
RBK_BOOL(uchar, uchar)
RBK_BOOL(short, short)
RBK_BOOL(ushort, ushort)
RBK_BOOL(half, half)
