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

struct SparseMatmulParams {
    ulong sourceRows;
    ulong sourceColumns;
    ulong outputRows;
    ulong rhsColumns;
    ulong outputStrides[4];
    ulong rhsStrides[4];
    uint operation;
    uint grouped;
};

// First index whose key is at least target. CSR row pointers may repeat.
inline uint sparseLowerBound(const device int* keys, uint size, uint target) {
    uint lo = 0, hi = size;
    while (lo < hi) {
        uint mid = lo + (hi - lo) / 2;
        if (uint(keys[mid]) < target) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

inline float sparseProduct(float a, float b, bool) { return a * b; }

inline float2 sparseProduct(float2 a, float2 b, bool conjugate) {
    if (conjugate) a.y = -a.y;
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

template<typename T>
inline void sparseMatmul(device T* output, const device T* values,
                         const device int* rows, const device int* columns,
                         const device T* rhs, constant SparseMatmulParams& p,
                         const device uint* permutation, uint2 position) {
    const ulong row = position.x;
    const ulong column = position.y;
    if (row >= p.outputRows || column >= p.rhsColumns) return;
    rhs += column * p.rhsStrides[1];
    T result = T(0);
    if (p.operation == 0) {
        for (int i = rows[row]; i < rows[row + 1]; ++i) {
            result += sparseProduct(values[i], rhs[ulong(columns[i]) * p.rhsStrides[0]], false);
        }
    } else if (p.grouped) {
        // Source columns are sorted, so each output row visits only its run.
        uint nnz = uint(rows[p.sourceRows]);
        uint i = sparseLowerBound(columns, nnz, uint(row));
        for (; i < nnz && uint(columns[i]) == row; ++i) {
            uint element = permutation[i];
            uint sourceRow = sparseLowerBound(rows + 1, uint(p.sourceRows),
                                              element + 1);
            result += sparseProduct(values[element], rhs[sourceRow * p.rhsStrides[0]],
                                    p.operation == 2);
        }
    } else {
        for (ulong r = 0; r < p.sourceRows; ++r) {
            for (int i = rows[r]; i < rows[r + 1]; ++i) {
                if (ulong(columns[i]) == row) {
                    result += sparseProduct(values[i], rhs[r * p.rhsStrides[0]],
                                            p.operation == 2);
                }
            }
        }
    }
    output[row * p.outputStrides[0] + column * p.outputStrides[1]] = result;
}

#define DEFINE_SPARSE_MATMUL(NAME, TYPE)                                      \
kernel void NAME(device TYPE* output [[buffer(0)]],                            \
                 const device TYPE* values [[buffer(1)]],                      \
                 const device int* rows [[buffer(2)]],                         \
                 const device int* columns [[buffer(3)]],                      \
                 const device TYPE* rhs [[buffer(4)]],                         \
                 constant SparseMatmulParams& p [[buffer(5)]],                 \
                 const device uint* permutation [[buffer(6)]],                 \
                 uint2 position [[thread_position_in_grid]]) {                 \
    sparseMatmul(output, values, rows, columns, rhs, p, permutation, position); \
}

DEFINE_SPARSE_MATMUL(sparse_matmul_float, float)
DEFINE_SPARSE_MATMUL(sparse_matmul_cfloat, float2)
