/*******************************************************
 * Copyright (c) 2026, ArrayFire
 * All rights reserved.
 *
 * This file is distributed under 3-clause BSD license.
 * The complete license agreement can be obtained at:
 * http://arrayfire.com/licenses/BSD-3-Clause
 ********************************************************/

#pragma once

#include <Array.hpp>
#include <Param.hpp>
#include <platform.hpp>
#include <queue.hpp>
#include <limits>
#include <type_traits>

namespace arrayfire {
namespace metal {
namespace kernel {

// Each threadgroup handles 256 lanes with four consecutive elements each.
constexpr dim_t compactBlock = 1024;
enum class CompactMode : uint32_t { Where, Unique, Keys };

void launchCompact(BufferParam input, BufferParam counts, BufferParam output,
                   BufferParam offsets, dim_t length, dim_t stride,
                   af_dtype type, CompactMode mode, bool scatter);

template<typename T>
bool supportsCompact(const Array<T>& in) {
    return !std::is_same_v<T, double> && !std::is_same_v<T, cdouble> &&
           in.isLinear() &&
           in.elements() <= std::numeric_limits<uint32_t>::max();
}

template<CompactMode mode, typename T>
auto compact(const Array<T>& in, Array<uint>* offsets = nullptr) {
    using Out = std::conditional_t<mode == CompactMode::Where, uint, T>;
    const dim_t length = in.elements();
    const dim_t blocks = (length + compactBlock - 1) / compactBlock;
    const dim_t stride = mode == CompactMode::Keys ? in.strides()[0] : 1;
    const auto type = static_cast<af_dtype>(af::dtype_traits<T>::af_type);
    auto counts = createEmptyArray<uint>(blocks);
    launchCompact(in.bufferParam(), counts.bufferParam(), {}, {}, length,
                  stride, type, mode, false);

    // Output allocation needs the count on the host. Scan one shared-memory
    // count per block while the device is synchronized.
    getQueue().sync();
    uint* starts = counts.getHostPtr();
    uint total = 0;
    for (dim_t i = 0; i < blocks; ++i) {
        const uint count = starts[i];
        starts[i] = total;
        total += count;
    }
    auto out = createEmptyArray<Out>(total);
    if (!total) return out;
    BufferParam positions{};
    if constexpr (mode == CompactMode::Keys) {
        *offsets = createEmptyArray<uint>(total);
        positions = offsets->bufferParam();
    }
    launchCompact(in.bufferParam(), counts.bufferParam(), out.bufferParam(),
                  positions, length, stride, type, mode, true);
    return out;
}

}  // namespace kernel
}  // namespace metal
}  // namespace arrayfire
