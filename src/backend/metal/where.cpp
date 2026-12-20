/*******************************************************
 * Copyright (c) 2014, ArrayFire
 * All rights reserved.
 *
 * This file is distributed under 3-clause BSD license.
 * The complete license agreement can be obtained at:
 * http://arrayfire.com/licenses/BSD-3-Clause
 ********************************************************/

#include <Array.hpp>
#include <common/Binary.hpp>
#include <common/Transform.hpp>
#include <kernel/compact.hpp>
#include <math.hpp>
#include <memory.hpp>
#include <platform.hpp>
#include <where.hpp>
#include <af/dim4.hpp>

#include <complex>
#include <vector>

using af::dim4;

namespace arrayfire {
namespace metal {

template<typename T>
Array<uint> where(const Array<T> &in) {
    const dim_t *dims    = in.dims().get();
    const dim_t *strides = in.strides().get();
    static const T zero  = scalar<T>(0);

    const T *iptr = in.getHostPtr();
    getQueue().sync();
    if (kernel::supportsCompact(in) && in.elements() >= (1 << 20)) {
        // Predictable masks are cheap to scan on the CPU. Sample adjacent
        // pairs across the array to detect frequent changes in membership.
        constexpr dim_t samples = 256;
        const dim_t step = in.elements() / samples;
        unsigned changes = 0;
        for (dim_t i = 0; i < samples; ++i) {
            const dim_t j = i * step + i;
            changes += (iptr[j] != zero) != (iptr[j + 1] != zero);
        }
        if (changes >= samples / 8)
            return kernel::compact<kernel::CompactMode::Where>(in);
    }
    auto out_vec  = memAlloc<uint>(in.elements());
    uint *out_ptr = bufferData<uint>(out_vec.get());
    dim_t count = 0;
    dim_t idx   = 0;
    for (dim_t w = 0; w < dims[3]; w++) {
        uint offw = w * strides[3];

        for (dim_t z = 0; z < dims[2]; z++) {
            uint offz = offw + z * strides[2];

            for (dim_t y = 0; y < dims[1]; y++) {
                uint offy = y * strides[1] + offz;

                for (dim_t x = 0; x < dims[0]; x++) {
                    T val = iptr[offy + x];
                    if (val != zero) {
                        out_ptr[count] = idx;
                        count++;
                    }
                    idx++;
                }
            }
        }
    }

    Array<uint> out = createEmptyArray<uint>(dim4(count));
    std::copy(out_ptr, out_ptr + count, out.getHostPtr());
    return out;
}

#define INSTANTIATE(T) template Array<uint> where<T>(const Array<T> &in);

INSTANTIATE(float)
INSTANTIATE(cfloat)
INSTANTIATE(double)
INSTANTIATE(cdouble)
INSTANTIATE(char)
INSTANTIATE(int)
INSTANTIATE(uint)
INSTANTIATE(intl)
INSTANTIATE(uintl)
INSTANTIATE(schar)
INSTANTIATE(uchar)
INSTANTIATE(short)
INSTANTIATE(ushort)

}  // namespace metal
}  // namespace arrayfire
