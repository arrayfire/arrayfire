/*******************************************************
 * Copyright (c) 2026, ArrayFire
 * All rights reserved.
 *
 * This file is distributed under 3-clause BSD license.
 * The complete license agreement can be obtained at:
 * http://arrayfire.com/licenses/BSD-3-Clause
 ********************************************************/

#include <Metal.hpp>

#include <Array.hpp>
#include <err_metal.hpp>
#include <kernel/dispatch_common.hpp>
#include <kernel/metal_runtime.hpp>
#include <Param.hpp>
#include <platform.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace arrayfire {
namespace metal {
namespace kernel {

namespace {

struct HistogramZeroParams {
    uint64_t count;
};

const char* floodFillStepKernelName(const af_dtype type) noexcept {
    switch (type) {
        case f32: return "flood_fill_step_float";
        case u32: return "flood_fill_step_uint";
        case u16: return "flood_fill_step_ushort";
        case u8: return "flood_fill_step_uchar";
        default: return nullptr;
    }
}

const char* floodFillFinalizeKernelName(const af_dtype type) noexcept {
    switch (type) {
        case f32: return "flood_fill_finalize_float";
        case u32: return "flood_fill_finalize_uint";
        case u16: return "flood_fill_finalize_ushort";
        case u8: return "flood_fill_finalize_uchar";
        default: return nullptr;
    }
}

const char* morph2dTiledFunctionName(const af_dtype type) noexcept {
    switch (type) {
        case f32: return "morph2d_tiled_float";
        case s32: return "morph2d_tiled_int";
        case u32: return "morph2d_tiled_uint";
        case s8: return "morph2d_tiled_char";
        case u8:
        case b8: return "morph2d_tiled_uchar";
        case s16: return "morph2d_tiled_short";
        case u16: return "morph2d_tiled_ushort";
        default: return nullptr;
    }
}

const char* morphChunkedFunctionName(const af_dtype type) noexcept {
    switch (type) {
        case f32: return "morph_chunked_float";
        case s32: return "morph_chunked_int";
        case u32: return "morph_chunked_uint";
        case s8: return "morph_chunked_char";
        case u8:
        case b8: return "morph_chunked_uchar";
        case s16: return "morph_chunked_short";
        case u16: return "morph_chunked_ushort";
        default: return nullptr;
    }
}

const char* bilateralTiledFunctionName(const af_dtype inputType,
                                       const af_dtype outputType) noexcept {
    if (outputType != f32) return nullptr;
    switch (inputType) {
        case f32: return "bilateral_tiled_float";
        case s32: return "bilateral_tiled_int";
        case u32: return "bilateral_tiled_uint";
        case s8: return "bilateral_tiled_char";
        case u8:
        case b8: return "bilateral_tiled_uchar";
        case s16: return "bilateral_tiled_short";
        case u16: return "bilateral_tiled_ushort";
        default: return nullptr;
    }
}

}  // namespace

bool supportsMetalHistogram(const af_dtype type) noexcept {
    return histogramFunctionName(type) != nullptr;
}

void launchMetalHistogram(BufferParam output, const size_t outputBytes,
                          const af::dim4& outputStrides, BufferParam input,
                          const size_t inputBytes, const af::dim4& inputDims,
                          const af::dim4& inputStrides, const unsigned bins,
                          const double minValue, const double maxValue,
                          const bool linear, const af_dtype type) {
    HistogramParams params{};
    for (int i = 0; i < 4; ++i) {
        params.inputDims[i]     = static_cast<uint64_t>(inputDims[i]);
        params.outputStrides[i] = static_cast<uint64_t>(outputStrides[i]);
        params.inputStrides[i]  = static_cast<uint64_t>(inputStrides[i]);
    }
    params.bins     = bins;
    params.minValue = static_cast<float>(minValue);
    params.maxValue = static_cast<float>(maxValue);
    params.linear   = linear;

    const size_t planeCount = static_cast<size_t>(inputDims[0]) *
                              static_cast<size_t>(inputDims[1]);
    const size_t batchCount = static_cast<size_t>(inputDims[2]) *
                              static_cast<size_t>(inputDims[3]);

    const char* functionName = histogramFunctionName(type);
    const auto* pipeline = metalPipeline(functionName);
    const size_t threadgroupSize = static_cast<size_t>(
        std::min<NS::UInteger>(256, pipeline->maxTotalThreadsPerThreadgroup()));
    params.threadgroupSize = static_cast<uint32_t>(threadgroupSize);

    HistogramZeroParams zeroParams{
        static_cast<uint64_t>(outputBytes / sizeof(uint32_t))};
    launchOutputKernel(output, outputBytes,
                       static_cast<size_t>(zeroParams.count), &zeroParams,
                       sizeof(zeroParams), "histogram_zero", "histogram zero");

    const size_t groupsPerBatch =
        (planeCount + threadgroupSize - 1) / threadgroupSize;
    const size_t dispatchTotal =
        groupsPerBatch * batchCount * threadgroupSize;
    launchSingleInputKernel(output, outputBytes, af::dim4(dispatchTotal),
                            input, inputBytes, &params, sizeof(params),
                            functionName, "histogram");
}

bool supportsMetalMorph(const af_dtype type) noexcept {
    return morphFunctionName(type) != nullptr;
}

void launchMetalMorph(BufferParam output, const size_t outputBytes,
                      const af::dim4& outputDims, const af::dim4& outputStrides,
                      BufferParam input, const size_t inputBytes,
                      const af::dim4& inputDims, const af::dim4& inputStrides,
                      BufferParam mask, const size_t maskBytes,
                      const af::dim4& maskDims, const af::dim4& maskStrides,
                      const bool dilation, const bool volume,
                      const af_dtype type) {
    MorphParams params{};
    for (int i = 0; i < 4; ++i) {
        params.outputDims[i]    = static_cast<uint64_t>(outputDims[i]);
        params.outputStrides[i] = static_cast<uint64_t>(outputStrides[i]);
        params.inputDims[i]     = static_cast<uint64_t>(inputDims[i]);
        params.inputStrides[i]  = static_cast<uint64_t>(inputStrides[i]);
        params.maskDims[i]      = static_cast<uint64_t>(maskDims[i]);
        params.maskStrides[i]   = static_cast<uint64_t>(maskStrides[i]);
    }
    params.dilation = dilation;
    params.volume   = volume;

    if (outputBytes == 0 || outputDims.elements() == 0) return;
    const char* functionName = volume ? morphChunkedFunctionName(type)
                                      : morph2dTiledFunctionName(type);
    if (!functionName) {
        AF_ERROR("Morphology type is not supported by the Metal tiled kernel",
                 AF_ERR_NOT_SUPPORTED);
    }
    if (!output.buffer || !input.buffer || !mask.buffer)
        AF_ERROR("Could not allocate Metal morphology buffers", AF_ERR_NO_MEM);

    constexpr NS::UInteger tileX = 16;
    constexpr NS::UInteger tileY = 8;
    constexpr size_t chunkX = 8;
    constexpr size_t chunkY = 8;
    constexpr size_t maxThreadgroupBytes = 16 * 1024;
    const size_t maskWidth = static_cast<size_t>(maskDims[0]);
    const size_t maskHeight = static_cast<size_t>(maskDims[1]);
    const size_t maxSize = std::numeric_limits<size_t>::max();
    const bool widthOverflow =
        maskWidth > maxSize - (static_cast<size_t>(tileX) - 1);
    const bool heightOverflow =
        maskHeight > maxSize - (static_cast<size_t>(tileY) - 1);
    bool useChunkedKernel = volume || widthOverflow || heightOverflow;
    size_t sharedBytes =
        (static_cast<size_t>(tileX) + chunkX - 1) *
        (static_cast<size_t>(tileY) + chunkY - 1) * sizeof(uint32_t);
    if (!useChunkedKernel) {
        const size_t sharedWidth = static_cast<size_t>(tileX) + maskWidth - 1;
        const size_t sharedHeight =
            static_cast<size_t>(tileY) + maskHeight - 1;
        if (sharedWidth > maxSize / sharedHeight) {
            useChunkedKernel = true;
        } else {
            const size_t tileElements = sharedWidth * sharedHeight;
            if (tileElements > maxSize / sizeof(uint32_t) ||
                tileElements * sizeof(uint32_t) > maxThreadgroupBytes) {
                useChunkedKernel = true;
            } else {
                sharedBytes = tileElements * sizeof(uint32_t);
            }
        }
    }
    if (useChunkedKernel) functionName = morphChunkedFunctionName(type);
    const size_t groupsX =
        (static_cast<size_t>(outputDims[0]) + tileX - 1) / tileX;
    const size_t groupsY =
        (static_cast<size_t>(outputDims[1]) + tileY - 1) / tileY;
    const size_t groupsZ = static_cast<size_t>(outputDims[2]) *
                           static_cast<size_t>(outputDims[3]);

    auto commandBuffer = NS::RetainPtr(metalCommandQueue()->commandBuffer());
    auto encoder = commandBuffer
                       ? NS::RetainPtr(commandBuffer->computeCommandEncoder())
                       : nullptr;
    if (!commandBuffer || !encoder)
        AF_ERROR("Could not create a Metal morphology command encoder",
                 AF_ERR_RUNTIME);
    auto* pipeline = metalPipeline(functionName);
    encoder->setComputePipelineState(pipeline);
    encoder->setBuffer(input.buffer, input.offset, 0);
    encoder->setBuffer(mask.buffer, mask.offset, 1);
    encoder->setBuffer(output.buffer, output.offset, 2);
    encoder->setBytes(&params, sizeof(params), 3);
    encoder->setThreadgroupMemoryLength(sharedBytes, 0);
    encoder->dispatchThreadgroups(MTL::Size(groupsX, groupsY, groupsZ),
                                  MTL::Size(tileX, tileY, 1));
    encoder->endEncoding();
    submitCommandBuffer(commandBuffer.get());
    if (commandBuffer->status() == MTL::CommandBufferStatusError) {
        const std::string message = metalErrorDescription(
            commandBuffer->error(), "Metal morphology dispatch failed");
        AF_ERROR(message.c_str(), AF_ERR_RUNTIME);
    }
}

bool supportsMetalNearestNeighbour(const af_dtype inputType,
                                   const af_dtype outputType,
                                   const af_match_type distanceType) noexcept {
    return nearestNeighbourFunctionName(inputType, outputType, distanceType) !=
           nullptr;
}

void launchMetalNearestNeighbour(
    BufferParam output, const size_t outputBytes, const af::dim4& outputDims,
    const af::dim4& outputStrides, BufferParam query, const size_t queryBytes,
    const af::dim4& queryDims, const af::dim4& queryStrides, BufferParam train,
    const size_t trainBytes, const af::dim4& trainDims,
    const af::dim4& trainStrides, const unsigned distanceDimension,
    const af_match_type distanceType, const af_dtype inputType,
    const af_dtype outputType) {
    NearestNeighbourParams params{};
    for (int i = 0; i < 4; ++i) {
        params.outputDims[i]    = static_cast<uint64_t>(outputDims[i]);
        params.outputStrides[i] = static_cast<uint64_t>(outputStrides[i]);
        params.queryDims[i]     = static_cast<uint64_t>(queryDims[i]);
        params.queryStrides[i]  = static_cast<uint64_t>(queryStrides[i]);
        params.trainDims[i]     = static_cast<uint64_t>(trainDims[i]);
        params.trainStrides[i]  = static_cast<uint64_t>(trainStrides[i]);
    }
    params.distanceDimension = distanceDimension;
    params.distanceType      = static_cast<uint32_t>(distanceType);

    const char* baseName =
        nearestNeighbourFunctionName(inputType, outputType, distanceType);
    const size_t count = static_cast<size_t>(outputDims.elements());
    // A SIMD group per pair pays off for long, contiguous descriptors.
    // Large batches already expose parallelism across pairs.
    constexpr size_t simdWidth = 32;
    const bool simd =
        queryDims[distanceDimension] >= (count <= 1024 ? 2048 : 4096) &&
        queryStrides[distanceDimension] == 1 &&
        trainStrides[distanceDimension] == 1 &&
        count <= std::numeric_limits<uint32_t>::max() / simdWidth &&
        inputType != s64 && (inputType != u64 || distanceType == AF_SHD) &&
        metalDevice()->supportsFamily(MTL::GPUFamilyApple7);
    const std::string name = simd ? std::string(baseName) + "_simd" : baseName;
    launchTwoInputKernel(
        output, outputBytes, query, queryBytes, train, trainBytes, &params,
        sizeof(params), simd ? count * simdWidth : count, name.c_str(),
        "nearest neighbour");
}

bool supportsMetalIir(const af_dtype type) noexcept {
    return iirFunctionName(type) != nullptr;
}

void launchMetalIir(BufferParam output, const size_t outputBytes,
                    const af::dim4& outputDims, const af::dim4& outputStrides,
                    BufferParam coefficients, const size_t coefficientBytes,
                    const af::dim4& coefficientStrides, BufferParam feedback,
                    const size_t feedbackBytes, const af::dim4& feedbackDims,
                    const af::dim4& feedbackStrides, const bool feedbackBatched,
                    const af_dtype type) {
    IirParams params{};
    for (int i = 0; i < 4; ++i) {
        params.outputDims[i]    = static_cast<uint64_t>(outputDims[i]);
        params.outputStrides[i] = static_cast<uint64_t>(outputStrides[i]);
        params.coefficientStrides[i] =
            static_cast<uint64_t>(coefficientStrides[i]);
        params.feedbackDims[i]    = static_cast<uint64_t>(feedbackDims[i]);
        params.feedbackStrides[i] = static_cast<uint64_t>(feedbackStrides[i]);
    }
    params.feedbackBatched = feedbackBatched;
    const size_t series =
        static_cast<size_t>(outputDims[1] * outputDims[2] * outputDims[3]);
    launchTwoInputKernel(output, outputBytes, coefficients, coefficientBytes,
                         feedback, feedbackBytes, &params, sizeof(params),
                         series, iirFunctionName(type), "IIR");
}

bool supportsMetalDot(const af_dtype type) noexcept {
    return dotFunctionName(type) != nullptr;
}

void launchMetalDot(BufferParam output, const size_t outputBytes,
                    BufferParam lhs,
                    const size_t lhsBytes, const af::dim4& lhsDims,
                    const af::dim4& lhsStrides, BufferParam rhs,
                    const size_t rhsBytes, const af::dim4& rhsStrides,
                    const af_mat_prop lhsOption, const af_mat_prop rhsOption,
                    const af_dtype type) {
    DotParams params{};
    params.length       = static_cast<uint64_t>(lhsDims[0]);
    params.lhsStride    = static_cast<uint64_t>(lhsStrides[0]);
    params.rhsStride    = static_cast<uint64_t>(rhsStrides[0]);
    params.conjugateLhs = lhsOption == AF_MAT_CONJ;
    params.conjugateRhs = rhsOption == AF_MAT_CONJ;
    constexpr size_t threads = 256;
    constexpr size_t chunkSize = 4 * threads;
    const size_t length = static_cast<size_t>(params.length);
    UNUSED(outputBytes);
    UNUSED(lhsBytes);
    UNUSED(rhsBytes);
    const char* baseName = dotFunctionName(type);
    if (!baseName)
        AF_ERROR("Dot type is not supported by Metal", AF_ERR_NOT_SUPPORTED);
    const std::string partialName = std::string(baseName) + "_partial";
    const std::string finalName = std::string(baseName) + "_final";
    auto* partialPipeline = metalPipeline(partialName.c_str());
    const size_t chunkCount =
        std::max<size_t>((length + chunkSize - 1) / chunkSize, 1);
    if (chunkCount > std::numeric_limits<uint32_t>::max())
        AF_ERROR("Metal dot dispatch exceeds the supported grid size",
                 AF_ERR_SIZE);
    if (chunkCount > std::numeric_limits<size_t>::max() / sizeof(uint64_t))
        AF_ERROR("Metal dot scratch size overflow", AF_ERR_SIZE);
    NS::SharedPtr<MTL::Buffer> partials;
    MTL::ComputePipelineState* finalPipeline = nullptr;
    if (chunkCount > 1) {
        finalPipeline = metalPipeline(finalName.c_str());
        partials = NS::TransferPtr(metalDevice()->newBuffer(
            chunkCount * (type == c32 ? 2 : 1) * sizeof(float),
            MTL::ResourceStorageModePrivate));
        if (!partials)
            AF_ERROR("Could not allocate Metal dot scratch", AF_ERR_NO_MEM);
    }

    auto commandBuffer =
        NS::RetainPtr(metalCommandQueue()->commandBuffer());
    auto encoder = commandBuffer
                       ? NS::RetainPtr(commandBuffer->computeCommandEncoder())
                       : nullptr;
    if (!commandBuffer || !encoder)
        AF_ERROR("Could not create a Metal command encoder", AF_ERR_RUNTIME);
    encoder->setComputePipelineState(partialPipeline);
    encoder->setBuffer(lhs.buffer, lhs.offset, 0);
    encoder->setBuffer(rhs.buffer, rhs.offset, 1);
    encoder->setBuffer(partials ? partials.get() : output.buffer,
                       partials ? 0 : output.offset, 2);
    encoder->setBytes(&params, sizeof(params), 3);
    encoder->dispatchThreadgroups(MTL::Size(chunkCount, 1, 1),
                                  MTL::Size(threads, 1, 1));
    if (partials) {
        encoder->memoryBarrier(MTL::BarrierScopeBuffers);
        encoder->setComputePipelineState(finalPipeline);
        encoder->setBuffer(partials.get(), 0, 0);
        encoder->setBuffer(output.buffer, output.offset, 1);
        encoder->setBytes(&params, sizeof(params), 2);
        encoder->dispatchThreadgroups(MTL::Size(1, 1, 1),
                                      MTL::Size(threads, 1, 1));
    }
    encoder->endEncoding();
    submitCommandBuffer(commandBuffer.get());
    if (commandBuffer->status() == MTL::CommandBufferStatusError) {
        const std::string message = metalErrorDescription(
            commandBuffer->error(), "Metal dot dispatch failed");
        AF_ERROR(message.c_str(), AF_ERR_RUNTIME);
    }
}

bool supportsMetalBilateral(const af_dtype inputType,
                            const af_dtype outputType) noexcept {
    return bilateralFunctionName(inputType, outputType) != nullptr;
}

void launchMetalBilateral(BufferParam output, const size_t outputBytes,
                          const af::dim4& outputDims,
                          const af::dim4& outputStrides, BufferParam input,
                          const size_t inputBytes, const af::dim4& inputStrides,
                          const float spatialSigma, const float chromaticSigma,
                          const af_dtype inputType, const af_dtype outputType) {
    BilateralParams params{};
    for (int i = 0; i < 4; ++i) {
        params.dims[i]          = static_cast<uint64_t>(outputDims[i]);
        params.outputStrides[i] = static_cast<uint64_t>(outputStrides[i]);
        params.inputStrides[i]  = static_cast<uint64_t>(inputStrides[i]);
    }
    params.spatialSigma   = spatialSigma;
    params.chromaticSigma = chromaticSigma;
    if (outputBytes == 0 || outputDims.elements() == 0) return;
    const char* functionName =
        bilateralTiledFunctionName(inputType, outputType);
    if (!functionName) {
        AF_ERROR("Bilateral filter type combination is not supported by Metal",
                 AF_ERR_NOT_SUPPORTED);
    }
    if (!input.buffer || !output.buffer)
        AF_ERROR("Could not allocate Metal bilateral buffers", AF_ERR_NO_MEM);

    constexpr NS::UInteger tileX = 16;
    constexpr NS::UInteger tileY = 8;
    const float space = std::clamp(spatialSigma, 0.0f, 11.5f);
    const size_t radius = static_cast<size_t>(
        std::max(static_cast<int>(space * 1.5f), 1));
    const size_t sharedWidth = static_cast<size_t>(tileX) + 2 * radius;
    const size_t sharedHeight = static_cast<size_t>(tileY) + 2 * radius;
    const size_t maxSize = std::numeric_limits<size_t>::max();
    const size_t windowSize = 2 * radius + 1;
    if (sharedWidth > maxSize / sharedHeight ||
        windowSize > maxSize / windowSize) {
        AF_ERROR("Metal bilateral tile size overflow", AF_ERR_SIZE);
    }
    const size_t tileElements = sharedWidth * sharedHeight;
    const size_t weightElements = windowSize * windowSize;
    constexpr size_t maxThreadgroupMemoryBytes = 16 * 1024;
    if (tileElements > maxSize / sizeof(float) ||
        weightElements > maxSize / sizeof(float) ||
        tileElements > maxSize - weightElements ||
        tileElements + weightElements >
            maxSize / sizeof(float)) {
        AF_ERROR("Metal bilateral tile size overflow", AF_ERR_SIZE);
    }
    const size_t sharedBytes =
        (tileElements + weightElements) * sizeof(float);
    if (sharedBytes > maxThreadgroupMemoryBytes) {
        AF_ERROR("Metal bilateral threadgroup storage exceeds its limit",
                 AF_ERR_SIZE);
    }
    const size_t groupsX =
        (static_cast<size_t>(outputDims[0]) + tileX - 1) / tileX;
    const size_t groupsY =
        (static_cast<size_t>(outputDims[1]) + tileY - 1) / tileY;
    const size_t groupsZ = static_cast<size_t>(outputDims[2]) *
                           static_cast<size_t>(outputDims[3]);

    auto commandBuffer = NS::RetainPtr(metalCommandQueue()->commandBuffer());
    auto encoder = commandBuffer
                       ? NS::RetainPtr(commandBuffer->computeCommandEncoder())
                       : nullptr;
    if (!commandBuffer || !encoder)
        AF_ERROR("Could not create a Metal bilateral command encoder",
                 AF_ERR_RUNTIME);
    auto* pipeline = metalPipeline(functionName);
    encoder->setComputePipelineState(pipeline);
    encoder->setBuffer(input.buffer, input.offset, 0);
    encoder->setBuffer(output.buffer, output.offset, 1);
    encoder->setBytes(&params, sizeof(params), 2);
    encoder->setThreadgroupMemoryLength(sharedBytes, 0);
    encoder->dispatchThreadgroups(MTL::Size(groupsX, groupsY, groupsZ),
                                  MTL::Size(tileX, tileY, 1));
    encoder->endEncoding();
    submitCommandBuffer(commandBuffer.get());
    if (commandBuffer->status() == MTL::CommandBufferStatusError) {
        const std::string message = metalErrorDescription(
            commandBuffer->error(), "Metal bilateral dispatch failed");
        AF_ERROR(message.c_str(), AF_ERR_RUNTIME);
    }
}

bool supportsMetalMeanshift(const af_dtype type) noexcept {
    return meanshiftFunctionName(type) != nullptr;
}

void launchMetalMeanshift(BufferParam output, const size_t outputBytes,
                          const af::dim4& dims, const af::dim4& outputStrides,
                          BufferParam input, const size_t inputBytes,
                          const af::dim4& inputStrides,
                          const float spatialSigma, const float chromaticSigma,
                          const unsigned iterations, const bool color,
                          const af_dtype type) {
    MeanshiftParams params{};
    for (int i = 0; i < 4; ++i) {
        params.dims[i]          = static_cast<uint64_t>(dims[i]);
        params.outputStrides[i] = static_cast<uint64_t>(outputStrides[i]);
        params.inputStrides[i]  = static_cast<uint64_t>(inputStrides[i]);
    }
    params.spatialSigma   = spatialSigma;
    params.chromaticSigma = chromaticSigma;
    params.iterations     = iterations;
    params.color          = color;
    af::dim4 dispatchDims = dims;
    if (color) dispatchDims[2] = 1;
    launchSingleInputKernel(output, outputBytes, dispatchDims, input,
                            inputBytes, &params, sizeof(params),
                            meanshiftFunctionName(type), "meanshift");
}

bool supportsMetalMedfilt(const af_dtype type, const dim_t windowLength,
                          const dim_t windowWidth) noexcept {
    return medfiltFunctionName(type) != nullptr && windowLength > 0 &&
           windowWidth > 0;
}

void launchMetalMedfilt(BufferParam output, const size_t outputBytes,
                        const af::dim4& dims, const af::dim4& outputStrides,
                        BufferParam input, const size_t inputBytes,
                        const af::dim4& inputStrides, const dim_t windowLength,
                        const dim_t windowWidth, const af_border_type padding,
                        const bool oneDimensional, const af_dtype type) {
    MedfiltParams params{};
    for (int i = 0; i < 4; ++i) {
        params.dims[i]          = static_cast<uint64_t>(dims[i]);
        params.outputStrides[i] = static_cast<uint64_t>(outputStrides[i]);
        params.inputStrides[i]  = static_cast<uint64_t>(inputStrides[i]);
    }
    params.windowLength   = static_cast<uint32_t>(windowLength);
    params.windowWidth    = static_cast<uint32_t>(windowWidth);
    params.padding        = static_cast<uint32_t>(padding);
    params.oneDimensional = oneDimensional;
    launchSingleInputKernel(output, outputBytes, dims, input, inputBytes,
                            &params, sizeof(params), medfiltFunctionName(type),
                            "median filter");
}
bool supportsMetalMatchTemplate(const af_dtype inputType,
                                const af_dtype outputType) noexcept {
    return matchTemplateFunctionName(inputType, outputType) != nullptr;
}
void launchMetalMatchTemplate(
    BufferParam output, const size_t outputBytes, const af::dim4& dims,
    const af::dim4& outputStrides, BufferParam search, const size_t searchBytes,
    const af::dim4& searchStrides, BufferParam templ,
    const size_t templateBytes, const af::dim4& templateDims,
    const af::dim4& templateStrides, const af_match_type matchType,
    const af_dtype inputType, const af_dtype outputType) {
    MatchTemplateParams p{};
    for (int i = 0; i < 4; ++i) {
        p.dims[i]            = uint64_t(dims[i]);
        p.outputStrides[i]   = uint64_t(outputStrides[i]);
        p.searchStrides[i]   = uint64_t(searchStrides[i]);
        p.templateDims[i]    = uint64_t(templateDims[i]);
        p.templateStrides[i] = uint64_t(templateStrides[i]);
    }
    p.matchType = uint32_t(matchType);
    launchTwoInputKernel(output, outputBytes, search, searchBytes, templ,
                         templateBytes, &p, sizeof(p), size_t(dims.elements()),
                         matchTemplateFunctionName(inputType, outputType),
                         "match template");
}
bool supportsMetalRotate(const af_dtype t, const af_interp_type m) noexcept {
    return rotateFunctionName(t) &&
           (m == AF_INTERP_NEAREST || m == AF_INTERP_LOWER ||
            m == AF_INTERP_BILINEAR || m == AF_INTERP_BILINEAR_COSINE ||
            m == AF_INTERP_BICUBIC || m == AF_INTERP_BICUBIC_SPLINE);
}
void launchMetalRotate(BufferParam o, size_t ob, const af::dim4& od,
                       const af::dim4& os, BufferParam i, size_t ib,
                       const af::dim4& id, const af::dim4& is, float theta,
                       af_interp_type method, af_dtype type) {
    RotateParams p{};
    for (int k = 0; k < 4; ++k) {
        p.odims[k]    = uint64_t(od[k]);
        p.ostrides[k] = uint64_t(os[k]);
        p.idims[k]    = uint64_t(id[k]);
        p.istrides[k] = uint64_t(is[k]);
    }
    const float cosine = std::cos(-theta);
    const float sine   = std::sin(-theta);
    const float nx     = 0.5f * static_cast<float>(id[0] - 1);
    const float ny     = 0.5f * static_cast<float>(id[1] - 1);
    const float mx     = 0.5f * static_cast<float>(od[0] - 1);
    const float my     = 0.5f * static_cast<float>(od[1] - 1);
    const float tx     = -(mx * cosine - my * sine - nx);
    const float ty     = -(mx * sine + my * cosine - ny);
    p.transform[0]     = std::round(cosine * 1000.0f) / 1000.0f;
    p.transform[1]     = std::round(-sine * 1000.0f) / 1000.0f;
    p.transform[2]     = std::round(tx * 1000.0f) / 1000.0f;
    p.transform[3]     = std::round(sine * 1000.0f) / 1000.0f;
    p.transform[4]     = std::round(cosine * 1000.0f) / 1000.0f;
    p.transform[5]     = std::round(ty * 1000.0f) / 1000.0f;
    p.method = uint32_t(method);
    launchSingleInputKernel(o, ob, od, i, ib, &p, sizeof(p),
                            rotateFunctionName(type), "rotate");
}
bool supportsMetalLu(const af_dtype t) noexcept {
    return luFunctionName(t) != nullptr;
}

bool supportsMetalLuFactor(const af_dtype t) noexcept {
    return luFactorFunctionName(t) != nullptr;
}

void launchMetalLuFactor(BufferParam input, size_t inputBytes,
                         const af::dim4& dims, const af::dim4& strides,
                         BufferParam pivot, size_t pivotBytes,
                         const af::dim4& pivotDims, const af_dtype type) {
    UNUSED(inputBytes);
    UNUSED(pivotBytes);
    UNUSED(pivotDims);
    if (!input.buffer || !pivot.buffer) {
        AF_ERROR("Could not allocate Metal LU buffers", AF_ERR_NO_MEM);
    }
    if (dims[2] != 1 || dims[3] != 1) {
        AF_ERROR("Metal LU currently supports one matrix at a time",
                 AF_ERR_NOT_SUPPORTED);
    }
    const char* functionName = luFactorFunctionName(type);
    if (!functionName) {
        AF_ERROR("Input type is not supported by the Metal LU kernel",
                 AF_ERR_NOT_SUPPORTED);
    }

    auto commandBuffer = NS::RetainPtr(metalCommandQueue()->commandBuffer());
    auto encoder = commandBuffer
                       ? NS::RetainPtr(commandBuffer->computeCommandEncoder())
                       : nullptr;
    if (!commandBuffer || !encoder) {
        AF_ERROR("Could not create a Metal LU command encoder", AF_ERR_RUNTIME);
    }

    const std::string base(functionName);
    const std::string pivotName = base + "_pivot";
    const std::string swapName = base + "_swap";
    const std::string updateName = base + "_update";
    const std::string factorName = base + "_factor";
    auto* pivotPipeline = metalPipeline(pivotName.c_str());
    auto* swapPipeline = metalPipeline(swapName.c_str());
    auto* updatePipeline = metalPipeline(updateName.c_str());
    auto* factorPipeline = metalPipeline(factorName.c_str());
    encoder->setBuffer(input.buffer, input.offset, 0);
    encoder->setBuffer(pivot.buffer, pivot.offset, 1);

    const uint64_t rows = static_cast<uint64_t>(dims[0]);
    const uint64_t columns = static_cast<uint64_t>(dims[1]);
    const uint64_t steps = std::min(rows, columns);
    const NS::UInteger vectorWidth = std::min<NS::UInteger>(64,
        swapPipeline->maxTotalThreadsPerThreadgroup());
    for (uint64_t step = 0; step < steps; ++step) {
        LuFactorParams params{};
        params.rows = rows;
        params.columns = columns;
        params.stride0 = static_cast<uint64_t>(strides[0]);
        params.stride1 = static_cast<uint64_t>(strides[1]);
        params.step = static_cast<uint32_t>(step);
        encoder->setBytes(&params, sizeof(params), 2);

        encoder->setComputePipelineState(pivotPipeline);
        encoder->dispatchThreads(MTL::Size(1, 1, 1), MTL::Size(1, 1, 1));
        encoder->memoryBarrier(MTL::BarrierScopeBuffers);

        encoder->setComputePipelineState(swapPipeline);
        encoder->dispatchThreads(MTL::Size(columns, 1, 1),
                                 MTL::Size(vectorWidth, 1, 1));
        encoder->memoryBarrier(MTL::BarrierScopeBuffers);

        encoder->setComputePipelineState(updatePipeline);
        encoder->dispatchThreads(MTL::Size(columns, rows, 1),
                                 MTL::Size(8, 8, 1));
        encoder->memoryBarrier(MTL::BarrierScopeBuffers);

        encoder->setComputePipelineState(factorPipeline);
        encoder->dispatchThreads(MTL::Size(rows, 1, 1),
                                 MTL::Size(vectorWidth, 1, 1));
        encoder->memoryBarrier(MTL::BarrierScopeBuffers);
    }
    encoder->endEncoding();
    submitCommandBuffer(commandBuffer.get());
    if (commandBuffer->status() == MTL::CommandBufferStatusError) {
        const std::string message = metalErrorDescription(
            commandBuffer->error(), "Metal LU factorization failed");
        AF_ERROR(message.c_str(), AF_ERR_RUNTIME);
    }
}

void launchMetalLuPart(BufferParam o, size_t ob, const af::dim4& od,
                       const af::dim4& os, BufferParam i, size_t ib,
                       const af::dim4& id, const af::dim4& is, bool lower,
                       af_dtype type) {
    LuParams p{};
    for (int k = 0; k < 4; ++k) {
        p.odims[k]    = uint64_t(od[k]);
        p.ostrides[k] = uint64_t(os[k]);
        p.idims[k]    = uint64_t(id[k]);
        p.istrides[k] = uint64_t(is[k]);
    }
    p.lower = lower;
    launchSingleInputKernel(o, ob, od, i, ib, &p, sizeof(p),
                            luFunctionName(type), "LU split");
}
void launchMetalConvertPivot(BufferParam o, size_t ob, const af::dim4& od,
                             BufferParam pivot, size_t pb,
                             const af::dim4& pd) {
    PivotParams p{uint64_t(od.elements()), uint64_t(pd.elements())};
    launchTwoInputKernel(o, ob, o, ob, pivot, pb, &p, sizeof(p), 1,
                         "convert_pivot", "pivot conversion");
}

void launchMetalFloodFillStateInit(BufferParam state, const size_t stateBytes,
                                   const size_t stateElements) {
    const uint64_t count = static_cast<uint64_t>(stateElements);
    launchOutputKernel(state, stateBytes, stateElements, &count, sizeof(count),
                       "flood_fill_state_init", "flood fill state init");
}

void launchMetalFloodFillSeedState(
    BufferParam state, const size_t stateBytes, BufferParam seedX,
    const size_t seedXBytes, BufferParam seedY, const size_t seedYBytes,
    const af::dim4& imageDims, const af::dim4& imageStrides,
    const af::dim4& seedDims, const af::dim4& seedXStrides,
    const af::dim4& seedYStrides) {
    FloodFillParams params{};
    for (int i = 0; i < 4; ++i) {
        params.imageDims[i]    = static_cast<uint64_t>(imageDims[i]);
        params.imageStrides[i] = static_cast<uint64_t>(imageStrides[i]);
        params.seedDims[i]     = static_cast<uint64_t>(seedDims[i]);
        params.seedXStrides[i] = static_cast<uint64_t>(seedXStrides[i]);
        params.seedYStrides[i] = static_cast<uint64_t>(seedYStrides[i]);
    }
    const size_t seedCount = static_cast<size_t>(seedDims.elements());
    launchTwoInputKernel(state, stateBytes, seedX, seedXBytes, seedY,
                         seedYBytes, &params, sizeof(params), seedCount,
                         "flood_fill_seed_state", "flood fill seed init");
}

void launchMetalFloodFillStep(
    BufferParam state, const size_t stateBytes, BufferParam image,
    const size_t imageBytes, BufferParam changed, const size_t changedBytes,
    const af::dim4& imageDims, const af::dim4& imageStrides,
    const void* lower, const void* upper, const size_t valueBytes,
    const af_dtype type) {
    const char* functionName = floodFillStepKernelName(type);
    if (!functionName)
        AF_ERROR("Flood fill type is not supported by Metal",
                 AF_ERR_NOT_SUPPORTED);
    const size_t total = static_cast<size_t>(imageDims[0]) *
                         static_cast<size_t>(imageDims[1]);
    if (stateBytes == 0 || changedBytes == 0 || total == 0) return;
    UNUSED(imageBytes);
    if (!state.buffer || !image.buffer || !changed.buffer)
        AF_ERROR("Could not allocate Metal buffers", AF_ERR_NO_MEM);

    FloodFillParams params{};
    for (int i = 0; i < 4; ++i) {
        params.imageDims[i]    = static_cast<uint64_t>(imageDims[i]);
        params.imageStrides[i] = static_cast<uint64_t>(imageStrides[i]);
    }

    auto commandBuffer =
        NS::RetainPtr(metalCommandQueue()->commandBuffer());
    auto encoder = commandBuffer
                       ? NS::RetainPtr(commandBuffer->computeCommandEncoder())
                       : nullptr;
    if (!commandBuffer || !encoder)
        AF_ERROR("Could not create a Metal command encoder", AF_ERR_RUNTIME);
    auto* pipeline = metalPipeline(functionName);
    encoder->setComputePipelineState(pipeline);
    encoder->setBuffer(image.buffer, image.offset, 0);
    encoder->setBuffer(changed.buffer, changed.offset, 1);
    encoder->setBuffer(state.buffer, state.offset, 2);
    encoder->setBytes(&params, sizeof(params), 3);
    encoder->setBytes(lower, valueBytes, 4);
    encoder->setBytes(upper, valueBytes, 5);
    const auto width =
        std::min<NS::UInteger>(256, pipeline->maxTotalThreadsPerThreadgroup());
    encoder->dispatchThreads(MTL::Size(total, 1, 1), MTL::Size(width, 1, 1));
    encoder->endEncoding();
    submitCommandBuffer(commandBuffer.get());
    syncCommandQueue();
    if (commandBuffer->status() == MTL::CommandBufferStatusError) {
        const std::string message = metalErrorDescription(
            commandBuffer->error(), "Metal flood fill step failed");
        AF_ERROR(message.c_str(), AF_ERR_RUNTIME);
    }
}

void launchMetalFloodFillFinalize(
    BufferParam output, const size_t outputBytes,
    const af::dim4& outputDims, BufferParam state, const size_t stateBytes,
    std::shared_ptr<MTL::Buffer> stateLifetime, const void* newValue,
    const size_t valueBytes, const af_dtype type) {
    const char* functionName = floodFillFinalizeKernelName(type);
    if (!functionName)
        AF_ERROR("Flood fill type is not supported by Metal",
                 AF_ERR_NOT_SUPPORTED);
    launchSingleInputKernel(output, outputBytes, outputDims, state, stateBytes,
                            newValue, valueBytes, functionName,
                            "flood fill finalize",
                            std::move(stateLifetime));
}

void launchMetalCannyNonmax(
    BufferParam output, const size_t outputBytes, const af::dim4& dims,
    const af::dim4& outputStrides, BufferParam magnitude,
    const size_t magnitudeBytes, const af::dim4& magnitudeStrides,
    BufferParam derivativeX, const size_t derivativeXBytes,
    const af::dim4& derivativeXStrides, BufferParam derivativeY,
    const size_t derivativeYBytes, const af::dim4& derivativeYStrides) {
    CannyParams params{};
    for (int i = 0; i < 4; ++i) {
        params.dims[i]          = static_cast<uint64_t>(dims[i]);
        params.outputStrides[i] = static_cast<uint64_t>(outputStrides[i]);
        params.firstStrides[i]  = static_cast<uint64_t>(magnitudeStrides[i]);
        params.secondStrides[i] = static_cast<uint64_t>(derivativeXStrides[i]);
        params.thirdStrides[i]  = static_cast<uint64_t>(derivativeYStrides[i]);
    }
    launchThreeInputKernel(
        output, outputBytes, magnitude, magnitudeBytes, derivativeX,
        derivativeXBytes, derivativeY, derivativeYBytes, &params,
        sizeof(params), static_cast<size_t>(dims.elements()),
        "canny_nonmax_float", "Canny non-maximum suppression");
}

void launchMetalCannyHysteresis(BufferParam output, const size_t outputBytes,
                                const af::dim4& dims,
                                const af::dim4& outputStrides,
                                BufferParam strong, const size_t strongBytes,
                                const af::dim4& strongStrides, BufferParam weak,
                                const size_t weakBytes,
                                const af::dim4& weakStrides) {
    CannyParams params{};
    for (int i = 0; i < 4; ++i) {
        params.dims[i]          = static_cast<uint64_t>(dims[i]);
        params.outputStrides[i] = static_cast<uint64_t>(outputStrides[i]);
        params.firstStrides[i]  = static_cast<uint64_t>(strongStrides[i]);
        params.secondStrides[i] = static_cast<uint64_t>(weakStrides[i]);
    }

    UNUSED(strongBytes);
    UNUSED(weakBytes);
    auto changedBuffer    = NS::TransferPtr(metalDevice()->newBuffer(
        sizeof(uint32_t), MTL::ResourceStorageModeShared));
    if (!strong.buffer || !weak.buffer || !output.buffer || !changedBuffer)
        AF_ERROR("Could not allocate Metal Canny buffers", AF_ERR_NO_MEM);

    const size_t total = static_cast<size_t>(dims.elements());
    auto dispatch      = [&](const char* functionName, auto bindBuffers) {
        auto commandBuffer =
            NS::RetainPtr(metalCommandQueue()->commandBuffer());
        auto encoder =
            commandBuffer
                     ? NS::RetainPtr(commandBuffer->computeCommandEncoder())
                     : nullptr;
        if (!commandBuffer || !encoder)
            AF_ERROR("Could not create a Metal command encoder",
                          AF_ERR_RUNTIME);
        auto* pipeline = metalPipeline(functionName);
        encoder->setComputePipelineState(pipeline);
        bindBuffers(encoder.get());
        const auto width = std::min<NS::UInteger>(
            256, pipeline->maxTotalThreadsPerThreadgroup());
        encoder->dispatchThreads(MTL::Size(total, 1, 1),
                                      MTL::Size(width, 1, 1));
        encoder->endEncoding();
        submitCommandBuffer(commandBuffer.get());
        // The convergence loop reads changedBuffer on the CPU.
        syncCommandQueue();
        if (commandBuffer->status() == MTL::CommandBufferStatusError) {
            const std::string message = metalErrorDescription(
                commandBuffer->error(), "Metal Canny hysteresis failed");
            AF_ERROR(message.c_str(), AF_ERR_RUNTIME);
        }
    };

    dispatch("canny_hysteresis_init_char", [&](MTL::ComputeCommandEncoder* e) {
        e->setBuffer(strong.buffer, strong.offset, 0);
        e->setBuffer(output.buffer, output.offset, 1);
        e->setBytes(&params, sizeof(params), 2);
    });

    auto* changed = static_cast<uint32_t*>(changedBuffer->contents());
    do {
        *changed = 0;
        dispatch("canny_hysteresis_step_char",
                 [&](MTL::ComputeCommandEncoder* e) {
                     e->setBuffer(weak.buffer, weak.offset, 0);
                     e->setBuffer(output.buffer, output.offset, 1);
                     e->setBuffer(changedBuffer.get(), 0, 2);
                     e->setBytes(&params, sizeof(params), 3);
                 });
    } while (*changed != 0);

}

namespace {

const char* regionsFunctionName(const af_dtype type) noexcept {
    switch (type) {
        case f32: return "regions_finalize_float";
        case s32: return "regions_finalize_int";
        case u32: return "regions_finalize_uint";
        case s16: return "regions_finalize_short";
        case u16: return "regions_finalize_ushort";
        default: return nullptr;
    }
}

uint32_t regionsMaxLabel(const af_dtype type) noexcept {
    switch (type) {
        case f32: return 1u << 24u;
        case s32: return static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
        case u32: return std::numeric_limits<uint32_t>::max();
        case s16: return static_cast<uint32_t>(std::numeric_limits<int16_t>::max());
        case u16: return std::numeric_limits<uint16_t>::max();
        default: return 0;
    }
}

}  // namespace

bool supportsMetalRegions(const af_dtype type) noexcept {
    return regionsFunctionName(type) != nullptr;
}

void launchMetalRegions(BufferParam output, const size_t outputBytes,
                        const af::dim4& dims, BufferParam input,
                        const af::dim4& inputStrides,
                        const af_connectivity connectivity,
                        const af_dtype type) {
    const size_t count = static_cast<size_t>(dims.elements());
    if (count == 0) return;
    if (count > std::numeric_limits<uint32_t>::max())
        AF_ERROR("Metal connected components supports at most 2^32-1 pixels",
                 AF_ERR_SIZE);
    if (!output.buffer || !input.buffer)
        AF_ERROR("Could not allocate Metal connected components buffers",
                 AF_ERR_NO_MEM);

    const char* finalizer = regionsFunctionName(type);
    if (!finalizer)
        AF_ERROR("Output type is not supported by Metal connected components",
                 AF_ERR_NOT_SUPPORTED);

    RegionsParams params{};
    params.width        = static_cast<uint64_t>(dims[0]);
    params.height       = static_cast<uint64_t>(dims[1]);
    params.inputStrideX = static_cast<uint64_t>(inputStrides[0]);
    params.inputStrideY = static_cast<uint64_t>(inputStrides[1]);
    params.connectivity = static_cast<uint32_t>(connectivity);

    const size_t labelBytes = count * sizeof(uint32_t);
    auto allocatePrivateBuffer = [](const size_t bytes) {
        auto buffer = NS::TransferPtr(metalDevice()->newBuffer(
            bytes, MTL::ResourceStorageModePrivate));
        if (!buffer)
            AF_ERROR("Could not allocate Metal connected components scratch",
                     AF_ERR_NO_MEM);
        return buffer;
    };

    auto parent = allocatePrivateBuffer(labelBytes);
    auto roots  = allocatePrivateBuffer(labelBytes);
    auto invalidCount = NS::TransferPtr(metalDevice()->newBuffer(
        sizeof(uint32_t), MTL::ResourceStorageModeShared));
    if (!invalidCount)
        AF_ERROR("Could not allocate Metal connected components status buffer",
                 AF_ERR_NO_MEM);

    constexpr size_t scanWidth = 256;
    using PrivateBuffer = decltype(allocatePrivateBuffer(size_t{}));
    std::vector<PrivateBuffer> prefixes;
    std::vector<PrivateBuffer> blockSums;
    std::vector<size_t> levelCounts;
    size_t levelCount = count;
    while (true) {
        const size_t groups = (levelCount + scanWidth - 1) / scanWidth;
        prefixes.emplace_back(allocatePrivateBuffer(levelCount * sizeof(uint32_t)));
        blockSums.emplace_back(allocatePrivateBuffer(groups * sizeof(uint32_t)));
        levelCounts.push_back(levelCount);
        if (groups == 1) break;
        levelCount = groups;
    }

    auto* initPipeline = metalPipeline("regions_init_uint");
    auto* unionPipeline = metalPipeline("regions_union_uint");
    auto* rootsPipeline = metalPipeline("regions_roots_uint");
    auto* scanPipeline = metalPipeline("regions_scan_uint");
    auto* offsetsPipeline = metalPipeline("regions_add_offsets_uint");
    auto* validatePipeline = metalPipeline("regions_validate_count_uint");
    auto* finalizerPipeline = metalPipeline(finalizer);

    auto commandBuffer =
        NS::RetainPtr(metalCommandQueue()->commandBuffer());
    auto encoder = commandBuffer
                       ? NS::RetainPtr(commandBuffer->computeCommandEncoder())
                       : nullptr;
    if (!commandBuffer || !encoder)
        AF_ERROR("Could not create a Metal connected components encoder",
                 AF_ERR_RUNTIME);

    auto dispatch = [&](MTL::ComputePipelineState* pipeline,
                        const size_t total) {
        encoder->setComputePipelineState(pipeline);
        const auto width = std::min<NS::UInteger>(
            256, pipeline->maxTotalThreadsPerThreadgroup());
        encoder->dispatchThreads(MTL::Size(total, 1, 1), MTL::Size(width, 1, 1));
        encoder->memoryBarrier(MTL::BarrierScopeBuffers);
    };

    encoder->setBuffer(input.buffer, input.offset, 0);
    encoder->setBuffer(parent.get(), 0, 1);
    encoder->setBytes(&params, sizeof(params), 2);
    dispatch(initPipeline, count);

    encoder->setBuffer(input.buffer, input.offset, 0);
    encoder->setBuffer(parent.get(), 0, 1);
    encoder->setBytes(&params, sizeof(params), 2);
    dispatch(unionPipeline, count);

    RegionsCountParams countParams{static_cast<uint64_t>(count)};
    encoder->setBuffer(parent.get(), 0, 0);
    encoder->setBuffer(roots.get(), 0, 1);
    encoder->setBytes(&countParams, sizeof(countParams), 2);
    dispatch(rootsPipeline, count);

    for (size_t level = 0; level < levelCounts.size(); ++level) {
        const size_t groups =
            (levelCounts[level] + scanWidth - 1) / scanWidth;
        RegionsScanParams scanParams{
            static_cast<uint64_t>(levelCounts[level]), level == 0 ? 1u : 0u};
        encoder->setBuffer(level == 0 ? roots.get() : blockSums[level - 1].get(),
                           0, 0);
        encoder->setBuffer(prefixes[level].get(), 0, 1);
        encoder->setBuffer(blockSums[level].get(), 0, 2);
        encoder->setBytes(&scanParams, sizeof(scanParams), 3);
        encoder->setComputePipelineState(scanPipeline);
        encoder->dispatchThreadgroups(MTL::Size(groups, 1, 1),
                                      MTL::Size(scanWidth, 1, 1));
        encoder->memoryBarrier(MTL::BarrierScopeBuffers);
    }

    for (size_t level = levelCounts.size(); level-- > 1;) {
        const size_t target = level - 1;
        RegionsCountParams targetParams{
            static_cast<uint64_t>(levelCounts[target])};
        encoder->setBuffer(prefixes[target].get(), 0, 0);
        encoder->setBuffer(prefixes[level].get(), 0, 1);
        encoder->setBytes(&targetParams, sizeof(targetParams), 2);
        dispatch(offsetsPipeline, levelCounts[target]);
    }

    RegionsValidationParams validationParams{regionsMaxLabel(type)};
    encoder->setBuffer(blockSums.back().get(), 0, 0);
    encoder->setBuffer(invalidCount.get(), 0, 1);
    encoder->setBytes(&validationParams, sizeof(validationParams), 2);
    dispatch(validatePipeline, 1);

    encoder->setBuffer(roots.get(), 0, 0);
    encoder->setBuffer(prefixes[0].get(), 0, 1);
    encoder->setBuffer(output.buffer, output.offset, 2);
    encoder->setBytes(&countParams, sizeof(countParams), 3);
    dispatch(finalizerPipeline, count);

    UNUSED(outputBytes);
    encoder->endEncoding();
    submitCommandBuffer(commandBuffer.get());
    syncCommandQueue();
    if (commandBuffer->status() == MTL::CommandBufferStatusError) {
        const std::string message = metalErrorDescription(
            commandBuffer->error(), "Metal connected components failed");
        AF_ERROR(message.c_str(), AF_ERR_RUNTIME);
    }
    if (*static_cast<const uint32_t*>(invalidCount->contents()) != 0)
        AF_ERROR("Metal connected component count exceeds output type range",
                 AF_ERR_SIZE);
}

void launchMetalAnisotropicDiffusion(BufferParam output,
                                     const size_t outputBytes,
                                     const af::dim4& outputDims,
                                     const af::dim4& outputStrides,
                                     BufferParam input,
                                     const size_t inputBytes,
                                     const af::dim4& inputStrides,
                                     std::shared_ptr<MTL::Buffer> inputLifetime,
                                     const float dt, const float mct,
                                     const af_flux_function flux,
                                     const bool curvature) {
    DiffusionParams params{};
    for (int i = 0; i < 4; ++i) {
        params.dims[i]           = static_cast<uint64_t>(outputDims[i]);
        params.inputStrides[i]   = static_cast<uint64_t>(inputStrides[i]);
        params.outputStrides[i]  = static_cast<uint64_t>(outputStrides[i]);
    }
    params.dt        = dt;
    params.mct       = mct;
    params.flux      = static_cast<uint32_t>(flux);
    params.curvature = curvature;
    launchSingleInputKernel(output, outputBytes, outputDims, input, inputBytes,
                            &params, sizeof(params),
                            "anisotropic_diffusion_float",
                            "anisotropic diffusion",
                            std::move(inputLifetime));
}

}  // namespace kernel
}  // namespace metal
}  // namespace arrayfire
