// Compatibility shim for GPUs without CUDA memory-pool support.
//
// NVIDIA vGPU profiles (e.g. "RTX Pro 6000 Blackwell DC-96Q") report
// cudaDevAttrMemoryPoolsSupported == 0, so every cudaMallocAsync/cudaFreeAsync
// call fails with cudaErrorNotSupported (801). 3DGRUT's tracers allocate their
// BVH/IAS/GAS and scratch buffers exclusively through the async API, so the
// failures leave null device pointers behind and the next kernel launch dies
// with cudaErrorIllegalAddress.
//
// This header is force-included (-include) into every 3DGRUT native
// translation unit by threedgrut/utils/jit.py. The pool-support probe happens
// at runtime, so on hardware that *does* support memory pools the real
// cudaMallocAsync/cudaFreeAsync are called and behaviour is unchanged. On
// pool-less devices the calls fall back to synchronous cudaMalloc/cudaFree,
// preceded by a stream synchronize to preserve the stream-ordering semantics
// the async API would have guaranteed.
//
// Set THREEDGRUT_NO_ALLOC_COMPAT=1 before the first native build to opt out.

#pragma once

#include <cuda_runtime.h>

namespace threedgrut_vgpu_compat {

inline bool memoryPoolsSupported() {
    static const bool supported = [] {
        int device = 0;
        if (::cudaGetDevice(&device) != cudaSuccess) {
            return false;
        }
        int value = 0;
        if (::cudaDeviceGetAttribute(&value, cudaDevAttrMemoryPoolsSupported, device) != cudaSuccess) {
            return false;
        }
        return value != 0;
    }();
    return supported;
}

inline cudaError_t mallocAsync(void** ptr, size_t size, cudaStream_t stream) {
    if (memoryPoolsSupported()) {
        return ::cudaMallocAsync(ptr, size, stream);
    }
    // cudaMalloc is not stream-ordered: drain the stream so that work already
    // queued against the memory being (re)allocated has completed.
    const cudaError_t synced = ::cudaStreamSynchronize(stream);
    if (synced != cudaSuccess) {
        return synced;
    }
    return ::cudaMalloc(ptr, size);
}

inline cudaError_t freeAsync(void* ptr, cudaStream_t stream) {
    if (memoryPoolsSupported()) {
        return ::cudaFreeAsync(ptr, stream);
    }
    const cudaError_t synced = ::cudaStreamSynchronize(stream);
    if (synced != cudaSuccess) {
        return synced;
    }
    return ::cudaFree(ptr);
}

} // namespace threedgrut_vgpu_compat

// Whole-token macros: they rewrite only bare `cudaMallocAsync`/`cudaFreeAsync`
// call sites and leave compound identifiers such as libtorch's
// `used_cudaMallocAsync` parameter untouched.
#define cudaMallocAsync(ptr, size, stream) \
    ::threedgrut_vgpu_compat::mallocAsync(reinterpret_cast<void**>(ptr), (size), (stream))

#define cudaFreeAsync(ptr, stream) \
    ::threedgrut_vgpu_compat::freeAsync(reinterpret_cast<void*>(ptr), (stream))
