#pragma once

#include <iostream>
#include "omp.h"
#include <limits>
#include <fstream>
#include <type_traits>
#include <vector>
#include <random>
#include <algorithm>
#include <cmath>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include "Decl.cuh"
using namespace cooperative_groups;

#define V u32
#define WARP_SIZE 32
#define UNSIGNED_MAX 4294967295
#define UNSIGNED_LONG_MAX 18446744073709551615
//#define PROFILING
constexpr u8 LIGHTWEIGHT_PREPROCESSING = false;
constexpr u32 PREFETCH_RANGE = 8;
constexpr u32 PERSISTENT_CACHE_SIZE = 28; // in mb
constexpr u32 MAX_QUEUE_SIZE = 1048576;
constexpr u32 MAX_FACTOR = 16;
constexpr u32 ALLOCATION_SIZE = MAX_QUEUE_SIZE * 3;
constexpr u32 NUM_QUEUES = 16;
constexpr u32 SWITCHING_BOUND = MAX_QUEUE_SIZE;

#define gpuErrchk(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const i8 *file, i32 line, bool abort=true)
{
    if (code != cudaSuccess)
    {
        fprintf(stderr,"GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
        if (abort) exit(code);
    }
}

__device__ __forceinline__ u64 getTime()
{
    u64 t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}

__device__ __forceinline__ u32 getSmId()
{
    u32 smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    return smid;
}

__device__ __forceinline__ u32 getLaneId() { u32 r; asm volatile("mov.u32 %0, %%laneid;" : "=r"(r)); return r; }
__device__ __forceinline__ u32 getThreadIdx() { u32 r; asm volatile("mov.u32 %0, %%tid.x;" : "=r"(r)); return r; }
__device__ __forceinline__ u32 getBlockIdx() { u32 r; asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(r)); return r; }
__device__ __forceinline__ u32 getBlockDim() { u32 r; asm volatile("mov.u32 %0, %%ntid.x;" : "=r"(r)); return r; }
__device__ __forceinline__ u32 getGridDim() { u32 r; asm volatile("mov.u32 %0, %%nctaid.x;" : "=r"(r)); return r; }

__device__ __forceinline__ void prefetchL1(const u32x2* const address)
{
    asm volatile(
        "prefetch.global.L1 [%0];"
        :
        : "l"(address)
    );
}

__device__ __forceinline__ u32 loadL1bypassL2stream(const u32* const __restrict__ address)
{
    u32 value;
    asm volatile(
        "{\n\t"
        ".reg .b64 policy;\n\t"
        "createpolicy.fractional.L2::evict_first.b64 policy, 1.0;\n\t"
        "ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], policy;\n\t"
        "}"
        : "=r"(value) : "l"(address) : "memory");
    return value;
}

__device__ __forceinline__ void storeL1bypassL2stream(u32* const __restrict__ address, const u32 value)
{
    asm volatile(
        "{\n\t"
        ".reg .b64 policy;\n\t"
        "createpolicy.fractional.L2::evict_first.b64 policy, 1.0;\n\t"
        "st.global.L1::no_allocate.L2::cache_hint.u32 [%0], %1, policy;\n\t"
        "}"
        : : "l"(address), "r"(value) : "memory");
}

__device__ __forceinline__ u32 loadL1normalL2stream(const u32* const __restrict__ address)
{
    u32 value;
    asm volatile(
        "{\n\t"
        ".reg .b64 policy;\n\t"
        "createpolicy.fractional.L2::evict_first.b64 policy, 1.0;\n\t"
        "ld.global.L1::evict_normal.L2::cache_hint.u32 %0, [%1], policy;\n\t"
        "}"
        : "=r"(value) : "l"(address) : "memory");
    return value;
}

__device__ __forceinline__ void storeL1normalL2stream(u32* const __restrict__ address, const u32 value)
{
    asm volatile(
        "{\n\t"
        ".reg .b64 policy;\n\t"
        "createpolicy.fractional.L2::evict_first.b64 policy, 1.0;\n\t"
        "st.global.L1::evict_normal.L2::cache_hint.u32 [%0], %1, policy;\n\t"
        "}"
        : : "l"(address), "r"(value) : "memory");
}

__device__ __forceinline__ u32 loadL1streamL2normal(const u32* const __restrict__ address)
{
    u32 value;
    asm volatile(
        "{\n\t"
        ".reg .b64 policy;\n\t"
        "createpolicy.fractional.L2::evict_normal.b64 policy, 1.0;\n\t"
        "ld.global.L1::evict_first.L2::cache_hint.u32 %0, [%1], policy;\n\t"
        "}"
        : "=r"(value) : "l"(address) : "memory");
    return value;
}

__device__ __forceinline__ void storeL1streamL2normal(u32* const __restrict__ address, const u32 value)
{
    asm volatile(
        "{\n\t"
        ".reg .b64 policy;\n\t"
        "createpolicy.fractional.L2::evict_normal.b64 policy, 1.0;\n\t"
        "st.global.L1::evict_first.L2::cache_hint.u32 [%0], %1, policy;\n\t"
        "}"
        : : "l"(address), "r"(value) : "memory");
}

__device__ __forceinline__ void redMinL2stream(u32* address, u32 value)
{
    asm volatile(
        "{\n\t"
        ".reg .b64 policy;\n\t"
        "createpolicy.fractional.L2::evict_first.b64 policy, 1.0;\n\t"
        "red.relaxed.gpu.global.min.L2::cache_hint.u32 [%0], %1, policy;\n\t"
        "}"
        : : "l"(address), "r"(value) : "memory");
}

__device__ __forceinline__ void redMinL2normal(u32* address, u32 value)
{
    asm volatile(
        "{\n\t"
        ".reg .b64 policy;\n\t"
        "createpolicy.fractional.L2::evict_normal.b64 policy, 1.0;\n\t"
        "red.relaxed.gpu.global.min.L2::cache_hint.u32 [%0], %1, policy;\n\t"
        "}"
        : : "l"(address), "r"(value) : "memory");
}

template<typename T>
__device__ __forceinline__ void swap(T* __restrict__& ptr1, T* __restrict__& ptr2)
{
    T* temp = ptr2;
    ptr2 = ptr1;
    ptr1 = temp;
}

struct ShortestPathResult
{
    u32* distances;
    f64 landmarkTook;
    f64 time;
};

void verifyCorrectness(u32 n, u32* reference, u32* result)
{
    for (u32 i = 0; i < n; ++i)
    {
        if (reference[i] != result[i])
        {
            throw std::runtime_error("Kernel is incorrect.");
        }
    }
}

u32 rand(u32 min, u32 max, u32 seed)
{
    static thread_local std::mt19937 gen(seed);
    std::uniform_int_distribution<u32> dist(min, max);
    return dist(gen);
}

u32* chainPermutations(u32 n, u32* perm1, u32* perm2)
{
    u32* chained = new u32[n];
    for (u32 i = 0; i < n; ++i)
    {
        chained[i] = perm2[perm1[i]];
    }
    delete[] perm1;
    delete[] perm2;
    return chained;
}

void radixSort(u32 n, u32* list, u32* degrees)
{
    u32* result = new u32[n];

    constexpr u32 BITS = 4;
    constexpr u32 NO_BUCKETS = 1u << BITS;
    constexpr u32 MASK = NO_BUCKETS - 1;
    constexpr u32 WIDTH = std::numeric_limits<u32>::digits;
    constexpr u32 NO_PASSES = (WIDTH + BITS - 1) / BITS;

    u32* buckets = new u32[NO_BUCKETS];

    u32* src = list;
    u32* dst = result;
    for (u32 iter = 0; iter < NO_PASSES; ++iter)
    {
        std::fill(buckets, buckets + NO_BUCKETS, 0);
        u32 shift = iter * BITS;
        for (u32 i = 0; i < n; ++i)
        {
            u32 degree = degrees[src[i]];
            u32 val = ((degree >> shift) & MASK);
            ++buckets[val];
        }
        u32 total = 0;
        for (u32 i = 0; i < NO_BUCKETS; ++i)
        {
            u32 count = buckets[i];
            buckets[i] = total;
            total += count;
        }
        for (u32 i = 0; i < n; ++i)
        {
            u32 degree = degrees[src[i]];
            u32 val = ((degree >> shift) & MASK);
            dst[buckets[val]++] = src[i];
        }
        std::swap(src, dst);
    }

    if (src != list)
    {
        std::copy(result, result + n, list);
    }

    delete[] result;
}
