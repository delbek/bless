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

#define V unsigned
#define WARP_SIZE 32
#define UNSIGNED_MAX 4294967295
#define UNSIGNED_LONG_MAX 18446744073709551615
//#define PROFILING
constexpr unsigned PREFETCH_RANGE = 8;
constexpr unsigned PERSISTENT_CACHE_SIZE = 28; // in mb
constexpr unsigned MAX_QUEUE_SIZE = 1048576;
constexpr unsigned MAX_FACTOR = 16;
constexpr unsigned ALLOCATION_SIZE = 33554432;
constexpr unsigned NUM_QUEUES = 16;
constexpr unsigned SWITCHING_BOUND = MAX_QUEUE_SIZE;

#define gpuErrchk(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort=true)
{
    if (code != cudaSuccess)
    {
        fprintf(stderr,"GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
        if (abort) exit(code);
    }
}

__device__ __forceinline__ unsigned long long getTime()
{
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}

__device__ __forceinline__ unsigned getSmId()
{
    unsigned smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    return smid;
}

__device__ __forceinline__ unsigned getLaneId() { unsigned r; asm volatile("mov.u32 %0, %%laneid;" : "=r"(r)); return r; }
__device__ __forceinline__ unsigned getThreadIdx() { unsigned r; asm volatile("mov.u32 %0, %%tid.x;" : "=r"(r)); return r; }
__device__ __forceinline__ unsigned getBlockIdx() { unsigned r; asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(r)); return r; }
__device__ __forceinline__ unsigned getBlockDim() { unsigned r; asm volatile("mov.u32 %0, %%ntid.x;" : "=r"(r)); return r; }
__device__ __forceinline__ unsigned getGridDim() { unsigned r; asm volatile("mov.u32 %0, %%nctaid.x;" : "=r"(r)); return r; }

__device__ __forceinline__ void prefetchL1(const u32x2* const address)
{
    asm volatile(
        "prefetch.global.L1 [%0];"
        :
        : "l"(address)
    );
}

__device__ __forceinline__ unsigned loadL1bypassL2stream(const unsigned* const __restrict__ address)
{
    unsigned value;
    asm volatile(
        "{\n\t"
        ".reg .b64 policy;\n\t"
        "createpolicy.fractional.L2::evict_first.b64 policy, 1.0;\n\t"
        "ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], policy;\n\t"
        "}"
        : "=r"(value) : "l"(address) : "memory");
    return value;
}

__device__ __forceinline__ void storeL1bypassL2stream(unsigned* const __restrict__ address, const unsigned value)
{
    asm volatile(
        "{\n\t"
        ".reg .b64 policy;\n\t"
        "createpolicy.fractional.L2::evict_first.b64 policy, 1.0;\n\t"
        "st.global.L1::no_allocate.L2::cache_hint.u32 [%0], %1, policy;\n\t"
        "}"
        : : "l"(address), "r"(value) : "memory");
}

__device__ __forceinline__ unsigned loadL1normalL2stream(const unsigned* const __restrict__ address)
{
    unsigned value;
    asm volatile(
        "{\n\t"
        ".reg .b64 policy;\n\t"
        "createpolicy.fractional.L2::evict_first.b64 policy, 1.0;\n\t"
        "ld.global.L1::evict_normal.L2::cache_hint.u32 %0, [%1], policy;\n\t"
        "}"
        : "=r"(value) : "l"(address) : "memory");
    return value;
}
__device__ __forceinline__ void storeL1normalL2stream(unsigned* const __restrict__ address, const unsigned value)
{
    asm volatile(
        "{\n\t"
        ".reg .b64 policy;\n\t"
        "createpolicy.fractional.L2::evict_first.b64 policy, 1.0;\n\t"
        "st.global.L1::evict_normal.L2::cache_hint.u32 [%0], %1, policy;\n\t"
        "}"
        : : "l"(address), "r"(value) : "memory");
}

__device__ __forceinline__ unsigned loadL1streamL2normal(const unsigned* const __restrict__ address)
{
    unsigned value;
    asm volatile(
        "{\n\t"
        ".reg .b64 policy;\n\t"
        "createpolicy.fractional.L2::evict_normal.b64 policy, 1.0;\n\t"
        "ld.global.L1::evict_first.L2::cache_hint.u32 %0, [%1], policy;\n\t"
        "}"
        : "=r"(value) : "l"(address) : "memory");
    return value;
}
__device__ __forceinline__ void storeL1streamL2normal(unsigned* const __restrict__ address, const unsigned value)
{
    asm volatile(
        "{\n\t"
        ".reg .b64 policy;\n\t"
        "createpolicy.fractional.L2::evict_normal.b64 policy, 1.0;\n\t"
        "st.global.L1::evict_first.L2::cache_hint.u32 [%0], %1, policy;\n\t"
        "}"
        : : "l"(address), "r"(value) : "memory");
}

__device__ __forceinline__ void redMinL2stream(unsigned* address, unsigned value)
{
    asm volatile(
        "{\n\t"
        ".reg .b64 policy;\n\t"
        "createpolicy.fractional.L2::evict_first.b64 policy, 1.0;\n\t"
        "red.relaxed.gpu.global.min.L2::cache_hint.u32 [%0], %1, policy;\n\t"
        "}"
        : : "l"(address), "r"(value) : "memory");
}

__device__ __forceinline__ void redMinL2normal(unsigned* address, unsigned value)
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
    unsigned* distances;
    double landmarkTook;
    double time;
};

void verifyCorrectness(unsigned n, unsigned* reference, unsigned* result)
{
    for (unsigned i = 0; i < n; ++i)
    {
        if (reference[i] != result[i])
        {
            throw std::runtime_error("Kernel is incorrect.");
        }
    }
}

unsigned rand(unsigned min, unsigned max, unsigned seed)
{
    static thread_local std::mt19937 gen(seed);
    std::uniform_int_distribution<unsigned> dist(min, max);
    return dist(gen);
}

unsigned* chainPermutations(unsigned n, unsigned* perm1, unsigned* perm2)
{
    unsigned* chained = new unsigned[n];
    for (unsigned i = 0; i < n; ++i)
    {
        chained[i] = perm2[perm1[i]];
    }
    delete[] perm1;
    delete[] perm2;
    return chained;
}

void radixSort(unsigned n, unsigned* list, unsigned* degrees)
{
    unsigned* result = new unsigned[n];

    constexpr unsigned BITS = 4;
    constexpr unsigned NO_BUCKETS = 1u << BITS;
    constexpr unsigned MASK = NO_BUCKETS - 1;
    constexpr unsigned WIDTH = std::numeric_limits<unsigned>::digits;
    constexpr unsigned NO_PASSES = (WIDTH + BITS - 1) / BITS;

    unsigned* buckets = new unsigned[NO_BUCKETS];

    unsigned* src = list;
    unsigned* dst = result;
    for (unsigned iter = 0; iter < NO_PASSES; ++iter)
    {
        std::fill(buckets, buckets + NO_BUCKETS, 0);
        unsigned shift = iter * BITS;
        for (unsigned i = 0; i < n; ++i)
        {
            unsigned degree = degrees[src[i]];
            unsigned val = ((degree >> shift) & MASK);
            ++buckets[val];
        }
        unsigned total = 0;
        for (unsigned i = 0; i < NO_BUCKETS; ++i)
        {
            unsigned count = buckets[i];
            buckets[i] = total;
            total += count;
        }
        for (unsigned i = 0; i < n; ++i)
        {
            unsigned degree = degrees[src[i]];
            unsigned val = ((degree >> shift) & MASK);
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
