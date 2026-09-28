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
#define DIRECTORY "/arf/scratch/delbek/"
#define WARP_SIZE 32
#define UNSIGNED_MAX 4294967295
#define UNSIGNED_LONG_MAX 18446744073709551615
//#define PROFILING
#define TEST
constexpr unsigned MAX_QUEUE_SIZE = 524288 * 2;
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

unsigned rand(unsigned min, unsigned max)
{
    static thread_local std::mt19937 gen(std::random_device{}());
    std::uniform_int_distribution<unsigned> dist(min, max);
    return dist(gen);
}
