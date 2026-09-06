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
#include <stdint.h>
#include <cooperative_groups.h>
using namespace cooperative_groups;

#define V unsigned
#define DIRECTORY "/arf/scratch/delbek/"
#define WARP_SIZE 32
#define UNSIGNED_MAX 4294967295
#define UNSIGNED_LONG_MAX 18446744073709551615
#define PROFILING
//#define TEST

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

// 1 x unsigned
using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

// 2 x unsigned
using u8x2 = uchar2;
using u16x2 = ushort2;
using u32x2 = uint2;
using u64x2 = ulonglong2;

// 4 x unsigned
using u8x4 = uchar4;
using u16x4 = ushort4;
using u32x4 = uint4;
using u64x4 = ulonglong4_32a;

// 1 x float
using f16 = __half;
using f32 = float;
using f64 = double;
using f128 = __float128;

// 2 x float
using f32x2 = float2;
using f64x2 = double2;

// 4 x float
using f32x4 = float4;
using f64x4 = double4_32a;

// 1 x signed
using i8 = int8_t;
using i16 = int16_t;
using i32 = int32_t;
using i64 = int64_t;

// 2 x signed
using i8x2 = char2;
using i16x2 = short2;
using i32x2 = int2;
using i64x2 = longlong2;

// 4 x signed
using i8x4 = char4;
using i16x4 = short4;
using i32x4 = int4;
using i64x4 = longlong4_32a;
