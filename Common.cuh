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
#include "Decl.cuh"
using namespace cooperative_groups;

#define V unsigned
#define DIRECTORY "/arf/scratch/delbek/"
#define WARP_SIZE 32
#define UNSIGNED_MAX 4294967295
#define UNSIGNED_LONG_MAX 18446744073709551615
//#define PROFILING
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

__device__ __forceinline__ unsigned getSmId()
{
    unsigned smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    return smid;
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
