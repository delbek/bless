#pragma once

#include "Common.cuh"

namespace BellmanFordKernels
{
    struct BellmanFordPerformance
    {
        unsigned noLevels;
        unsigned* numFrontiers;
        unsigned* numRelaxations;
        unsigned long long* levelTime;
        unsigned long long* lazyCost;
        unsigned long long* cacheCost;
    };

    __host__ BellmanFordPerformance* allocatePerformanceDevice(unsigned n)
    {
        unsigned* d_NumFrontiers;
        unsigned* d_NumRelaxations;
        unsigned long long* d_LevelTime;
        unsigned long long* d_LazyCost;
        unsigned long long* d_CacheCost;
        gpuErrchk(cudaMalloc(&d_NumFrontiers, sizeof(unsigned) * n))
        gpuErrchk(cudaMalloc(&d_NumRelaxations, sizeof(unsigned) * n))
        gpuErrchk(cudaMalloc(&d_LevelTime, sizeof(unsigned long long) * n))
        gpuErrchk(cudaMalloc(&d_LazyCost, sizeof(unsigned long long) * n))
        gpuErrchk(cudaMalloc(&d_CacheCost, sizeof(unsigned long long) * n))

        gpuErrchk(cudaMemset(d_NumRelaxations, 0, sizeof(unsigned) * n))

        BellmanFordKernels::BellmanFordPerformance performance;
        performance.noLevels = 0;
        performance.numFrontiers = d_NumFrontiers;
        performance.numRelaxations = d_NumRelaxations;
        performance.levelTime = d_LevelTime;
        performance.lazyCost = d_LazyCost;
        performance.cacheCost = d_CacheCost;

        BellmanFordKernels::BellmanFordPerformance* d_Performance;
        gpuErrchk(cudaMalloc(&d_Performance, sizeof(BellmanFordKernels::BellmanFordPerformance)))
        gpuErrchk(cudaMemcpy(d_Performance, &performance, sizeof(BellmanFordKernels::BellmanFordPerformance), cudaMemcpyHostToDevice))

        return d_Performance;
    }

    __host__ BellmanFordPerformance getPerformanceToHost(BellmanFordPerformance* d_Performance)
    {
        BellmanFordKernels::BellmanFordPerformance performance;
        gpuErrchk(cudaMemcpy(&performance, d_Performance, sizeof(BellmanFordKernels::BellmanFordPerformance), cudaMemcpyDeviceToHost))
        gpuErrchk(cudaFree(d_Performance))

        BellmanFordKernels::BellmanFordPerformance ret;
        ret.noLevels = performance.noLevels;
        ret.numFrontiers = new unsigned[ret.noLevels];
        ret.numRelaxations = new unsigned[ret.noLevels];
        ret.levelTime = new unsigned long long[ret.noLevels + 1];
        ret.lazyCost = new unsigned long long[ret.noLevels + 1];
        ret.cacheCost = new unsigned long long[ret.noLevels + 1];

        gpuErrchk(cudaMemcpy(ret.numFrontiers, performance.numFrontiers, sizeof(unsigned) * ret.noLevels, cudaMemcpyDeviceToHost))
        gpuErrchk(cudaMemcpy(ret.numRelaxations, performance.numRelaxations, sizeof(unsigned) * ret.noLevels, cudaMemcpyDeviceToHost))
        gpuErrchk(cudaMemcpy(ret.levelTime, performance.levelTime, sizeof(unsigned long long) * (ret.noLevels + 1), cudaMemcpyDeviceToHost))
        gpuErrchk(cudaMemcpy(ret.lazyCost, performance.lazyCost, sizeof(unsigned long long) * (ret.noLevels + 1), cudaMemcpyDeviceToHost))
        gpuErrchk(cudaMemcpy(ret.cacheCost, performance.cacheCost, sizeof(unsigned long long) * (ret.noLevels + 1), cudaMemcpyDeviceToHost))

        gpuErrchk(cudaFree(performance.numFrontiers))
        gpuErrchk(cudaFree(performance.numRelaxations))
        gpuErrchk(cudaFree(performance.levelTime))
        gpuErrchk(cudaFree(performance.lazyCost))
        gpuErrchk(cudaFree(performance.cacheCost))
        
        return ret;
    }

    __host__ void deallocatePerformanceHost(BellmanFordPerformance performance)
    {
        delete[] performance.numFrontiers;
        delete[] performance.numRelaxations;
        delete[] performance.levelTime;
        delete[] performance.lazyCost;
        delete[] performance.cacheCost;
    }
    
    __global__ void integerBellmanFordFiltered( const unsigned* const __restrict__ rowPtrs,
                                                const unsigned* const __restrict__ cols,
                                                const unsigned* const __restrict__ vals,
                                                unsigned long long* const __restrict__ distances,
                                                unsigned* __restrict__ frontier,
                                                unsigned* __restrict__ frontierNext,
                                                unsigned* const __restrict__ frontierNextSize,
                                                BellmanFordPerformance* const __restrict__ performance)
    {
        auto grid = this_grid();
        const unsigned threadID = blockIdx.x * blockDim.x + threadIdx.x;
        const unsigned noThreads = gridDim.x * blockDim.x;

        const unsigned virtualWarpSize = WARP_SIZE;
        const unsigned noWarps = noThreads / virtualWarpSize;
        const unsigned warpID = threadID / virtualWarpSize;
        const unsigned laneID = threadID % virtualWarpSize;

        unsigned currQueueSize = 1;
        unsigned iter = 0;
        while (currQueueSize != 0)
        {
            #ifdef PROFILING
            if (threadID == 0)
            {
                performance->levelTime[performance->noLevels] = getTime();
                performance->numFrontiers[performance->noLevels] = currQueueSize;
                ++performance->noLevels;
            }
            #endif
            if (threadID == 0)
            {
                *frontierNextSize = 0;
            }
            grid.sync();
            ++iter;
            #ifdef PROFILING
            unsigned relaxedCount = 0;
            #endif
            for (unsigned i = warpID; i < currQueueSize; i += noWarps)
            {
                unsigned u = frontier[i];
                unsigned distanceU = static_cast<unsigned>(distances[u] >> 32);
                unsigned s = rowPtrs[u];
                unsigned e = rowPtrs[u + 1];
                for (unsigned ptr = s + laneID; ptr < e; ptr += virtualWarpSize)
                {
                    unsigned v = cols[ptr];
                    unsigned newDistance = distanceU + vals[ptr];
                    if (newDistance < static_cast<unsigned>(distances[v] >> 32))
                    {
                        unsigned long long op = (static_cast<unsigned long long>(newDistance) << 32);
                        op |= iter;
                        unsigned long long old = atomicMin(distances + v, op);
                        #ifdef PROFILING
                        ++relaxedCount;
                        #endif
                        if (old > op && static_cast<unsigned>(old & 0xFFFFFFFF) != iter)
                        {
                            frontierNext[atomicAdd(frontierNextSize, 1)] = v;
                        }
                    }
                }
            }
            #ifdef PROFILING
            atomicAdd(performance->numRelaxations + performance->noLevels - 1, relaxedCount);
            #endif
            grid.sync();
            currQueueSize = *frontierNextSize;
            swap(frontier, frontierNext);
            grid.sync();
        }
        #ifdef PROFILING
        if (threadID == 0)
        {
            performance->levelTime[performance->noLevels] = getTime();
        }
        #endif
    }

    __global__ void integerBellmanFordFilteredLazyVirtualFullCoherent(  const unsigned* const __restrict__ nPtr,
                                                                        const unsigned* const __restrict__ virtualRowPtrs,
                                                                        const u32x2* const __restrict__ nonzeros,
                                                                        const unsigned* const __restrict__ virtualToReal,
                                                                        const unsigned* const __restrict__ realPtrs,
                                                                        unsigned* const __restrict__ distances,
                                                                        unsigned* const __restrict__ distancesNext,
                                                                        unsigned* const __restrict__ frontier,
                                                                        unsigned* const __restrict__ frontierInitialSize,
                                                                        unsigned* const __restrict__ frontierNextSize,
                                                                        BellmanFordPerformance* const __restrict__ performance)
    {
        auto grid = this_grid();
        const unsigned threadID = blockIdx.x * blockDim.x + threadIdx.x;
        const unsigned noThreads = gridDim.x * blockDim.x;

        const unsigned virtualWarpSize = WARP_SIZE;
        const unsigned noWarps = noThreads / virtualWarpSize;
        const unsigned warpID = threadID / virtualWarpSize;
        const unsigned laneID = threadID % virtualWarpSize;

        unsigned n = *nPtr;

        unsigned currQueueSize = *frontierInitialSize;
        #ifdef PROFILING
        unsigned level = 0;
        #endif
        while (currQueueSize != 0)
        {
            #ifdef PROFILING
            if (threadID == 0)
            {
                performance->levelTime[performance->noLevels] = getTime();
                performance->numFrontiers[performance->noLevels] = currQueueSize;
                ++performance->noLevels;
            }
            unsigned relaxedCount = 0;
            #endif
            for (unsigned i = warpID; i < currQueueSize; i += noWarps)
            {
                unsigned uVirtual = frontier[i];
                unsigned uReal = virtualToReal[uVirtual];
                unsigned distanceU = __ldcg(distancesNext + uReal); // prefetch these into registers (either by ILP or by prefetching instructions)
                unsigned s = virtualRowPtrs[uVirtual];
                unsigned e = virtualRowPtrs[uVirtual + 1];
                for (unsigned ptr = s + laneID; ptr < e; ptr += virtualWarpSize) // tail divergence could be significant
                {
                    u32x2 nonzero = nonzeros[ptr];
                    unsigned newDistance = distanceU;
                    newDistance += nonzero.y;
                    #ifdef TEST
                    unsigned oldDistance = __ldcg(distancesNext + nonzero.x);
                    if (newDistance < oldDistance) // why does this version give 2x speedup
                    {
                        atomicMin(distancesNext + nonzero.x, newDistance);
                        #ifdef PROFILING
                        ++relaxedCount;
                        #endif
                    }
                    #else
                    atomicMin(distancesNext + nonzero.x, newDistance);
                    #ifdef PROFILING
                    ++relaxedCount;
                    #endif
                    #endif
                }
            }
            if (threadID == 0)
            {
                *frontierNextSize = 0;
            }
            #ifdef PROFILING
            atomicAdd(performance->numRelaxations + level, relaxedCount);
            #endif
            grid.sync();
            #ifdef PROFILING
            if (threadID == 0)
            {
                performance->lazyCost[performance->noLevels] = getTime();
            }
            #endif
            for (unsigned i = threadID; i < n; i += noThreads)
            {
                unsigned distanceCurr = distances[i];
                unsigned distanceNext = __ldcg(distancesNext + i);
                if (distanceCurr != distanceNext)
                {
                    distances[i] = distanceNext;

                    unsigned start = realPtrs[i];
                    unsigned end = realPtrs[i + 1];
                    unsigned scan = end - start;
                    if (scan)
                    {
                        auto coalesced = coalesced_threads();

                        for (unsigned stride = 1; stride < coalesced.size(); stride <<= 1)
                        {
                            unsigned from = coalesced.shfl_up(scan, stride);
                            if (coalesced.thread_rank() >= stride)
                            {
                                scan += from;
                            }
                        }
                        
                        unsigned base = 0;
                        if (coalesced.thread_rank() == coalesced.size() - 1)
                        {
                            base = atomicAdd(frontierNextSize, scan);
                        }
                        base = coalesced.shfl(base, coalesced.size() - 1);
                        
                        for (unsigned vid = start; vid < end; ++vid)
                        {
                            frontier[base + --scan] = vid;
                        }
                    }
                }
            }
            grid.sync();
            currQueueSize = *frontierNextSize;
            grid.sync();
            #ifdef PROFILING
            ++level;
            #endif
        }
        #ifdef PROFILING
        if (threadID == 0)
        {
            performance->levelTime[performance->noLevels] = getTime();
        }
        #endif
    }

    __global__ void integerBellmanFordFilteredLazyVirtualNotCoherent(   const unsigned* const __restrict__ nPtr,
                                                                        const unsigned* const __restrict__ virtualRowPtrs,
                                                                        const u32x2* const __restrict__ nonzeros,
                                                                        const unsigned* const __restrict__ virtualToReal,
                                                                        const unsigned* const __restrict__ realPtrs,
                                                                        unsigned* const __restrict__ distances,
                                                                        unsigned* const __restrict__ distancesNext,
                                                                        unsigned* const __restrict__ frontier,
                                                                        unsigned* const __restrict__ frontierInitialSize,
                                                                        unsigned* const __restrict__ frontierNextSize,
                                                                        BellmanFordPerformance* const __restrict__ performance)
    {
        auto grid = this_grid();
        const unsigned threadID = blockIdx.x * blockDim.x + threadIdx.x;
        const unsigned noThreads = gridDim.x * blockDim.x;

        const unsigned virtualWarpSize = WARP_SIZE;
        const unsigned noWarps = noThreads / virtualWarpSize;
        const unsigned warpID = threadID / virtualWarpSize;
        const unsigned laneID = threadID % virtualWarpSize;

        unsigned n = *nPtr;

        unsigned currQueueSize = *frontierInitialSize;
        #ifdef PROFILING
        unsigned level = 0;
        #endif
        while (currQueueSize != 0)
        {
            #ifdef PROFILING
            if (threadID == 0)
            {
                performance->levelTime[performance->noLevels] = getTime();
                performance->numFrontiers[performance->noLevels] = currQueueSize;
                ++performance->noLevels;
            }
            unsigned relaxedCount = 0;
            #endif
            for (unsigned i = warpID; i < currQueueSize; i += noWarps)
            {
                unsigned uVirtual = frontier[i];
                unsigned uReal = virtualToReal[uVirtual];
                unsigned distanceU = distances[uReal];
                unsigned s = virtualRowPtrs[uVirtual];
                unsigned e = virtualRowPtrs[uVirtual + 1];
                for (unsigned ptr = s + laneID; ptr < e; ptr += virtualWarpSize)
                {
                    u32x2 nonzero = nonzeros[ptr];
                    unsigned newDistance = distanceU;
                    newDistance += nonzero.y;
                    atomicMin(distancesNext + nonzero.x, newDistance);
                    #ifdef PROFILING
                    ++relaxedCount;
                    #endif
                }
            }
            if (threadID == 0)
            {
                *frontierNextSize = 0;
            }
            #ifdef PROFILING
            atomicAdd(performance->numRelaxations + level, relaxedCount);
            #endif
            grid.sync();
            #ifdef PROFILING
            if (threadID == 0)
            {
                performance->lazyCost[performance->noLevels] = getTime();
            }
            #endif
            for (unsigned i = threadID; i < n; i += noThreads)
            {
                unsigned distanceCurr = distances[i];
                unsigned distanceNext = __ldcg(distancesNext + i);
                if (distanceCurr != distanceNext)
                {
                    distances[i] = distanceNext;

                    unsigned start = realPtrs[i];
                    unsigned end = realPtrs[i + 1];
                    unsigned scan = end - start;
                    if (scan)
                    {
                        auto coalesced = coalesced_threads();

                        for (unsigned stride = 1; stride < coalesced.size(); stride <<= 1)
                        {
                            unsigned from = coalesced.shfl_up(scan, stride);
                            if (coalesced.thread_rank() >= stride)
                            {
                                scan += from;
                            }
                        }
                        
                        unsigned base = 0;
                        if (coalesced.thread_rank() == coalesced.size() - 1)
                        {
                            base = atomicAdd(frontierNextSize, scan);
                        }
                        base = coalesced.shfl(base, coalesced.size() - 1);
                        
                        for (unsigned vid = start; vid < end; ++vid)
                        {
                            frontier[base + --scan] = vid;
                        }
                    }
                }
            }
            grid.sync();
            currQueueSize = *frontierNextSize;
            grid.sync();
            #ifdef PROFILING
            ++level;
            #endif
        }
        #ifdef PROFILING
        if (threadID == 0)
        {
            performance->levelTime[performance->noLevels] = getTime();
        }
        #endif
    }

    __global__ void integerBellmanFordFilteredLazyVirtualHybridCoherent(const unsigned* const __restrict__ nPtr,
                                                                        const unsigned* const __restrict__ virtualRowPtrs,
                                                                        const u32x2* const __restrict__ nonzeros,
                                                                        const unsigned* const __restrict__ virtualToReal,
                                                                        const unsigned* const __restrict__ realPtrs,
                                                                        unsigned* const __restrict__ distances,
                                                                        unsigned* const __restrict__ distancesNext,
                                                                        unsigned* const __restrict__ frontierCoherent,
                                                                        unsigned* const __restrict__ frontierNotCoherent,
                                                                        unsigned* const __restrict__ frontierInitialCoherentSize,
                                                                        unsigned* const __restrict__ frontierInitialNotCoherentSize,
                                                                        unsigned* const __restrict__ frontierNextCoherentSize,
                                                                        unsigned* const __restrict__ frontierNextNotCoherentSize,
                                                                        BellmanFordPerformance* const __restrict__ performance)
    {
        auto grid = this_grid();
        const unsigned threadID = blockIdx.x * blockDim.x + threadIdx.x;
        const unsigned noThreads = gridDim.x * blockDim.x;

        const unsigned virtualWarpSize = WARP_SIZE;
        const unsigned noWarps = noThreads / virtualWarpSize;
        const unsigned warpID = threadID / virtualWarpSize;
        const unsigned laneID = threadID % virtualWarpSize;

        unsigned n = *nPtr;

        unsigned coherentQueueSize = __ldcs(frontierInitialCoherentSize);
        unsigned notCoherentQueueSize = __ldcs(frontierInitialNotCoherentSize);
        #ifdef PROFILING
        unsigned level = 0;
        #endif
        while ((coherentQueueSize != 0) || (notCoherentQueueSize != 0))
        {
            #ifdef PROFILING
            if (threadID == 0)
            {
                performance->levelTime[performance->noLevels] = getTime();
                performance->numFrontiers[performance->noLevels] = (coherentQueueSize + notCoherentQueueSize);
                ++performance->noLevels;
            }
            unsigned relaxedCount = 0;
            #endif
            for (unsigned i = warpID; i < notCoherentQueueSize; i += noWarps)
            {
                unsigned uVirtual = __ldcs(frontierNotCoherent + i);
                unsigned uReal = virtualToReal[uVirtual];
                unsigned distanceU = distances[uReal];
                unsigned s = virtualRowPtrs[uVirtual];
                unsigned e = virtualRowPtrs[uVirtual + 1];
                for (unsigned ptr = s + laneID; ptr < e; ptr += virtualWarpSize)
                {
                    u32x2 nonzero = nonzeros[ptr];
                    unsigned newDistance = distanceU;
                    newDistance += nonzero.y;
                    atomicMin(distancesNext + nonzero.x, newDistance);
                    #ifdef PROFILING
                    ++relaxedCount;
                    #endif
                }
            }
            for (unsigned i = warpID; i < coherentQueueSize; i += noWarps)
            {
                unsigned uVirtual = __ldcs(frontierCoherent + i);
                unsigned uReal = virtualToReal[uVirtual];
                unsigned distanceU = __ldcg(distancesNext + uReal);
                unsigned s = virtualRowPtrs[uVirtual];
                unsigned e = virtualRowPtrs[uVirtual + 1];
                for (unsigned ptr = s + laneID; ptr < e; ptr += virtualWarpSize)
                {
                    u32x2 nonzero = nonzeros[ptr];
                    unsigned newDistance = distanceU;
                    newDistance += nonzero.y;
                    atomicMin(distancesNext + nonzero.x, newDistance);
                    #ifdef PROFILING
                    ++relaxedCount;
                    #endif
                }
            }
            if (threadID == 0)
            {
                *frontierNextCoherentSize = 0;
                *frontierNextNotCoherentSize = 0;
            }
            #ifdef PROFILING
            atomicAdd(performance->numRelaxations + level, relaxedCount);
            #endif
            grid.sync();
            #ifdef PROFILING
            if (threadID == 0)
            {
                performance->lazyCost[performance->noLevels] = getTime();
            }
            #endif
            for (unsigned i = threadID; i < n; i += noThreads)
            {
                unsigned distanceCurr = __ldcg(distances + i);
                unsigned distanceNext = __ldcg(distancesNext + i);
                if (distanceCurr != distanceNext)
                {
                    distances[i] = distanceNext;

                    unsigned start = realPtrs[i];
                    u8 coherent = (start >> 31);
                    unsigned end = realPtrs[i + 1];
                    start &= (0x7FFFFFFF);
                    end &= (0x7FFFFFFF);
                    unsigned scan = end - start;
                    if (scan)
                    {
                        if (coherent)
                        {
                            auto coalesced = coalesced_threads();

                            for (unsigned stride = 1; stride < coalesced.size(); stride <<= 1)
                            {
                                unsigned from = coalesced.shfl_up(scan, stride);
                                if (coalesced.thread_rank() >= stride)
                                {
                                    scan += from;
                                }
                            }
                            
                            unsigned base = 0;
                            if (coalesced.thread_rank() == coalesced.size() - 1)
                            {
                                base = atomicAdd(frontierNextCoherentSize, scan);
                            }
                            base = coalesced.shfl(base, coalesced.size() - 1);
                            
                            for (unsigned vid = start; vid < end; ++vid)
                            {
                                frontierCoherent[base + --scan] = vid;
                            }
                        }
                        else
                        {
                            auto coalesced = coalesced_threads();

                            for (unsigned stride = 1; stride < coalesced.size(); stride <<= 1)
                            {
                                unsigned from = coalesced.shfl_up(scan, stride);
                                if (coalesced.thread_rank() >= stride)
                                {
                                    scan += from;
                                }
                            }
                            
                            unsigned base = 0;
                            if (coalesced.thread_rank() == coalesced.size() - 1)
                            {
                                base = atomicAdd(frontierNextNotCoherentSize, scan);
                            }
                            base = coalesced.shfl(base, coalesced.size() - 1);
                            
                            for (unsigned vid = start; vid < end; ++vid)
                            {
                                frontierNotCoherent[base + --scan] = vid;
                            }
                        }
                    }
                }
            }
            grid.sync();
            coherentQueueSize = __ldcs(frontierNextCoherentSize);
            notCoherentQueueSize = __ldcs(frontierNextNotCoherentSize);
            grid.sync();
            #ifdef PROFILING
            ++level;
            #endif
        }
        #ifdef PROFILING
        if (threadID == 0)
        {
            performance->levelTime[performance->noLevels] = getTime();
        }
        #endif
    }
};
