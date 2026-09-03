#pragma once

#include "Common.cuh"

namespace BellmanFordKernels
{
    struct BellmanFordPerformance
    {
        unsigned noLevels;
        unsigned* numFrontiers;
        unsigned long long* levelTime;
        unsigned long long* lazyCost;
        unsigned long long* cacheCost;
    };

    __host__ BellmanFordPerformance* allocatePerformanceDevice(unsigned n)
    {
        unsigned* d_NumFrontiers;
        unsigned long long* d_LevelTime;
        unsigned long long* d_LazyCost;
        unsigned long long* d_CacheCost;
        gpuErrchk(cudaMalloc(&d_NumFrontiers, sizeof(unsigned) * n))
        gpuErrchk(cudaMalloc(&d_LevelTime, sizeof(unsigned long long) * n))
        gpuErrchk(cudaMalloc(&d_LazyCost, sizeof(unsigned long long) * n))
        gpuErrchk(cudaMalloc(&d_CacheCost, sizeof(unsigned long long) * n))

        BellmanFordKernels::BellmanFordPerformance performance;
        performance.noLevels = 0;
        performance.numFrontiers = d_NumFrontiers;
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
        ret.levelTime = new unsigned long long[ret.noLevels + 1];
        ret.lazyCost = new unsigned long long[ret.noLevels + 1];
        ret.cacheCost = new unsigned long long[ret.noLevels + 1];

        gpuErrchk(cudaMemcpy(ret.numFrontiers, performance.numFrontiers, sizeof(unsigned) * ret.noLevels, cudaMemcpyDeviceToHost))
        gpuErrchk(cudaMemcpy(ret.levelTime, performance.levelTime, sizeof(unsigned long long) * (ret.noLevels + 1), cudaMemcpyDeviceToHost))
        gpuErrchk(cudaMemcpy(ret.lazyCost, performance.lazyCost, sizeof(unsigned long long) * (ret.noLevels + 1), cudaMemcpyDeviceToHost))
        gpuErrchk(cudaMemcpy(ret.cacheCost, performance.cacheCost, sizeof(unsigned long long) * (ret.noLevels + 1), cudaMemcpyDeviceToHost))

        gpuErrchk(cudaFree(performance.numFrontiers))
        gpuErrchk(cudaFree(performance.levelTime))
        gpuErrchk(cudaFree(performance.lazyCost))
        gpuErrchk(cudaFree(performance.cacheCost))
        
        return ret;
    }

    __host__ void deallocatePerformanceHost(BellmanFordPerformance performance)
    {
        delete[] performance.numFrontiers;
        delete[] performance.levelTime;
        delete[] performance.lazyCost;
        delete[] performance.cacheCost;
    }
    
    __global__ void integerBellmanFordFilteredLazy( const unsigned* const __restrict__ nPtr,
                                                    const unsigned* const __restrict__ rowPtrs,
                                                    const unsigned* const __restrict__ cols,
                                                    const unsigned* const __restrict__ vals,
                                                    unsigned* const __restrict__ distances,
                                                    unsigned* const __restrict__ distancesNext,
                                                    unsigned* const __restrict__ frontier,
                                                    unsigned* const __restrict__ frontierNextSize,
                                                    BellmanFordPerformance* const __restrict__ performance)
    {
        auto warp = coalesced_threads();
        auto grid = this_grid();
        const unsigned threadID = blockIdx.x * blockDim.x + threadIdx.x;
        const unsigned noThreads = gridDim.x * blockDim.x;

        const unsigned virtualWarpSize = WARP_SIZE;
        const unsigned noWarps = noThreads / virtualWarpSize;
        const unsigned warpID = threadID / virtualWarpSize;
        const unsigned laneID = threadID % virtualWarpSize;

        unsigned n = *nPtr;

        unsigned currQueueSize = 1;
        while (currQueueSize != 0)
        {
            if (threadID == 0)
            {
                performance->levelTime[performance->noLevels] = getTime();
                performance->numFrontiers[performance->noLevels] = currQueueSize;
                ++performance->noLevels;
            }
            for (unsigned i = warpID; i < currQueueSize; i += noWarps)
            {
                unsigned u = frontier[i];
                unsigned distanceU = __ldcg(distancesNext + u); // distancesNext[u] or __ldcg(distancesNext + u) -- benchmark the performance extensively (with microbenchmarking claude designed)
                unsigned s = rowPtrs[u];
                unsigned e = rowPtrs[u + 1];
                for (unsigned ptr = s + laneID; ptr < e; ptr += virtualWarpSize)
                {
                    unsigned v = cols[ptr];
                    unsigned newDistance = distanceU + vals[ptr];
                    atomicMin(distancesNext + v, newDistance);
                }
            }
            if (threadID == 0)
            {
                *frontierNextSize = 0;
            }
            grid.sync();
            if (threadID == 0)
            {
                performance->lazyCost[performance->noLevels] = getTime();
            }
            for (unsigned i = threadID; i < n; i += noThreads)
            {
                unsigned distanceCurr = distances[i];
                unsigned distanceNext = __ldcg(distancesNext + i);
                if (distanceCurr != distanceNext)
                {
                    distances[i] = distanceNext;
                    frontier[atomicAdd(frontierNextSize, 1)] = i;
                }
            }
            grid.sync();
            currQueueSize = *frontierNextSize;
        }
        if (threadID == 0)
        {
            performance->levelTime[performance->noLevels] = getTime();
        }
    }

    __global__ void integerBellmanFordFilteredLazyVirtual(  const unsigned* const __restrict__ nPtr,
                                                            const unsigned* const __restrict__ virtualRowPtrs,
                                                            const u32x2* const __restrict__ nonzeros,
                                                            const unsigned* const __restrict__ virtualToReal,
                                                            const unsigned* const __restrict__ realPtrs,
                                                            unsigned* const __restrict__ distances,
                                                            unsigned* const __restrict__ frontier,
                                                            unsigned* const __restrict__ frontierInitialSize,
                                                            unsigned* const __restrict__ frontierNextSize,
                                                            unsigned* const __restrict__ dirtyVertices,
                                                            BellmanFordPerformance* const __restrict__ performance)
    {
        auto grid = this_grid();
        auto cluster = this_cluster();
        const unsigned threadID = blockIdx.x * blockDim.x + threadIdx.x;
        const unsigned noThreads = gridDim.x * blockDim.x;

        const unsigned virtualWarpSize = WARP_SIZE;
        const unsigned noWarps = noThreads / virtualWarpSize;
        const unsigned warpID = threadID / virtualWarpSize;
        const unsigned laneID = threadID % virtualWarpSize;

        unsigned n = *nPtr;

        unsigned currQueueSize = *frontierInitialSize;
        while (currQueueSize != 0)
        {
            if (threadID == 0)
            {
                performance->levelTime[performance->noLevels] = getTime();
                performance->numFrontiers[performance->noLevels] = currQueueSize;
                ++performance->noLevels;
            }
            for (unsigned i = warpID; i < currQueueSize; i += noWarps)
            {
                unsigned uVirtual = frontier[i];
                unsigned uReal = virtualToReal[uVirtual];
                unsigned distanceU = __ldcg(distances + uReal);
                unsigned s = virtualRowPtrs[uVirtual];
                unsigned e = virtualRowPtrs[uVirtual + 1];
                for (unsigned ptr = s + laneID; ptr < e; ptr += virtualWarpSize) // tail divergence could be significant
                {
                    u32x2 nonzero = nonzeros[ptr];
                    unsigned newDistance = distanceU + nonzero.y;
                    unsigned currentDistance = __ldcg(distances + nonzero.x);
                    if (newDistance < currentDistance)
                    {
                        atomicMin(distances + nonzero.x, newDistance);
                        unsigned word = nonzero.x >> 5;
                        unsigned bit = nonzero.x & 31;
                        atomicOr(dirtyVertices + word, (1u << bit));
                    }
                }
            }
            if (threadID == 0)
            {
                *frontierNextSize = 0;
            }
            grid.sync();
            if (threadID == 0)
            {
                performance->lazyCost[performance->noLevels] = getTime();
            }
            for (unsigned i = threadID; i < n; i += noThreads)
            {
                unsigned word = i >> 5;
                unsigned bit = i & 31; 
                u8 dirty = ((__ldcg(dirtyVertices + word) >> bit) & 1);
                if (dirty)
                {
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
                
                    auto coalesced = coalesced_threads();
                    if (coalesced.thread_rank() == 0)
                    {
                        dirtyVertices[word] = 0;
                    }
                }
            }
            grid.sync();
            currQueueSize = *frontierNextSize;
        }
        if (threadID == 0)
        {
            performance->levelTime[performance->noLevels] = getTime();
        }
    }
    
    __device__ __forceinline__ unsigned* cacheSlotPtr(unsigned* const smem, cluster_group& cluster, unsigned slotsPerBlock, unsigned slot)
    {
        unsigned targetRank = slot / slotsPerBlock;
        unsigned localOffset = slot % slotsPerBlock;
        return cluster.map_shared_rank(smem, targetRank) + localOffset;
    }

    __device__ __forceinline__ unsigned readDistance(   unsigned* const smem,
                                                        cluster_group& cluster,
                                                        const unsigned* const __restrict__ idtocache,
                                                        const unsigned* const __restrict__ distances,
                                                        unsigned slotsPerBlock,
                                                        unsigned v)
    {
        unsigned raw = idtocache[v];
        if (raw & 0x80000000u)
        {
            return __ldcg(distances + v);
        }
        return *cacheSlotPtr(smem, cluster, slotsPerBlock, raw);
    }

    __device__ __forceinline__ void relaxDistance(  unsigned* const smem,
                                                    cluster_group& cluster,
                                                    const unsigned* const __restrict__ idtocache,
                                                    unsigned* const __restrict__ distances,
                                                    unsigned* const __restrict__ dirtyVertices,
                                                    unsigned slotsPerBlock,
                                                    unsigned v,
                                                    unsigned newDistance)
    {
        unsigned raw = idtocache[v];
        bool notCached = raw & 0x80000000u;
        unsigned* slot = notCached ? nullptr : cacheSlotPtr(smem, cluster, slotsPerBlock, raw);
        unsigned currentDistance = notCached ? __ldcg(distances + v) : *slot;
        if (newDistance < currentDistance)
        {
            if (notCached) atomicMin(distances + v, newDistance);
            else atomicMin(slot, newDistance);

            unsigned word = v >> 5;
            unsigned bit = v & 31;
            atomicOr(dirtyVertices + word, (1u << bit));
        }
    }

    __device__ __forceinline__ void cache(  unsigned* const smem,
                                            unsigned clusterBlockRank,
                                            const unsigned* const __restrict__ cachetoid,
                                            const unsigned* const __restrict__ distances,
                                            unsigned slotsPerBlock)
    {
        unsigned base = clusterBlockRank * slotsPerBlock;
        for (unsigned local = threadIdx.x; local < slotsPerBlock; local += blockDim.x)
        {
            unsigned v = cachetoid[base + local];
            smem[local] = __ldcg(distances + v);
        }
    }

    __device__ __forceinline__ void flush(  unsigned* const smem,
                                            unsigned clusterBlockRank,
                                            const unsigned* const __restrict__ cachetoid,
                                            unsigned* const __restrict__ distances,
                                            unsigned slotsPerBlock)
    {
        unsigned base = clusterBlockRank * slotsPerBlock;
        for (unsigned local = threadIdx.x; local < slotsPerBlock; local += blockDim.x)
        {
            unsigned v = cachetoid[base + local];
            atomicMin(distances + v, smem[local]);
        }
    }

    __global__ void integerBellmanFordFilteredLazyVirtualIndegreeCaching(   const unsigned* const __restrict__ nPtr,
                                                                            const unsigned* const __restrict__ virtualRowPtrs,
                                                                            const u32x2* const __restrict__ nonzeros,
                                                                            const unsigned* const __restrict__ virtualToReal,
                                                                            const unsigned* const __restrict__ realPtrs,
                                                                            unsigned* const __restrict__ distances,
                                                                            unsigned* const __restrict__ frontier,
                                                                            unsigned* const __restrict__ frontierInitialSize,
                                                                            unsigned* const __restrict__ frontierNextSize,
                                                                            unsigned* const __restrict__ dirtyVertices,
                                                                            const unsigned* const __restrict__ idtocache,
                                                                            const unsigned* const __restrict__ cachetoid,
                                                                            const unsigned* const __restrict__ noVerticesCached,
                                                                            BellmanFordPerformance* const __restrict__ performance)
    {
        auto grid = this_grid();
        auto cluster = this_cluster();
        const unsigned threadID = blockIdx.x * blockDim.x + threadIdx.x;
        const unsigned noThreads = gridDim.x * blockDim.x;

        const unsigned virtualWarpSize = WARP_SIZE;
        const unsigned noWarps = noThreads / virtualWarpSize;
        const unsigned warpID = threadID / virtualWarpSize;
        const unsigned laneID = threadID % virtualWarpSize;

        unsigned n = *nPtr;

        extern __shared__ unsigned smem[];
        unsigned cacheSize = *noVerticesCached;
        unsigned clusterBlockRank = cluster.block_rank();
        unsigned slotsPerBlock = cacheSize / cluster.num_blocks();

        cache(smem, clusterBlockRank, cachetoid, distances, slotsPerBlock);
        cluster.sync();

        unsigned currQueueSize = *frontierInitialSize;
        while (currQueueSize != 0)
        {
            if (threadID == 0)
            {
                performance->levelTime[performance->noLevels] = getTime();
                performance->numFrontiers[performance->noLevels] = currQueueSize;
                ++performance->noLevels;
            }
            for (unsigned i = warpID; i < currQueueSize; i += noWarps)
            {
                unsigned uVirtual = frontier[i];
                unsigned uReal = virtualToReal[uVirtual];
                unsigned distanceU = readDistance(smem, cluster, idtocache, distances, slotsPerBlock, uReal);
                unsigned s = virtualRowPtrs[uVirtual];
                unsigned e = virtualRowPtrs[uVirtual + 1];
                for (unsigned ptr = s + laneID; ptr < e; ptr += virtualWarpSize)
                {
                    u32x2 nonzero = nonzeros[ptr];
                    unsigned newDistance = distanceU + nonzero.y;
                    relaxDistance(smem, cluster, idtocache, distances, dirtyVertices, slotsPerBlock, nonzero.x, newDistance);
                }
            }
            cluster.sync();
            if (threadID == 0)
            {
                performance->cacheCost[performance->noLevels] = getTime();
                *frontierNextSize = 0;
            }
            flush(smem, clusterBlockRank, cachetoid, distances, slotsPerBlock);
            grid.sync();
            cache(smem, clusterBlockRank, cachetoid, distances, slotsPerBlock);
            if (threadID == 0)
            {
                performance->lazyCost[performance->noLevels] = getTime();
            }
            for (unsigned i = threadID; i < n; i += noThreads)
            {
                unsigned word = i >> 5;
                unsigned bit = i & 31; 
                u8 dirty = ((__ldcg(dirtyVertices + word) >> bit) & 1);
                if (dirty)
                {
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
                
                    auto coalesced = coalesced_threads();
                    if (coalesced.thread_rank() == 0)
                    {
                        dirtyVertices[word] = 0;
                    }
                }
            }
            grid.sync();
            currQueueSize = *frontierNextSize;
        }
        if (threadID == 0)
        {
            performance->levelTime[performance->noLevels] = getTime();
        }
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
        auto warp = coalesced_threads();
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
            if (threadID == 0)
            {
                performance->levelTime[performance->noLevels] = getTime();
                performance->numFrontiers[performance->noLevels] = currQueueSize;
                ++performance->noLevels;

                *frontierNextSize = 0;
            }
            grid.sync();
            ++iter;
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
                        if (old > op && static_cast<unsigned>(old & 0xFFFFFFFF) != iter)
                        {
                            frontierNext[atomicAdd(frontierNextSize, 1)] = v;
                        }
                    }
                }
            }
            grid.sync();
            currQueueSize = *frontierNextSize;
            swap(frontier, frontierNext);
            grid.sync();
        }
        if (threadID == 0)
        {
            performance->levelTime[performance->noLevels] = getTime();
        }
    }
};
