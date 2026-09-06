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
        if (threadID == 0)
        {
            performance->levelTime[performance->noLevels] = getTime();
        }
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
        #ifdef PROFILING
        unsigned level = 0;
        #endif
        while (currQueueSize != 0)
        {
            if (threadID == 0)
            {
                performance->levelTime[performance->noLevels] = getTime();
                performance->numFrontiers[performance->noLevels] = currQueueSize;
                ++performance->noLevels;
            }
            #ifdef PROFILING
            unsigned relaxedCount = 0;
            #endif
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
            #ifdef PROFILING
            ++level;
            #endif
            grid.sync();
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
                                                            unsigned* const __restrict__ distancesNext,
                                                            unsigned* const __restrict__ frontier,
                                                            unsigned* const __restrict__ frontierInitialSize,
                                                            unsigned* const __restrict__ frontierNextSize,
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
        #ifdef PROFILING
        unsigned level = 0;
        #endif
        while (currQueueSize != 0)
        {
            if (threadID == 0)
            {
                performance->levelTime[performance->noLevels] = getTime();
                performance->numFrontiers[performance->noLevels] = currQueueSize;
                ++performance->noLevels;
            }
            #ifdef PROFILING
            unsigned relaxedCount = 0;
            #endif
            for (unsigned i = warpID; i < currQueueSize; i += noWarps)
            {
                unsigned uVirtual = frontier[i];
                unsigned uReal = virtualToReal[uVirtual];
                unsigned distanceU = __ldcg(distancesNext + uReal);
                unsigned s = virtualRowPtrs[uVirtual];
                unsigned e = virtualRowPtrs[uVirtual + 1];
                for (unsigned ptr = s + laneID; ptr < e; ptr += virtualWarpSize) // tail divergence could be significant
                {
                    u32x2 nonzero = nonzeros[ptr];
                    unsigned newDistance = distanceU + nonzero.y;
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
            #ifdef PROFILING
            ++level;
            #endif
            grid.sync();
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

    __device__ __forceinline__ bool isCached(unsigned raw)
    {
        return !static_cast<bool>(raw & 0x80000000);
    }

    __device__ __forceinline__ void cache(  unsigned* const smem,
                                            cluster_group& cluster,
                                            const unsigned* const __restrict__ cachetoid,
                                            const unsigned* const __restrict__ distances,
                                            unsigned slotsPerBlock,
                                            unsigned cacheSize)
    {
        unsigned base = cluster.block_rank() * slotsPerBlock;
        for (unsigned local = threadIdx.x; local < slotsPerBlock; local += blockDim.x)
        {
            if (base + local < cacheSize)
            {
                unsigned v = cachetoid[base + local];
                smem[local] = distances[v];
            }
        }
    }

    __device__ __forceinline__ void flush(  unsigned* const smem,
                                            cluster_group& cluster,
                                            const unsigned* const __restrict__ cachetoid,
                                            unsigned* const __restrict__ distances,
                                            unsigned slotsPerBlock,
                                            unsigned cacheSize)
    {
        unsigned base = cluster.block_rank() * slotsPerBlock;
        for (unsigned local = threadIdx.x; local < slotsPerBlock; local += blockDim.x)
        {
            if (base + local < cacheSize)
            {
                unsigned v = cachetoid[base + local];
                atomicMin(distances + v, smem[local]);
            }
        }
    }

    __global__ void integerBellmanFordFilteredLazyVirtualIndegreeCaching(   const unsigned* const __restrict__ nPtr,
                                                                            const unsigned* const __restrict__ virtualRowPtrs,
                                                                            const u32x2* const __restrict__ nonzeros,
                                                                            const unsigned* const __restrict__ virtualToReal,
                                                                            const unsigned* const __restrict__ realPtrs,
                                                                            unsigned* const __restrict__ distances,
                                                                            unsigned* const __restrict__ distancesNext,
                                                                            unsigned* const __restrict__ frontier,
                                                                            unsigned* const __restrict__ frontierInitialSize,
                                                                            unsigned* const __restrict__ frontierNextSize,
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
        unsigned slotsPerBlock = (cacheSize + cluster.num_blocks() - 1) / cluster.num_blocks();

        cache(smem, cluster, cachetoid, distancesNext, slotsPerBlock, cacheSize);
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
                unsigned distanceU;
                unsigned raw = idtocache[uReal];
                if (isCached(raw))
                {
                    distanceU = *cacheSlotPtr(smem, cluster, slotsPerBlock, raw);
                }
                else
                {
                    distanceU = distancesNext[uReal];
                }
                unsigned s = virtualRowPtrs[uVirtual];
                unsigned e = virtualRowPtrs[uVirtual + 1];
                for (unsigned ptr = s + laneID; ptr < e; ptr += virtualWarpSize)
                {
                    u32x2 nonzero = nonzeros[ptr];
                    unsigned newDistance = distanceU + nonzero.y;
                    unsigned raw = idtocache[nonzero.x];
                    if (isCached(raw))
                    {
                        atomicMin(cacheSlotPtr(smem, cluster, slotsPerBlock, raw), newDistance);
                    }
                    else
                    {
                        atomicMin(distancesNext + nonzero.x, newDistance);
                    }
                }
            }
            cluster.sync();
            if (threadID == 0)
            {
                performance->cacheCost[performance->noLevels] = getTime();
                *frontierNextSize = 0;
            }
            flush(smem, cluster, cachetoid, distancesNext, slotsPerBlock, cacheSize);
            grid.sync();
            cache(smem, cluster, cachetoid, distancesNext, slotsPerBlock, cacheSize);
            if (threadID == 0)
            {
                performance->lazyCost[performance->noLevels] = getTime();
            }
            for (unsigned i = threadID; i < n; i += noThreads)
            {
                unsigned distanceCurr = distances[i];
                unsigned distanceNext = distancesNext[i];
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
        }
        if (threadID == 0)
        {
            performance->levelTime[performance->noLevels] = getTime();
        }
    }

    __global__ void integerBellmanFordFilteredLazyVirtualPartition( const unsigned* const __restrict__ nPtr,
                                                                    const unsigned* const __restrict__ virtualNPtr,
                                                                    const unsigned* const __restrict__ virtualRowPtrs,
                                                                    const u32x2* const __restrict__ nonzeros,
                                                                    const unsigned* const __restrict__ virtualToReal,
                                                                    const unsigned* const __restrict__ realPtrs,
                                                                    unsigned* const __restrict__ distances,
                                                                    unsigned* const __restrict__ distancesNext,
                                                                    unsigned* const __restrict__ frontiers,
                                                                    unsigned* const __restrict__ frontierInitialSizes,
                                                                    unsigned* const __restrict__ frontierNextSizes,
                                                                    u32x2* const __restrict__ cutQueues,
                                                                    unsigned* const __restrict__ cutQueueSizes,
                                                                    const unsigned* const __restrict__ parts,
                                                                    const unsigned* const __restrict__ partPtrs,
                                                                    BellmanFordPerformance* const __restrict__ performance)
    {
        auto grid = this_grid();
        auto cluster = this_cluster();
        const unsigned threadID = blockIdx.x * blockDim.x + threadIdx.x;

        const unsigned virtualWarpSize = WARP_SIZE;
        unsigned laneID = threadID % virtualWarpSize;

        unsigned n = *nPtr;
        unsigned virtualN = *virtualNPtr;

        extern __shared__ unsigned smem[];

        unsigned partID = blockIdx.x / cluster.num_blocks();
        unsigned svertex = partPtrs[partID];
        unsigned evertex = partPtrs[partID + 1];
        unsigned totalCached = evertex - svertex;

        unsigned slotsPerBlock = (totalCached + cluster.num_blocks() - 1) / cluster.num_blocks();
        unsigned clusterThreadRank = cluster.block_rank() * blockDim.x + threadIdx.x;
        unsigned clusterThreads = blockDim.x * cluster.num_blocks();
        unsigned clusterWarpID = clusterThreadRank / virtualWarpSize;
        unsigned noClusterWarps = clusterThreads / virtualWarpSize;

        {
            unsigned base = cluster.block_rank() * slotsPerBlock;
            for (unsigned local = threadIdx.x; local < slotsPerBlock; local += blockDim.x)
            {
                if (base + local < totalCached)
                {
                    smem[local] = distancesNext[svertex + base + local];
                }
            }
        }
        cluster.sync();

        unsigned noParts = gridDim.x / cluster.num_blocks();
        unsigned currQueueSize = frontierInitialSizes[partID];
        unsigned* const __restrict__ myFrontier = frontiers + partID * virtualN;
        unsigned* const __restrict__ myFrontierSize = frontierNextSizes + partID;

        unsigned totalQueueSize = 0;
        for (unsigned p = 0; p < noParts; ++p)
        {
            totalQueueSize += frontierInitialSizes[p];
        }
        while (totalQueueSize != 0)
        {
            if (threadID == 0)
            {
                performance->levelTime[performance->noLevels] = getTime();
                performance->numFrontiers[performance->noLevels] = totalQueueSize;
                ++performance->noLevels;
            }
            for (unsigned i = clusterWarpID; i < currQueueSize; i += noClusterWarps)
            {
                unsigned uVirtual = myFrontier[i];
                unsigned uReal = virtualToReal[uVirtual];
                unsigned uRelative = uReal - svertex;
                unsigned distanceU = *cacheSlotPtr(smem, cluster, slotsPerBlock, uRelative);
                unsigned s = virtualRowPtrs[uVirtual];
                unsigned e = virtualRowPtrs[uVirtual + 1];
                for (unsigned ptr = s + laneID; ptr < e; ptr += virtualWarpSize)
                {
                    u32x2 nonzero = nonzeros[ptr];
                    unsigned newDistance = distanceU + nonzero.y;
                    unsigned part = parts[nonzero.x];
                    if (part != partID)
                    {
                        unsigned old = atomicAdd(cutQueueSizes + part, 1);
                        u32x2 push = {nonzero.x, newDistance};
                        cutQueues[part * n + old] = push;
                    }
                    else
                    {
                        unsigned relative = nonzero.x - svertex;
                        unsigned* slot = cacheSlotPtr(smem, cluster, slotsPerBlock, relative);
                        atomicMin(slot, newDistance);
                    }
                }
            }
            if (clusterThreadRank == 0)
            {
                *myFrontierSize = 0;
            }
            grid.sync();
            if (threadID == 0)
            {
                performance->lazyCost[performance->noLevels] = getTime();
            }
            unsigned cutSize = cutQueueSizes[partID];
            for (unsigned idx = clusterThreadRank; idx < cutSize; idx += clusterThreads)
            {
                u32x2 pop = cutQueues[partID * n + idx];
                unsigned relative = pop.x - svertex;
                unsigned* slot = cacheSlotPtr(smem, cluster, slotsPerBlock, relative);
                atomicMin(slot, pop.y);
            }
            grid.sync();
            if (clusterThreadRank == 0)
            {
                cutQueueSizes[partID] = 0;
            }
            for (unsigned idx = clusterThreadRank; idx < totalCached; idx += clusterThreads)
            {
                unsigned vertex = svertex + idx;
                unsigned distanceCurr = distances[vertex];
                unsigned distanceNext = *cacheSlotPtr(smem, cluster, slotsPerBlock, idx);

                if (distanceCurr != distanceNext)
                {
                    distances[vertex] = distanceNext;

                    unsigned start = realPtrs[vertex];
                    unsigned end = realPtrs[vertex + 1];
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
                            base = atomicAdd(myFrontierSize, scan);
                        }
                        base = coalesced.shfl(base, coalesced.size() - 1);

                        for (unsigned vid = start; vid < end; ++vid)
                        {
                            myFrontier[base + --scan] = vid;
                        }
                    }
                }
            }
            grid.sync();
            currQueueSize = *myFrontierSize;
            totalQueueSize = 0;
            for (unsigned p = 0; p < noParts; ++p)
            {
                totalQueueSize += frontierNextSizes[p];
            }
            grid.sync();
        }
        if (threadID == 0)
        {
            performance->levelTime[performance->noLevels] = getTime();
        }
    }
};
