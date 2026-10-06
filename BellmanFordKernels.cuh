#pragma once

#include "Common.cuh"

namespace BellmanFordKernels
{
    struct BellmanFordPerformance
    {
        unsigned noLevels;
        unsigned* numFrontiers;
        unsigned* numRealFrontiers;
		unsigned* numDeferredVertices;
        unsigned* config;
        unsigned* numSkipped;
        unsigned* numRelaxations;
        unsigned long long* levelTime;
        unsigned long long* lazyCost;
        unsigned long long* cacheCost;
    };

    __host__ BellmanFordPerformance* allocatePerformanceDevice(unsigned n)
    {
        unsigned* d_NumFrontiers;
        unsigned* d_NumRealFrontiers;
		unsigned* d_NumDeferredVertices;
        unsigned* d_Config;
        unsigned* d_NumSkipped;
        unsigned* d_NumRelaxations;
        unsigned long long* d_LevelTime;
        unsigned long long* d_LazyCost;
        unsigned long long* d_CacheCost;
        gpuErrchk(cudaMalloc(&d_NumFrontiers, sizeof(unsigned) * n))
        gpuErrchk(cudaMalloc(&d_NumRealFrontiers, sizeof(unsigned) * n))
		gpuErrchk(cudaMalloc(&d_NumDeferredVertices, sizeof(unsigned) * n))
        gpuErrchk(cudaMalloc(&d_Config, sizeof(unsigned) * n))
        gpuErrchk(cudaMalloc(&d_NumSkipped, sizeof(unsigned) * n))
        gpuErrchk(cudaMalloc(&d_NumRelaxations, sizeof(unsigned) * n))
        gpuErrchk(cudaMalloc(&d_LevelTime, sizeof(unsigned long long) * n))
        gpuErrchk(cudaMalloc(&d_LazyCost, sizeof(unsigned long long) * n))
        gpuErrchk(cudaMalloc(&d_CacheCost, sizeof(unsigned long long) * n))

        gpuErrchk(cudaMemset(d_NumRealFrontiers, 0, sizeof(unsigned) * n))
        gpuErrchk(cudaMemset(d_NumSkipped, 0, sizeof(unsigned) * n))
        gpuErrchk(cudaMemset(d_NumRelaxations, 0, sizeof(unsigned) * n))

        BellmanFordKernels::BellmanFordPerformance performance;
        performance.noLevels = 0;
        performance.numFrontiers = d_NumFrontiers;
        performance.numRealFrontiers = d_NumRealFrontiers;
		performance.numDeferredVertices = d_NumDeferredVertices;
        performance.config = d_Config;
        performance.numSkipped = d_NumSkipped;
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
        ret.numRealFrontiers = new unsigned[ret.noLevels];
		ret.numDeferredVertices = new unsigned[ret.noLevels + 1];
        ret.config = new unsigned[ret.noLevels];
        ret.numSkipped = new unsigned[ret.noLevels];
        ret.numRelaxations = new unsigned[ret.noLevels];
        ret.levelTime = new unsigned long long[ret.noLevels + 1];
        ret.lazyCost = new unsigned long long[ret.noLevels + 1];
        ret.cacheCost = new unsigned long long[ret.noLevels + 1];

        gpuErrchk(cudaMemcpy(ret.numFrontiers, performance.numFrontiers, sizeof(unsigned) * ret.noLevels, cudaMemcpyDeviceToHost))
        gpuErrchk(cudaMemcpy(ret.numRealFrontiers, performance.numRealFrontiers, sizeof(unsigned) * ret.noLevels, cudaMemcpyDeviceToHost))
		gpuErrchk(cudaMemcpy(ret.numDeferredVertices, performance.numDeferredVertices, sizeof(unsigned) * (ret.noLevels + 1), cudaMemcpyDeviceToHost))
        gpuErrchk(cudaMemcpy(ret.config, performance.config, sizeof(unsigned) * ret.noLevels, cudaMemcpyDeviceToHost))
        gpuErrchk(cudaMemcpy(ret.numSkipped, performance.numSkipped, sizeof(unsigned) * ret.noLevels, cudaMemcpyDeviceToHost))
        gpuErrchk(cudaMemcpy(ret.numRelaxations, performance.numRelaxations, sizeof(unsigned) * ret.noLevels, cudaMemcpyDeviceToHost))
        gpuErrchk(cudaMemcpy(ret.levelTime, performance.levelTime, sizeof(unsigned long long) * (ret.noLevels + 1), cudaMemcpyDeviceToHost))
        gpuErrchk(cudaMemcpy(ret.lazyCost, performance.lazyCost, sizeof(unsigned long long) * (ret.noLevels + 1), cudaMemcpyDeviceToHost))
        gpuErrchk(cudaMemcpy(ret.cacheCost, performance.cacheCost, sizeof(unsigned long long) * (ret.noLevels + 1), cudaMemcpyDeviceToHost))

        gpuErrchk(cudaFree(performance.numFrontiers))
        gpuErrchk(cudaFree(performance.numRealFrontiers))
		gpuErrchk(cudaFree(performance.numDeferredVertices))
        gpuErrchk(cudaFree(performance.config))
        gpuErrchk(cudaFree(performance.numSkipped))
        gpuErrchk(cudaFree(performance.numRelaxations))
        gpuErrchk(cudaFree(performance.levelTime))
        gpuErrchk(cudaFree(performance.lazyCost))
        gpuErrchk(cudaFree(performance.cacheCost))
        
        return ret;
    }

    __host__ void deallocatePerformanceHost(BellmanFordPerformance performance)
    {
        delete[] performance.numFrontiers;
        delete[] performance.numRealFrontiers;
		delete[] performance.numDeferredVertices;
        delete[] performance.config;
        delete[] performance.numSkipped;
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

        unsigned currQueueSize = loadL1normalL2stream(frontierInitialSize);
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
                unsigned uVirtual = loadL1normalL2stream(frontier + i);
                unsigned uReal = loadL1normalL2stream(virtualToReal + uVirtual);
                unsigned distanceU = __ldcg(distancesNext + uReal);
                unsigned s = loadL1normalL2stream(virtualRowPtrs + uVirtual);
                unsigned e = loadL1normalL2stream(virtualRowPtrs + uVirtual + 1);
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
                __stcg(frontierNextSize, 0);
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
                unsigned distanceCurr = loadL1bypassL2stream(distances + i);
                unsigned distanceNext = __ldcg(distancesNext + i);
                if (distanceCurr != distanceNext)
                {
                    storeL1bypassL2stream(distances + i, distanceNext);

                    unsigned start = loadL1bypassL2stream(realPtrs + i); // why l1 normal l2 stream is not working for this
                    unsigned end = loadL1bypassL2stream(realPtrs + i + 1); // since this load would be served faster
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
                            __stcg(frontier + base + --scan, vid);
                        }
                    }
                }
            }
            grid.sync();
            currQueueSize = loadL1normalL2stream(frontierNextSize);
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

    __global__ void landmarkKernel( const unsigned* const __restrict__ nPtr,
                                    const unsigned* const __restrict__ kPtr,
                                    const unsigned* const __restrict__ sourcePtr,
                                    const unsigned* const __restrict__ landmarks,
                                    unsigned* const __restrict__ distances)
    {
        const unsigned threadID = blockIdx.x * blockDim.x + threadIdx.x;
        const unsigned noThreads = gridDim.x * blockDim.x;

        unsigned n = *nPtr;
        unsigned k = *kPtr;
        unsigned source = *sourcePtr;

        for (unsigned i = threadID; i < n; i += noThreads)
        {
            unsigned dist = distances[i];
            for (unsigned lndidx = 0; lndidx < k; ++lndidx)
            {
                unsigned sourceToLandmark = landmarks[static_cast<u64>(lndidx) * n + source];
                unsigned landmarkToMe = landmarks[static_cast<u64>(lndidx) * n + i];
                unsigned newDist = sourceToLandmark + landmarkToMe;
                if (newDist < dist)
                {
                    dist = newDist;
                }
            }
            distances[i] = dist;
        }
    }
    
    __global__ void integerBellmanFordFilteredLazyVirtualFullCoherentSkipper(   const unsigned* const __restrict__ nPtr,
                                                                                const unsigned* const __restrict__ virtualRowPtrs,
                                                                                const u32x2* const __restrict__ nonzeros,
                                                                                const unsigned* const __restrict__ virtualToReal,
                                                                                const unsigned* const __restrict__ realPtrs,
                                                                                unsigned* const __restrict__ thresholds,
                                                                                unsigned* const __restrict__ distances,
                                                                                unsigned* const __restrict__ distancesNext,
                                                                                unsigned* const __restrict__ frontier,
                                                                                unsigned* const __restrict__ frontierInitialSize,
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

        unsigned currQueueSize = loadL1normalL2stream(frontierInitialSize);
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
            unsigned skippedCount = 0;
            #endif
            for (unsigned i = warpID; i < currQueueSize; i += noWarps) // 012 543 876
            {
                unsigned virtualID = loadL1normalL2stream(frontier + i);
                unsigned threshold = thresholds[virtualID];
                unsigned realID = loadL1normalL2stream(virtualToReal + virtualID);
                unsigned distance = __ldcg(distancesNext + realID);
                if (distance >= threshold)
                {
                    #ifdef PROFILING
                    if (warp.thread_rank() == 0)
                    {
                        ++skippedCount;
                    }
                    #endif
                    continue;
                }

                unsigned s = loadL1normalL2stream(virtualRowPtrs + virtualID);
                unsigned e = loadL1normalL2stream(virtualRowPtrs + virtualID + 1);

                unsigned updatedThreshold = 0;
                for (unsigned ptr = s + laneID; ptr < e; ptr += virtualWarpSize)
                {
                    u32x2 nonzero = nonzeros[ptr];
                    unsigned newDistance = distance + nonzero.y;
                    #ifdef TEST
                    unsigned oldDistance = __ldcg(distancesNext + nonzero.x);
                    unsigned bound = min(oldDistance, newDistance);
                    unsigned newThreshold = bound > nonzero.y ? bound - nonzero.y : 0;
                    updatedThreshold = newThreshold > updatedThreshold ? newThreshold : updatedThreshold;
                    if (newDistance < oldDistance)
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
                updatedThreshold = reduce(warp, updatedThreshold, greater<unsigned>());
                if (warp.thread_rank() == 0 && threshold != updatedThreshold)
                {
                    __stcg(thresholds + virtualID, updatedThreshold);
                }
            }
            if (threadID == 0)
            {
                __stcg(frontierNextSize, 0);
            }
            #ifdef PROFILING
            atomicAdd(performance->numRelaxations + level, relaxedCount);
            if (warp.thread_rank() == 0) atomicAdd(performance->numSkipped + level, skippedCount);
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
                unsigned distanceCurr = loadL1bypassL2stream(distances + i);
                unsigned distanceNext = __ldcg(distancesNext + i);
                if (distanceCurr != distanceNext)
                {
                    storeL1bypassL2stream(distances + i, distanceNext);

                    unsigned start = loadL1bypassL2stream(realPtrs + i);
                    unsigned end = loadL1bypassL2stream(realPtrs + i + 1);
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
                            __stcg(frontier + base + --scan, vid);
                        }
                    }
                }
            }
            grid.sync();
            currQueueSize = loadL1normalL2stream(frontierNextSize);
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

    __device__ inline unsigned hash(unsigned x, unsigned iteration)
    {
        x ^= iteration * 0x9e3779b9U;
        x ^= x >> 16;
        x *= 0x7feb352dU;
        x ^= x >> 15;
        x *= 0x846ca68bU;
        x ^= x >> 16;
        return x;
    }

    __global__ void pstepping(  const unsigned* const __restrict__ nPtr,
                                const unsigned* const __restrict__ virtualRowPtrs,
                                const u32x2* const __restrict__ nonzeros,
                                const unsigned* const __restrict__ virtualToReal,
                                const unsigned* const __restrict__ realPtrs,
                                unsigned* const __restrict__ distances,
                                unsigned* const __restrict__ distancesNext,
                                u32x2* const __restrict__ topkQueue,
                                unsigned* const __restrict__ noActiveVerticesPtr,
                                unsigned* const __restrict__ frontier,
                                unsigned* const __restrict__ frontierInitialSize,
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

        unsigned currQueueSize = loadL1normalL2stream(frontierInitialSize);
        unsigned level = 0;
        unsigned activeVertices;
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
            unsigned skippedCount = 0;
            #endif
            activeVertices = 0;
            for (unsigned i = warpID; i < currQueueSize; i += noWarps)
            {
                unsigned virtualID = loadL1normalL2stream(frontier + i);
                unsigned realID = loadL1normalL2stream(virtualToReal + virtualID);
                unsigned distance = __ldcg(distancesNext + realID);

                unsigned s = loadL1normalL2stream(virtualRowPtrs + virtualID);
                unsigned e = loadL1normalL2stream(virtualRowPtrs + virtualID + 1);

                for (unsigned ptr = s + laneID; ptr < e; ptr += virtualWarpSize)
                {
                    u32x2 nonzero = nonzeros[ptr];
                    unsigned newDistance = distance + nonzero.y;
                    #ifdef TEST
                    unsigned oldDistance = __ldcg(distancesNext + nonzero.x);
                    if (newDistance < oldDistance)
                    {
                        ++activeVertices;
                    	atomicMin(distancesNext + nonzero.x, newDistance);
                        
                        auto coalesced = coalesced_threads();
                        unsigned hashed = hash(nonzero.x, level);
                        unsigned slotid = (((reduce(coalesced, hashed, bit_xor<unsigned>()) + coalesced.thread_rank())) & (MAX_QUEUE_SIZE - 1));
                        u32x2 slot = topkQueue[slotid];
                        if (newDistance < slot.x)
                        {
                            topkQueue[slotid] = {newDistance, nonzero.x};
                        }
                        /*
                        unsigned slotid = hash(nonzero.x, level) & (MAX_QUEUE_SIZE - 1);
                        u32x2 slot = topkQueue[slotid];
                        if (newDistance < slot.x)
                        {
                            topkQueue[slotid] = {newDistance, nonzero.x};
                        }
                        */
                        /* DOUBLE PROBING
                        unsigned slot1id = hash(nonzero.x, level) & (MAX_QUEUE_SIZE - 1);
                        unsigned slot2id = hash(nonzero.x ^ 0xd1b54a35U, level) & (MAX_QUEUE_SIZE - 1);
                        u32x2 slot1 = topkQueue[slot1id];
                        u32x2 slot2 = topkQueue[slot2id];
                        if (slot1.y == nonzero.x)
                        {
                            if (newDistance < slot1.x)
                            {
                                topkQueue[slot1id] = {newDistance, nonzero.x};
                            }
                        }
                        else if (slot2.y == nonzero.x)
                        {
                            if (newDistance < slot2.x)
                            {
                                topkQueue[slot2id] = {newDistance, nonzero.x};
                            }
                        }
                        else
                        {
                            if (slot1.x < slot2.x) // slot2 update
                            {
                                if (newDistance < slot2.x)
                                {
                                    topkQueue[slot2id] = {newDistance, nonzero.x};
                                }
                            }
                            else // slot1 update
                            {
                                if (newDistance < slot1.x)
                                {
                                    topkQueue[slot1id] = {newDistance, nonzero.x};
                                }
                            }
                        }
                        */
						#ifdef PROFILING
						++relaxedCount;
						#endif
                    }
                    #else
                    updatedThreshold = distance;
                    atomicMin(distancesNext + nonzero.x, newDistance);
                    #ifdef PROFILING
                    ++relaxedCount;
                    #endif
                    #endif
                }
            }
            if (threadID == 0)
            {
                __stcg(frontierNextSize, 0);
            }
            #ifdef PROFILING
            atomicAdd(performance->numRelaxations + level, relaxedCount);
            if (warp.thread_rank() == 0) atomicAdd(performance->numSkipped + level, skippedCount);
            #endif

            activeVertices = reduce(warp, activeVertices, plus<unsigned>());
            if (warp.thread_rank() == 0) atomicAdd(noActiveVerticesPtr, activeVertices);
            grid.sync();

            #ifdef PROFILING
            if (threadID == 0)
            {
                performance->lazyCost[performance->noLevels] = getTime();
            }
            unsigned noReal = 0;
            unsigned config;
            #endif

            activeVertices = loadL1normalL2stream(noActiveVerticesPtr);

            if (activeVertices > SWITCHING_BOUND)
            {
                #ifdef PROFILING
                config = 0;
                #endif

                for (unsigned i = threadID; i < MAX_QUEUE_SIZE; i += noThreads)
                {
                    u32x2 slot = topkQueue[i];
                    if (slot.y != UNSIGNED_MAX)
                    {
                        unsigned distanceCurr = loadL1bypassL2stream(distances + slot.y);
                        unsigned distanceNext = __ldcg(distancesNext + slot.y);

                        topkQueue[i] = {UNSIGNED_MAX, UNSIGNED_MAX};
                        if (distanceCurr != distanceNext)
                        {
                            storeL1bypassL2stream(distances + slot.y, distanceNext);

                            #ifdef PROFILING
                            ++noReal;
                            #endif

                            unsigned start = loadL1bypassL2stream(realPtrs + slot.y);
                            unsigned end = loadL1bypassL2stream(realPtrs + slot.y + 1);
                            unsigned scan = end - start;
                            if (scan)
                            {
                                auto coalesced = coalesced_threads();
                                for (unsigned stride = 1; stride < coalesced.size(); stride <<= 1)
                                {
                                    unsigned from = coalesced.shfl_up(scan, stride);
                                    if (coalesced.thread_rank() >= stride) scan += from;
                                }
                                unsigned base = 0;
                                if (coalesced.thread_rank() == coalesced.size() - 1)
                                {
                                    base = atomicAdd(frontierNextSize, scan);
                                }
                                base = coalesced.shfl(base, coalesced.size() - 1);
                                for (unsigned vid = start; vid < end; ++vid)
                                {
                                    __stcg(frontier + base + --scan, vid);
                                }
                            }
                        }
                    }
                }
            }
            else
            {
                #ifdef PROFILING
                config = 2;
                #endif
                for (unsigned i = threadID; i < n; i += noThreads)
                {
                    unsigned distanceCurr = loadL1bypassL2stream(distances + i);
                    unsigned distanceNext = __ldcg(distancesNext + i);
                    if (distanceCurr != distanceNext)
                    {
                        storeL1bypassL2stream(distances + i, distanceNext);

                        #ifdef PROFILING
                        ++noReal;
                        #endif

                        unsigned start = loadL1bypassL2stream(realPtrs + i);
                        unsigned end = loadL1bypassL2stream(realPtrs + i + 1);
                        unsigned scan = end - start;
                        if (scan)
                        {
                            auto coalesced = coalesced_threads();
                            for (unsigned stride = 1; stride < coalesced.size(); stride <<= 1)
                            {
                                unsigned from = coalesced.shfl_up(scan, stride);
                                if (coalesced.thread_rank() >= stride) scan += from;
                            }
                            unsigned base = 0;
                            if (coalesced.thread_rank() == coalesced.size() - 1)
                            {
                                base = atomicAdd(frontierNextSize, scan);
                            }
                            base = coalesced.shfl(base, coalesced.size() - 1);
                            for (unsigned vid = start; vid < end; ++vid)
                            {
                                __stcg(frontier + base + --scan, vid);
                            }
                        }
                    }
                }
            }
            grid.sync();
            if (threadID == 0) storeL1bypassL2stream(noActiveVerticesPtr, 0);
            currQueueSize = loadL1normalL2stream(frontierNextSize);
            #ifdef PROFILING
            noReal = reduce(warp, noReal, plus<unsigned>());
            if (currQueueSize != 0 && warp.thread_rank() == 0) atomicAdd(performance->numRealFrontiers + performance->noLevels, noReal);
            if (threadID == 0) performance->config[performance->noLevels - 1] = config;
            if (threadID == 0) performance->numDeferredVertices[performance->noLevels - 1] = activeVertices;
            #endif
            grid.sync();
            ++level;
        }
        #ifdef PROFILING
        if (threadID == 0)
        {
            performance->levelTime[performance->noLevels] = getTime();
        }
        #endif
    }

    __global__ void psteppingChained(   const unsigned* const __restrict__ nPtr,
                                        const unsigned* const __restrict__ virtualRowPtrs,
                                        const u32x2* const __restrict__ nonzeros,
                                        const unsigned* const __restrict__ virtualToReal,
                                        const unsigned* const __restrict__ realPtrs,
                                        unsigned* const __restrict__ distances,
                                        unsigned* const __restrict__ distancesNext,
                                        u32x2* const __restrict__ topkQueues,
                                        unsigned* const __restrict__ numEnqueuedPtr,
                                        unsigned* const __restrict__ frontier,
                                        unsigned* const __restrict__ frontierInitialSize,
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

        unsigned currentQueueIdx = 0;

        unsigned currQueueSize = loadL1normalL2stream(frontierInitialSize);
        unsigned level = 0;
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
            unsigned skippedCount = 0;
            #endif
            for (unsigned i = warpID; i < currQueueSize; i += noWarps)
            {
                unsigned virtualID = loadL1normalL2stream(frontier + i);
                unsigned realID = loadL1normalL2stream(virtualToReal + virtualID);
                unsigned distance = __ldcg(distancesNext + realID);

                unsigned s = loadL1normalL2stream(virtualRowPtrs + virtualID);
                unsigned e = loadL1normalL2stream(virtualRowPtrs + virtualID + 1);

                for (unsigned ptr = s + laneID; ptr < e; ptr += virtualWarpSize)
                {
                    u32x2 nonzero = nonzeros[ptr];
                    unsigned newDistance = distance + nonzero.y;
                    #ifdef TEST
                    unsigned oldDistance = __ldcg(distancesNext + nonzero.x);
                    if (newDistance < oldDistance)
                    {
                    	atomicMin(distancesNext + nonzero.x, newDistance);
                        
                        u32x2 replace = {newDistance, nonzero.x};
                        for (unsigned q = 0; q < NUM_QUEUES; ++q)
                        {
                            unsigned qidx = ((q + currentQueueIdx) & (NUM_QUEUES - 1));

                            auto coalesced = coalesced_threads();
                            unsigned hashed = hash(nonzero.x, level);
                            unsigned slotid = (((reduce(coalesced, hashed, bit_xor<unsigned>()) + coalesced.thread_rank())) & (MAX_QUEUE_SIZE - 1));
                            u32x2 slot = topkQueues[qidx * MAX_QUEUE_SIZE + slotid];
                            
                            if (replace.x < slot.x)
                            {
                                topkQueues[qidx * MAX_QUEUE_SIZE + slotid] = replace;
                                if (slot.y == UNSIGNED_MAX)
                                {
                                    break;
                                }
                                else
                                {
                                    replace = slot;
                                }
                            }
                        }
						#ifdef PROFILING
						++relaxedCount;
						#endif
                    }
                    #else
                    updatedThreshold = distance;
                    atomicMin(distancesNext + nonzero.x, newDistance);
                    #ifdef PROFILING
                    ++relaxedCount;
                    #endif
                    #endif
                }
            }
            if (threadID == 0)
            {
                __stcg(frontierNextSize, 0);
            }
            #ifdef PROFILING
            atomicAdd(performance->numRelaxations + level, relaxedCount);
            if (warp.thread_rank() == 0) atomicAdd(performance->numSkipped + level, skippedCount);
            #endif

            grid.sync();

            #ifdef PROFILING
            if (threadID == 0)
            {
                performance->lazyCost[performance->noLevels] = getTime();
            }
            unsigned noReal = 0;
            unsigned config;
            #endif

            #ifdef PROFILING
            config = 0;
            #endif

            unsigned numEnqueued;
            for (unsigned q = 0; q < NUM_QUEUES; ++q)
            {
                numEnqueued = 0;

                unsigned qidx = ((q + currentQueueIdx) & (NUM_QUEUES - 1));
                for (unsigned i = threadID; i < MAX_QUEUE_SIZE; i += noThreads)
                {
                    u32x2 slot = topkQueues[qidx * MAX_QUEUE_SIZE + i];
                    if (slot.y != UNSIGNED_MAX)
                    {
                        unsigned distanceCurr = loadL1bypassL2stream(distances + slot.y);
                        unsigned distanceNext = __ldcg(distancesNext + slot.y);

                        topkQueues[qidx * MAX_QUEUE_SIZE + i] = {UNSIGNED_MAX, UNSIGNED_MAX};
                        if (distanceCurr != distanceNext)
                        {
                            storeL1bypassL2stream(distances + slot.y, distanceNext);
                            ++numEnqueued;

                            #ifdef PROFILING
                            ++noReal;
                            #endif

                            unsigned start = loadL1bypassL2stream(realPtrs + slot.y);
                            unsigned end = loadL1bypassL2stream(realPtrs + slot.y + 1);
                            unsigned scan = end - start;
                            if (scan)
                            {
                                auto coalesced = coalesced_threads();
                                for (unsigned stride = 1; stride < coalesced.size(); stride <<= 1)
                                {
                                    unsigned from = coalesced.shfl_up(scan, stride);
                                    if (coalesced.thread_rank() >= stride) scan += from;
                                }
                                unsigned base = 0;
                                if (coalesced.thread_rank() == coalesced.size() - 1)
                                {
                                    base = atomicAdd(frontierNextSize, scan);
                                }
                                base = coalesced.shfl(base, coalesced.size() - 1);
                                for (unsigned vid = start; vid < end; ++vid)
                                {
                                    __stcg(frontier + base + --scan, vid);
                                }
                            }
                        }
                    }
                }
                numEnqueued = reduce(warp, numEnqueued, plus<unsigned>());
                grid.sync();
                if (warp.thread_rank() == 0)
                {
                    atomicAdd(numEnqueuedPtr, numEnqueued);
                }
                grid.sync();
                numEnqueued = *numEnqueuedPtr;
                if (numEnqueued >= SWITCHING_BOUND)
                {
                    currentQueueIdx = ((qidx + 1) & (NUM_QUEUES - 1));
                    break;
                }
            }
            if (numEnqueued < SWITCHING_BOUND)
            {
                currentQueueIdx = 0;
                grid.sync();
                #ifdef PROFILING
                config = 2;
                #endif
                for (unsigned i = threadID; i < n; i += noThreads)
                {
                    unsigned distanceCurr = loadL1bypassL2stream(distances + i);
                    unsigned distanceNext = __ldcg(distancesNext + i);
                    if (distanceCurr != distanceNext)
                    {
                        storeL1bypassL2stream(distances + i, distanceNext);

                        #ifdef PROFILING
                        ++noReal;
                        #endif

                        unsigned start = loadL1bypassL2stream(realPtrs + i);
                        unsigned end = loadL1bypassL2stream(realPtrs + i + 1);
                        unsigned scan = end - start;
                        if (scan)
                        {
                            auto coalesced = coalesced_threads();
                            for (unsigned stride = 1; stride < coalesced.size(); stride <<= 1)
                            {
                                unsigned from = coalesced.shfl_up(scan, stride);
                                if (coalesced.thread_rank() >= stride) scan += from;
                            }
                            unsigned base = 0;
                            if (coalesced.thread_rank() == coalesced.size() - 1)
                            {
                                base = atomicAdd(frontierNextSize, scan);
                            }
                            base = coalesced.shfl(base, coalesced.size() - 1);
                            for (unsigned vid = start; vid < end; ++vid)
                            {
                                __stcg(frontier + base + --scan, vid);
                            }
                        }
                    }
                }
            }
            grid.sync();
            if (threadID == 0) storeL1bypassL2stream(numEnqueuedPtr, 0);
            currQueueSize = loadL1normalL2stream(frontierNextSize);
            #ifdef PROFILING
            noReal = reduce(warp, noReal, plus<unsigned>());
            if (currQueueSize != 0 && warp.thread_rank() == 0) atomicAdd(performance->numRealFrontiers + performance->noLevels, noReal);
            if (threadID == 0) performance->config[performance->noLevels - 1] = config;
            if (threadID == 0) performance->numDeferredVertices[performance->noLevels - 1] = numEnqueued;
            #endif
            grid.sync();
            ++level;
        }
        #ifdef PROFILING
        if (threadID == 0)
        {
            performance->levelTime[performance->noLevels] = getTime();
        }
        #endif
    }

    __global__ void psteppingV2(const unsigned* const __restrict__ nPtr,
                                const unsigned* const __restrict__ virtualRowPtrs,
                                const u32x2* const __restrict__ nonzeros,
                                const unsigned* const __restrict__ virtualToReal,
                                const unsigned* const __restrict__ realPtrs,
                                unsigned* const __restrict__ distances,
                                unsigned* const __restrict__ distancesNext,
                                u32x2* const __restrict__ topkQueue,
                                unsigned* const __restrict__ frontier,
                                unsigned* const __restrict__ frontierInitialSize,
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

        unsigned currQueueSize = loadL1normalL2stream(frontierInitialSize);
        unsigned level = 0;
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
            unsigned skippedCount = 0;
            #endif
            for (unsigned i = warpID; i < currQueueSize; i += noWarps)
            {
                unsigned virtualID = loadL1normalL2stream(frontier + i);
                unsigned realID = loadL1normalL2stream(virtualToReal + virtualID);
                unsigned distance = __ldcg(distancesNext + realID);

                unsigned s = loadL1normalL2stream(virtualRowPtrs + virtualID);
                unsigned e = loadL1normalL2stream(virtualRowPtrs + virtualID + 1);
                
                for (unsigned ptr = s + laneID; ptr < e; ptr += virtualWarpSize)
                {
                    u32x2 nonzero = nonzeros[ptr];
                    unsigned newDistance = distance + nonzero.y;
                    #ifdef TEST
                    unsigned oldDistance = __ldcg(distancesNext + nonzero.x);
                    if (newDistance < oldDistance)
                    {
                    	atomicMin(distancesNext + nonzero.x, newDistance);
						#ifdef PROFILING
						++relaxedCount;
						#endif
                    }
                    #else
                    updatedThreshold = distance;
                    atomicMin(distancesNext + nonzero.x, newDistance);
                    #ifdef PROFILING
                    ++relaxedCount;
                    #endif
                    #endif
                }
            }
            if (threadID == 0)
            {
                __stcg(frontierNextSize, 0);
            }
            #ifdef PROFILING
            atomicAdd(performance->numRelaxations + level, relaxedCount);
            if (warp.thread_rank() == 0) atomicAdd(performance->numSkipped + level, skippedCount);
            #endif

            grid.sync();

            #ifdef PROFILING
            if (threadID == 0)
            {
                performance->lazyCost[performance->noLevels] = getTime();
            }
            unsigned noReal = 0;
            unsigned config;
            #endif

            #ifdef PROFILING
            config = 0;
            #endif

            for (unsigned i = threadID; i < n; i += noThreads)
            {
                unsigned distanceCurr = loadL1bypassL2stream(distances + i);
                unsigned distanceNext = __ldcg(distancesNext + i);
                if (distanceCurr != distanceNext)
                {
                    auto coalesced = coalesced_threads();
                    unsigned hashed = hash(i, level);
                    unsigned slotid = (((reduce(coalesced, hashed, bit_xor<unsigned>()) + coalesced.thread_rank())) & (MAX_QUEUE_SIZE - 1));
                    u32x2 slot = topkQueue[slotid];
                    if (distanceNext < slot.x)
                    {
                        topkQueue[slotid] = {distanceNext, i};
                    }
                }
            }

            grid.sync();

            for (unsigned i = threadID; i < MAX_QUEUE_SIZE; i += noThreads)
            {
                u32x2 slot = topkQueue[i];
                if (slot.y != UNSIGNED_MAX)
                {
                    topkQueue[i] = {UNSIGNED_MAX, UNSIGNED_MAX};
                    storeL1bypassL2stream(distances + slot.y, slot.x);

                    #ifdef PROFILING
                    ++noReal;
                    #endif

                    unsigned start = loadL1bypassL2stream(realPtrs + slot.y);
                    unsigned end = loadL1bypassL2stream(realPtrs + slot.y + 1);
                    unsigned scan = end - start;
                    if (scan)
                    {
                        auto coalesced = coalesced_threads();
                        for (unsigned stride = 1; stride < coalesced.size(); stride <<= 1)
                        {
                            unsigned from = coalesced.shfl_up(scan, stride);
                            if (coalesced.thread_rank() >= stride) scan += from;
                        }
                        unsigned base = 0;
                        if (coalesced.thread_rank() == coalesced.size() - 1)
                        {
                            base = atomicAdd(frontierNextSize, scan);
                        }
                        base = coalesced.shfl(base, coalesced.size() - 1);
                        for (unsigned vid = start; vid < end; ++vid)
                        {
                            __stcg(frontier + base + --scan, vid);
                        }
                    }
                }
            }
            grid.sync();
            currQueueSize = loadL1normalL2stream(frontierNextSize);
            #ifdef PROFILING
            noReal = reduce(warp, noReal, plus<unsigned>());
            if (currQueueSize != 0 && warp.thread_rank() == 0) atomicAdd(performance->numRealFrontiers + performance->noLevels, noReal);
            if (threadID == 0) performance->config[performance->noLevels - 1] = config;
            #endif
            grid.sync();
            ++level;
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
                    unsigned newDistance = distanceU + nonzero.y;
                    #ifdef TEST
                    unsigned oldDistance = distances[nonzero.x];
                    if (newDistance < oldDistance)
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
                unsigned uVirtual = frontierNotCoherent[i];
                unsigned uReal = virtualToReal[uVirtual];
                unsigned distanceU = distances[uReal]; // TEST: 3% - NORMAL: 5%
                unsigned s = virtualRowPtrs[uVirtual];
                unsigned e = virtualRowPtrs[uVirtual + 1];
                for (unsigned ptr = s + laneID; ptr < e; ptr += virtualWarpSize)
                {
                    u32x2 nonzero = nonzeros[ptr]; // TEST: 5% - NORMAL: 8%
                    unsigned newDistance = distanceU + nonzero.y;
                    #ifdef TEST
                    unsigned oldDistance = distances[nonzero.x]; // TEST: 8%
                    if (newDistance < oldDistance)
                    {
                        atomicMin(distancesNext + nonzero.x, newDistance);
                        #ifdef PROFILING
                        ++relaxedCount;
                        #endif
                    }
                    #else
                    atomicMin(distancesNext + nonzero.x, newDistance); // NORMAL: 0.18%
                    #ifdef PROFILING
                    ++relaxedCount;
                    #endif
                    #endif
                }
            }
            for (unsigned i = warpID; i < coherentQueueSize; i += noWarps)
            {
                unsigned uVirtual = frontierCoherent[i];
                unsigned uReal = virtualToReal[uVirtual];
                unsigned distanceU = __ldcg(distancesNext + uReal); // TEST: 3% - NORMAL: 9.35%
                unsigned s = virtualRowPtrs[uVirtual];
                unsigned e = virtualRowPtrs[uVirtual + 1];
                for (unsigned ptr = s + laneID; ptr < e; ptr += virtualWarpSize)
                {
                    u32x2 nonzero = nonzeros[ptr]; // TEST: 16% - NORMAL: 30%
                    unsigned newDistance = distanceU + nonzero.y;
                    #ifdef TEST
                    unsigned oldDistance = __ldcg(distancesNext + nonzero.x); // TEST: 25%
                    if (newDistance < oldDistance)
                    {
                        atomicMin(distancesNext + nonzero.x, newDistance);
                        #ifdef PROFILING
                        ++relaxedCount;
                        #endif
                    }
                    #else
                    atomicMin(distancesNext + nonzero.x, newDistance); // NORMAL: 0.84%
                    #ifdef PROFILING
                    ++relaxedCount;
                    #endif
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
