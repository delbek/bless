#pragma once

#include <climits>

#include "Common.cuh"

namespace BellmanFordKernels
{
    constexpr u32 SURVIVOR_CAPACITY = 2 * WARP_SIZE;
    constexpr u32 OWNER_TABLE_CAPACITY = WARP_SIZE;
    constexpr u32 SHARED_BYTES_PER_WARP = sizeof(u32x2) * SURVIVOR_CAPACITY + sizeof(u32) * OWNER_TABLE_CAPACITY;
    constexpr u32 BIG_PUSH_THRESHOLD = 256;
    constexpr u32 BIG_PUSH_CAPACITY = 65536;

    constexpr unsigned TOPK_MAX_QUEUE_SIZE = 8388608;
    constexpr unsigned TOPK_BASE_QUEUE_SIZE = 2097152;
    constexpr unsigned TOPK_MIN_QUEUE_SIZE = 65536;
    constexpr unsigned ADAPT_RATIO = 16;

    constexpr u32 PERSISTENT_WINDOW_MIB = 28;
    constexpr u32 SHARED_MEMORY_CARVEOUT = 30;

    constexpr i32 NO_CUT = INT_MIN;
    constexpr u32 SAMPLES = 16;
    constexpr u32 HUB_CANDIDATES = 4096;
    constexpr u32 LANDMARK_VERTICES = 16;
    constexpr u32 LANDMARK_CANDIDATES = 128;
    constexpr u32 LANDMARK_SAMPLE_SHIFT = 20;
    constexpr u32 HUB_SCORE_CAP = 0x3FFFFFFF;
    constexpr u32 MIN_BOUND_BITS = 4;

    struct HubParameters
    {
        u32 vertexBits;
        u32 vertexMask;
        u32 weightMask;
        u32 boundShift;
        u32 noBound;
        u32 hubDistance;
        const i32* virtualMinKeys;
        const i32* realMinKeys;
    };

    struct BellmanFordPerformance
    {
        unsigned noLevels;
        unsigned* numFrontiers;
        unsigned* numRealFrontiers;
        unsigned* config;
        unsigned* numSkipped;
        unsigned* numRelaxations;
        unsigned* numPathChange;
        unsigned* numDistanceChange;
        unsigned* numSettled;
        unsigned long long* levelTime;
        unsigned long long* lazyCost;
        unsigned long long* cacheCost;
    };

    __host__ BellmanFordPerformance* allocatePerformanceDevice(unsigned n)
    {
        unsigned* d_NumFrontiers;
        unsigned* d_NumRealFrontiers;
        unsigned* d_Config;
        unsigned* d_NumSkipped;
        unsigned* d_NumRelaxations;
        unsigned* d_NumPathChange;
        unsigned* d_NumDistanceChange;
        unsigned* d_NumSettled;
        unsigned long long* d_LevelTime;
        unsigned long long* d_LazyCost;
        unsigned long long* d_CacheCost;
        gpuErrchk(cudaMalloc(&d_NumFrontiers, sizeof(unsigned) * n))
        gpuErrchk(cudaMalloc(&d_NumRealFrontiers, sizeof(unsigned) * n))
        gpuErrchk(cudaMalloc(&d_Config, sizeof(unsigned) * n))
        gpuErrchk(cudaMalloc(&d_NumSkipped, sizeof(unsigned) * n))
        gpuErrchk(cudaMalloc(&d_NumRelaxations, sizeof(unsigned) * n))
        gpuErrchk(cudaMalloc(&d_NumPathChange, sizeof(unsigned) * n))
        gpuErrchk(cudaMalloc(&d_NumDistanceChange, sizeof(unsigned) * n))
        gpuErrchk(cudaMalloc(&d_NumSettled, sizeof(unsigned) * n))
        gpuErrchk(cudaMalloc(&d_LevelTime, sizeof(unsigned long long) * n))
        gpuErrchk(cudaMalloc(&d_LazyCost, sizeof(unsigned long long) * n))
        gpuErrchk(cudaMalloc(&d_CacheCost, sizeof(unsigned long long) * n))

        gpuErrchk(cudaMemset(d_NumRealFrontiers, 0, sizeof(unsigned) * n))
        gpuErrchk(cudaMemset(d_NumSkipped, 0, sizeof(unsigned) * n))
        gpuErrchk(cudaMemset(d_NumRelaxations, 0, sizeof(unsigned) * n))
        gpuErrchk(cudaMemset(d_NumPathChange, 0, sizeof(unsigned) * n))
        gpuErrchk(cudaMemset(d_NumDistanceChange, 0, sizeof(unsigned) * n))
        gpuErrchk(cudaMemset(d_NumSettled, 0, sizeof(unsigned) * n))

        BellmanFordKernels::BellmanFordPerformance performance;
        performance.noLevels = 0;
        performance.numFrontiers = d_NumFrontiers;
        performance.numRealFrontiers = d_NumRealFrontiers;
        performance.config = d_Config;
        performance.numSkipped = d_NumSkipped;
        performance.numRelaxations = d_NumRelaxations;
        performance.numPathChange = d_NumPathChange;
        performance.numDistanceChange = d_NumDistanceChange;
        performance.numSettled = d_NumSettled;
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
        ret.config = new unsigned[ret.noLevels];
        ret.numSkipped = new unsigned[ret.noLevels];
        ret.numRelaxations = new unsigned[ret.noLevels];
        ret.numPathChange = new unsigned[ret.noLevels];
        ret.numDistanceChange = new unsigned[ret.noLevels];
        ret.numSettled = new unsigned[ret.noLevels];
        ret.levelTime = new unsigned long long[ret.noLevels + 1];
        ret.lazyCost = new unsigned long long[ret.noLevels + 1];
        ret.cacheCost = new unsigned long long[ret.noLevels + 1];

        gpuErrchk(cudaMemcpy(ret.numFrontiers, performance.numFrontiers, sizeof(unsigned) * ret.noLevels, cudaMemcpyDeviceToHost))
        gpuErrchk(cudaMemcpy(ret.numRealFrontiers, performance.numRealFrontiers, sizeof(unsigned) * ret.noLevels, cudaMemcpyDeviceToHost))
        gpuErrchk(cudaMemcpy(ret.config, performance.config, sizeof(unsigned) * ret.noLevels, cudaMemcpyDeviceToHost))
        gpuErrchk(cudaMemcpy(ret.numSkipped, performance.numSkipped, sizeof(unsigned) * ret.noLevels, cudaMemcpyDeviceToHost))
        gpuErrchk(cudaMemcpy(ret.numRelaxations, performance.numRelaxations, sizeof(unsigned) * ret.noLevels, cudaMemcpyDeviceToHost))
        gpuErrchk(cudaMemcpy(ret.numPathChange, performance.numPathChange, sizeof(unsigned) * ret.noLevels, cudaMemcpyDeviceToHost))
        gpuErrchk(cudaMemcpy(ret.numDistanceChange, performance.numDistanceChange, sizeof(unsigned) * ret.noLevels, cudaMemcpyDeviceToHost))
        gpuErrchk(cudaMemcpy(ret.numSettled, performance.numSettled, sizeof(unsigned) * ret.noLevels, cudaMemcpyDeviceToHost))
        gpuErrchk(cudaMemcpy(ret.levelTime, performance.levelTime, sizeof(unsigned long long) * (ret.noLevels + 1), cudaMemcpyDeviceToHost))
        gpuErrchk(cudaMemcpy(ret.lazyCost, performance.lazyCost, sizeof(unsigned long long) * (ret.noLevels + 1), cudaMemcpyDeviceToHost))
        gpuErrchk(cudaMemcpy(ret.cacheCost, performance.cacheCost, sizeof(unsigned long long) * (ret.noLevels + 1), cudaMemcpyDeviceToHost))

        gpuErrchk(cudaFree(performance.numFrontiers))
        gpuErrchk(cudaFree(performance.numRealFrontiers))
        gpuErrchk(cudaFree(performance.config))
        gpuErrchk(cudaFree(performance.numSkipped))
        gpuErrchk(cudaFree(performance.numRelaxations))
        gpuErrchk(cudaFree(performance.numPathChange))
        gpuErrchk(cudaFree(performance.numDistanceChange))
        gpuErrchk(cudaFree(performance.numSettled))
        gpuErrchk(cudaFree(performance.levelTime))
        gpuErrchk(cudaFree(performance.lazyCost))
        gpuErrchk(cudaFree(performance.cacheCost))
        
        return ret;
    }

    __host__ void deallocatePerformanceHost(BellmanFordPerformance performance)
    {
        delete[] performance.numFrontiers;
        delete[] performance.numRealFrontiers;
        delete[] performance.config;
        delete[] performance.numSkipped;
        delete[] performance.numRelaxations;
        delete[] performance.numPathChange;
        delete[] performance.numDistanceChange;
        delete[] performance.numSettled;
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
                    #ifdef PROFILING
                    ++relaxedCount;
                    #endif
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
                    #ifdef PROFILING
                    ++relaxedCount;
                    #endif
                    u32x2 nonzero = nonzeros[ptr];
                    unsigned newDistance = distanceU + nonzero.y;
                    unsigned oldDistance = __ldcg(distancesNext + nonzero.x);
                    if (newDistance < oldDistance)
                    {
                        atomicMin(distancesNext + nonzero.x, newDistance);
                    }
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
                    #ifdef PROFILING
                    ++relaxedCount;
                    #endif
                    u32x2 nonzero = nonzeros[ptr];
                    unsigned newDistance = distance + nonzero.y;
                    unsigned oldDistance = __ldcg(distancesNext + nonzero.x);
                    unsigned bound = min(oldDistance, newDistance);
                    unsigned newThreshold = bound > nonzero.y ? bound - nonzero.y : 0;
                    updatedThreshold = newThreshold > updatedThreshold ? newThreshold : updatedThreshold;
                    if (newDistance < oldDistance)
                    {
                        atomicMin(distancesNext + nonzero.x, newDistance);
                    }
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
                    #ifdef PROFILING
                    ++relaxedCount;
                    #endif
                    u32x2 nonzero = nonzeros[ptr];
                    unsigned newDistance = distance + nonzero.y;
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
                    }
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
            if (warp.thread_rank() == 0) atomicAdd(performance->numRealFrontiers + performance->noLevels, noReal);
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
                    #ifdef PROFILING
                    ++relaxedCount;
                    #endif
                    u32x2 nonzero = nonzeros[ptr];
                    unsigned newDistance = distance + nonzero.y;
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
                    }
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
            if (warp.thread_rank() == 0) atomicAdd(performance->numRealFrontiers + performance->noLevels, noReal);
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
                    #ifdef PROFILING
                    ++relaxedCount;
                    #endif
                    u32x2 nonzero = nonzeros[ptr];
                    unsigned newDistance = distance + nonzero.y;
                    unsigned oldDistance = __ldcg(distancesNext + nonzero.x);
                    if (newDistance < oldDistance)
                    {
                    	atomicMin(distancesNext + nonzero.x, newDistance);
                    }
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

                    unsigned start = loadL1bypassL2stream(realPtrs + slot.y);
                    unsigned end = loadL1bypassL2stream(realPtrs + slot.y + 1);
                    unsigned scan = end - start;
                    if (scan)
                    {
                        #ifdef PROFILING
                        ++noReal;
                        #endif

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
            if (warp.thread_rank() == 0) atomicAdd(performance->numRealFrontiers + performance->noLevels, noReal);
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

    __global__ void allToHub(   const unsigned n,
                                const unsigned* const __restrict__ rowPtrs,
                                const u32x2* const __restrict__ edges,
                                unsigned* const R,
                                unsigned* const changed)
    {
        auto grid = this_grid();
        auto warp = coalesced_threads();
        const unsigned noWarps = (gridDim.x * blockDim.x) / WARP_SIZE;
        const unsigned warpID = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;

        unsigned round = 0;
        bool cont = true;
        while (cont)
        {
            if (grid.thread_rank() == 0)
            {
                __stcg(changed + (round + 1) % 3, 0u);
            }
            for (unsigned u = warpID; u < n; u += noWarps)
            {
                const unsigned current = __ldcg(R + u);
                u32 best = current;
                for (unsigned e = rowPtrs[u] + warp.thread_rank(); e < rowPtrs[u + 1]; e += WARP_SIZE)
                {
                    u32x2 edge = edges[e];
                    unsigned targetDistance = __ldcg(R + edge.x);
                    if (targetDistance != UNSIGNED_MAX) best = min(best, targetDistance + edge.y);
                }
                best = reduce(warp, best, less<u32>());
                if (warp.thread_rank() == 0 && best < current && best < UNSIGNED_MAX)
                {
                    __stcg(R + u, best);
                    __stcg(changed + round % 3, 1u);
                }
            }
            grid.sync();
            cont = __ldcg(changed + round % 3) != 0;
            ++round;
        }
    }

    __global__ void setLandmarkDistances(   const unsigned sinkStart,
                                            const unsigned n,
                                            const unsigned source,
                                            const unsigned* const forwardDistances,
                                            const unsigned* const backwardDistances,
                                            unsigned* distances)
    {
        const unsigned threadID = blockIdx.x * blockDim.x + threadIdx.x;
        const unsigned noThreads = gridDim.x * blockDim.x;

        __shared__ u32 sourceToLandmarks[LANDMARK_VERTICES];
        for (unsigned k = threadIdx.x; k < LANDMARK_VERTICES; k += blockDim.x)
        {
            sourceToLandmarks[k] = backwardDistances[static_cast<u64>(source) * LANDMARK_VERTICES + k];
        }
        __syncthreads();

        for (unsigned i = threadID; i < sinkStart; i += noThreads)
        {
            unsigned dist = UNSIGNED_MAX;
            if (i == source) dist = 0;
            else
            {
                for (unsigned k = 0; k < LANDMARK_VERTICES; ++k)
                {
                    unsigned sourceToLandmark = sourceToLandmarks[k];
                    unsigned landmarkToMe = forwardDistances[static_cast<u64>(k) * sinkStart + i];
                    unsigned newDist = sourceToLandmark != UNSIGNED_MAX && landmarkToMe != UNSIGNED_MAX ? sourceToLandmark + landmarkToMe : UNSIGNED_MAX;
                    if (newDist < dist)
                    {
                        dist = newDist;
                    }
                }
            }
            distances[i] = dist;
        }
    }

    __device__ __forceinline__ u32 fnsll(u64 mask, u32 n)
    {
        u32 lo = static_cast<u32>(mask);
        u32 c = __popc(lo);
        return (n <= c) ? __fns(lo, 0, n) : __fns(static_cast<u32>(mask >> 32), 0, n - c) + 32;
    }

    __global__ void psteppingV2Final(   const unsigned noSinkEdges,
                                        const unsigned noWords,
                                        const u32x4* const __restrict__ virtualMeta,
                                        const u32x2* const __restrict__ nonzeros,
                                        const unsigned* const __restrict__ sinkSources,
                                        const u32x2* const __restrict__ sinkEdges,
                                        const unsigned* const __restrict__ realPtrs,
                                        unsigned* const __restrict__ distances,
                                        u32x2* const __restrict__ topkQueue,
                                        unsigned* const __restrict__ frontier,
                                        unsigned* const __restrict__ frontierInitialSize,
                                        unsigned* const __restrict__ frontierNextSize,
                                        u64* const __restrict__ dirtyVertices,
                                        u32x4* const __restrict__ bigPushes,
                                        unsigned* const __restrict__ bigPushCount,
                                        u32* const __restrict__ activeCount,
                                        u32* const __restrict__ frontierCount,
                                        const HubParameters hub,
                                        BellmanFordPerformance* const __restrict__ performance)
    {
        auto warp = coalesced_threads();
        auto grid = this_grid();

        #define threadID (getBlockIdx() * getBlockDim() + getThreadIdx())
        #define noThreads (getGridDim() * getBlockDim())
        #define noWarps (noThreads >> 5)
        #define warpID (threadID >> 5)
        #define laneID (getLaneId())
        #define noWarpsBlock (getBlockDim() >> 5)
        #define warpInBlock (getThreadIdx() >> 5)

        extern __shared__ u32 smem[];
        #define survivors (reinterpret_cast<u32x2*>(smem))
        #define ownerTable (reinterpret_cast<u32*>(survivors + noWarpsBlock * SURVIVOR_CAPACITY))
        #define survivorBuffer (survivors + warpInBlock * SURVIVOR_CAPACITY)
        #define table (ownerTable + warpInBlock * OWNER_TABLE_CAPACITY)
        u32 survivorCount = 0;
        u32 hubDistance = hub.hubDistance;
        
        u32 TOPK_QUEUE_SIZE = TOPK_BASE_QUEUE_SIZE;

        unsigned currQueueSize = loadL1normalL2stream(frontierInitialSize);
        unsigned level = 0;
        u32 ac = 1;
        u32 fc = 1;
        bool cont = currQueueSize != 0;
        while (cont)
        {
            #ifdef PROFILING
            if (threadID == 0)
            {
                performance->levelTime[performance->noLevels] = getTime();
                performance->numFrontiers[performance->noLevels] = currQueueSize;
                ++performance->noLevels;
            }
            unsigned relaxedCount = 0;
            unsigned noReal = 0;
            #endif

            if (TOPK_QUEUE_SIZE <= TOPK_BASE_QUEUE_SIZE)
            {
                TOPK_QUEUE_SIZE = TOPK_MIN_QUEUE_SIZE;
                while (TOPK_QUEUE_SIZE < TOPK_BASE_QUEUE_SIZE && TOPK_QUEUE_SIZE < ac) TOPK_QUEUE_SIZE <<= 1;
                if (TOPK_QUEUE_SIZE == TOPK_BASE_QUEUE_SIZE && ac > ADAPT_RATIO * TOPK_QUEUE_SIZE) TOPK_QUEUE_SIZE <<= 1;
            }
            else
            {
                if (ac > ADAPT_RATIO * TOPK_QUEUE_SIZE && 2u * TOPK_QUEUE_SIZE <= TOPK_MAX_QUEUE_SIZE) TOPK_QUEUE_SIZE <<= 1;
                else if (ac < (TOPK_QUEUE_SIZE >> 1) && (TOPK_QUEUE_SIZE >> 1) >= TOPK_BASE_QUEUE_SIZE) TOPK_QUEUE_SIZE >>= 1;
            }
            
            // Expand
            const bool spread = currQueueSize < noThreads;
            for (unsigned base = spread ? warpID : warpID * WARP_SIZE; base < currQueueSize; base += spread ? currQueueSize : noWarps * WARP_SIZE)
            {
                unsigned j = spread ? base + laneID * noWarps : base + laneID;
                unsigned i = j < currQueueSize ? j : UNSIGNED_MAX;

                unsigned distance;
                u32x4 meta;
                if (i != UNSIGNED_MAX)
                {
                    unsigned virtualID = loadL1normalL2stream(frontier + i);
                    meta = virtualMeta[virtualID];
                    distance = __ldcg(distances + meta.z);

                    if (hubDistance != UNSIGNED_MAX)
                    {
                        i32 minKey = static_cast<i32>(meta.w);
                        if (minKey != NO_CUT && minKey > static_cast<i32>(hubDistance) - static_cast<i32>(distance))
                        {
                            i = UNSIGNED_MAX;
                        };
                    }
                }

                unsigned count = i != UNSIGNED_MAX ? meta.y - meta.x : 0;
                unsigned end = count;

                #pragma unroll
                for (u32 stride = 1; stride < WARP_SIZE; stride <<= 1)
                {
                    u32 from = warp.shfl_up(end, stride);
                    if (laneID >= stride) end += from;
                }
                u32 total = warp.shfl(end, WARP_SIZE - 1);
                u32 start = end - count;

                for (unsigned ws = 0; ws < total; ws += WARP_SIZE)
                {
                    unsigned we = ws + WARP_SIZE;
                    unsigned idx = ws + laneID;
                    bool activeOwner = count != 0 && start < we && end > ws;
                    unsigned slot = start > ws ? start - ws : 0;
                    unsigned slotStarts = activeOwner ? 1u << slot : 0;
                    slotStarts = reduce(warp, slotStarts, bit_or<unsigned>());
                    if (activeOwner) table[slot] = laneID;
                    warp.sync();
                    u32 owner = table[WARP_SIZE - 1 - __clz(slotStarts & (UNSIGNED_MAX >> (WARP_SIZE - 1 - laneID)))]; // inverse
                    unsigned ownerPtr = warp.shfl(meta.x, owner);
                    unsigned ownerStart = warp.shfl(start, owner);
                    unsigned ownerDistance = warp.shfl(distance, owner);
                    bool survived = false;
                    u32 target;
                    u32 newDistance;
                    if (idx < total)
                    {
                        u32x2 nonzero = nonzeros[ownerPtr + idx - ownerStart];
                        u64 packed = (static_cast<u64>(nonzero.y) << 32) | nonzero.x;
                        target = static_cast<u32>(packed) & hub.vertexMask;
                        u32 weight = static_cast<u32>(packed >> hub.vertexBits) & hub.weightMask;
                        u32 bound = static_cast<u32>(packed >> hub.boundShift);
                        newDistance = ownerDistance + weight;
                        if (bound == hub.noBound || hubDistance == UNSIGNED_MAX || newDistance <= hubDistance + bound)
                        {
                            survived = true;
                        }
                    }
                    unsigned mask = warp.ballot(survived);
                    if (survived)
                    {
                        survivorBuffer[survivorCount + __popc(mask & ((1u << laneID) - 1))] = {target, newDistance};
                    }
                    survivorCount += __popc(mask);
                    if (survivorCount >= WARP_SIZE)
                    {
                        warp.sync();
                        #ifdef PROFILING
                        ++relaxedCount;
                        #endif
                        u32x2 update = survivorBuffer[laneID];
                        if (update.y < __ldcg(distances + update.x))
                        {
                            atomicOr(dirtyVertices + (update.x >> 6), (1ull << (update.x & 63)));
                            atomicMin(distances + update.x, update.y);
                        }
                        if (WARP_SIZE + laneID < survivorCount) survivorBuffer[laneID] = survivorBuffer[WARP_SIZE + laneID];
                        survivorCount -= WARP_SIZE;
                        warp.sync();
                    }
                }
            }
            warp.sync();
            if (laneID < survivorCount)
            {
                #ifdef PROFILING
                ++relaxedCount;
                #endif
                u32x2 update = survivorBuffer[laneID];
                if (update.y < __ldcg(distances + update.x))
                {
                    atomicOr(dirtyVertices + (update.x >> 6), (1ull << (update.x & 63)));
                    atomicMin(distances + update.x, update.y);
                }
            }
            survivorCount = 0;

            if (threadID == 0)
            {
                __stcg(frontierNextSize, 0);
                __stcg(bigPushCount, 0);
                __stcg(activeCount, 0);
                __stcg(frontierCount, 0);
            }
            #ifdef PROFILING
            relaxedCount = reduce(warp, relaxedCount, plus<unsigned>());
            if (laneID == 0) atomicAdd(performance->numRelaxations + level, relaxedCount);
            #endif

            grid.sync();

            #ifdef PROFILING
            if (threadID == 0)
            {
                performance->lazyCost[performance->noLevels] = getTime();
            }
            #endif

            // Sweep
            ac = 0;
            fc = 0;
            for (u32 base = warpID; base < noWords; base += noWarps * WARP_SIZE)
            {
                u32 myBase = base + laneID * noWarps;
                u64 word = (myBase < noWords) ? __ldcg(dirtyVertices + myBase) : 0;
                u32 count = __popcll(word);
                u32 end = count;
                #pragma unroll
                for (u32 stride = 1; stride < WARP_SIZE; stride <<= 1)
                {
                    u32 from = warp.shfl_up(end, stride);
                    if (laneID >= stride) end += from;
                }
                u32 start = end - count;
                u32 total = warp.shfl(end, WARP_SIZE - 1);

                u64 newWord = 0;

                for (u32 ws = 0; ws < total; ws += WARP_SIZE)
                {
                    u32 idx = ws + laneID;
                    u32 we = ws + WARP_SIZE;

                    bool activeOwner = count != 0 && start < we && end > ws;
                    unsigned slot = start > ws ? start - ws : 0;
                    unsigned slotStarts = activeOwner ? 1u << slot : 0;
                    slotStarts = reduce(warp, slotStarts, bit_or<unsigned>());
                    if (activeOwner) table[slot] = laneID;
                    warp.sync();
                    u32 owner = table[WARP_SIZE - 1 - __clz(slotStarts & (UNSIGNED_MAX >> (WARP_SIZE - 1 - laneID)))]; // inverse

                    u64 keep = 0;
                    /*
                    u32 owner = 0;
                    bool activeOwner = count != 0 && start < we && end > ws;
                    #pragma unroll
                    for (u32 step = WARP_SIZE >> 1; step > 0; step >>= 1)
                    {
                        if (warp.shfl(end, owner + step - 1) <= idx) owner += step;
                    }
                    */

                    u32 ownerBase = warp.shfl(myBase, owner);
                    u64 ownerWord = warp.shfl(word, owner);
                    u32 ownerStart = warp.shfl(start, owner);

                    if (idx < total)
                    {
                        u32 myBit = idx - ownerStart;
                        u32 setBit = fnsll(ownerWord, myBit + 1);
                        u32 i = ownerBase * 64 + setBit;
                        u32 distance = __ldcg(distances + i);
                        bool keepIt = true;
                        if (hubDistance != UNSIGNED_MAX)
                        {
                            i32 minKey = hub.realMinKeys[i];
                            keepIt = (minKey == NO_CUT || minKey <= static_cast<i32>(hubDistance) - static_cast<i32>(distance));
                        }
                        if (keepIt)
                        {
                            ++ac;
                            keep |= (1ull << setBit);
                            auto coalesced = coalesced_threads();
                            unsigned hashed = hash(i, level);
                            unsigned slotid = (((reduce(coalesced, hashed, bit_xor<unsigned>()) + coalesced.thread_rank())) & (TOPK_QUEUE_SIZE - 1));
                            u32x2 slot = topkQueue[slotid];
                            if (distance < slot.x)
                            {
                                topkQueue[slotid] = {distance, i};
                            }
                        }
                    }
                    #pragma unroll
                    for (u32 stride = 1; stride < WARP_SIZE; stride <<= 1)
                    {
                        u64 otherKeep = warp.shfl_down(keep, stride);
                        u32 otherOwner = warp.shfl_down(owner, stride);
                        if (otherOwner == owner) keep |= otherKeep;
                    }
                    unsigned reducedLane = start > ws ? start - ws : 0;
                    u64 reducedKeep = warp.shfl(keep, reducedLane);
                    if (activeOwner) newWord |= reducedKeep;
                }
                if (word != 0) __stcg(dirtyVertices + myBase, newWord);
            }

            grid.sync();

            // Drain
            for (unsigned i = threadID; i < TOPK_QUEUE_SIZE; i += noThreads)
            {
                u32 firstVirtual = 0;
                u32 count = 0;
                u32x2 slot = topkQueue[i];
                if (slot.y != UNSIGNED_MAX)
                {
                    ++fc;
                    topkQueue[i] = {UNSIGNED_MAX, UNSIGNED_MAX};
                    atomicAnd(dirtyVertices + (slot.y >> 6), ~(1ull << (slot.y & 63)));

                    firstVirtual = loadL1bypassL2stream(realPtrs + slot.y);
                    u32 lastVirtual = loadL1bypassL2stream(realPtrs + slot.y + 1);
                    if (hubDistance != UNSIGNED_MAX)
                    {
                        i32 theta = static_cast<i32>(hubDistance) - static_cast<i32>(slot.x);
                        u32 high = lastVirtual;
                        while (firstVirtual < high)
                        {
                            u32 middle = (firstVirtual + high) / 2;
                            i32 minKey = hub.virtualMinKeys[middle];
                            if (minKey != NO_CUT && minKey > theta)
                            {
                                firstVirtual = middle + 1;
                            }
                            else
                            {
                                high = middle;
                            }
                        }
                    }
                    count = lastVirtual - firstVirtual;
                    #ifdef PROFILING
                    if (count) ++noReal;
                    #endif
                    if (count >= BIG_PUSH_THRESHOLD)
                    {
                        auto coalesced = coalesced_threads();

                        u32 totalBigVirtual = count;
                            for (u32 stride = 1; stride < coalesced.size(); stride <<= 1)
                        {
                            u32 from = coalesced.shfl_up(totalBigVirtual, stride);
                            if (coalesced.thread_rank() >= stride) totalBigVirtual += from;
                        }

                        u32 bigPushBase;
                        u32 bigFrontierBase;
                        if (coalesced.thread_rank() == coalesced.size() - 1)
                        {
                            bigPushBase = atomicAdd(bigPushCount, coalesced.size());
                            bigFrontierBase = atomicAdd(frontierNextSize, totalBigVirtual);
                        }
                        bigPushBase = coalesced.shfl(bigPushBase, coalesced.size() - 1);
                        bigFrontierBase = coalesced.shfl(bigFrontierBase, coalesced.size() - 1);

                        bigPushes[bigPushBase + coalesced.thread_rank()] = {bigFrontierBase + totalBigVirtual - count, firstVirtual, count, 0};
                        count = 0;
                    }
                }

                u32 end = count;
                for (u32 stride = 1; stride < WARP_SIZE; stride <<= 1)
                {
                    u32 from = warp.shfl_up(end, stride);
                    if (laneID >= stride) end += from;
                }
                u32 total = warp.shfl(end, WARP_SIZE - 1);
                u32 start = end - count;

                u32 base;
                if (laneID == WARP_SIZE - 1)
                {
                    base = atomicAdd(frontierNextSize, total);
                }
                base = warp.shfl(base, WARP_SIZE - 1);
                for (u32 ws = 0; ws < total; ws += WARP_SIZE)
                {
                    u32 idx = ws + laneID;
                    unsigned we = ws + WARP_SIZE;

                    bool activeOwner = count != 0 && start < we && end > ws;
                    unsigned slot = start > ws ? start - ws : 0;
                    unsigned slotStarts = activeOwner ? 1u << slot : 0;
                    slotStarts = reduce(warp, slotStarts, bit_or<unsigned>());
                    if (activeOwner) table[slot] = laneID;
                    warp.sync();
                    u32 owner = table[WARP_SIZE - 1 - __clz(slotStarts & (UNSIGNED_MAX >> (WARP_SIZE - 1 - laneID)))]; // inverse
                    /*
                    u32 owner = 0;
                    #pragma unroll
                    for (u32 step = WARP_SIZE >> 1; step > 0; step >>= 1)
                    {
                        if (warp.shfl(end, owner + step - 1) <= idx) owner += step;
                    }
                    */
                    u32 ownerFirstVirtual = warp.shfl(firstVirtual, owner);
                    u32 ownerStart = warp.shfl(start, owner);
                    if (idx < total)
                    {
                        __stcg(frontier + base + idx, ownerFirstVirtual + idx - ownerStart);
                    }
                }
            }
            ac = reduce(warp, ac, plus<u32>());
            fc = reduce(warp, fc, plus<u32>());
            if (laneID == 0)
            {
                atomicAdd(activeCount, ac);
                atomicAdd(frontierCount, fc);
            }
            grid.sync();
            currQueueSize = loadL1normalL2stream(frontierNextSize);
            const u32 noBigPushes = __ldcg(bigPushCount);
            #pragma unroll 8
            for (u32 b = 0; b < noBigPushes; ++b)
            {
                u32x4 big = __ldcg(bigPushes + b);
                for (u32 k = threadID; k < big.z; k += noThreads)
                {
                    __stcg(frontier + big.x + k, big.y + k);
                }
            }
            #ifdef PROFILING
            noReal = reduce(warp, noReal, plus<unsigned>());
            if (laneID == 0) atomicAdd(performance->numRealFrontiers + performance->noLevels, noReal);
            #endif
            ac = __ldcg(activeCount);
            fc = __ldcg(frontierCount);
            unsigned defCount = ac - fc;
            cont = currQueueSize != 0 || defCount != 0;
            grid.sync();
            ++level;
        }

        for (unsigned i = threadID; i < noSinkEdges; i += noThreads)
        {
            unsigned distance = __ldcg(distances + sinkSources[i]);
            if (distance != UNSIGNED_MAX)
            {
                u32x2 edge = sinkEdges[i];
                atomicMin(distances + edge.x, distance + edge.y);
            }
        }
        #ifdef PROFILING
        grid.sync();
        if (threadID == 0)
        {
            performance->levelTime[performance->noLevels] = getTime();
        }
        #endif
    }
    #undef threadID
    #undef noThreads
    #undef noWarps
    #undef warpID
    #undef laneID
    #undef noWarpsBlock
    #undef warpInBlock
    #undef survivors
    #undef pushes
    #undef ownerTable
    #undef survivorBuffer
    #undef pushBuffer
    #undef table

    __global__ void psteppingV2FinalPrefetch(   const unsigned* const __restrict__ nPtr,
                                                const unsigned* const __restrict__ virtualRowPtrs,
                                                const u32x2* const __restrict__ nonzeros,
                                                const unsigned* const __restrict__ virtualToReal,
                                                const unsigned* const __restrict__ realPtrs,
                                                unsigned* const __restrict__ distances,
                                                unsigned* const __restrict__ distancesNext,
                                                u32x2* const __restrict__ topkQueue,
                                                unsigned* const __restrict__ frontier,
                                                unsigned* const __restrict__ frontierInitialSize,
                                                unsigned* const __restrict__ frontierNextSize)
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
            unsigned noIters = (currQueueSize + PREFETCH_RANGE - 1) / PREFETCH_RANGE;
            for (unsigned i = warpID; i < noIters; i += noWarps)
            {
                unsigned myFetch = i * PREFETCH_RANGE + laneID;
                unsigned myDistance;
                unsigned myS;
                unsigned myE;
                if (laneID < PREFETCH_RANGE && myFetch < currQueueSize)
                {
                    unsigned virtualID = loadL1normalL2stream(frontier + myFetch);
                    unsigned realID = loadL1normalL2stream(virtualToReal + virtualID);
                    myDistance = __ldcg(distancesNext + realID);

                    myS = loadL1normalL2stream(virtualRowPtrs + virtualID);
                    myE = loadL1normalL2stream(virtualRowPtrs + virtualID + 1);
                    #pragma unroll 8
                    for (unsigned r = myS; r < myE; r += 16)
                    {
                        prefetchL1(nonzeros + r);
                    }
                }
                myFetch -= laneID;
                for (unsigned iter = 0; iter < PREFETCH_RANGE && myFetch + iter < currQueueSize; ++iter)
                {
                    unsigned distance = warp.shfl(myDistance, iter);
                    unsigned s = warp.shfl(myS, iter);
                    unsigned e = warp.shfl(myE, iter);
                    for (unsigned ptr = s + laneID; ptr < e; ptr += virtualWarpSize)
                    {
                        u32x2 nonzero = nonzeros[ptr];
                        unsigned newDistance = distance + nonzero.y;
                        unsigned oldDistance = __ldcg(distancesNext + nonzero.x);
                        if (newDistance < oldDistance)
                        {
                            atomicMin(distancesNext + nonzero.x, newDistance);
                        }
                    }
                }
            }
            if (threadID == 0)
            {
                __stcg(frontierNextSize, 0);
            }

            grid.sync();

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
            grid.sync();
            ++level;
        }
    }

    __global__ void psteppingV2Parent(  const unsigned* const __restrict__ nPtr,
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
                                        unsigned* const __restrict__ parents,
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
        bool first = false;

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
            unsigned noPathChange = 0;
            unsigned noDistanceChange = 0;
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
                    #ifdef PROFILING
                    ++relaxedCount;
                    #endif
                    u32x2 nonzero = nonzeros[ptr];
                    unsigned newDistance = distance + nonzero.y;
                    unsigned oldDistance = __ldcg(distancesNext + nonzero.x);
                    if (newDistance < oldDistance)
                    {
                    	atomicMin(distancesNext + nonzero.x, newDistance);
                        #ifdef PROFILING
                        unsigned oldParent = parents[nonzero.x];
                        #endif
                        parents[nonzero.x] = realID;
                        #ifdef PROFILING
                        if (oldParent != realID)
                        {
                            ++noPathChange;
                        }
                        else
                        {
                            ++noDistanceChange;
                        }
                        #endif
                    }
                }
            }
            if (threadID == 0)
            {
                __stcg(frontierNextSize, 0);
            }
            #ifdef PROFILING
            relaxedCount = reduce(warp, relaxedCount, plus<unsigned>());
            noPathChange = reduce(warp, noPathChange, plus<unsigned>());
            noDistanceChange = reduce(warp, noDistanceChange, plus<unsigned>());
            if (warp.thread_rank() == 0)
            {
                atomicAdd(performance->numRelaxations + level, relaxedCount);
                atomicAdd(performance->numPathChange + level, noPathChange);
                atomicAdd(performance->numDistanceChange + level, noDistanceChange);

            }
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

            retry:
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

                    unsigned parent = parents[slot.y];
                    unsigned parentDistanceCurr = loadL1bypassL2stream(distances + parent);
                    unsigned parentDistanceNext = __ldcg(distancesNext + parent);

                    if (first || parentDistanceCurr == parentDistanceNext)
                    {
                        storeL1bypassL2stream(distances + slot.y, slot.x);

                        unsigned start = loadL1bypassL2stream(realPtrs + slot.y);
                        unsigned end = loadL1bypassL2stream(realPtrs + slot.y + 1);
                        unsigned scan = end - start;
                        if (scan)
                        {
                            #ifdef PROFILING
                            ++noReal;
                            #endif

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
            currQueueSize = loadL1normalL2stream(frontierNextSize);
            if (currQueueSize == 0)
            {
                if (first == false)
                {
                    first = true;
                    goto retry;
                }
            }
            else
            {
                first = false;
            }
            #ifdef PROFILING
            noReal = reduce(warp, noReal, plus<unsigned>());
            if (warp.thread_rank() == 0) atomicAdd(performance->numRealFrontiers + performance->noLevels, noReal);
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

    __global__ void pDeltastepping( const unsigned* const __restrict__ nPtr,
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
                                    unsigned* const __restrict__ deltaPtr,
                                    unsigned* const __restrict__ settled,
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
        unsigned delta = 0;

        unsigned currQueueSize = loadL1normalL2stream(frontierInitialSize);
        unsigned level = 0;
        while (currQueueSize != 0)
        {
            #ifdef PROFILING
            unsigned noReal;
            unsigned relaxedCount = 0;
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
                        #ifdef PROFILING
                        ++relaxedCount;
                        #endif
                        u32x2 nonzero = nonzeros[ptr];
                        unsigned newDistance = distance + nonzero.y;
                        unsigned oldDistance = __ldcg(distancesNext + nonzero.x);
                        if (newDistance < oldDistance)
                        {
                            atomicMin(distancesNext + nonzero.x, newDistance);
                        }
                    }
                }

                if (threadID == 0)
                {
                    __stcg(frontierNextSize, 0);
                }

                grid.sync();

                #ifdef PROFILING
                if (threadID == 0)
                {
                    performance->lazyCost[performance->noLevels] = getTime();
                }
                #endif

                #ifdef PROFILING
                noReal = 0;
                #endif
                for (unsigned i = threadID; i < n; i += noThreads)
                {
                    unsigned word = settled[i >> 5];

                    unsigned distanceCurr = loadL1bypassL2stream(distances + i);
                    unsigned distanceNext = __ldcg(distancesNext + i);
                    if (distanceCurr != distanceNext && distanceNext <= delta)
                    {
                        word |= (1u << laneID);

                        storeL1bypassL2stream(distances + i, distanceNext);

                        unsigned start = loadL1bypassL2stream(realPtrs + i);
                        unsigned end = loadL1bypassL2stream(realPtrs + i + 1);
                        unsigned scan = end - start;
                        if (scan)
                        {
                            #ifdef PROFILING
                            ++noReal;
                            #endif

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
                    auto coalesced = coalesced_threads();
                    word = reduce(coalesced, word, bit_or<unsigned>());
                    if (warp.thread_rank() == 0)
                    {
                        settled[i >> 5] = word;
                    }
                }

                grid.sync();

                currQueueSize = *frontierNextSize;
                #ifdef PROFILING
                if (currQueueSize != 0)
                {
                    noReal = reduce(warp, noReal, plus<unsigned>());
                    if (warp.thread_rank() == 0) atomicAdd(performance->numRealFrontiers + performance->noLevels, noReal);
                }
                #endif

                grid.sync();
            }

            if (threadID == 0)
            {
                __stcg(frontierNextSize, 0);
                __stcg(deltaPtr, 0);
            }

            grid.sync();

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

            delta = 0;
            for (unsigned i = threadID; i < MAX_QUEUE_SIZE; i += noThreads)
            {
                u32x2 slot = topkQueue[i];
                if (slot.y != UNSIGNED_MAX)
                {
                    topkQueue[i] = {UNSIGNED_MAX, UNSIGNED_MAX};
                    delta = slot.x > delta ? slot.x : delta;
                }
            }
            delta = reduce(warp, delta, greater<unsigned>());
            if (warp.thread_rank() == 0) atomicMax(deltaPtr, delta);

            grid.sync();

            delta = *deltaPtr;

            #ifdef PROFILING
            noReal = 0;
            #endif
            for (unsigned i = threadID; i < n; i += noThreads)
            {
                unsigned word = settled[i >> 5];

                unsigned distanceCurr = loadL1bypassL2stream(distances + i);
                unsigned distanceNext = __ldcg(distancesNext + i);
                if (distanceCurr != distanceNext && distanceNext <= delta)
                {
                    word |= (1u << laneID);

                    storeL1bypassL2stream(distances + i, distanceNext);

                    unsigned start = loadL1bypassL2stream(realPtrs + i);
                    unsigned end = loadL1bypassL2stream(realPtrs + i + 1);
                    unsigned scan = end - start;
                    if (scan)
                    {
                        #ifdef PROFILING
                        ++noReal;
                        #endif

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
                auto coalesced = coalesced_threads();
                word = reduce(coalesced, word, bit_or<unsigned>());
                if (warp.thread_rank() == 0)
                {
                    settled[i >> 5] = word;
                }
            }
            grid.sync();
            currQueueSize = loadL1normalL2stream(frontierNextSize);
            #ifdef PROFILING
            if (currQueueSize != 0)
            {
                noReal = reduce(warp, noReal, plus<unsigned>());
                if (warp.thread_rank() == 0) atomicAdd(performance->numRealFrontiers + performance->noLevels, noReal);
            }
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

    __global__ void psteppingV2Switching(   const unsigned* const __restrict__ nPtr,
                                            const unsigned* const __restrict__ virtualRowPtrs,
                                            const u32x2* const __restrict__ nonzeros,
                                            const unsigned* const __restrict__ virtualToReal,
                                            const unsigned* const __restrict__ realPtrs,
                                            const unsigned* const __restrict__ cscColPtrs,
                                            const u32x2* const __restrict__ cscNonzeros,
                                            unsigned* const __restrict__ distances,
                                            unsigned* const __restrict__ distancesNext,
                                            u32x2* const __restrict__ topkQueue,
                                            unsigned* const __restrict__ frontier,
                                            unsigned* const __restrict__ frontierInitialSize,
                                            unsigned* const __restrict__ frontierNextSize,
                                            unsigned* const __restrict__ deltaPtr,
                                            unsigned* const __restrict__ noSettledPtr,
                                            unsigned* const __restrict__ pullCont,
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
        unsigned delta = UNSIGNED_MAX;
        unsigned settleBoundary = 0;
        bool locked = false;
        bool first = false;
        bool PULL = false;
        u8 changed = 0;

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
            if (!PULL)
            {
                for (unsigned i = warpID; i < currQueueSize; i += noWarps)
                {
                    unsigned virtualID = loadL1normalL2stream(frontier + i);
                    unsigned realID = loadL1normalL2stream(virtualToReal + virtualID);
                    unsigned distance = __ldcg(distancesNext + realID);

                    unsigned s = loadL1normalL2stream(virtualRowPtrs + virtualID);
                    unsigned e = loadL1normalL2stream(virtualRowPtrs + virtualID + 1);
                    
                    for (unsigned ptr = s + laneID; ptr < e; ptr += virtualWarpSize)
                    {
                        #ifdef PROFILING
                        ++relaxedCount;
                        #endif
                        u32x2 nonzero = nonzeros[ptr];
                        unsigned newDistance = distance + nonzero.y;
                        unsigned oldDistance = __ldcg(distancesNext + nonzero.x);
                        if (newDistance < oldDistance)
                        {
                            atomicMin(distancesNext + nonzero.x, newDistance);
                        }
                    }
                }
            }
            else
            {
                changed = 0;
                for (unsigned i = threadID; i < currQueueSize; i += noThreads)
                {
                    unsigned realID = loadL1normalL2stream(frontier + i);
                    unsigned distance = __ldcg(distancesNext + realID);

                    unsigned s = loadL1normalL2stream(cscColPtrs + realID);
                    unsigned e = loadL1normalL2stream(cscColPtrs + realID + 1);
                    
                    unsigned updatedDistance = distance;
                    for (unsigned ptr = s; ptr < e; ++ptr)
                    {
                        #ifdef PROFILING
                        ++relaxedCount;
                        #endif
                        u32x2 nonzero = cscNonzeros[ptr];
                        unsigned newDistance = __ldcg(distancesNext + nonzero.x);
                        if (newDistance != UNSIGNED_MAX)
                        {
                            newDistance += nonzero.y;
                            if (newDistance < updatedDistance)
                            {
                                updatedDistance = newDistance;
                            }
                        }
                    }
                    if (updatedDistance != distance)
                    {
                        __stcg(distancesNext + realID, updatedDistance);
                        changed = 1;
                    }
                }
                changed = reduce(warp, changed, bit_or<u8>());
                if (warp.thread_rank() == 0) atomicOr(pullCont, changed);
                
            }
            if (threadID == 0)
            {
                if (!PULL) __stcg(frontierNextSize, 0);
                __stcg(deltaPtr, 0);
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
            unsigned noSettled = 0;

            if (!PULL)
            {
                restart:
                if (threadID == 0)
                {
                    __stcg(noSettledPtr, 0);
                }
                grid.sync();
                noSettled = 0;
                for (unsigned i = threadID; i < n; i += noThreads)
                {
                    unsigned distanceCurr = loadL1bypassL2stream(distances + i);
                    unsigned distanceNext = __ldcg(distancesNext + i);
                    if (distanceCurr != distanceNext && distanceNext <= delta)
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
                    if (distanceNext <= settleBoundary)
                    {
                        ++noSettled;
                    }
                }

                noSettled = reduce(warp, noSettled, plus<unsigned>());
                if (warp.thread_rank() == 0)
                {
                    atomicAdd(noSettledPtr, noSettled);
                }

                grid.sync();

                noSettled = *noSettledPtr;

                if (noSettled > n * 0.8f)
                {
                    PULL = true;
                    first = true;
                }
            }

            if (!PULL)
            {
                #ifdef PROFILING
                config = 0;
                #endif

                unsigned sum = 0;
                for (unsigned i = threadID; i < MAX_QUEUE_SIZE; i += noThreads)
                {
                    u32x2 slot = topkQueue[i];
                    if (slot.y != UNSIGNED_MAX)
                    {
                        sum += slot.x;
                        topkQueue[i] = {UNSIGNED_MAX, UNSIGNED_MAX};
                        storeL1bypassL2stream(distances + slot.y, slot.x);

                        unsigned start = loadL1bypassL2stream(realPtrs + slot.y);
                        unsigned end = loadL1bypassL2stream(realPtrs + slot.y + 1);
                        unsigned scan = end - start;
                        if (scan) // sink issue
                        {
                            #ifdef PROFILING
                            ++noReal;
                            #endif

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
                if (!locked)
                {
                    sum = reduce(warp, sum, plus<unsigned>());
                    if (warp.thread_rank() == 0) atomicAdd(deltaPtr, sum);
                    grid.sync();
                    delta = ((*deltaPtr) / MAX_QUEUE_SIZE);
                    locked = true;
                }
            }
            else
            {
                #ifdef PROFILING
                config = 2;
                #endif

                changed = *pullCont;
                if (changed)
                {
                    
                }
                else if (first)
                {
                    for (unsigned i = threadID; i < n; i += noThreads)
                    {
                        unsigned distanceNext = __ldcg(distancesNext + i);
                        if (distanceNext > settleBoundary)
                        {
                            #ifdef PROFILING
                            ++noReal;
                            #endif

                            auto coalesced = coalesced_threads();
                            unsigned base = 0;
                            if (coalesced.thread_rank() == coalesced.size() - 1)
                            {
                                base = atomicAdd(frontierNextSize, coalesced.size());
                            }
                            base = coalesced.shfl(base, coalesced.size() - 1);
                            __stcg(frontier + base + coalesced.thread_rank(), i);
                        }
                    }
                }
                else
                {
                    if (threadID == 0) __stcg(frontierNextSize, 0);
                    for (unsigned i = threadID; i < n; i += noThreads)
                    {
                        unsigned distanceNext = __ldcg(distancesNext + i);
                        if (distanceNext > settleBoundary)
                        {
                            storeL1bypassL2stream(distances + i, distanceNext);
                        }
                    }
                }
            }

            grid.sync();
            if (threadID == 0) __stcg(pullCont, 0);
            currQueueSize = loadL1normalL2stream(frontierNextSize);
            if (!PULL && currQueueSize == 0)
            {
                if (first == true)
                {
                    break;
                }
                first = true;
                settleBoundary = delta;
                delta = UNSIGNED_MAX;
                locked = false;
                goto restart;
            }
            else
            {
                first = false;
            }
            #ifdef PROFILING
            noReal = reduce(warp, noReal, plus<unsigned>());
            if (threadID == 0)
            {
                performance->numSettled[performance->noLevels - 1] = noSettled;
            }
            if (warp.thread_rank() == 0)
            {
                atomicAdd(performance->numRealFrontiers + performance->noLevels, noReal);
            }
            if (threadID == 0) performance->config[performance->noLevels] = config;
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

    __global__ void psteppingV2QueueSizeAdjustment( const unsigned* const __restrict__ nPtr,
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
                                                    unsigned* const __restrict__ activeSizePtr,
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
        unsigned maxQueueSizeDyn = UNSIGNED_MAX;
        if (threadID == 0) performance->config[0] = 2;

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
                    #ifdef PROFILING
                    ++relaxedCount;
                    #endif
                    u32x2 nonzero = nonzeros[ptr];
                    unsigned newDistance = distance + nonzero.y;
                    unsigned oldDistance = __ldcg(distancesNext + nonzero.x);
                    if (newDistance < oldDistance)
                    {
                    	atomicMin(distancesNext + nonzero.x, newDistance);
                    }
                }
            }
            if (threadID == 0)
            {
                __stcg(activeSizePtr, 0);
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

            unsigned activeSize = 0;
            if (maxQueueSizeDyn != UNSIGNED_MAX)
            {
                #ifdef PROFILING
                config = 0;
                #endif

                for (unsigned i = threadID; i < n; i += noThreads)
                {
                    unsigned distanceCurr = loadL1bypassL2stream(distances + i);
                    unsigned distanceNext = __ldcg(distancesNext + i);
                    if (distanceCurr != distanceNext)
                    {
                        ++activeSize;
                        auto coalesced = coalesced_threads();
                        unsigned hashed = hash(i, level);
                        unsigned slotid = (((reduce(coalesced, hashed, bit_xor<unsigned>()) + coalesced.thread_rank())) % maxQueueSizeDyn);
                        u32x2 slot = topkQueue[slotid];
                        if (distanceNext < slot.x)
                        {
                            topkQueue[slotid] = {distanceNext, i};
                        }
                    }
                }

                grid.sync();

                for (unsigned i = threadID; i < maxQueueSizeDyn; i += noThreads)
                {
                    u32x2 slot = topkQueue[i];
                    if (slot.y != UNSIGNED_MAX)
                    {
                        topkQueue[i] = {UNSIGNED_MAX, UNSIGNED_MAX};
                        storeL1bypassL2stream(distances + slot.y, slot.x);

                        unsigned start = loadL1bypassL2stream(realPtrs + slot.y);
                        unsigned end = loadL1bypassL2stream(realPtrs + slot.y + 1);
                        unsigned scan = end - start;
                        if (scan)
                        {
                            #ifdef PROFILING
                            ++noReal;
                            #endif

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
                        ++activeSize;

                        storeL1bypassL2stream(distances + i, distanceNext);

                        unsigned start = loadL1bypassL2stream(realPtrs + i);
                        unsigned end = loadL1bypassL2stream(realPtrs + i + 1);
                        unsigned scan = end - start;
                        if (scan)
                        {
                            #ifdef PROFILING
                            ++noReal;
                            #endif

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

            activeSize = reduce(warp, activeSize, plus<unsigned>());
            if (warp.thread_rank() == 0)
            {
                atomicAdd(activeSizePtr, activeSize);
            }

            grid.sync();

            activeSize = *activeSizePtr;
            if (activeSize < MAX_QUEUE_SIZE)
            {
                maxQueueSizeDyn = UNSIGNED_MAX;
            }
            else
            {
                maxQueueSizeDyn = MAX_QUEUE_SIZE;
                unsigned newQueueSize = activeSize / MAX_FACTOR;
                maxQueueSizeDyn = newQueueSize > maxQueueSizeDyn ? newQueueSize : maxQueueSizeDyn;
                maxQueueSizeDyn = maxQueueSizeDyn > ALLOCATION_SIZE ? ALLOCATION_SIZE : maxQueueSizeDyn;
            }
            grid.sync();
            currQueueSize = loadL1normalL2stream(frontierNextSize);
            #ifdef PROFILING
            noReal = reduce(warp, noReal, plus<unsigned>());
            if (warp.thread_rank() == 0) atomicAdd(performance->numRealFrontiers + performance->noLevels, noReal);
            if (threadID == 0) performance->config[performance->noLevels] = config;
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
                    #ifdef PROFILING
                    ++relaxedCount;
                    #endif
                    u32x2 nonzero = nonzeros[ptr];
                    unsigned newDistance = distanceU + nonzero.y;
                    unsigned oldDistance = distances[nonzero.x];
                    if (newDistance < oldDistance)
                    {
                        atomicMin(distancesNext + nonzero.x, newDistance);
                    }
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
                    #ifdef PROFILING
                    ++relaxedCount;
                    #endif
                    u32x2 nonzero = nonzeros[ptr]; // TEST: 5% - NORMAL: 8%
                    unsigned newDistance = distanceU + nonzero.y;
                    unsigned oldDistance = distances[nonzero.x]; // TEST: 8%
                    if (newDistance < oldDistance)
                    {
                        atomicMin(distancesNext + nonzero.x, newDistance);
                    }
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
                    #ifdef PROFILING
                    ++relaxedCount;
                    #endif
                    u32x2 nonzero = nonzeros[ptr]; // TEST: 16% - NORMAL: 30%
                    unsigned newDistance = distanceU + nonzero.y;
                    unsigned oldDistance = __ldcg(distancesNext + nonzero.x); // TEST: 25%
                    if (newDistance < oldDistance)
                    {
                        atomicMin(distancesNext + nonzero.x, newDistance);
                    }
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
