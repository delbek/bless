#pragma once

#include "Common.cuh"

namespace BellmanFordKernels
{
    struct BellmanFordPerformance
    {
        unsigned noLevels;
        unsigned* bigFrontiers;
        unsigned* smallFrontiers;
        unsigned long long* lazyCost;
        unsigned long long* levelTime;
    };
    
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
                performance->bigFrontiers[performance->noLevels] = currQueueSize;
                ++performance->noLevels;
            }
            for (unsigned i = warpID; i < currQueueSize; i += noWarps) // virtual warp size could be little lower than average degree (tested it does not work now)
            {
                unsigned u = frontier[i];
                unsigned distanceU = __ldcg(distancesNext + u); // distancesNext[u] or __ldcg(distancesNext + u)? Inside or outside the loop below?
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
                                                            const unsigned* const __restrict__ cols,
                                                            const unsigned* const __restrict__ vals,
                                                            const unsigned* const __restrict__ virtualToReal,
                                                            const unsigned* const __restrict__ realPtrs,
                                                            unsigned* const __restrict__ distances,
                                                            unsigned* const __restrict__ distancesNext,
                                                            unsigned* const __restrict__ frontierBig,
                                                            unsigned* const __restrict__ frontierSmall,
                                                            unsigned* const __restrict__ frontierInitialSize,
                                                            unsigned* const __restrict__ frontierBigNextSize,
                                                            unsigned* const __restrict__ frontierSmallNextSize,
                                                            unsigned* const __restrict__ dirtyVertices,
                                                            BellmanFordPerformance* const __restrict__ performance)
    {
        auto grid = this_grid();
        const unsigned threadID = blockIdx.x * blockDim.x + threadIdx.x;
        const unsigned noThreads = gridDim.x * blockDim.x;

        const unsigned virtualBigWarpSize = WARP_SIZE;
        const unsigned noBigWarps = noThreads / virtualBigWarpSize;
        const unsigned bigWarpID = threadID / virtualBigWarpSize;
        const unsigned bigLaneID = threadID % virtualBigWarpSize;

        const unsigned virtualSmallWarpSize = 8;
        const unsigned noSmallWarps = noThreads / virtualSmallWarpSize;
        const unsigned smallWarpID = threadID / virtualSmallWarpSize;
        const unsigned smallLaneID = threadID % virtualSmallWarpSize;

        unsigned n = *nPtr;

        unsigned currBigQueueSize = *frontierInitialSize;
        unsigned currSmallQueueSize = 0;
        while (currBigQueueSize != 0 || currSmallQueueSize != 0)
        {
            if (threadID == 0)
            {
                performance->levelTime[performance->noLevels] = getTime();
                performance->bigFrontiers[performance->noLevels] = currBigQueueSize;
                performance->smallFrontiers[performance->noLevels] = currSmallQueueSize;
                ++performance->noLevels;
            }
            for (unsigned i = bigWarpID; i < currBigQueueSize; i += noBigWarps)
            {
                unsigned uVirtual = frontierBig[i];
                unsigned uReal = virtualToReal[uVirtual];
                unsigned distanceU = __ldcg(distancesNext + uReal);
                unsigned s = virtualRowPtrs[uVirtual];
                unsigned e = virtualRowPtrs[uVirtual + 1];
                for (unsigned ptr = s + bigLaneID; ptr < e; ptr += virtualBigWarpSize) // tail divergence could be significant
                {
                    unsigned v = cols[ptr];
                    unsigned newDistance = distanceU + vals[ptr];
                    unsigned currentDistance = __ldcg(distancesNext + v);
                    if (newDistance < currentDistance)
                    {
                        atomicMin(distancesNext + v, newDistance);
                        unsigned word = v >> 5;
                        unsigned bit = v & 31;                        
                        atomicOr(dirtyVertices + word, (1u << bit)); // test the performance without dirty
                    }
                }
            }
            for (unsigned i = smallWarpID; i < currSmallQueueSize; i += noSmallWarps)
            {
                unsigned uVirtual = frontierSmall[i];
                unsigned uReal = virtualToReal[uVirtual];
                unsigned distanceU = __ldcg(distancesNext + uReal);
                unsigned s = virtualRowPtrs[uVirtual];
                unsigned e = virtualRowPtrs[uVirtual + 1];
                for (unsigned ptr = s + smallLaneID; ptr < e; ptr += virtualSmallWarpSize) // tail divergence could be significant
                {
                    unsigned v = cols[ptr];
                    unsigned newDistance = distanceU + vals[ptr];
                    unsigned currentDistance = __ldcg(distancesNext + v);
                    if (newDistance < currentDistance)
                    {
                        atomicMin(distancesNext + v, newDistance);
                        unsigned word = v >> 5;
                        unsigned bit = v & 31;                        
                        atomicOr(dirtyVertices + word, (1u << bit)); // test the performance without dirty
                    }
                }
            }
            if (threadID == 0)
            {
                *frontierBigNextSize = 0;
                *frontierSmallNextSize = 0;
            }
            grid.sync();
            if (threadID == 0)
            {
                performance->lazyCost[performance->noLevels] = getTime();
            }
            for (unsigned i = threadID; i < n; i += noThreads) // very expensive for graphs with high levels
            {
                unsigned word = i >> 5;
                unsigned bit = i & 31; 
                u8 dirty = ((__ldcg(dirtyVertices + word) >> bit) & 1);
                if (dirty) // problem when threads diverge significantly
                {
                    //unsigned distanceNext = __ldcg(distancesNext + i);
                    //distances[i] = distanceNext;

                    unsigned start = realPtrs[i];
                    unsigned end = realPtrs[i + 1];
                    unsigned scan = end - start;
                    if (scan)
                    {
                        auto coalesced = coalesced_threads();

                        unsigned bigScan = scan - 1;
                        unsigned smallScan = scan - bigScan;

                        for (unsigned stride = 1; stride < coalesced.size(); stride <<= 1)
                        {
                            unsigned fromBig = coalesced.shfl_up(bigScan, stride);
                            unsigned fromSmall = coalesced.shfl_up(smallScan, stride);
                            if (coalesced.thread_rank() >= stride)
                            {
                                bigScan += fromBig;
                                smallScan += fromSmall;
                            }
                        }
                        
                        unsigned baseBig = 0;
                        unsigned baseSmall = 0;
                        if (coalesced.thread_rank() == coalesced.size() - 1)
                        {
                            if (bigScan) baseBig = atomicAdd(frontierBigNextSize, bigScan);
                            if (smallScan) baseSmall = atomicAdd(frontierSmallNextSize, smallScan);
                        }
                        baseBig = coalesced.shfl(baseBig, coalesced.size() - 1);
                        baseSmall = coalesced.shfl(baseSmall, coalesced.size() - 1);
                        
                        for (unsigned i = 0; i < (scan - 1); ++i)
                        {
                            frontierBig[baseBig + --bigScan] = start + i;
                        }
                        if (smallScan)
                        {
                            frontierSmall[baseSmall + --smallScan] = (end - 1);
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
            currBigQueueSize = *frontierBigNextSize;
            currSmallQueueSize = *frontierSmallNextSize;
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
                performance->bigFrontiers[performance->noLevels] = currQueueSize;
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
