#pragma once

#include "Common.cuh"

namespace BellmanFordKernels
{
    struct BellmanFordPerformance
    {
        unsigned noLevels = 0;
        unsigned noFrontiers = 0;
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
                performance->noFrontiers += currQueueSize;
                ++performance->noLevels;
            }
            for (unsigned i = warpID; i < currQueueSize; i += noWarps) // virtual warp size could be little lower than average degree (tested it does not work now)
            {
                unsigned u = frontier[i];
                unsigned distanceU = distances[u]; // distancesNext[u] or __ldcg(distancesNext + u)? Inside or outside the loop below?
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
    }

    __global__ void integerBellmanFordFilteredLazyVirtual(  const unsigned* const __restrict__ nPtr,
                                                            const unsigned* const __restrict__ virtualRowPtrs,
                                                            const unsigned* const __restrict__ cols,
                                                            const unsigned* const __restrict__ vals,
                                                            const unsigned* const __restrict__ virtualToReal,
                                                            const unsigned* const __restrict__ realPtrs,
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

        unsigned currQueueSize = *frontierInitialSize;
        while (currQueueSize != 0)
        {
            if (threadID == 0)
            {
                performance->noFrontiers += currQueueSize;
                ++performance->noLevels;
            }
            for (unsigned i = warpID; i < currQueueSize; i += noWarps) // virtual warp size could be little lower than average degree (tested it does not work now)
            {
                unsigned uVirtual = frontier[i];
                unsigned uReal = virtualToReal[uVirtual];
                unsigned distanceU = distances[uReal]; // distancesNext[u] or __ldcg(distancesNext + u)? Inside or outside the loop below?
                unsigned s = virtualRowPtrs[uVirtual];
                unsigned e = virtualRowPtrs[uVirtual + 1];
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
                    
                    for (unsigned virtualVertex = start; virtualVertex < end; ++virtualVertex)
                    {
                        frontier[base + --scan] = virtualVertex;
                    }

                    // 3 - 7 - 9
                    // 8 - 5 - 4
                    // 0 - 8 - 13 - 17
                    // 

                    /*
                    unsigned base = atomicAdd(frontierNextSize, end - start);
                    auto coalesced = coalesced_threads();
                    for (unsigned lid = 0; lid < coalesced.size(); ++lid)
                    {
                        unsigned currStart = coalesced.shfl(start, lid);
                        unsigned currEnd = coalesced.shfl(end, lid);
                        unsigned currBase = coalesced.shfl(base, lid);
                        for (unsigned vid = currStart + coalesced.thread_rank(); vid < currEnd; vid += coalesced.size())
                        {
                            frontier[currBase + (vid - currStart)] = vid;
                        }
                    }
                    */
                }
            }
            grid.sync();
            currQueueSize = *frontierNextSize;
        }
    }

    __global__ void integerBellmanFordFiltered( const unsigned* const __restrict__ rowPtrs,
                                                const unsigned* const __restrict__ cols,
                                                const unsigned* const __restrict__ vals,
                                                unsigned long long* const __restrict__ distances,
                                                unsigned* __restrict__ frontier,
                                                unsigned* __restrict__ frontierNext,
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

        unsigned currQueueSize = 1;
        unsigned iter = 0;
        while (currQueueSize != 0)
        {
            if (threadID == 0)
            {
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
    }
};
