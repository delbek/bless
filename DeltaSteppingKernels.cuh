#pragma once

#include "Common.cuh"

namespace DeltaSteppingKernels
{
    struct DeltaSteppingPerformance
    {
        unsigned noLevels = 0;
        unsigned noFrontiers = 0;
    };

    __global__ void nearFar(const unsigned* const __restrict__ nPtr,
                            const unsigned* const __restrict__ rowPtrs,
                            const unsigned* const __restrict__ cols,
                            const unsigned* const __restrict__ vals,
                            const unsigned* const __restrict__ offsets,
                            const unsigned* const __restrict__ deltaPtr,
                            unsigned* const __restrict__ distances,
                            unsigned* const __restrict__ distancesNext,
                            unsigned* const __restrict__ far,
                            unsigned* const __restrict__ near,
                            unsigned* const __restrict__ contPtr,
                            unsigned* const __restrict__ frontier,
                            unsigned* const __restrict__ frontierNextSize,
                            DeltaSteppingPerformance* const __restrict__ performance)
    {
        auto grid = this_grid();
        const unsigned threadID = blockIdx.x * blockDim.x + threadIdx.x;
        const unsigned noThreads = gridDim.x * blockDim.x;

        const unsigned virtualWarpSize = WARP_SIZE;
        const unsigned noWarps = noThreads / virtualWarpSize;
        const unsigned warpID = threadID / virtualWarpSize;
        const unsigned laneID = threadID % virtualWarpSize;

        unsigned n = *nPtr;

        unsigned delta = *deltaPtr;
        unsigned currDelta = delta;
        unsigned cont = 1;

        unsigned nearQueueSize = 1;
        while (cont)
        {
            unsigned levelPeakSize = 0;

            // near drain
            while (nearQueueSize != 0)
            {
                if (nearQueueSize > levelPeakSize)
                {
                    levelPeakSize = nearQueueSize;
                }
                if (threadID == 0)
                {
                    ++performance->noLevels;
                    performance->noFrontiers += nearQueueSize;
                }
                for (unsigned i = warpID; i < nearQueueSize; i += noWarps)
                {
                    unsigned u = frontier[i];
                    unsigned distanceU = distances[u];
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
                    unsigned idx = i >> 5;
                    unsigned farBit = 0;
                    unsigned clearBit = 0;

                    unsigned distanceCurr = distances[i];
                    unsigned distanceNext = distancesNext[i];
                    if (distanceCurr != distanceNext)
                    {
                        auto warp = coalesced_threads();
                        distances[i] = distanceNext;
                        if (distanceNext < currDelta)
                        {
                            clearBit = 1;
                            frontier[atomicAdd(frontierNextSize, 1)] = i;
                        }
                        else
                        {
                            farBit = 1;
                        }
                        farBit <<= laneID;
                        clearBit <<= laneID;
                        for (unsigned stride = 1; stride < warp.size(); stride <<= 1)
                        {
                            unsigned fromFar = warp.shfl_up(farBit, stride);
                            unsigned fromClear = warp.shfl_up(clearBit, stride);
                            if (warp.thread_rank() >= stride)
                            {
                                farBit |= fromFar;
                                clearBit |= fromClear;
                            }
                        }
                        if ((warp.thread_rank() == warp.size() - 1) && (farBit || clearBit))
                        {
                            unsigned word = far[idx];
                            word |= farBit;
                            word &= ~clearBit;
                            far[idx] = word;
                        }
                    }
                }
                grid.sync();
                nearQueueSize = *frontierNextSize;
                grid.sync();
            }
            // near ends

            currDelta += delta;

            // reconstruction
            if (threadID == 0)
            {
                *contPtr = 0;
            }
            grid.sync();
            for (unsigned i = threadID; i < n; i += noThreads)
            {
                auto warp = coalesced_threads();
                unsigned idx = i >> 5;
                unsigned farBit = ((far[idx] >> laneID) & 1);

                unsigned distance = distances[i];
                if (farBit) // it is in the far in the current iteration
                {
                    if (distance < currDelta) // it will be in near in the next iteration
                    {
                        farBit = 0;
                        frontier[atomicAdd(frontierNextSize, 1)] = i;
                    }
                    // if not: it will still be in far in the next iteration
                }
                farBit <<= laneID;
                for (unsigned stride = (WARP_SIZE >> 1); stride > 0; stride >>= 1)
                {
                    farBit |= warp.shfl_down(farBit, stride);
                }
                if (laneID == 0)
                {
                    far[idx] = farBit;
                    if (farBit)
                    {
                        *contPtr = 1;
                    }
                }
            }
            grid.sync();
            // reconstruction
            
            nearQueueSize = *frontierNextSize;
            cont = (*contPtr) || (nearQueueSize);
            grid.sync();
        }
    }

    __global__ void nearFarEdgeSep( const unsigned* const __restrict__ nPtr,
                                    const unsigned* const __restrict__ rowPtrs,
                                    const unsigned* const __restrict__ cols,
                                    const unsigned* const __restrict__ vals,
                                    const unsigned* const __restrict__ offsets,
                                    const unsigned* const __restrict__ deltaPtr,
                                    unsigned* const __restrict__ distances,
                                    unsigned* const __restrict__ distancesNext,
                                    unsigned* const __restrict__ far,
                                    unsigned* const __restrict__ near,
                                    unsigned* const __restrict__ contPtr,
                                    unsigned* const __restrict__ frontier,
                                    unsigned* const __restrict__ frontierNextSize,
                                    DeltaSteppingPerformance* const __restrict__ performance)
    {
        auto grid = this_grid();
        const unsigned threadID = blockIdx.x * blockDim.x + threadIdx.x;
        const unsigned noThreads = gridDim.x * blockDim.x;

        const unsigned virtualWarpSize = WARP_SIZE;
        const unsigned noWarps = noThreads / virtualWarpSize;
        const unsigned warpID = threadID / virtualWarpSize;
        const unsigned laneID = threadID % virtualWarpSize;

        unsigned n = *nPtr;

        unsigned delta = *deltaPtr;
        unsigned currDelta = delta;
        unsigned cont = 1;

        unsigned nearQueueSize = 1;
        while (cont)
        {
            unsigned levelPeakSize = 0;

            // near drain
            while (nearQueueSize)
            {
                if (nearQueueSize > levelPeakSize)
                {
                    levelPeakSize = nearQueueSize;
                }
                if (threadID == 0)
                {
                    ++performance->noLevels;
                    performance->noFrontiers += nearQueueSize;
                }
                for (unsigned i = warpID; i < nearQueueSize; i += noWarps)
                {
                    unsigned u = frontier[i];
                    unsigned distanceU = distances[u];
                    unsigned s = rowPtrs[u];
                    unsigned e = offsets[u];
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
                    unsigned idx = i >> 5;
                    unsigned nearBit = 0;
                    unsigned farBit = 0;

                    unsigned distanceCurr = distances[i];
                    unsigned distanceNext = distancesNext[i];
                    if (distanceCurr != distanceNext) // the implementation could benefit from a reordering where consecutive vertices has a high chance of being in the frontier simultaneously (reduced warp divergence)
                    {                                 // -- even more reduced divergence if they reordered in a way that they are in the near frontier simultaneously
                        auto warp = coalesced_threads();
                        distances[i] = distanceNext;
                        if (distanceNext < currDelta) // in which case this branch is processed together by the warp, hmm weight based reordering, think about that.
                        {
                            nearBit = 1;
                            frontier[atomicAdd(frontierNextSize, 1)] = i;
                        }
                        else
                        {
                            farBit = 1;
                        }
                        farBit <<= laneID;
                        nearBit <<= laneID;
                        for (unsigned stride = 1; stride < warp.size(); stride <<= 1)
                        {
                            unsigned fromFar = warp.shfl_up(farBit, stride);
                            unsigned fromNear = warp.shfl_up(nearBit, stride);
                            if (warp.thread_rank() >= stride)
                            {
                                farBit |= fromFar;
                                nearBit |= fromNear;
                            }
                        }
                        if (warp.thread_rank() == warp.size() - 1)
                        {
                            unsigned word = far[idx];
                            if (farBit)
                            {
                                word |= farBit;
                            }
                            if (nearBit)
                            {
                                word &= ~nearBit;
                                near[idx] |= nearBit;
                            }
                            far[idx] = word;
                        }
                    }
                }
                grid.sync();
                nearQueueSize = *frontierNextSize;
                grid.sync();
            }
            // near ends

            currDelta += delta;

            // heavy edge processing -- because delta could change dynamically, edge seperation could lead to one of the two things:
            // 1) Delta decreases (w.r.t initial delta) that the light edge processing phase makes unnecessary insertion to the near queue, reducing work efficiency
            // 2) Delta increases (w.r.t initial delta) that the current iteration could offload some of the work, that really belongs to the current iteration, to the next iteration as it falsely identifies
            // some edges as belonging to the far queue, whereas they belong to the near queue, increasing iteration-level work balance.
            for (unsigned i = warpID; i < n; i += noWarps)
            {
                unsigned idx = i >> 5;
                unsigned bit = i & 31;
                u8 nearBit = static_cast<u8>((near[idx] >> bit) & 1);
                if (nearBit)
                {
                    unsigned distanceU = distances[i];
                    unsigned s = offsets[i];
                    unsigned e = rowPtrs[i + 1];
                    for (unsigned ptr = s + laneID; ptr < e; ptr += WARP_SIZE)
                    {
                        unsigned v = cols[ptr];
                        unsigned newDistance = distanceU + vals[ptr];
                        atomicMin(distancesNext + v, newDistance);
                    }
                }
            }
            // heavy edge processing

            // reconstruction
            if (threadID == 0)
            {
                *contPtr = 0;
            }
            grid.sync();
            for (unsigned i = threadID; i < n; i += noThreads)
            {
                auto warp = coalesced_threads();
                unsigned idx = i >> 5;
                unsigned nearBit = 0;
                unsigned farBit = ((far[idx] >> laneID) & 1);

                unsigned distance = distancesNext[i];
                if (distances[i] != distance)
                {
                    distances[i] = distance;
                    farBit = 1;
                }
                if (farBit) // it is in the far in the current iteration
                {
                    if (distance < currDelta) // it will be in near in the next iteration
                    {
                        farBit = 0;
                        nearBit = 1;
                        frontier[atomicAdd(frontierNextSize, 1)] = i;
                    }
                    // if not: it will still be in far in the next iteration
                }
                farBit <<= laneID;
                nearBit <<= laneID;
                for (unsigned stride = (WARP_SIZE >> 1); stride > 0; stride >>= 1)
                {
                    farBit |= warp.shfl_down(farBit, stride);
                    nearBit |= warp.shfl_down(nearBit, stride);
                }
                if (laneID == 0)
                {
                    far[idx] = farBit;
                    near[idx] = nearBit;
                    if (farBit || nearBit)
                    {
                        *contPtr = 1;
                    }
                }
            }
            grid.sync();
            // reconstruction
            
            nearQueueSize = *frontierNextSize;
            cont = (*contPtr);
            grid.sync();
        }
    }
}
