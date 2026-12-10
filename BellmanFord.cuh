#pragma once

#include <array>
#include <bit>

#include "Common.cuh"
#include "CSR.cuh"
#include "BellmanFordKernels.cuh"

class BellmanFord
{
public:
    BellmanFord(CSR<V>* csr)
    : csr(csr) {}
	BellmanFord(const BellmanFord& other) = delete;
	BellmanFord(BellmanFord&& other) noexcept = delete;
	BellmanFord& operator=(const BellmanFord& other) = delete;
	BellmanFord& operator=(BellmanFord&& other) noexcept = delete;
	~BellmanFord() = default;

    ShortestPathResult bellmanFordIntFiltered(u32 source);

    ShortestPathResult bellmanFordIntFilteredLazyVirtualFullCoherent(u32 source);
    ShortestPathResult bellmanFordIntFilteredLazyVirtualFullCoherentSkipperPersisting(u32 source);
    ShortestPathResult bellmanFordIntFilteredLazyVirtualFullCoherentLandmark(u32 source, u32* vertices, u32 k);
    u32* bellmanFordIntFilteredLazyVirtualFullCoherentAPSPSubgraph(u32* vertices, u32 k);

    ShortestPathResult bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingPersisting(u32 source);
    ShortestPathResult bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingChainedPersisting(u32 source);
    ShortestPathResult bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingV2Persisting(u32 source);
    std::vector<ShortestPathResult> bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingV2PersistingMultiSource(const std::vector<u32>& sources);
    ShortestPathResult bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingV2SwitchingPersisting(u32 source);
    ShortestPathResult bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingV2ParentPersisting(u32 source);
    ShortestPathResult bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingV2QueueSizeAdjustmentPersisting(u32 source);

    ShortestPathResult bellmanFordIntFilteredLazyVirtualNotCoherent(u32 source);
    ShortestPathResult bellmanFordIntFilteredLazyVirtualHybridCoherent(u32 source);

private:
    CSR<V>* csr;
};

ShortestPathResult BellmanFord::bellmanFordIntFiltered(u32 source)
{
    i32 device = 0;
    gpuErrchk(cudaSetDevice(device))

    u32 n = csr->getN();
    u32 nnz = csr->getNNZ();
    u32* rowPtrs = csr->getRowPtrs();
    u32* cols = csr->getCols();
    u32* vals = reinterpret_cast<u32*>(csr->getVals());

    ShortestPathResult result;
    result.distances = new u32[n];
    std::fill(result.distances, result.distances + n, UNSIGNED_MAX);
    result.distances[source] = 0;

    auto allocateSharedMemory = [](i32 blockSize) -> size_t
    {
        return 0;
    };

    void* kernelPtr = (void*)BellmanFordKernels::integerBellmanFordFiltered;

    gpuErrchk(cudaFuncSetAttribute(
        kernelPtr,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        0))

    i32 gridSize, blockSize;
    gpuErrchk(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
                                                &gridSize, 
                                                &blockSize, 
                                                kernelPtr,
                                                allocateSharedMemory,
                                                0))

    u32* d_RowPtrs;
    u32* d_Cols;
    u32* d_Vals;
    u64* d_Distances;
    u32* d_Frontier;
    u32* d_FrontierNext;
    u32* d_FrontierNextSize;

    gpuErrchk(cudaMalloc(&d_RowPtrs, sizeof(u32) * (n + 1)))
    gpuErrchk(cudaMalloc(&d_Cols, sizeof(u32) * nnz))
    gpuErrchk(cudaMalloc(&d_Vals, sizeof(u32) * nnz))
    gpuErrchk(cudaMalloc(&d_Distances, sizeof(u64) * n))
    gpuErrchk(cudaMalloc(&d_Frontier, sizeof(u32) * n))
    gpuErrchk(cudaMalloc(&d_FrontierNext, sizeof(u32) * n))
    gpuErrchk(cudaMalloc(&d_FrontierNextSize, sizeof(u32)))

    gpuErrchk(cudaMemcpy(d_RowPtrs, rowPtrs, sizeof(u32) * (n + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Cols, cols, sizeof(u32) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Vals, vals, sizeof(u32) * nnz, cudaMemcpyHostToDevice))
    u64* kernelDistances = new u64[n];
    std::fill(kernelDistances, kernelDistances + n, 0);
    for (u32 i = 0; i < n; ++i)
    {
        kernelDistances[i] = (static_cast<u64>(result.distances[i]) << 32);
    }
    gpuErrchk(cudaMemcpy(d_Distances, kernelDistances, sizeof(u64) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Frontier, &source, sizeof(u32), cudaMemcpyHostToDevice))

    // performance allocation
    auto d_Performance = BellmanFordKernels::allocatePerformanceDevice(n);
    // performance allocation

    std::array<void*, 8> args =
    {
        (void*)&d_RowPtrs,
        (void*)&d_Cols,
        (void*)&d_Vals,
        (void*)&d_Distances,
        (void*)&d_Frontier,
        (void*)&d_FrontierNext,
        (void*)&d_FrontierNextSize,
        (void*)&d_Performance
    };

    f64 start = omp_get_wtime();
    gpuErrchk(cudaLaunchCooperativeKernel(
        kernelPtr,
        gridSize,
        blockSize,
        args.data(),
        allocateSharedMemory(blockSize),
        0))
    gpuErrchk(cudaPeekAtLastError())
    gpuErrchk(cudaDeviceSynchronize())
    result.time = omp_get_wtime() - start;

    gpuErrchk(cudaMemcpy(kernelDistances, d_Distances, sizeof(u64) * n, cudaMemcpyDeviceToHost))
    for (u32 i = 0; i < n; ++i)
    {
        result.distances[i] = static_cast<u32>(kernelDistances[i] >> 32);
    }
    delete[] kernelDistances;

    // performance results
    auto performance = BellmanFordKernels::getPerformanceToHost(d_Performance);

    #ifdef PROFILING
    u32 totalFrontiers = 0;
    u64 totalRelax = 0;
    u64 total = 0;
    for (u32 i = 0; i < performance.noLevels; ++i)
    {
        total += (performance.levelTime[i + 1] - performance.levelTime[i]);
    }
    f64 mult = static_cast<f64>(total) / (result.time * 1000);
    for (u32 i = 0; i < performance.noLevels; ++i)
    {
        f64 took = static_cast<f64>(performance.levelTime[i + 1] - performance.levelTime[i]) / mult;
        std::cout << std::fixed << "LEVEL: " << i << " - Took: " << took << " - No Frontiers: " << performance.numFrontiers[i] << " - No Relaxations: " << performance.numRelaxations[i] << std::endl;
        totalFrontiers += performance.numFrontiers[i];
        totalRelax += performance.numRelaxations[i];
    }
    std::cout << "No levels: " << performance.noLevels << std::endl;
    std::cout << "No frontiers: " << totalFrontiers << std::endl;
    std::cout << "No relaxations: " << totalRelax << std::endl;
    #endif

    BellmanFordKernels::deallocatePerformanceHost(performance);
    // performance results

    gpuErrchk(cudaFree(d_RowPtrs))
    gpuErrchk(cudaFree(d_Cols))
    gpuErrchk(cudaFree(d_Vals))
    gpuErrchk(cudaFree(d_Distances))
    gpuErrchk(cudaFree(d_Frontier))
    gpuErrchk(cudaFree(d_FrontierNext))
    gpuErrchk(cudaFree(d_FrontierNextSize))

    return result;
}

ShortestPathResult BellmanFord::bellmanFordIntFilteredLazyVirtualFullCoherent(u32 source)
{
    i32 device = 0;
    gpuErrchk(cudaSetDevice(device))

    u32 n = csr->getN();
    u32 virtualN = csr->getVirtualN();
    u32 nnz = csr->getNNZ();
    u32* virtualRowPtrs = csr->getVirtualRowPtrs();
    u32* virtualToReal = csr->getVirtualToReal();
    u32* realPtrs = csr->getRealPtrs();
    u32* cols = csr->getCols();
    u32* vals = reinterpret_cast<u32*>(csr->getVals());

    u32x2* nonzeros = new u32x2[nnz];
    for (u32 i = 0; i < nnz; ++i)
    {
        nonzeros[i].x = cols[i];
        nonzeros[i].y = vals[i];
    }

    ShortestPathResult result;
    result.distances = new u32[n];
    std::fill(result.distances, result.distances + n, UNSIGNED_MAX);
    result.distances[source] = 0;

    auto kernelPtr = BellmanFordKernels::integerBellmanFordFilteredLazyVirtualFullCoherent;

    auto allocateSharedMemory = [](i32 blockSize) -> size_t
    {
        return 0;
    };

    gpuErrchk(cudaFuncSetAttribute(
        kernelPtr,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        0))

    i32 gridSize, blockSize;
    gpuErrchk(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
                                                &gridSize,
                                                &blockSize,
                                                kernelPtr,
                                                allocateSharedMemory,
                                                0))

    u32* d_N;
    u32* d_VirtualRowPtrs;
    u32x2* d_Nonzeros;
    u32* d_VirtualToReal;
    u32* d_RealPtrs;
    u32* d_Distances;
    u32* d_DistancesNext;
    u32* d_Frontier;
    u32* d_FrontierInitialSize;
    u32* d_FrontierNextSize;

    gpuErrchk(cudaMalloc(&d_N, sizeof(u32)))
    gpuErrchk(cudaMalloc(&d_VirtualRowPtrs, sizeof(u32) * (virtualN + 1)))
    gpuErrchk(cudaMalloc(&d_Nonzeros, sizeof(u32x2) * nnz))
    gpuErrchk(cudaMalloc(&d_VirtualToReal, sizeof(u32) * virtualN))
    gpuErrchk(cudaMalloc(&d_RealPtrs, sizeof(u32) * (n + 1)))
    gpuErrchk(cudaMalloc(&d_Distances, sizeof(u32) * n))
    gpuErrchk(cudaMalloc(&d_DistancesNext, sizeof(u32) * n))
    gpuErrchk(cudaMalloc(&d_Frontier, sizeof(u32) * virtualN))
    gpuErrchk(cudaMalloc(&d_FrontierInitialSize, sizeof(u32)))
    gpuErrchk(cudaMalloc(&d_FrontierNextSize, sizeof(u32)))

    gpuErrchk(cudaMemcpy(d_N, &n, sizeof(u32), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualRowPtrs, virtualRowPtrs, sizeof(u32) * (virtualN + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Nonzeros, nonzeros, sizeof(u32x2) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualToReal, virtualToReal, sizeof(u32) * virtualN, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_RealPtrs, realPtrs, sizeof(u32) * (n + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Distances, result.distances, sizeof(u32) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_DistancesNext, result.distances, sizeof(u32) * n, cudaMemcpyHostToDevice))

    std::vector<u32> initialFrontiers;
    for (u32 vid = realPtrs[source]; vid < realPtrs[source + 1]; ++vid)
    {
        initialFrontiers.emplace_back(vid);
    }
    gpuErrchk(cudaMemcpy(d_Frontier, initialFrontiers.data(), sizeof(u32) * initialFrontiers.size(), cudaMemcpyHostToDevice))
    u32 size = initialFrontiers.size();
    gpuErrchk(cudaMemcpy(d_FrontierInitialSize, &size, sizeof(u32), cudaMemcpyHostToDevice))

    // performance allocation
    auto d_Performance = BellmanFordKernels::allocatePerformanceDevice(n);
    // performance allocation

    cudaLaunchConfig_t launchConfig = {};
    launchConfig.gridDim = dim3(gridSize);
    launchConfig.blockDim = dim3(blockSize);
    launchConfig.dynamicSmemBytes = 0;
    launchConfig.stream = 0;

    cudaLaunchAttribute attrs[1];

    attrs[0].id = cudaLaunchAttributeCooperative;
    attrs[0].val.cooperative = 1;

    launchConfig.attrs = attrs;
    launchConfig.numAttrs = 1;

    f64 start = omp_get_wtime();
    gpuErrchk(cudaLaunchKernelEx(
        &launchConfig,
        kernelPtr,
        d_N,
        d_VirtualRowPtrs,
        d_Nonzeros,
        d_VirtualToReal,
        d_RealPtrs,
        d_Distances,
        d_DistancesNext,
        d_Frontier,
        d_FrontierInitialSize,
        d_FrontierNextSize,
        d_Performance))
    gpuErrchk(cudaPeekAtLastError())
    gpuErrchk(cudaDeviceSynchronize())
    result.time = omp_get_wtime() - start;

    gpuErrchk(cudaMemcpy(result.distances, d_Distances, sizeof(u32) * n, cudaMemcpyDeviceToHost))

    // performance results
    auto performance = BellmanFordKernels::getPerformanceToHost(d_Performance);

    #ifdef PROFILING
    u32 totalFrontiers = 0;
    u64 totalRelax = 0;
    u64 total = 0;
    for (u32 i = 0; i < performance.noLevels; ++i)
    {
        total += (performance.levelTime[i + 1] - performance.levelTime[i]);
    }
    f64 mult = static_cast<f64>(total) / (result.time * 1000);
    f64 totalLazy = 0;
    for (u32 i = 0; i < performance.noLevels; ++i)
    {
        f64 lazyTook = static_cast<f64>(performance.levelTime[i + 1] - performance.lazyCost[i + 1]) / mult;
        f64 took = static_cast<f64>(performance.levelTime[i + 1] - performance.levelTime[i]) / mult;
        totalLazy += lazyTook;
        std::cout << std::fixed << "LEVEL: " << i << " - Took: " << took << " - No Frontiers: " << performance.numFrontiers[i] << " - No Relaxations: " << performance.numRelaxations[i] << " - Lazy Cost: " << lazyTook << std::endl;
        totalFrontiers += performance.numFrontiers[i];
        totalRelax += performance.numRelaxations[i];
    }
    std::cout << "Total lazy cost: " << totalLazy << std::endl;
    std::cout << "No levels: " << performance.noLevels << std::endl;
    std::cout << "No frontiers: " << totalFrontiers << std::endl;
    std::cout << "No relaxations: " << totalRelax << std::endl;
    #endif

    BellmanFordKernels::deallocatePerformanceHost(performance);
    // performance results

    gpuErrchk(cudaFree(d_N))
    gpuErrchk(cudaFree(d_VirtualRowPtrs))
    gpuErrchk(cudaFree(d_Nonzeros))
    delete[] nonzeros;
    gpuErrchk(cudaFree(d_VirtualToReal))
    gpuErrchk(cudaFree(d_RealPtrs))
    gpuErrchk(cudaFree(d_Distances))
    gpuErrchk(cudaFree(d_DistancesNext))
    gpuErrchk(cudaFree(d_Frontier))
    gpuErrchk(cudaFree(d_FrontierInitialSize))
    gpuErrchk(cudaFree(d_FrontierNextSize))

    return result;
}

ShortestPathResult BellmanFord::bellmanFordIntFilteredLazyVirtualFullCoherentSkipperPersisting(u32 source)
{
    i32 device = 0;
    gpuErrchk(cudaSetDevice(device))
    cudaDeviceProp prop;

    gpuErrchk(cudaGetDevice(&device))
    gpuErrchk(cudaGetDeviceProperties(&prop, device))

    std::cout << "Max L2 cache size for persisting access (MB): " << prop.persistingL2CacheMaxSize / (1024 * 1024) << std::endl;

    u32 n = csr->getN();
    u32 virtualN = csr->getVirtualN();
    u32 nnz = csr->getNNZ();
    u32* virtualRowPtrs = csr->getVirtualRowPtrs();
    u32* virtualToReal = csr->getVirtualToReal();
    u32* realPtrs = csr->getRealPtrs();
    u32* cols = csr->getCols();
    u32* vals = reinterpret_cast<u32*>(csr->getVals());

    u32x2* nonzeros = new u32x2[nnz];
    for (u32 i = 0; i < nnz; ++i)
    {
        nonzeros[i].x = cols[i];
        nonzeros[i].y = vals[i];
    }

    ShortestPathResult result;
    result.distances = new u32[n];
    std::fill(result.distances, result.distances + n, UNSIGNED_MAX);
    result.distances[source] = 0;

    auto kernelPtr = BellmanFordKernels::integerBellmanFordFilteredLazyVirtualFullCoherentSkipper;

    auto allocateSharedMemory = [](i32 blockSize) -> size_t
    {
        return 0;
    };

    gpuErrchk(cudaFuncSetAttribute(
        kernelPtr,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        0))

    size_t persistingBytes = std::min(static_cast<size_t>(PERSISTENT_CACHE_SIZE) * 1024 * 1024, static_cast<size_t>(prop.persistingL2CacheMaxSize));
    gpuErrchk(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persistingBytes));
    gpuErrchk(cudaDeviceGetLimit(&persistingBytes, cudaLimitPersistingL2CacheSize));
    u32 noVerticesPersisting = static_cast<u32>(std::min(static_cast<size_t>(n), persistingBytes / sizeof(u32)));

    i32 gridSize, blockSize;
    gpuErrchk(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
                                                &gridSize,
                                                &blockSize,
                                                kernelPtr,
                                                allocateSharedMemory,
                                                0))

    u32* d_N;
    u32* d_VirtualRowPtrs;
    u32x2* d_Nonzeros;
    u32* d_VirtualToReal;
    u32* d_RealPtrs;
    u32* d_Thresholds;
    u32* d_Distances;
    u32* d_DistancesNext;
    u32* d_Frontier;
    u32* d_FrontierInitialSize;
    u32* d_FrontierNextSize;

    gpuErrchk(cudaMalloc(&d_N, sizeof(u32)))
    gpuErrchk(cudaMalloc(&d_VirtualRowPtrs, sizeof(u32) * (virtualN + 1)))
    gpuErrchk(cudaMalloc(&d_Nonzeros, sizeof(u32x2) * nnz))
    gpuErrchk(cudaMalloc(&d_VirtualToReal, sizeof(u32) * virtualN))
    gpuErrchk(cudaMalloc(&d_RealPtrs, sizeof(u32) * (n + 1)))
    gpuErrchk(cudaMalloc(&d_Thresholds, sizeof(u32) * virtualN))
    gpuErrchk(cudaMalloc(&d_Distances, sizeof(u32) * n))
    gpuErrchk(cudaMalloc(&d_DistancesNext, sizeof(u32) * n))
    gpuErrchk(cudaMalloc(&d_Frontier, sizeof(u32) * virtualN))
    gpuErrchk(cudaMalloc(&d_FrontierInitialSize, sizeof(u32)))
    gpuErrchk(cudaMalloc(&d_FrontierNextSize, sizeof(u32)))

    u32* thresholds = new u32[virtualN];
    std::fill(thresholds, thresholds + virtualN, UNSIGNED_MAX);

    gpuErrchk(cudaMemcpy(d_N, &n, sizeof(u32), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualRowPtrs, virtualRowPtrs, sizeof(u32) * (virtualN + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Nonzeros, nonzeros, sizeof(u32x2) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualToReal, virtualToReal, sizeof(u32) * virtualN, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_RealPtrs, realPtrs, sizeof(u32) * (n + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Thresholds, thresholds, sizeof(u32) * virtualN, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Distances, result.distances, sizeof(u32) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_DistancesNext, result.distances, sizeof(u32) * n, cudaMemcpyHostToDevice))

    delete[] thresholds;

    std::vector<u32> initialFrontiers;
    for (u32 vid = realPtrs[source]; vid < realPtrs[source + 1]; ++vid)
    {
        initialFrontiers.emplace_back(vid);
    }
    gpuErrchk(cudaMemcpy(d_Frontier, initialFrontiers.data(), sizeof(u32) * initialFrontiers.size(), cudaMemcpyHostToDevice))
    u32 size = initialFrontiers.size();
    gpuErrchk(cudaMemcpy(d_FrontierInitialSize, &size, sizeof(u32), cudaMemcpyHostToDevice))

    // performance allocation
    auto d_Performance = BellmanFordKernels::allocatePerformanceDevice(n);
    // performance allocation

    // launch
    void* base = d_DistancesNext + n - noVerticesPersisting;
    u64 persistingWindowBytes = sizeof(u32) * noVerticesPersisting;

    cudaLaunchConfig_t launchConfig = {};
    launchConfig.gridDim = dim3(gridSize);
    launchConfig.blockDim = dim3(blockSize);
    launchConfig.dynamicSmemBytes = 0;
    launchConfig.stream = 0;

    cudaLaunchAttribute attrs[2];
    attrs[0].id = cudaLaunchAttributeCooperative;
    attrs[0].val.cooperative = 1;
    attrs[1].id = cudaLaunchAttributeAccessPolicyWindow;
    attrs[1].val.accessPolicyWindow.base_ptr = base;
    attrs[1].val.accessPolicyWindow.num_bytes = persistingWindowBytes;
    attrs[1].val.accessPolicyWindow.hitRatio = 1.0f;
    attrs[1].val.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attrs[1].val.accessPolicyWindow.missProp = cudaAccessPropertyNormal;

    launchConfig.attrs = attrs;
    launchConfig.numAttrs = 2;

    f64 start = omp_get_wtime();
    gpuErrchk(cudaLaunchKernelEx(
        &launchConfig,
        kernelPtr,
        d_N,
        d_VirtualRowPtrs,
        d_Nonzeros,
        d_VirtualToReal,
        d_RealPtrs,
        d_Thresholds,
        d_Distances,
        d_DistancesNext,
        d_Frontier,
        d_FrontierInitialSize,
        d_FrontierNextSize,
        d_Performance))
    gpuErrchk(cudaPeekAtLastError())
    gpuErrchk(cudaDeviceSynchronize())
    result.time = omp_get_wtime() - start;

    gpuErrchk(cudaMemcpy(result.distances, d_Distances, sizeof(u32) * n, cudaMemcpyDeviceToHost))

    // performance results
    auto performance = BellmanFordKernels::getPerformanceToHost(d_Performance);

    #ifdef PROFILING
    u32 totalFrontiers = 0;
    u64 totalRelax = 0;
    u64 total = 0;
    for (u32 i = 0; i < performance.noLevels; ++i)
    {
        total += (performance.levelTime[i + 1] - performance.levelTime[i]);
    }
    f64 mult = static_cast<f64>(total) / (result.time * 1000);
    f64 totalLazy = 0;
    for (u32 i = 0; i < performance.noLevels; ++i)
    {
        f64 lazyTook = static_cast<f64>(performance.levelTime[i + 1] - performance.lazyCost[i + 1]) / mult;
        f64 took = static_cast<f64>(performance.levelTime[i + 1] - performance.levelTime[i]) / mult;
        totalLazy += lazyTook;
        u32 noFrontiers = performance.numFrontiers[i];
        u32 noSkipped = performance.numSkipped[i];
        u32 noUsefulWork = noFrontiers - noSkipped;
        f64 workSkipped = noUsefulWork == 0 ? 0 : static_cast<f64>(noFrontiers) / noUsefulWork;
        std::cout << std::fixed << "LEVEL: " << i << " - Took: " << took << " - No Frontiers: " << noFrontiers << " - No Skipped: " << noSkipped << " - Work Skipped: " << workSkipped << "x - No Relaxations: " << performance.numRelaxations[i] << " - Lazy Cost: " << lazyTook << std::endl;
        totalFrontiers += performance.numFrontiers[i];
        totalRelax += performance.numRelaxations[i];
    }
    std::cout << "Total lazy cost: " << totalLazy << std::endl;
    std::cout << "No levels: " << performance.noLevels << std::endl;
    std::cout << "No frontiers: " << totalFrontiers << std::endl;
    std::cout << "No relaxations: " << totalRelax << std::endl;
    #endif

    BellmanFordKernels::deallocatePerformanceHost(performance);
    // performance results

    gpuErrchk(cudaCtxResetPersistingL2Cache());
    gpuErrchk(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));

    gpuErrchk(cudaFree(d_N))
    gpuErrchk(cudaFree(d_VirtualRowPtrs))
    gpuErrchk(cudaFree(d_Nonzeros))
    delete[] nonzeros;
    gpuErrchk(cudaFree(d_VirtualToReal))
    gpuErrchk(cudaFree(d_RealPtrs))
    gpuErrchk(cudaFree(d_Thresholds))
    gpuErrchk(cudaFree(d_Distances))
    gpuErrchk(cudaFree(d_DistancesNext))
    gpuErrchk(cudaFree(d_Frontier))
    gpuErrchk(cudaFree(d_FrontierInitialSize))
    gpuErrchk(cudaFree(d_FrontierNextSize))

    return result;
}

ShortestPathResult BellmanFord::bellmanFordIntFilteredLazyVirtualFullCoherentLandmark(u32 source, u32* vertices, u32 k)
{
    i32 device = 0;
    gpuErrchk(cudaSetDevice(device))

    u32 n = csr->getN();
    u32 virtualN = csr->getVirtualN();
    u32 nnz = csr->getNNZ();
    u32* virtualRowPtrs = csr->getVirtualRowPtrs();
    u32* virtualToReal = csr->getVirtualToReal();
    u32* realPtrs = csr->getRealPtrs();
    u32* cols = csr->getCols();
    u32* vals = reinterpret_cast<u32*>(csr->getVals());

    u32x2* nonzeros = new u32x2[nnz];
    for (u32 i = 0; i < nnz; ++i)
    {
        nonzeros[i].x = cols[i];
        nonzeros[i].y = vals[i];
    }

    ShortestPathResult result;
    result.distances = new u32[n];
    std::fill(result.distances, result.distances + n, UNSIGNED_MAX);

    u32* landmarks = this->bellmanFordIntFilteredLazyVirtualFullCoherentAPSPSubgraph(vertices, k);
    {
        auto kernelPtr = BellmanFordKernels::landmarkKernel;

        auto allocateSharedMemory = [](i32 blockSize) -> size_t
        {
            return 0;
        };

        gpuErrchk(cudaFuncSetAttribute(
            kernelPtr,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            0))

        i32 gridSize, blockSize;
        gpuErrchk(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
                                                    &gridSize,
                                                    &blockSize,
                                                    kernelPtr,
                                                    allocateSharedMemory,
                                                    0))

        u32* d_N;
        u32* d_K;
        u32* d_Source;
        u32* d_Landmarks;
        u32* d_Distances;

        gpuErrchk(cudaMalloc(&d_N, sizeof(u32)))
        gpuErrchk(cudaMalloc(&d_K, sizeof(u32)))
        gpuErrchk(cudaMalloc(&d_Source, sizeof(u32)))
        gpuErrchk(cudaMalloc(&d_Landmarks, sizeof(u32) * static_cast<u64>(k) * n))
        gpuErrchk(cudaMalloc(&d_Distances, sizeof(u32) * n))

        gpuErrchk(cudaMemcpy(d_N, &n, sizeof(u32), cudaMemcpyHostToDevice))
        gpuErrchk(cudaMemcpy(d_K, &k, sizeof(u32), cudaMemcpyHostToDevice))
        gpuErrchk(cudaMemcpy(d_Source, &source, sizeof(u32), cudaMemcpyHostToDevice))
        gpuErrchk(cudaMemcpy(d_Landmarks, landmarks, sizeof(u32) * static_cast<u64>(k) * n, cudaMemcpyHostToDevice))
        gpuErrchk(cudaMemcpy(d_Distances, result.distances, sizeof(u32) * n, cudaMemcpyHostToDevice))

        cudaLaunchConfig_t launchConfig = {};
        launchConfig.gridDim = dim3(gridSize);
        launchConfig.blockDim = dim3(blockSize);
        launchConfig.dynamicSmemBytes = 0;
        launchConfig.stream = 0;

        cudaLaunchAttribute attrs[1];

        attrs[0].id = cudaLaunchAttributeCooperative;
        attrs[0].val.cooperative = 1;

        launchConfig.attrs = attrs;
        launchConfig.numAttrs = 1;

        f64 start = omp_get_wtime();
        gpuErrchk(cudaLaunchKernelEx(
            &launchConfig,
            kernelPtr,
            d_N,
            d_K,
            d_Source,
            d_Landmarks,
            d_Distances))
        gpuErrchk(cudaPeekAtLastError())
        gpuErrchk(cudaDeviceSynchronize())
        std::cout << "Dense pass took: " << omp_get_wtime() - start << " seconds." << std::endl;

        gpuErrchk(cudaMemcpy(result.distances, d_Distances, sizeof(u32) * n, cudaMemcpyDeviceToHost))

        gpuErrchk(cudaFree(d_N))
        gpuErrchk(cudaFree(d_K))
        gpuErrchk(cudaFree(d_Source))
        gpuErrchk(cudaFree(d_Landmarks))
        gpuErrchk(cudaFree(d_Distances))
    }
    delete[] landmarks;
    result.distances[source] = 0;

    auto kernelPtr = BellmanFordKernels::integerBellmanFordFilteredLazyVirtualFullCoherent;

    auto allocateSharedMemory = [](i32 blockSize) -> size_t
    {
        return 0;
    };

    gpuErrchk(cudaFuncSetAttribute(
        kernelPtr,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        0))

    i32 gridSize, blockSize;
    gpuErrchk(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
                                                &gridSize,
                                                &blockSize,
                                                kernelPtr,
                                                allocateSharedMemory,
                                                0))

    u32* d_N;
    u32* d_VirtualRowPtrs;
    u32x2* d_Nonzeros;
    u32* d_VirtualToReal;
    u32* d_RealPtrs;
    u32* d_Distances;
    u32* d_DistancesNext;
    u32* d_Frontier;
    u32* d_FrontierInitialSize;
    u32* d_FrontierNextSize;

    gpuErrchk(cudaMalloc(&d_N, sizeof(u32)))
    gpuErrchk(cudaMalloc(&d_VirtualRowPtrs, sizeof(u32) * (virtualN + 1)))
    gpuErrchk(cudaMalloc(&d_Nonzeros, sizeof(u32x2) * nnz))
    gpuErrchk(cudaMalloc(&d_VirtualToReal, sizeof(u32) * virtualN))
    gpuErrchk(cudaMalloc(&d_RealPtrs, sizeof(u32) * (n + 1)))
    gpuErrchk(cudaMalloc(&d_Distances, sizeof(u32) * n))
    gpuErrchk(cudaMalloc(&d_DistancesNext, sizeof(u32) * n))
    gpuErrchk(cudaMalloc(&d_Frontier, sizeof(u32) * virtualN))
    gpuErrchk(cudaMalloc(&d_FrontierInitialSize, sizeof(u32)))
    gpuErrchk(cudaMalloc(&d_FrontierNextSize, sizeof(u32)))

    gpuErrchk(cudaMemcpy(d_N, &n, sizeof(u32), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualRowPtrs, virtualRowPtrs, sizeof(u32) * (virtualN + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Nonzeros, nonzeros, sizeof(u32x2) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualToReal, virtualToReal, sizeof(u32) * virtualN, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_RealPtrs, realPtrs, sizeof(u32) * (n + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Distances, result.distances, sizeof(u32) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_DistancesNext, result.distances, sizeof(u32) * n, cudaMemcpyHostToDevice))

    std::vector<u32> initialFrontiers;
    for (u32 vid = realPtrs[source]; vid < realPtrs[source + 1]; ++vid)
    {
        initialFrontiers.emplace_back(vid);
    }
    gpuErrchk(cudaMemcpy(d_Frontier, initialFrontiers.data(), sizeof(u32) * initialFrontiers.size(), cudaMemcpyHostToDevice))
    u32 size = initialFrontiers.size();
    gpuErrchk(cudaMemcpy(d_FrontierInitialSize, &size, sizeof(u32), cudaMemcpyHostToDevice))

    // performance allocation
    auto d_Performance = BellmanFordKernels::allocatePerformanceDevice(n);
    // performance allocation

    cudaLaunchConfig_t launchConfig = {};
    launchConfig.gridDim = dim3(gridSize);
    launchConfig.blockDim = dim3(blockSize);
    launchConfig.dynamicSmemBytes = 0;
    launchConfig.stream = 0;

    cudaLaunchAttribute attrs[1];

    attrs[0].id = cudaLaunchAttributeCooperative;
    attrs[0].val.cooperative = 1;

    launchConfig.attrs = attrs;
    launchConfig.numAttrs = 1;

    f64 start = omp_get_wtime();
    gpuErrchk(cudaLaunchKernelEx(
        &launchConfig,
        kernelPtr,
        d_N,
        d_VirtualRowPtrs,
        d_Nonzeros,
        d_VirtualToReal,
        d_RealPtrs,
        d_Distances,
        d_DistancesNext,
        d_Frontier,
        d_FrontierInitialSize,
        d_FrontierNextSize,
        d_Performance))
    gpuErrchk(cudaPeekAtLastError())
    gpuErrchk(cudaDeviceSynchronize())
    result.time = omp_get_wtime() - start;

    gpuErrchk(cudaMemcpy(result.distances, d_Distances, sizeof(u32) * n, cudaMemcpyDeviceToHost))

    // performance results
    auto performance = BellmanFordKernels::getPerformanceToHost(d_Performance);

    #ifdef PROFILING
    u32 totalFrontiers = 0;
    u64 totalRelax = 0;
    u64 total = 0;
    for (u32 i = 0; i < performance.noLevels; ++i)
    {
        total += (performance.levelTime[i + 1] - performance.levelTime[i]);
    }
    f64 mult = static_cast<f64>(total) / (result.time * 1000);
    f64 totalLazy = 0;
    for (u32 i = 0; i < performance.noLevels; ++i)
    {
        f64 lazyTook = static_cast<f64>(performance.levelTime[i + 1] - performance.lazyCost[i + 1]) / mult;
        f64 took = static_cast<f64>(performance.levelTime[i + 1] - performance.levelTime[i]) / mult;
        totalLazy += lazyTook;
        std::cout << std::fixed << "LEVEL: " << i << " - Took: " << took << " - No Frontiers: " << performance.numFrontiers[i] << " - No Relaxations: " << performance.numRelaxations[i] << " - Lazy Cost: " << lazyTook << std::endl;
        totalFrontiers += performance.numFrontiers[i];
        totalRelax += performance.numRelaxations[i];
    }
    std::cout << "Total lazy cost: " << totalLazy << std::endl;
    std::cout << "No levels: " << performance.noLevels << std::endl;
    std::cout << "No frontiers: " << totalFrontiers << std::endl;
    std::cout << "No relaxations: " << totalRelax << std::endl;
    #endif

    BellmanFordKernels::deallocatePerformanceHost(performance);
    // performance results

    gpuErrchk(cudaFree(d_N))
    gpuErrchk(cudaFree(d_VirtualRowPtrs))
    gpuErrchk(cudaFree(d_Nonzeros))
    delete[] nonzeros;
    gpuErrchk(cudaFree(d_VirtualToReal))
    gpuErrchk(cudaFree(d_RealPtrs))
    gpuErrchk(cudaFree(d_Distances))
    gpuErrchk(cudaFree(d_DistancesNext))
    gpuErrchk(cudaFree(d_Frontier))
    gpuErrchk(cudaFree(d_FrontierInitialSize))
    gpuErrchk(cudaFree(d_FrontierNextSize))

    return result;
}

u32* BellmanFord::bellmanFordIntFilteredLazyVirtualFullCoherentAPSPSubgraph(u32* vertices, u32 k)
{
    i32 device = 0;
    gpuErrchk(cudaSetDevice(device))

    u32 n = csr->getN();
    u32 virtualN = csr->getVirtualN();
    u32 nnz = csr->getNNZ();
    u32* virtualRowPtrs = csr->getVirtualRowPtrs();
    u32* virtualToReal = csr->getVirtualToReal();
    u32* realPtrs = csr->getRealPtrs();
    u32* cols = csr->getCols();
    u32* vals = reinterpret_cast<u32*>(csr->getVals());

    u32x2* nonzeros = new u32x2[nnz];
    for (u32 i = 0; i < nnz; ++i)
    {
        nonzeros[i].x = cols[i];
        nonzeros[i].y = vals[i];
    }

    auto kernelPtr = BellmanFordKernels::integerBellmanFordFilteredLazyVirtualFullCoherent;

    auto allocateSharedMemory = [](i32 blockSize) -> size_t
    {
        return 0;
    };

    gpuErrchk(cudaFuncSetAttribute(
        kernelPtr,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        0))

    i32 gridSize, blockSize;
    gpuErrchk(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
                                                &gridSize,
                                                &blockSize,
                                                kernelPtr,
                                                allocateSharedMemory,
                                                0))

    u32* d_N;
    u32* d_VirtualRowPtrs;
    u32x2* d_Nonzeros;
    u32* d_VirtualToReal;
    u32* d_RealPtrs;
    u32* d_Distances;
    u32* d_DistancesNext;
    u32* d_Frontier;
    u32* d_FrontierInitialSize;
    u32* d_FrontierNextSize;

    gpuErrchk(cudaMalloc(&d_N, sizeof(u32)))
    gpuErrchk(cudaMalloc(&d_VirtualRowPtrs, sizeof(u32) * (virtualN + 1)))
    gpuErrchk(cudaMalloc(&d_Nonzeros, sizeof(u32x2) * nnz))
    gpuErrchk(cudaMalloc(&d_VirtualToReal, sizeof(u32) * virtualN))
    gpuErrchk(cudaMalloc(&d_RealPtrs, sizeof(u32) * (n + 1)))
    gpuErrchk(cudaMalloc(&d_Distances, sizeof(u32) * n))
    gpuErrchk(cudaMalloc(&d_DistancesNext, sizeof(u32) * n))
    gpuErrchk(cudaMalloc(&d_Frontier, sizeof(u32) * virtualN))
    gpuErrchk(cudaMalloc(&d_FrontierInitialSize, sizeof(u32)))
    gpuErrchk(cudaMalloc(&d_FrontierNextSize, sizeof(u32)))

    gpuErrchk(cudaMemcpy(d_N, &n, sizeof(u32), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualRowPtrs, virtualRowPtrs, sizeof(u32) * (virtualN + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Nonzeros, nonzeros, sizeof(u32x2) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualToReal, virtualToReal, sizeof(u32) * virtualN, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_RealPtrs, realPtrs, sizeof(u32) * (n + 1), cudaMemcpyHostToDevice))

    // performance allocation
    auto d_Performance = BellmanFordKernels::allocatePerformanceDevice(n);
    // performance allocation

    u32* landmarks = new u32[static_cast<u64>(k) * n];
    f64 start = omp_get_wtime();
    for (u32 i = 0; i < k; ++i)
    {
        u32 source = vertices[i];
        u32* distances = (landmarks + static_cast<u64>(i) * n);
        std::fill(distances, distances + n, UNSIGNED_MAX);
        distances[source] = 0;

        gpuErrchk(cudaMemcpy(d_Distances, distances, sizeof(u32) * n, cudaMemcpyHostToDevice))
        gpuErrchk(cudaMemcpy(d_DistancesNext, distances, sizeof(u32) * n, cudaMemcpyHostToDevice))

        std::vector<u32> initialFrontiers;
        for (u32 vid = realPtrs[source]; vid < realPtrs[source + 1]; ++vid)
        {
            initialFrontiers.emplace_back(vid);
        }
        gpuErrchk(cudaMemcpy(d_Frontier, initialFrontiers.data(), sizeof(u32) * initialFrontiers.size(), cudaMemcpyHostToDevice))
        u32 size = initialFrontiers.size();
        gpuErrchk(cudaMemcpy(d_FrontierInitialSize, &size, sizeof(u32), cudaMemcpyHostToDevice))

        cudaLaunchConfig_t launchConfig = {};
        launchConfig.gridDim = dim3(gridSize);
        launchConfig.blockDim = dim3(blockSize);
        launchConfig.dynamicSmemBytes = 0;
        launchConfig.stream = 0;

        cudaLaunchAttribute attrs[1];

        attrs[0].id = cudaLaunchAttributeCooperative;
        attrs[0].val.cooperative = 1;

        launchConfig.attrs = attrs;
        launchConfig.numAttrs = 1;

        f64 start = omp_get_wtime();
        gpuErrchk(cudaLaunchKernelEx(
            &launchConfig,
            kernelPtr,
            d_N,
            d_VirtualRowPtrs,
            d_Nonzeros,
            d_VirtualToReal,
            d_RealPtrs,
            d_Distances,
            d_DistancesNext,
            d_Frontier,
            d_FrontierInitialSize,
            d_FrontierNextSize,
            d_Performance))
        gpuErrchk(cudaPeekAtLastError())
        gpuErrchk(cudaDeviceSynchronize())
        
        gpuErrchk(cudaMemcpy(distances, d_Distances, sizeof(u32) * n, cudaMemcpyDeviceToHost))
    }
    std::cout << "Landmark APSP took: " << omp_get_wtime() - start << " seconds." << std::endl;

    // performance results
    auto performance = BellmanFordKernels::getPerformanceToHost(d_Performance);
    BellmanFordKernels::deallocatePerformanceHost(performance);
    // performance results

    gpuErrchk(cudaFree(d_N))
    gpuErrchk(cudaFree(d_VirtualRowPtrs))
    gpuErrchk(cudaFree(d_Nonzeros))
    delete[] nonzeros;
    gpuErrchk(cudaFree(d_VirtualToReal))
    gpuErrchk(cudaFree(d_RealPtrs))
    gpuErrchk(cudaFree(d_Distances))
    gpuErrchk(cudaFree(d_DistancesNext))
    gpuErrchk(cudaFree(d_Frontier))
    gpuErrchk(cudaFree(d_FrontierInitialSize))
    gpuErrchk(cudaFree(d_FrontierNextSize))

    return landmarks;
}

ShortestPathResult BellmanFord::bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingPersisting(u32 source)
{
    i32 device = 0;
    gpuErrchk(cudaSetDevice(device))
    cudaDeviceProp prop;

    gpuErrchk(cudaGetDevice(&device))
    gpuErrchk(cudaGetDeviceProperties(&prop, device))

    std::cout << "Max L2 cache size for persisting access (MB): " << prop.persistingL2CacheMaxSize / (1024 * 1024) << std::endl;

    u32 n = csr->getN();
    u32 virtualN = csr->getVirtualN();
    u32 nnz = csr->getNNZ();
    u32* virtualRowPtrs = csr->getVirtualRowPtrs();
    u32* virtualToReal = csr->getVirtualToReal();
    u32* realPtrs = csr->getRealPtrs();
    u32* cols = csr->getCols();
    u32* vals = reinterpret_cast<u32*>(csr->getVals());

    u32x2* nonzeros = new u32x2[nnz];
    for (u32 i = 0; i < nnz; ++i)
    {
        nonzeros[i].x = cols[i];
        nonzeros[i].y = vals[i];
    }

    ShortestPathResult result;
    result.distances = new u32[n];
    std::fill(result.distances, result.distances + n, UNSIGNED_MAX);
    result.distances[source] = 0;

    auto kernelPtr = BellmanFordKernels::pstepping;

    auto allocateSharedMemory = [](i32 blockSize) -> size_t
    {
        return 0;
    };

    gpuErrchk(cudaFuncSetAttribute(
        kernelPtr,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        0))

    size_t persistingBytes = std::min(static_cast<size_t>(PERSISTENT_CACHE_SIZE) * 1024 * 1024, static_cast<size_t>(prop.persistingL2CacheMaxSize));
    gpuErrchk(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persistingBytes));
    gpuErrchk(cudaDeviceGetLimit(&persistingBytes, cudaLimitPersistingL2CacheSize));
    u32 noVerticesPersisting = static_cast<u32>(std::min(static_cast<size_t>(n), persistingBytes / sizeof(u32)));

    i32 gridSize, blockSize;
    gpuErrchk(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
                                                &gridSize,
                                                &blockSize,
                                                kernelPtr,
                                                allocateSharedMemory,
                                                0))

    u32* d_N;
    u32* d_VirtualRowPtrs;
    u32x2* d_Nonzeros;
    u32* d_VirtualToReal;
    u32* d_RealPtrs;
    u32* d_Distances;
    u32* d_DistancesNext;
    u32x2* d_TopkQueue;
    u32* d_NoActiveVertices;
    u32* d_Frontier;
    u32* d_FrontierInitialSize;
    u32* d_FrontierNextSize;

    gpuErrchk(cudaMalloc(&d_N, sizeof(u32)))
    gpuErrchk(cudaMalloc(&d_VirtualRowPtrs, sizeof(u32) * (virtualN + 1)))
    gpuErrchk(cudaMalloc(&d_Nonzeros, sizeof(u32x2) * nnz))
    gpuErrchk(cudaMalloc(&d_VirtualToReal, sizeof(u32) * virtualN))
    gpuErrchk(cudaMalloc(&d_RealPtrs, sizeof(u32) * (n + 1)))
    gpuErrchk(cudaMalloc(&d_Distances, sizeof(u32) * n))
    gpuErrchk(cudaMalloc(&d_DistancesNext, sizeof(u32) * n))
    gpuErrchk(cudaMalloc(&d_TopkQueue, sizeof(u32x2) * MAX_QUEUE_SIZE))
    gpuErrchk(cudaMalloc(&d_NoActiveVertices, sizeof(u32)))
    gpuErrchk(cudaMalloc(&d_Frontier, sizeof(u32) * virtualN))
    gpuErrchk(cudaMalloc(&d_FrontierInitialSize, sizeof(u32)))
    gpuErrchk(cudaMalloc(&d_FrontierNextSize, sizeof(u32)))

    gpuErrchk(cudaMemcpy(d_N, &n, sizeof(u32), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualRowPtrs, virtualRowPtrs, sizeof(u32) * (virtualN + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Nonzeros, nonzeros, sizeof(u32x2) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualToReal, virtualToReal, sizeof(u32) * virtualN, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_RealPtrs, realPtrs, sizeof(u32) * (n + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Distances, result.distances, sizeof(u32) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_DistancesNext, result.distances, sizeof(u32) * n, cudaMemcpyHostToDevice))

    u32x2* topkQueue = new u32x2[MAX_QUEUE_SIZE];
    u32x2 reset = {UNSIGNED_MAX, UNSIGNED_MAX};
    std::fill(topkQueue, topkQueue + MAX_QUEUE_SIZE, reset);
    gpuErrchk(cudaMemcpy(d_TopkQueue, topkQueue, sizeof(u32x2) * MAX_QUEUE_SIZE, cudaMemcpyHostToDevice))
    delete[] topkQueue;

    gpuErrchk(cudaMemset(d_NoActiveVertices, 0, sizeof(u32)))

    std::vector<u32> initialFrontiers;
    for (u32 vid = realPtrs[source]; vid < realPtrs[source + 1]; ++vid)
    {
        initialFrontiers.emplace_back(vid);
    }
    gpuErrchk(cudaMemcpy(d_Frontier, initialFrontiers.data(), sizeof(u32) * initialFrontiers.size(), cudaMemcpyHostToDevice))
    u32 size = initialFrontiers.size();
    gpuErrchk(cudaMemcpy(d_FrontierInitialSize, &size, sizeof(u32), cudaMemcpyHostToDevice))

    // performance allocation
    auto d_Performance = BellmanFordKernels::allocatePerformanceDevice(n);
    // performance allocation

    // launch
    void* base = d_DistancesNext + n - noVerticesPersisting;
    u64 persistingWindowBytes = sizeof(u32) * noVerticesPersisting;

    cudaLaunchConfig_t launchConfig = {};
    launchConfig.gridDim = dim3(gridSize);
    launchConfig.blockDim = dim3(blockSize);
    launchConfig.dynamicSmemBytes = 0;
    launchConfig.stream = 0;

    cudaLaunchAttribute attrs[2];
    attrs[0].id = cudaLaunchAttributeCooperative;
    attrs[0].val.cooperative = 1;
    attrs[1].id = cudaLaunchAttributeAccessPolicyWindow;
    attrs[1].val.accessPolicyWindow.base_ptr = base;
    attrs[1].val.accessPolicyWindow.num_bytes = persistingWindowBytes;
    attrs[1].val.accessPolicyWindow.hitRatio = 1.0f;
    attrs[1].val.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attrs[1].val.accessPolicyWindow.missProp = cudaAccessPropertyNormal;

    launchConfig.attrs = attrs;
    launchConfig.numAttrs = 2;

    f64 start = omp_get_wtime();
    gpuErrchk(cudaLaunchKernelEx(
        &launchConfig,
        kernelPtr,
        d_N,
        d_VirtualRowPtrs,
        d_Nonzeros,
        d_VirtualToReal,
        d_RealPtrs,
        d_Distances,
        d_DistancesNext,
        d_TopkQueue,
        d_NoActiveVertices,
        d_Frontier,
        d_FrontierInitialSize,
        d_FrontierNextSize,
        d_Performance))
    gpuErrchk(cudaPeekAtLastError())
    gpuErrchk(cudaDeviceSynchronize())
    result.time = omp_get_wtime() - start;

    gpuErrchk(cudaMemcpy(result.distances, d_Distances, sizeof(u32) * n, cudaMemcpyDeviceToHost))

    // performance results
    auto performance = BellmanFordKernels::getPerformanceToHost(d_Performance);

    #ifdef PROFILING
    u32 totalFrontiers = 0;
    u32 totalRealFrontiers = 0;
    u64 totalRelax = 0;
    u64 total = 0;
    for (u32 i = 0; i < performance.noLevels; ++i)
    {
        total += (performance.levelTime[i + 1] - performance.levelTime[i]);
    }
    f64 mult = static_cast<f64>(total) / (result.time * 1000);
    f64 totalLazy = 0;
    for (u32 i = 0; i < performance.noLevels; ++i)
    {
        f64 lazyTook = static_cast<f64>(performance.levelTime[i + 1] - performance.lazyCost[i + 1]) / mult;
        f64 took = static_cast<f64>(performance.levelTime[i + 1] - performance.levelTime[i]) / mult;
        totalLazy += lazyTook;
        u32 noFrontiers = performance.numFrontiers[i];
        u32 noRealFrontiers = performance.numRealFrontiers[i];
        u32 config = performance.config[i];
        std::string configStr;
        switch (config)
        {
            case 0:
                configStr = "Top-K Queue";
                break;
            case 1:
                configStr = "Top-K Queue with Refill";
                break;
            case 2:
            configStr = "Bellman-Ford";
                break;
            default:
                break;
        };
        std::cout << std::fixed << "LEVEL: " << i << " - Took: " << took << " - No Virtual Frontiers: " << noFrontiers << " - No Real Frontiers: " << noRealFrontiers << " - Config: " << configStr << " - No Relaxations: " << performance.numRelaxations[i] << " - Lazy Cost: " << lazyTook << std::endl;
        totalFrontiers += noFrontiers;
        totalRealFrontiers += noRealFrontiers;
        totalRelax += performance.numRelaxations[i];
    }
    std::cout << "Total lazy cost: " << totalLazy << std::endl;
    std::cout << "No levels: " << performance.noLevels << std::endl;
    std::cout << "No frontiers: " << totalFrontiers << std::endl;
    std::cout << "No real frontiers: " << totalRealFrontiers << std::endl;
    std::cout << "No relaxations: " << totalRelax << std::endl;
    #endif

    BellmanFordKernels::deallocatePerformanceHost(performance);
    // performance results

    gpuErrchk(cudaCtxResetPersistingL2Cache());
    gpuErrchk(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));

    gpuErrchk(cudaFree(d_N))
    gpuErrchk(cudaFree(d_VirtualRowPtrs))
    gpuErrchk(cudaFree(d_Nonzeros))
    delete[] nonzeros;
    gpuErrchk(cudaFree(d_VirtualToReal))
    gpuErrchk(cudaFree(d_RealPtrs))
    gpuErrchk(cudaFree(d_Distances))
    gpuErrchk(cudaFree(d_DistancesNext))
    gpuErrchk(cudaFree(d_TopkQueue))
    gpuErrchk(cudaFree(d_NoActiveVertices))
    gpuErrchk(cudaFree(d_Frontier))
    gpuErrchk(cudaFree(d_FrontierInitialSize))
    gpuErrchk(cudaFree(d_FrontierNextSize))

    return result;
}

ShortestPathResult BellmanFord::bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingChainedPersisting(u32 source)
{
    i32 device = 0;
    gpuErrchk(cudaSetDevice(device))
    cudaDeviceProp prop;

    gpuErrchk(cudaGetDevice(&device))
    gpuErrchk(cudaGetDeviceProperties(&prop, device))

    std::cout << "Max L2 cache size for persisting access (MB): " << prop.persistingL2CacheMaxSize / (1024 * 1024) << std::endl;

    u32 n = csr->getN();
    u32 virtualN = csr->getVirtualN();
    u32 nnz = csr->getNNZ();
    u32* virtualRowPtrs = csr->getVirtualRowPtrs();
    u32* virtualToReal = csr->getVirtualToReal();
    u32* realPtrs = csr->getRealPtrs();
    u32* cols = csr->getCols();
    u32* vals = reinterpret_cast<u32*>(csr->getVals());

    u32x2* nonzeros = new u32x2[nnz];
    for (u32 i = 0; i < nnz; ++i)
    {
        nonzeros[i].x = cols[i];
        nonzeros[i].y = vals[i];
    }

    ShortestPathResult result;
    result.distances = new u32[n];
    std::fill(result.distances, result.distances + n, UNSIGNED_MAX);
    result.distances[source] = 0;

    auto kernelPtr = BellmanFordKernels::psteppingChained;

    auto allocateSharedMemory = [](i32 blockSize) -> size_t
    {
        return 0;
    };

    gpuErrchk(cudaFuncSetAttribute(
        kernelPtr,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        0))

    size_t persistingBytes = std::min(static_cast<size_t>(PERSISTENT_CACHE_SIZE) * 1024 * 1024, static_cast<size_t>(prop.persistingL2CacheMaxSize));
    gpuErrchk(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persistingBytes));
    gpuErrchk(cudaDeviceGetLimit(&persistingBytes, cudaLimitPersistingL2CacheSize));
    u32 noVerticesPersisting = static_cast<u32>(std::min(static_cast<size_t>(n), persistingBytes / sizeof(u32)));

    i32 gridSize, blockSize;
    gpuErrchk(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
                                                &gridSize,
                                                &blockSize,
                                                kernelPtr,
                                                allocateSharedMemory,
                                                0))

    u32* d_N;
    u32* d_VirtualRowPtrs;
    u32x2* d_Nonzeros;
    u32* d_VirtualToReal;
    u32* d_RealPtrs;
    u32* d_Distances;
    u32* d_DistancesNext;
    u32x2* d_TopkQueues;
    u32* d_NumEnqueued;
    u32* d_Frontier;
    u32* d_FrontierInitialSize;
    u32* d_FrontierNextSize;

    gpuErrchk(cudaMalloc(&d_N, sizeof(u32)))
    gpuErrchk(cudaMalloc(&d_VirtualRowPtrs, sizeof(u32) * (virtualN + 1)))
    gpuErrchk(cudaMalloc(&d_Nonzeros, sizeof(u32x2) * nnz))
    gpuErrchk(cudaMalloc(&d_VirtualToReal, sizeof(u32) * virtualN))
    gpuErrchk(cudaMalloc(&d_RealPtrs, sizeof(u32) * (n + 1)))
    gpuErrchk(cudaMalloc(&d_Distances, sizeof(u32) * n))
    gpuErrchk(cudaMalloc(&d_DistancesNext, sizeof(u32) * n))
    gpuErrchk(cudaMalloc(&d_TopkQueues, sizeof(u32x2) * MAX_QUEUE_SIZE * NUM_QUEUES))
    gpuErrchk(cudaMalloc(&d_NumEnqueued, sizeof(u32)))
    gpuErrchk(cudaMalloc(&d_Frontier, sizeof(u32) * virtualN))
    gpuErrchk(cudaMalloc(&d_FrontierInitialSize, sizeof(u32)))
    gpuErrchk(cudaMalloc(&d_FrontierNextSize, sizeof(u32)))

    gpuErrchk(cudaMemcpy(d_N, &n, sizeof(u32), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualRowPtrs, virtualRowPtrs, sizeof(u32) * (virtualN + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Nonzeros, nonzeros, sizeof(u32x2) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualToReal, virtualToReal, sizeof(u32) * virtualN, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_RealPtrs, realPtrs, sizeof(u32) * (n + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Distances, result.distances, sizeof(u32) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_DistancesNext, result.distances, sizeof(u32) * n, cudaMemcpyHostToDevice))

    u32x2* topkQueues = new u32x2[MAX_QUEUE_SIZE * NUM_QUEUES];
    u32x2 reset = {UNSIGNED_MAX, UNSIGNED_MAX};
    std::fill(topkQueues, topkQueues + MAX_QUEUE_SIZE * NUM_QUEUES, reset);
    gpuErrchk(cudaMemcpy(d_TopkQueues, topkQueues, sizeof(u32x2) * MAX_QUEUE_SIZE * NUM_QUEUES, cudaMemcpyHostToDevice))
    delete[] topkQueues;

    gpuErrchk(cudaMemset(d_NumEnqueued, 0, sizeof(u32)))

    std::vector<u32> initialFrontiers;
    for (u32 vid = realPtrs[source]; vid < realPtrs[source + 1]; ++vid)
    {
        initialFrontiers.emplace_back(vid);
    }
    gpuErrchk(cudaMemcpy(d_Frontier, initialFrontiers.data(), sizeof(u32) * initialFrontiers.size(), cudaMemcpyHostToDevice))
    u32 size = initialFrontiers.size();
    gpuErrchk(cudaMemcpy(d_FrontierInitialSize, &size, sizeof(u32), cudaMemcpyHostToDevice))

    // performance allocation
    auto d_Performance = BellmanFordKernels::allocatePerformanceDevice(n);
    // performance allocation

    // launch
    void* base = d_DistancesNext + n - noVerticesPersisting;
    u64 persistingWindowBytes = sizeof(u32) * noVerticesPersisting;

    cudaLaunchConfig_t launchConfig = {};
    launchConfig.gridDim = dim3(gridSize);
    launchConfig.blockDim = dim3(blockSize);
    launchConfig.dynamicSmemBytes = 0;
    launchConfig.stream = 0;

    cudaLaunchAttribute attrs[2];
    attrs[0].id = cudaLaunchAttributeCooperative;
    attrs[0].val.cooperative = 1;
    attrs[1].id = cudaLaunchAttributeAccessPolicyWindow;
    attrs[1].val.accessPolicyWindow.base_ptr = base;
    attrs[1].val.accessPolicyWindow.num_bytes = persistingWindowBytes;
    attrs[1].val.accessPolicyWindow.hitRatio = 1.0f;
    attrs[1].val.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attrs[1].val.accessPolicyWindow.missProp = cudaAccessPropertyNormal;

    launchConfig.attrs = attrs;
    launchConfig.numAttrs = 2;

    f64 start = omp_get_wtime();
    gpuErrchk(cudaLaunchKernelEx(
        &launchConfig,
        kernelPtr,
        d_N,
        d_VirtualRowPtrs,
        d_Nonzeros,
        d_VirtualToReal,
        d_RealPtrs,
        d_Distances,
        d_DistancesNext,
        d_TopkQueues,
        d_NumEnqueued,
        d_Frontier,
        d_FrontierInitialSize,
        d_FrontierNextSize,
        d_Performance))
    gpuErrchk(cudaPeekAtLastError())
    gpuErrchk(cudaDeviceSynchronize())
    result.time = omp_get_wtime() - start;

    gpuErrchk(cudaMemcpy(result.distances, d_Distances, sizeof(u32) * n, cudaMemcpyDeviceToHost))

    // performance results
    auto performance = BellmanFordKernels::getPerformanceToHost(d_Performance);

    #ifdef PROFILING
    u32 totalFrontiers = 0;
    u32 totalRealFrontiers = 0;
    u64 totalRelax = 0;
    u64 total = 0;
    for (u32 i = 0; i < performance.noLevels; ++i)
    {
        total += (performance.levelTime[i + 1] - performance.levelTime[i]);
    }
    f64 mult = static_cast<f64>(total) / (result.time * 1000);
    f64 totalLazy = 0;
    for (u32 i = 0; i < performance.noLevels; ++i)
    {
        f64 lazyTook = static_cast<f64>(performance.levelTime[i + 1] - performance.lazyCost[i + 1]) / mult;
        f64 took = static_cast<f64>(performance.levelTime[i + 1] - performance.levelTime[i]) / mult;
        totalLazy += lazyTook;
        u32 noFrontiers = performance.numFrontiers[i];
        u32 noRealFrontiers = performance.numRealFrontiers[i];
        u32 config = performance.config[i];
        std::string configStr;
        switch (config)
        {
            case 0:
                configStr = "Top-K Queue";
                break;
            case 1:
                configStr = "Top-K Queue with Refill";
                break;
            case 2:
            configStr = "Bellman-Ford";
                break;
            default:
                break;
        };
        std::cout << std::fixed << "LEVEL: " << i << " - Took: " << took << " - No Virtual Frontiers: " << noFrontiers << " - No Real Frontiers: " << noRealFrontiers << " - Config: " << configStr << " - No Relaxations: " << performance.numRelaxations[i] << " - Lazy Cost: " << lazyTook << std::endl;
        totalFrontiers += noFrontiers;
        totalRealFrontiers += noRealFrontiers;
        totalRelax += performance.numRelaxations[i];
    }
    std::cout << "Total lazy cost: " << totalLazy << std::endl;
    std::cout << "No levels: " << performance.noLevels << std::endl;
    std::cout << "No frontiers: " << totalFrontiers << std::endl;
    std::cout << "No real frontiers: " << totalRealFrontiers << std::endl;
    std::cout << "No relaxations: " << totalRelax << std::endl;
    #endif

    BellmanFordKernels::deallocatePerformanceHost(performance);
    // performance results

    gpuErrchk(cudaCtxResetPersistingL2Cache());
    gpuErrchk(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));

    gpuErrchk(cudaFree(d_N))
    gpuErrchk(cudaFree(d_VirtualRowPtrs))
    gpuErrchk(cudaFree(d_Nonzeros))
    delete[] nonzeros;
    gpuErrchk(cudaFree(d_VirtualToReal))
    gpuErrchk(cudaFree(d_RealPtrs))
    gpuErrchk(cudaFree(d_Distances))
    gpuErrchk(cudaFree(d_DistancesNext))
    gpuErrchk(cudaFree(d_TopkQueues))
    gpuErrchk(cudaFree(d_NumEnqueued))
    gpuErrchk(cudaFree(d_Frontier))
    gpuErrchk(cudaFree(d_FrontierInitialSize))
    gpuErrchk(cudaFree(d_FrontierNextSize))

    return result;
}

ShortestPathResult BellmanFord::bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingV2Persisting(u32 source)
{
    i32 device = 0;
    gpuErrchk(cudaSetDevice(device))
    cudaDeviceProp prop;

    gpuErrchk(cudaGetDevice(&device))
    gpuErrchk(cudaGetDeviceProperties(&prop, device))

    std::cout << "Max L2 cache size for persisting access (MB): " << prop.persistingL2CacheMaxSize / (1024 * 1024) << std::endl;

    u32 n = csr->getN();
    u32 virtualN = csr->getVirtualN();
    u32 nnz = csr->getNNZ();
    u32* virtualRowPtrs = csr->getVirtualRowPtrs();
    u32* virtualToReal = csr->getVirtualToReal();
    u32* realPtrs = csr->getRealPtrs();
    u32* cols = csr->getCols();
    u32* vals = reinterpret_cast<u32*>(csr->getVals());

    u32x2* nonzeros = new u32x2[nnz];
    for (u32 i = 0; i < nnz; ++i)
    {
        nonzeros[i].x = cols[i];
        nonzeros[i].y = vals[i];
    }

    ShortestPathResult result;
    result.distances = new u32[n];
    std::fill(result.distances, result.distances + n, UNSIGNED_MAX);
    result.distances[source] = 0;

    auto kernelPtr = BellmanFordKernels::psteppingV2;

    auto allocateSharedMemory = [](i32 blockSize) -> size_t
    {
        return 0;
    };

    gpuErrchk(cudaFuncSetAttribute(
        kernelPtr,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        0))

    size_t persistingBytes = std::min(static_cast<size_t>(PERSISTENT_CACHE_SIZE) * 1024 * 1024, static_cast<size_t>(prop.persistingL2CacheMaxSize));
    gpuErrchk(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persistingBytes));
    gpuErrchk(cudaDeviceGetLimit(&persistingBytes, cudaLimitPersistingL2CacheSize));
    u32 noVerticesPersisting = static_cast<u32>(std::min(static_cast<size_t>(n), persistingBytes / sizeof(u32)));

    i32 gridSize, blockSize;
    gpuErrchk(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
                                                &gridSize,
                                                &blockSize,
                                                kernelPtr,
                                                allocateSharedMemory,
                                                0))

    u32* d_N;
    u32* d_VirtualRowPtrs;
    u32x2* d_Nonzeros;
    u32* d_VirtualToReal;
    u32* d_RealPtrs;
    u32* d_Distances;
    u32* d_DistancesNext;
    u32x2* d_TopkQueue;
    u32* d_Frontier;
    u32* d_FrontierInitialSize;
    u32* d_FrontierNextSize;

    gpuErrchk(cudaMalloc(&d_N, sizeof(u32)))
    gpuErrchk(cudaMalloc(&d_VirtualRowPtrs, sizeof(u32) * (virtualN + 1)))
    gpuErrchk(cudaMalloc(&d_Nonzeros, sizeof(u32x2) * nnz))
    gpuErrchk(cudaMalloc(&d_VirtualToReal, sizeof(u32) * virtualN))
    gpuErrchk(cudaMalloc(&d_RealPtrs, sizeof(u32) * (n + 1)))
    gpuErrchk(cudaMalloc(&d_Distances, sizeof(u32) * n))
    gpuErrchk(cudaMalloc(&d_DistancesNext, sizeof(u32) * n))
    gpuErrchk(cudaMalloc(&d_TopkQueue, sizeof(u32x2) * MAX_QUEUE_SIZE))
    gpuErrchk(cudaMalloc(&d_Frontier, sizeof(u32) * virtualN))
    gpuErrchk(cudaMalloc(&d_FrontierInitialSize, sizeof(u32)))
    gpuErrchk(cudaMalloc(&d_FrontierNextSize, sizeof(u32)))

    gpuErrchk(cudaMemcpy(d_N, &n, sizeof(u32), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualRowPtrs, virtualRowPtrs, sizeof(u32) * (virtualN + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Nonzeros, nonzeros, sizeof(u32x2) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualToReal, virtualToReal, sizeof(u32) * virtualN, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_RealPtrs, realPtrs, sizeof(u32) * (n + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Distances, result.distances, sizeof(u32) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_DistancesNext, result.distances, sizeof(u32) * n, cudaMemcpyHostToDevice))

    u32x2* topkQueue = new u32x2[MAX_QUEUE_SIZE];
    u32x2 reset = {UNSIGNED_MAX, UNSIGNED_MAX};
    std::fill(topkQueue, topkQueue + MAX_QUEUE_SIZE, reset);
    gpuErrchk(cudaMemcpy(d_TopkQueue, topkQueue, sizeof(u32x2) * MAX_QUEUE_SIZE, cudaMemcpyHostToDevice))
    delete[] topkQueue;

    std::vector<u32> initialFrontiers;
    for (u32 vid = realPtrs[source]; vid < realPtrs[source + 1]; ++vid)
    {
        initialFrontiers.emplace_back(vid);
    }
    gpuErrchk(cudaMemcpy(d_Frontier, initialFrontiers.data(), sizeof(u32) * initialFrontiers.size(), cudaMemcpyHostToDevice))
    u32 size = initialFrontiers.size();
    gpuErrchk(cudaMemcpy(d_FrontierInitialSize, &size, sizeof(u32), cudaMemcpyHostToDevice))

    // performance allocation
    auto d_Performance = BellmanFordKernels::allocatePerformanceDevice(n);
    // performance allocation

    // launch
    void* base = d_DistancesNext + n - noVerticesPersisting;
    u64 persistingWindowBytes = sizeof(u32) * noVerticesPersisting;

    cudaLaunchConfig_t launchConfig = {};
    launchConfig.gridDim = dim3(gridSize);
    launchConfig.blockDim = dim3(blockSize);
    launchConfig.dynamicSmemBytes = 0;
    launchConfig.stream = 0;

    cudaLaunchAttribute attrs[2];
    attrs[0].id = cudaLaunchAttributeCooperative;
    attrs[0].val.cooperative = 1;
    attrs[1].id = cudaLaunchAttributeAccessPolicyWindow;
    attrs[1].val.accessPolicyWindow.base_ptr = base;
    attrs[1].val.accessPolicyWindow.num_bytes = persistingWindowBytes;
    attrs[1].val.accessPolicyWindow.hitRatio = 1.0f;
    attrs[1].val.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attrs[1].val.accessPolicyWindow.missProp = cudaAccessPropertyNormal;

    launchConfig.attrs = attrs;
    launchConfig.numAttrs = 2;

    f64 start = omp_get_wtime();
    gpuErrchk(cudaLaunchKernelEx(
        &launchConfig,
        kernelPtr,
        d_N,
        d_VirtualRowPtrs,
        d_Nonzeros,
        d_VirtualToReal,
        d_RealPtrs,
        d_Distances,
        d_DistancesNext,
        d_TopkQueue,
        d_Frontier,
        d_FrontierInitialSize,
        d_FrontierNextSize,
        d_Performance))
    gpuErrchk(cudaPeekAtLastError())
    gpuErrchk(cudaDeviceSynchronize())
    result.time = omp_get_wtime() - start;

    gpuErrchk(cudaMemcpy(result.distances, d_Distances, sizeof(u32) * n, cudaMemcpyDeviceToHost))

    // performance results
    auto performance = BellmanFordKernels::getPerformanceToHost(d_Performance);

    #ifdef PROFILING
    u32 totalFrontiers = 0;
    u32 totalRealFrontiers = 0;
    u64 totalRelax = 0;
    u64 total = 0;
    for (u32 i = 0; i < performance.noLevels; ++i)
    {
        total += (performance.levelTime[i + 1] - performance.levelTime[i]);
    }
    f64 mult = static_cast<f64>(total) / (result.time * 1000);
    f64 totalLazy = 0;
    for (u32 i = 0; i < performance.noLevels; ++i)
    {
        f64 lazyTook = static_cast<f64>(performance.levelTime[i + 1] - performance.lazyCost[i + 1]) / mult;
        f64 took = static_cast<f64>(performance.levelTime[i + 1] - performance.levelTime[i]) / mult;
        totalLazy += lazyTook;
        u32 noFrontiers = performance.numFrontiers[i];
        u32 noRealFrontiers = performance.numRealFrontiers[i];
        u32 config = performance.config[i];
        std::string configStr;
        switch (config)
        {
            case 0:
                configStr = "Top-K Queue";
                break;
            case 1:
                configStr = "Top-K Queue with Refill";
                break;
            case 2:
            configStr = "Bellman-Ford";
                break;
            default:
                break;
        };
        std::cout << std::fixed << "LEVEL: " << i << " - Took: " << took << " - No Virtual Frontiers: " << noFrontiers << " - No Real Frontiers: " << noRealFrontiers << " - Config: " << configStr << " - No Relaxations: " << performance.numRelaxations[i] << " - Lazy Cost: " << lazyTook << std::endl;
        totalFrontiers += noFrontiers;
        totalRealFrontiers += noRealFrontiers;
        totalRelax += performance.numRelaxations[i];
    }
    std::cout << "Total lazy cost: " << totalLazy << std::endl;
    std::cout << "No levels: " << performance.noLevels << std::endl;
    std::cout << "No frontiers: " << totalFrontiers << std::endl;
    std::cout << "No real frontiers: " << totalRealFrontiers << std::endl;
    std::cout << "No relaxations: " << totalRelax << std::endl;
    #endif

    BellmanFordKernels::deallocatePerformanceHost(performance);
    // performance results

    gpuErrchk(cudaCtxResetPersistingL2Cache());
    gpuErrchk(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));

    gpuErrchk(cudaFree(d_N))
    gpuErrchk(cudaFree(d_VirtualRowPtrs))
    gpuErrchk(cudaFree(d_Nonzeros))
    delete[] nonzeros;
    gpuErrchk(cudaFree(d_VirtualToReal))
    gpuErrchk(cudaFree(d_RealPtrs))
    gpuErrchk(cudaFree(d_Distances))
    gpuErrchk(cudaFree(d_DistancesNext))
    gpuErrchk(cudaFree(d_TopkQueue))
    gpuErrchk(cudaFree(d_Frontier))
    gpuErrchk(cudaFree(d_FrontierInitialSize))
    gpuErrchk(cudaFree(d_FrontierNextSize))

    return result;
}

std::vector<ShortestPathResult> BellmanFord::bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingV2PersistingMultiSource(const std::vector<u32>& sources)
{
    i32 device = 0;
    gpuErrchk(cudaSetDevice(device))
    cudaDeviceProp prop;

    gpuErrchk(cudaGetDevice(&device))
    gpuErrchk(cudaGetDeviceProperties(&prop, device))

    std::cout << "Max L2 cache size for persisting access (MB): " << prop.persistingL2CacheMaxSize / (1024 * 1024) << std::endl;

    u32 n = csr->getN();
    u32* csrRowPtrs = csr->getRowPtrs();
    u32* cols = csr->getCols();
    u32* vals = reinterpret_cast<u32*>(csr->getVals());
    u32 maxVirtualDegree = csr->getVirtualMaxDegree();

    u32 outMaxDegree = 0;
    u32 outHub = 0;
    u32 sinkStart = UNSIGNED_MAX;
    for (u32 i = 0; i < n; ++i)
    {
        u32 degree = csrRowPtrs[i + 1] - csrRowPtrs[i];
        if (degree == 0)
        {
            sinkStart = std::min(sinkStart, i);
        }
        if (degree > outMaxDegree)
        {
            outMaxDegree = degree;
            outHub = i;
        }
    }
    sinkStart = std::min(n, sinkStart);

    std::vector<u32> rowPtrs(n + 1, 0);
    std::vector<u32> sinkRowPtrs(n + 1, 0);
    #pragma omp parallel for num_threads(omp_get_max_threads()) schedule(static, 4096)
    for (u32 u = 0; u < n; ++u)
    {
        for (u32 ptr = csrRowPtrs[u]; ptr < csrRowPtrs[u + 1]; ++ptr)
        {
            ++(cols[ptr] < sinkStart ? rowPtrs : sinkRowPtrs)[u + 1];
        }
    }
    for (u32 u = 0; u < n; ++u)
    {
        rowPtrs[u + 1] += rowPtrs[u];
        sinkRowPtrs[u + 1] += sinkRowPtrs[u];
    }
    u32 nnz = rowPtrs[n];
    u32 noSinkEdges = sinkRowPtrs[n];

    std::vector<u32x2> edges(nnz);
    std::vector<u32> sinkSources(noSinkEdges);
    std::vector<u32x2> sinkEdges(noSinkEdges);
    u32 maxWeight = 0;
    #pragma omp parallel for num_threads(omp_get_max_threads()) schedule(static, 4096) reduction(max : maxWeight)
    for (u32 u = 0; u < n; ++u)
    {
        u32 mainPtr = rowPtrs[u];
        u32 sinkPtr = sinkRowPtrs[u];
        for (u32 ptr = csrRowPtrs[u]; ptr < csrRowPtrs[u + 1]; ++ptr)
        {
            if (cols[ptr] < sinkStart)
            {
                edges[mainPtr++] = {cols[ptr], vals[ptr]};
                maxWeight = std::max(maxWeight, vals[ptr]);
            }
            else
            {
                sinkSources[sinkPtr] = u;
                sinkEdges[sinkPtr++] = {cols[ptr], vals[ptr]};
            }
        }
    }

    // virtual graph over the main adjacency
    std::vector<u32> realPtrs(n + 1, 0);
    for (u32 u = 0; u < n; ++u)
    {
        realPtrs[u + 1] = realPtrs[u] + (rowPtrs[u + 1] - rowPtrs[u] + maxVirtualDegree - 1) / maxVirtualDegree;
    }
    u32 virtualN = realPtrs[n];
    std::vector<u32> virtualRowPtrs(virtualN + 1);
    std::vector<u32> virtualToReal(virtualN);
    #pragma omp parallel for num_threads(omp_get_max_threads()) schedule(static, 2048)
    for (u32 u = 0; u < n; ++u)
    {
        for (u32 vid = realPtrs[u]; vid < realPtrs[u + 1]; ++vid)
        {
            virtualToReal[vid] = u;
            virtualRowPtrs[vid] = rowPtrs[u] + (vid - realPtrs[u]) * maxVirtualDegree;
        }
    }
    virtualRowPtrs[virtualN] = nnz;

    std::vector<u32x4> virtualMeta(virtualN);
    #pragma omp parallel for num_threads(omp_get_max_threads()) schedule(static, 2048)
    for (u32 vid = 0; vid < virtualN; ++vid)
    {
        u32 rowStart = virtualRowPtrs[vid];
        u32 rowEnd = virtualRowPtrs[vid + 1];
        u32 realID = virtualToReal[vid];
        virtualMeta[vid] = {rowStart, rowEnd, realID, UNSIGNED_MAX};
    }
    //

    BellmanFordKernels::HubParameters hub;
    hub.hubDistance = UNSIGNED_MAX;
    hub.vertexBits = std::bit_width(n - 1);
    u32 weightBits = std::bit_width(maxWeight);
    hub.boundShift = hub.vertexBits + weightBits;
    if (hub.boundShift >= 64)
    {
        throw std::runtime_error("Vertex and weight fields do not fit into a 64-bit packed edge.");
    }
    u32 boundBits = 64 - hub.boundShift;
    hub.vertexMask = ((1u << hub.vertexBits) - 1);
    hub.weightMask = ((1u << weightBits) - 1);
    hub.noBound = (boundBits >= 32) ? UNSIGNED_MAX : ((1u << boundBits) - 1);

    std::vector<ShortestPathResult> results;

    auto kernelPtr = BellmanFordKernels::psteppingV2Final;

    auto allocateSharedMemory = [](i32 blockSize) -> size_t
    {
        return (blockSize / WARP_SIZE) * BellmanFordKernels::SHARED_BYTES_PER_WARP;
    };

    gpuErrchk(cudaFuncSetAttribute(
        kernelPtr,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        BellmanFordKernels::SHARED_MEMORY_CARVEOUT))


    u32 noWords = (sinkStart + 63) / 64;
    u32 paddedNoWords = ((noWords + 31) / 32) * 32;
    size_t bitmapBytes = sizeof(u64) * paddedNoWords;
    size_t persistingBytes = std::min(static_cast<size_t>(BellmanFordKernels::PERSISTENT_WINDOW_MIB) * 1024 * 1024, static_cast<size_t>(prop.persistingL2CacheMaxSize));
    gpuErrchk(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persistingBytes));
    gpuErrchk(cudaDeviceGetLimit(&persistingBytes, cudaLimitPersistingL2CacheSize));

    i32 gridSize, blockSize;
    gpuErrchk(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
                                                &gridSize,
                                                &blockSize,
                                                kernelPtr,
                                                allocateSharedMemory,
                                                0))

    std::cout << "Grid Size: " << gridSize << " - Block Size: " << blockSize << std::endl;
    u32* d_SinkSources;
    u32x2* d_SinkEdges;
    u32x4* d_VirtualMeta;
    u32x2* d_Nonzeros;
    u32* d_RealPtrs;
    u32* d_Distances;
    u32x2* d_TopkQueue;
    u32* d_Frontier;
    u32* d_FrontierInitialSize;
    u32* d_FrontierNextSize;
    u64* d_DirtyVertices;
    u32x4* d_BigPushes;
    u32* d_BigPushCount;
    i32* d_VirtualMinKeys;
    i32* d_RealMinKeys;
    u32* d_ActiveCount;
    u32* d_FrontierCount;
    u32* d_ForwardLandmarks;
    u32* d_BackwardLandmarks;

    gpuErrchk(cudaMalloc(&d_SinkSources, sizeof(u32) * noSinkEdges))
    gpuErrchk(cudaMalloc(&d_SinkEdges, sizeof(u32x2) * noSinkEdges))
    gpuErrchk(cudaMalloc(&d_VirtualMeta, sizeof(u32x4) * virtualN))
    gpuErrchk(cudaMalloc(&d_Nonzeros, sizeof(u32x2) * nnz))
    gpuErrchk(cudaMalloc(&d_RealPtrs, sizeof(u32) * (n + 1)))
    gpuErrchk(cudaMalloc(&d_TopkQueue, sizeof(u32x2) * BellmanFordKernels::TOPK_MAX_QUEUE_SIZE))
    gpuErrchk(cudaMemset(d_TopkQueue, 0xFF, sizeof(u32x2) * BellmanFordKernels::TOPK_MAX_QUEUE_SIZE))
    gpuErrchk(cudaMalloc(&d_Frontier, sizeof(u32) * virtualN))
    gpuErrchk(cudaMalloc(&d_FrontierInitialSize, sizeof(u32)))
    gpuErrchk(cudaMalloc(&d_FrontierNextSize, sizeof(u32)))
    {
        i8* pool;
        gpuErrchk(cudaMalloc(&pool, bitmapBytes + sizeof(u32) * n))
        d_DirtyVertices = reinterpret_cast<u64*>(pool);
        d_Distances = reinterpret_cast<u32*>(pool + bitmapBytes);
    }
    gpuErrchk(cudaMalloc(&d_BigPushes, sizeof(u32x4) * BellmanFordKernels::BIG_PUSH_CAPACITY))
    gpuErrchk(cudaMalloc(&d_BigPushCount, sizeof(u32)))
    gpuErrchk(cudaMalloc(&d_VirtualMinKeys, sizeof(i32) * virtualN))
    gpuErrchk(cudaMalloc(&d_RealMinKeys, sizeof(i32) * n))
    gpuErrchk(cudaMalloc(&d_ActiveCount, sizeof(u32)))
    gpuErrchk(cudaMalloc(&d_FrontierCount, sizeof(u32)))
    hub.virtualMinKeys = d_VirtualMinKeys;
    hub.realMinKeys = d_RealMinKeys;

    gpuErrchk(cudaMemcpy(d_SinkSources, sinkSources.data(), sizeof(u32) * noSinkEdges, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_SinkEdges, sinkEdges.data(), sizeof(u32x2) * noSinkEdges, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualMeta, virtualMeta.data(), sizeof(u32x4) * virtualN, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_RealPtrs, realPtrs.data(), sizeof(u32) * (n + 1), cudaMemcpyHostToDevice))

    auto uploadNonzeros = [&](const std::vector<u32>& bounds)
    {
        std::vector<u32x2> nonzeros(nnz);
        #pragma omp parallel for num_threads(omp_get_max_threads()) schedule(static, 2048)
        for (u64 i = 0; i < nnz; ++i)
        {
            u64 bound = bounds.empty() ? hub.noBound : bounds[i];
            u64 packed = (bound << hub.boundShift) | (static_cast<u64>(edges[i].y) << hub.vertexBits) | edges[i].x;
            nonzeros[i] = {static_cast<u32>(packed), static_cast<u32>(packed >> 32)};
        }
        gpuErrchk(cudaMemcpy(d_Nonzeros, nonzeros.data(), sizeof(u32x2) * nnz, cudaMemcpyHostToDevice))
    };
    uploadNonzeros(std::vector<u32>());

    std::vector<i32> virtualMinKeys(virtualN, BellmanFordKernels::NO_CUT);
    gpuErrchk(cudaMemcpy(d_VirtualMinKeys, virtualMinKeys.data(), sizeof(i32) * virtualN, cudaMemcpyHostToDevice))
    std::vector<i32> realMinKeys(n, BellmanFordKernels::NO_CUT);
    gpuErrchk(cudaMemcpy(d_RealMinKeys, realMinKeys.data(), sizeof(i32) * n, cudaMemcpyHostToDevice))

    auto allToHub = [&n, &nnz, &rowPtrs, &edges, &prop](u32 hubVertex, std::vector<u32>& res)
    {
        // d(v, hub) for all v
        u32* d_RowPtrs;
        u32x2* d_Edges;
        u32* d_R;
        u32* d_Changed;
        gpuErrchk(cudaMalloc(&d_RowPtrs, sizeof(u32) * (n + 1)))
        gpuErrchk(cudaMalloc(&d_Edges, sizeof(u32x2) * nnz))
        gpuErrchk(cudaMalloc(&d_R, sizeof(u32) * n))
        gpuErrchk(cudaMalloc(&d_Changed, sizeof(u32) * 3))
        gpuErrchk(cudaMemcpy(d_RowPtrs, rowPtrs.data(), sizeof(u32) * (n + 1), cudaMemcpyHostToDevice))
        gpuErrchk(cudaMemcpy(d_Edges, edges.data(), sizeof(u32x2) * nnz, cudaMemcpyHostToDevice))
        gpuErrchk(cudaMemset(d_R, 0xFF, sizeof(u32) * n))
        gpuErrchk(cudaMemset(d_R + hubVertex, 0, sizeof(u32)))
        gpuErrchk(cudaMemset(d_Changed, 0, sizeof(u32) * 3))

        i32 toHubBlockSize = 256;
        i32 toHubBlocksPerSM = 0;
        gpuErrchk(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&toHubBlocksPerSM, BellmanFordKernels::allToHub, toHubBlockSize, 0))
        i32 toHubGridSize = toHubBlocksPerSM * prop.multiProcessorCount;
        void* toHubArgs[] = {(void*)&n, &d_RowPtrs, &d_Edges, &d_R, &d_Changed};
        gpuErrchk(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(BellmanFordKernels::allToHub), toHubGridSize, toHubBlockSize, toHubArgs, 0, 0))
        gpuErrchk(cudaPeekAtLastError())
        gpuErrchk(cudaDeviceSynchronize())

        gpuErrchk(cudaMemcpy(res.data(), d_R, sizeof(u32) * n, cudaMemcpyDeviceToHost))
        gpuErrchk(cudaFree(d_RowPtrs))
        gpuErrchk(cudaFree(d_Edges))
        gpuErrchk(cudaFree(d_R))
        gpuErrchk(cudaFree(d_Changed))
    };

    i32 landmarkBlockSize = 256;
    i32 landmarkBlocksPerSM = 0;
    gpuErrchk(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&landmarkBlocksPerSM, BellmanFordKernels::setLandmarkDistances, landmarkBlockSize, 0))
    i32 landmarkGridSize = landmarkBlocksPerSM * prop.multiProcessorCount;

    auto landmarkKernel = [&sinkStart, &n, &d_ForwardLandmarks, &d_BackwardLandmarks, &d_Distances, &landmarkBlockSize, &landmarkGridSize](u32 source)
    {
        void* args[] = {(void*)&sinkStart, (void*)&n, (void*)&source, (void*)&d_ForwardLandmarks, (void*)&d_BackwardLandmarks, (void*)&d_Distances};
        gpuErrchk(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(BellmanFordKernels::setLandmarkDistances), landmarkGridSize, landmarkBlockSize, args, 0, 0))
        gpuErrchk(cudaPeekAtLastError())
        gpuErrchk(cudaDeviceSynchronize())
    };

    std::vector<u32> toHub;
    u32* forwardLandmarks = new u32[static_cast<u64>(sinkStart) * BellmanFordKernels::LANDMARK_VERTICES]; // row major
    u32* backwardLandmarks = new u32[static_cast<u64>(sinkStart) * BellmanFordKernels::LANDMARK_VERTICES]; // col major
    bool landmarksActive = false;

    // launch
    auto solve = [&](u32 source, bool report = false) -> std::pair<f64, f64>
    {
        hub.hubDistance = toHub.empty() ? UNSIGNED_MAX : toHub[source];

        gpuErrchk(cudaMemset(d_Distances, 0xFF, sizeof(u32) * n))
        gpuErrchk(cudaMemset(d_Distances + source, 0, sizeof(u32)))

        std::vector<u32> initialFrontiers;
        for (u32 vid = realPtrs[source]; vid < realPtrs[source + 1]; ++vid)
        {
            initialFrontiers.emplace_back(vid);
        }
        gpuErrchk(cudaMemcpy(d_Frontier, initialFrontiers.data(), sizeof(u32) * initialFrontiers.size(), cudaMemcpyHostToDevice))
        u32 size = initialFrontiers.size();
        gpuErrchk(cudaMemcpy(d_FrontierInitialSize, &size, sizeof(u32), cudaMemcpyHostToDevice))
        gpuErrchk(cudaMemset(d_DirtyVertices, 0, sizeof(u64) * noWords))
        gpuErrchk(cudaMemset(d_BigPushCount, 0, sizeof(u32)))

        void* base = d_DirtyVertices;

        cudaLaunchConfig_t launchConfig = {};
        launchConfig.gridDim = dim3(gridSize);
        launchConfig.blockDim = dim3(blockSize);
        launchConfig.dynamicSmemBytes = allocateSharedMemory(blockSize);
        launchConfig.stream = 0;

        cudaLaunchAttribute attrs[2];
        attrs[0].id = cudaLaunchAttributeCooperative;
        attrs[0].val.cooperative = 1;
        attrs[1].id = cudaLaunchAttributeAccessPolicyWindow;
        attrs[1].val.accessPolicyWindow.base_ptr = base;
        attrs[1].val.accessPolicyWindow.num_bytes = persistingBytes;
        attrs[1].val.accessPolicyWindow.hitRatio = 1.0f;
        attrs[1].val.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        attrs[1].val.accessPolicyWindow.missProp = cudaAccessPropertyNormal;

        launchConfig.attrs = attrs;
        launchConfig.numAttrs = 2;

        auto d_Performance = BellmanFordKernels::allocatePerformanceDevice(n);

        f64 start = omp_get_wtime();
        if (landmarksActive && source < sinkStart)
        {
            landmarkKernel(source);
        }
        f64 landmarkTook = omp_get_wtime() - start;
        gpuErrchk(cudaLaunchKernelEx(
            &launchConfig,
            kernelPtr,
            noSinkEdges,
            noWords,
            d_VirtualMeta,
            d_Nonzeros,
            d_SinkSources,
            d_SinkEdges,
            d_RealPtrs,
            d_Distances,
            d_TopkQueue,
            d_Frontier,
            d_FrontierInitialSize,
            d_FrontierNextSize,
            d_DirtyVertices,
            d_BigPushes,
            d_BigPushCount,
            d_ActiveCount,
            d_FrontierCount,
            hub,
            d_Performance))
        gpuErrchk(cudaPeekAtLastError())
        gpuErrchk(cudaDeviceSynchronize())
        f64 time = omp_get_wtime() - start;

        // performance results
        auto performance = BellmanFordKernels::getPerformanceToHost(d_Performance);

        #ifdef PROFILING
        if (report)
        {
            u32 totalFrontiers = 0;
            u32 totalRealFrontiers = 0;
            u64 totalRelax = 0;
            u64 total = 0;
            for (u32 i = 0; i < performance.noLevels; ++i)
            {
                total += (performance.levelTime[i + 1] - performance.levelTime[i]);
            }
            f64 mult = static_cast<f64>(total) / (time * 1000);
            f64 totalLazy = 0;
            for (u32 i = 0; i < performance.noLevels; ++i)
            {
                f64 lazyTook = static_cast<f64>(performance.levelTime[i + 1] - performance.lazyCost[i + 1]) / mult;
                f64 took = static_cast<f64>(performance.levelTime[i + 1] - performance.levelTime[i]) / mult;
                totalLazy += lazyTook;
                u32 noFrontiers = performance.numFrontiers[i];
                u32 noRealFrontiers = performance.numRealFrontiers[i];
                std::cout << std::fixed << "LEVEL: " << i << " - Took: " << took << " - No Virtual Frontiers: " << noFrontiers << " - No Real Frontiers: " << noRealFrontiers << " - No Relaxations: " << performance.numRelaxations[i] << " - Lazy Cost: " << lazyTook << std::endl;
                totalFrontiers += noFrontiers;
                totalRealFrontiers += noRealFrontiers;
                totalRelax += performance.numRelaxations[i];
            }
            std::cout << "Total lazy cost: " << totalLazy << std::endl;
            std::cout << "No levels: " << performance.noLevels << std::endl;
            std::cout << "No frontiers: " << totalFrontiers << std::endl;
            std::cout << "No real frontiers: " << totalRealFrontiers << std::endl;
            std::cout << "No relaxations: " << totalRelax << std::endl;
        }
        #endif

        BellmanFordKernels::deallocatePerformanceHost(performance);
        // performance results

        return {time, landmarkTook};
    };

    // hub setup
    if (boundBits >= BellmanFordKernels::MIN_BOUND_BITS)
    {
        std::vector<u32> samples(BellmanFordKernels::SAMPLES, 0);
        samples[0] = outHub;
        for (u32 k = 1; k < BellmanFordKernels::SAMPLES; ++k)
        {
            u32 u = rand(0, sinkStart - 1, 42);
            samples[k] = u;
        }

        auto indegrees = csr->computeIndegrees();
        u32 noCandidates = std::min(BellmanFordKernels::HUB_CANDIDATES, sinkStart);
        std::vector<u32> candidates(sinkStart);
        for (u32 u = 0; u < sinkStart; ++u) candidates[u] = u;
        std::partial_sort(candidates.begin(), candidates.begin() + noCandidates, candidates.end(), [&](u32 a, u32 b)
        {
            return indegrees[a].second != indegrees[b].second ? indegrees[a].second > indegrees[b].second : a < b;
        });
        candidates.resize(noCandidates);
        std::vector<u64> scores(noCandidates, 0);
        std::vector<u32> sampleDistances(n);
        u32 sampleStride = std::max(1u, sinkStart >> BellmanFordKernels::LANDMARK_SAMPLE_SHIFT);
        u32 noLandmarkSamples = (sinkStart + sampleStride - 1) / sampleStride;
        std::vector<std::vector<u32>> trainingSamples; // [t][j] d(t, j * sampleStride) | SAMPLES x noLandmarkSamples
        std::vector<std::vector<u32>> trainingToCandidate; // [t][h] d(t, candidates[h]) | SAMPLES X HUB_CANDIDATES
        for (u32 sample: samples)
        {
            solve(sample);
            gpuErrchk(cudaMemcpy(sampleDistances.data(), d_Distances, sizeof(u32) * n, cudaMemcpyDeviceToHost))
            for (u32 h = 0; h < noCandidates; ++h)
            {
                scores[h] += std::min(sampleDistances[candidates[h]], BellmanFordKernels::HUB_SCORE_CAP);
            }
            u64 reached = 0;
            #pragma omp parallel for num_threads(omp_get_max_threads()) schedule(static, 65536) reduction(+ : reached)
            for (u32 i = 0; i < n; ++i) reached += (sampleDistances[i] != UNSIGNED_MAX);
            if (reached * 4 > n)
            {
                std::vector<u32> truth(noLandmarkSamples);
                for (u32 j = 0; j < noLandmarkSamples; ++j) truth[j] = sampleDistances[j * sampleStride];
                trainingSamples.emplace_back(std::move(truth));
                std::vector<u32> toCandidates(noCandidates);
                for (u32 h = 0; h < noCandidates; ++h) toCandidates[h] = sampleDistances[candidates[h]];
                trainingToCandidate.emplace_back(std::move(toCandidates));
            }
        }

        u32 noLandmarkCandidates = std::min(BellmanFordKernels::LANDMARK_CANDIDATES, noCandidates);
        std::vector<u32> order(noCandidates);
        for (u32 h = 0; h < noCandidates; ++h) order[h] = h;
        std::partial_sort(order.begin(), order.begin() + noLandmarkCandidates, order.end(), [&](u32 a, u32 b) { return scores[a] < scores[b]; });

        std::vector<u32> landmarkVertices;
        if (trainingSamples.empty() || noLandmarkCandidates <= BellmanFordKernels::LANDMARK_VERTICES)
        {
            for (u32 c = 0; c < noLandmarkCandidates; ++c) landmarkVertices.emplace_back(candidates[order[c]]);
        }
        else
        {
            u32 noTraining = trainingSamples.size();
            std::vector<std::vector<u32>> candidateSamples(noLandmarkCandidates, std::vector<u32>(noLandmarkSamples)); // [c][j] d(c, j * sampleStride) | LANDMARK_VERTICES x noLandmarkSamples
            for (u32 c = 0; c < noLandmarkCandidates; ++c)
            {
                solve(candidates[order[c]]);
                gpuErrchk(cudaMemcpy(sampleDistances.data(), d_Distances, sizeof(u32) * sinkStart, cudaMemcpyDeviceToHost))
                for (u32 j = 0; j < noLandmarkSamples; ++j) candidateSamples[c][j] = sampleDistances[j * sampleStride];
            }
            std::vector<std::vector<u32>> coverage(noTraining, std::vector<u32>(noLandmarkSamples, UNSIGNED_MAX)); // [t][j] best bound so far | SAMPLES x noLandmarkSamples
            std::vector<bool> used(noLandmarkCandidates, false);
            for (u32 step = 0; step < BellmanFordKernels::LANDMARK_VERTICES; ++step)
            {
                u64 bestScore = ~0ull;
                u32 best = 0;
                for (u32 c = 0; c < noLandmarkCandidates; ++c)
                {
                    if (used[c]) continue;
                    u64 score = 0;
                    for (u32 t = 0; t < noTraining; ++t)
                    {
                        u32 toCandidate = trainingToCandidate[t][order[c]];
                        const u32* fromCandidate = candidateSamples[c].data();
                        const u32* truth = trainingSamples[t].data();
                        const u32* bound = coverage[t].data();
                        #pragma omp parallel for num_threads(omp_get_max_threads()) schedule(static, 65536) reduction(+ : score)
                        for (u32 j = 0; j < noLandmarkSamples; ++j)
                        {
                            if (truth[j] == UNSIGNED_MAX) continue;
                            u32 b = bound[j];
                            if (toCandidate != UNSIGNED_MAX && fromCandidate[j] != UNSIGNED_MAX) b = std::min(b, toCandidate + fromCandidate[j]);
                            score += std::min<u32>(b - truth[j], truth[j]);
                        }
                    }
                    if (score < bestScore)
                    {
                        bestScore = score;
                        best = c;
                    }
                }
                used[best] = true;
                landmarkVertices.emplace_back(candidates[order[best]]);
                for (u32 t = 0; t < noTraining; ++t)
                {
                    u32 toCandidate = trainingToCandidate[t][order[best]];
                    if (toCandidate == UNSIGNED_MAX) continue;
                    for (u32 j = 0; j < noLandmarkSamples; ++j)
                    {
                        if (candidateSamples[best][j] != UNSIGNED_MAX) coverage[t][j] = std::min<u32>(coverage[t][j], toCandidate + candidateSamples[best][j]);
                    }
                }
            }
        }
        for (u32 found = landmarkVertices.size(); landmarkVertices.size() < BellmanFordKernels::LANDMARK_VERTICES;)
        {
            landmarkVertices.emplace_back(landmarkVertices[landmarkVertices.size() % found]);
        }
        
        u32 hubVertex = landmarkVertices[0];
        std::cout << "Landmarks:";
        for (u32 landmarkVertex: landmarkVertices) std::cout << " " << landmarkVertex;
        std::cout << std::endl;

        std::vector<u32> hubDistances(n);
        std::vector<u32> hubBackwardDistances;
        for (u32 landmarkNo = 0; landmarkNo < BellmanFordKernels::LANDMARK_VERTICES; ++landmarkNo)
        {
            u32 landmarkVertex = landmarkVertices[landmarkNo];
            solve(landmarkVertex);
            std::vector<u32> forwardDistances(sinkStart);
            gpuErrchk(cudaMemcpy(forwardDistances.data(), d_Distances, sizeof(u32) * sinkStart, cudaMemcpyDeviceToHost))
            std::vector<u32> backwardDistances(n);
            allToHub(landmarkVertex, backwardDistances);
            if (landmarkNo == 0)
            {
                gpuErrchk(cudaMemcpy(hubDistances.data(), d_Distances, sizeof(u32) * n, cudaMemcpyDeviceToHost))
                hubBackwardDistances = backwardDistances;
            }
            for (u32 i = 0; i < sinkStart; ++i)
            {
                u64 bidx = static_cast<u64>(i) * BellmanFordKernels::LANDMARK_VERTICES + landmarkNo;
                backwardLandmarks[bidx] = backwardDistances[i];
                u64 fidx = landmarkNo * static_cast<u64>(sinkStart) + i;
                forwardLandmarks[fidx] = forwardDistances[i];
            }
        }
        gpuErrchk(cudaMalloc(&d_ForwardLandmarks, sizeof(u32) * static_cast<u64>(sinkStart) * BellmanFordKernels::LANDMARK_VERTICES))
        gpuErrchk(cudaMalloc(&d_BackwardLandmarks, sizeof(u32) * static_cast<u64>(sinkStart) * BellmanFordKernels::LANDMARK_VERTICES))
        gpuErrchk(cudaMemcpy(d_ForwardLandmarks, forwardLandmarks, sizeof(u32) * static_cast<u64>(sinkStart) * BellmanFordKernels::LANDMARK_VERTICES, cudaMemcpyHostToDevice))
        gpuErrchk(cudaMemcpy(d_BackwardLandmarks, backwardLandmarks, sizeof(u32) * static_cast<u64>(sinkStart) * BellmanFordKernels::LANDMARK_VERTICES, cudaMemcpyHostToDevice))
        landmarksActive = true;

        auto KEY = [&](const u32x2& edge) -> i32
        {
            u32 hubDistance = hubDistances[edge.x];
            if (hubDistance == UNSIGNED_MAX) return BellmanFordKernels::NO_CUT;
            i64 key = (static_cast<i64>(edge.y) - hubDistance);
            if (key <= INT_MIN) return BellmanFordKernels::NO_CUT;
            if (key > INT_MAX) return INT_MAX;
            return static_cast<i32>(key);
        };

        #pragma omp parallel for num_threads(omp_get_max_threads()) schedule(static, 2048)
        for (u32 u = 0; u < n; ++u)
        {
            u32 degree = rowPtrs[u + 1] - rowPtrs[u];
            std::vector<std::pair<i32, u32x2>> keys;
            for (u32 ptr = rowPtrs[u]; ptr < rowPtrs[u + 1]; ++ptr)
            {
                i32 key = KEY(edges[ptr]);
                keys.emplace_back(key, edges[ptr]);
            }
            std::stable_sort(keys.begin(), keys.end(), [](const auto& a, const auto& b)
            {
                return a.first > b.first;
            });
            for (u32 i = 0; i < degree; ++i)
            {
                edges[rowPtrs[u] + i] = keys[i].second;
            }
            realMinKeys[u] = degree == 0 ? BellmanFordKernels::NO_CUT : keys[degree - 1].first;
        }

        #pragma omp parallel for num_threads(omp_get_max_threads()) schedule(static, 2048)
        for (u32 vid = 0; vid < virtualN; ++vid)
        {
            i32 minKey = INT_MAX;
            for (u32 i = virtualRowPtrs[vid]; i < virtualRowPtrs[vid + 1]; ++i)
            {
                minKey = std::min(minKey, KEY(edges[i]));
            }
            virtualMinKeys[vid] = minKey;
            virtualMeta[vid].w = static_cast<u32>(minKey);
        }

        std::vector<u32> bounds(nnz);
        #pragma omp parallel for num_threads(omp_get_max_threads()) schedule(static, 4096)
        for (u64 i = 0; i < nnz; ++i)
        {
            u32 hubDistance = hubDistances[edges[i].x];
            bounds[i] = (hubDistance == UNSIGNED_MAX || hubDistance > hub.noBound) ? hub.noBound : hubDistance;
        }

        uploadNonzeros(bounds);
        gpuErrchk(cudaMemcpy(d_VirtualMinKeys, virtualMinKeys.data(), sizeof(i32) * virtualN, cudaMemcpyHostToDevice))
        gpuErrchk(cudaMemcpy(d_VirtualMeta, virtualMeta.data(), sizeof(u32x4) * virtualN, cudaMemcpyHostToDevice))
        gpuErrchk(cudaMemcpy(d_RealMinKeys, realMinKeys.data(), sizeof(i32) * n, cudaMemcpyHostToDevice))
        std::cout << "Hub: " << hubVertex << std::endl;

        toHub = std::move(hubBackwardDistances);
    }
    // hub setup

    for (const auto& source: sources)
    {
        ShortestPathResult result;
        result.distances = new u32[n];
        auto res = solve(source, true);
        result.time = res.first;
        result.landmarkTook = res.second;
        gpuErrchk(cudaMemcpy(result.distances, d_Distances, sizeof(u32) * n, cudaMemcpyDeviceToHost))
        results.emplace_back(result);
    }
    // launch

    gpuErrchk(cudaCtxResetPersistingL2Cache());
    gpuErrchk(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));

    gpuErrchk(cudaFree(d_SinkSources))
    gpuErrchk(cudaFree(d_SinkEdges))
    gpuErrchk(cudaFree(d_VirtualMeta))
    gpuErrchk(cudaFree(d_Nonzeros))
    gpuErrchk(cudaFree(d_RealPtrs))
    gpuErrchk(cudaFree(d_TopkQueue))
    gpuErrchk(cudaFree(d_Frontier))
    gpuErrchk(cudaFree(d_FrontierInitialSize))
    gpuErrchk(cudaFree(d_FrontierNextSize))
    gpuErrchk(cudaFree(d_DirtyVertices))
    gpuErrchk(cudaFree(d_BigPushes))
    gpuErrchk(cudaFree(d_BigPushCount))
    gpuErrchk(cudaFree(d_VirtualMinKeys))
    gpuErrchk(cudaFree(d_RealMinKeys))
    gpuErrchk(cudaFree(d_ActiveCount))
    gpuErrchk(cudaFree(d_FrontierCount))
    gpuErrchk(cudaFree(d_ForwardLandmarks))
    gpuErrchk(cudaFree(d_BackwardLandmarks))

    delete[] forwardLandmarks;
    delete[] backwardLandmarks;

    return results;
}

ShortestPathResult BellmanFord::bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingV2SwitchingPersisting(u32 source)
{
    i32 device = 0;
    gpuErrchk(cudaSetDevice(device))
    cudaDeviceProp prop;

    gpuErrchk(cudaGetDevice(&device))
    gpuErrchk(cudaGetDeviceProperties(&prop, device))

    std::cout << "Max L2 cache size for persisting access (MB): " << prop.persistingL2CacheMaxSize / (1024 * 1024) << std::endl;

    u32 n = csr->getN();
    u32 nnz = csr->getNNZ();

    u32 virtualN = csr->getVirtualN();
    u32* virtualRowPtrs = csr->getVirtualRowPtrs();
    u32* virtualToReal = csr->getVirtualToReal();
    u32* realPtrs = csr->getRealPtrs();

    CSR<u32>* csc = csr->getCSC();
    u32* cscColPtrs = csc->getRowPtrs();

    u32x2* nonzeros = new u32x2[nnz];
    u32x2* cscNonzeros = new u32x2[nnz];
    for (u32 i = 0; i < nnz; ++i)
    {
        nonzeros[i].x = csr->getCols()[i];
        nonzeros[i].y = csr->getVals()[i];

        cscNonzeros[i].x = csc->getCols()[i];
        cscNonzeros[i].y = csc->getVals()[i];
    }
    
    ShortestPathResult result;
    result.distances = new u32[n];
    std::fill(result.distances, result.distances + n, UNSIGNED_MAX);
    result.distances[source] = 0;

    auto kernelPtr = BellmanFordKernels::psteppingV2Switching;

    auto allocateSharedMemory = [](i32 blockSize) -> size_t
    {
        return 0;
    };

    gpuErrchk(cudaFuncSetAttribute(
        kernelPtr,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        0))

    size_t persistingBytes = std::min(static_cast<size_t>(PERSISTENT_CACHE_SIZE) * 1024 * 1024, static_cast<size_t>(prop.persistingL2CacheMaxSize));
    gpuErrchk(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persistingBytes));
    gpuErrchk(cudaDeviceGetLimit(&persistingBytes, cudaLimitPersistingL2CacheSize));
    u32 noVerticesPersisting = static_cast<u32>(std::min(static_cast<size_t>(n), persistingBytes / sizeof(u32)));

    i32 gridSize, blockSize;
    gpuErrchk(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
                                                &gridSize,
                                                &blockSize,
                                                kernelPtr,
                                                allocateSharedMemory,
                                                0))

    u32* d_N;
    u32* d_VirtualRowPtrs;
    u32x2* d_Nonzeros;
    u32* d_VirtualToReal;
    u32* d_RealPtrs;
    u32* d_CSCColPtrs;
    u32x2* d_CSCNonzeros;
    u32* d_Distances;
    u32* d_DistancesNext;
    u32x2* d_TopkQueue;
    u32* d_Frontier;
    u32* d_FrontierInitialSize;
    u32* d_FrontierNextSize;
    u32* d_Delta;
    u32* d_NoSettled;
    u32* d_PullCont;

    gpuErrchk(cudaMalloc(&d_N, sizeof(u32)))    
    gpuErrchk(cudaMalloc(&d_VirtualRowPtrs, sizeof(u32) * (virtualN + 1)))
    gpuErrchk(cudaMalloc(&d_Nonzeros, sizeof(u32x2) * nnz))
    gpuErrchk(cudaMalloc(&d_VirtualToReal, sizeof(u32) * virtualN))
    gpuErrchk(cudaMalloc(&d_RealPtrs, sizeof(u32) * (n + 1)))
    gpuErrchk(cudaMalloc(&d_CSCColPtrs, sizeof(u32) * (n + 1)))
    gpuErrchk(cudaMalloc(&d_CSCNonzeros, sizeof(u32x2) * nnz))
    gpuErrchk(cudaMalloc(&d_Distances, sizeof(u32) * n))
    gpuErrchk(cudaMalloc(&d_DistancesNext, sizeof(u32) * n))
    gpuErrchk(cudaMalloc(&d_TopkQueue, sizeof(u32x2) * MAX_QUEUE_SIZE))
    gpuErrchk(cudaMalloc(&d_Frontier, sizeof(u32) * std::max(virtualN, n)))
    gpuErrchk(cudaMalloc(&d_FrontierInitialSize, sizeof(u32)))
    gpuErrchk(cudaMalloc(&d_FrontierNextSize, sizeof(u32)))
    gpuErrchk(cudaMalloc(&d_Delta, sizeof(u32)))
    gpuErrchk(cudaMalloc(&d_NoSettled, sizeof(u32)))
    gpuErrchk(cudaMalloc(&d_PullCont, sizeof(u32)))

    gpuErrchk(cudaMemcpy(d_N, &n, sizeof(u32), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualRowPtrs, virtualRowPtrs, sizeof(u32) * (virtualN + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Nonzeros, nonzeros, sizeof(u32x2) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualToReal, virtualToReal, sizeof(u32) * virtualN, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_RealPtrs, realPtrs, sizeof(u32) * (n + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_CSCColPtrs, cscColPtrs, sizeof(u32) * (n + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_CSCNonzeros, cscNonzeros, sizeof(u32x2) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Distances, result.distances, sizeof(u32) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_DistancesNext, result.distances, sizeof(u32) * n, cudaMemcpyHostToDevice))

    gpuErrchk(cudaMemset(d_PullCont, 0, sizeof(u32)))

    u32x2* topkQueue = new u32x2[MAX_QUEUE_SIZE];
    u32x2 reset = {UNSIGNED_MAX, UNSIGNED_MAX};
    std::fill(topkQueue, topkQueue + MAX_QUEUE_SIZE, reset);
    gpuErrchk(cudaMemcpy(d_TopkQueue, topkQueue, sizeof(u32x2) * MAX_QUEUE_SIZE, cudaMemcpyHostToDevice))
    delete[] topkQueue;

    std::vector<u32> initialFrontiers;
    for (u32 vid = realPtrs[source]; vid < realPtrs[source + 1]; ++vid)
    {
        initialFrontiers.emplace_back(vid);
    }
    gpuErrchk(cudaMemcpy(d_Frontier, initialFrontiers.data(), sizeof(u32) * initialFrontiers.size(), cudaMemcpyHostToDevice))
    u32 size = initialFrontiers.size();
    gpuErrchk(cudaMemcpy(d_FrontierInitialSize, &size, sizeof(u32), cudaMemcpyHostToDevice))

    // performance allocation
    auto d_Performance = BellmanFordKernels::allocatePerformanceDevice(n);
    // performance allocation

    // launch
    void* base = d_DistancesNext + n - noVerticesPersisting;
    u64 persistingWindowBytes = sizeof(u32) * noVerticesPersisting;

    cudaLaunchConfig_t launchConfig = {};
    launchConfig.gridDim = dim3(gridSize);
    launchConfig.blockDim = dim3(blockSize);
    launchConfig.dynamicSmemBytes = 0;
    launchConfig.stream = 0;

    cudaLaunchAttribute attrs[2];
    attrs[0].id = cudaLaunchAttributeCooperative;
    attrs[0].val.cooperative = 1;
    attrs[1].id = cudaLaunchAttributeAccessPolicyWindow;
    attrs[1].val.accessPolicyWindow.base_ptr = base;
    attrs[1].val.accessPolicyWindow.num_bytes = persistingWindowBytes;
    attrs[1].val.accessPolicyWindow.hitRatio = 1.0f;
    attrs[1].val.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attrs[1].val.accessPolicyWindow.missProp = cudaAccessPropertyNormal;

    launchConfig.attrs = attrs;
    launchConfig.numAttrs = 2;

    f64 start = omp_get_wtime();
    gpuErrchk(cudaLaunchKernelEx(
        &launchConfig,
        kernelPtr,
        d_N,
        d_VirtualRowPtrs,
        d_Nonzeros,
        d_VirtualToReal,
        d_RealPtrs,
        d_CSCColPtrs,
        d_CSCNonzeros,
        d_Distances,
        d_DistancesNext,
        d_TopkQueue,
        d_Frontier,
        d_FrontierInitialSize,
        d_FrontierNextSize,
        d_Delta,
        d_NoSettled,
        d_PullCont,
        d_Performance))
    gpuErrchk(cudaPeekAtLastError())
    gpuErrchk(cudaDeviceSynchronize())
    result.time = omp_get_wtime() - start;

    gpuErrchk(cudaMemcpy(result.distances, d_Distances, sizeof(u32) * n, cudaMemcpyDeviceToHost))

    // performance results
    auto performance = BellmanFordKernels::getPerformanceToHost(d_Performance);

    #ifdef PROFILING
    u32 totalFrontiers = 0;
    u32 totalRealFrontiers = 0;
    u64 totalRelax = 0;
    u64 total = 0;
    for (u32 i = 0; i < performance.noLevels; ++i)
    {
        total += (performance.levelTime[i + 1] - performance.levelTime[i]);
    }
    f64 mult = static_cast<f64>(total) / (result.time * 1000);
    f64 totalLazy = 0;
    for (u32 i = 0; i < performance.noLevels; ++i)
    {
        f64 lazyTook = static_cast<f64>(performance.levelTime[i + 1] - performance.lazyCost[i + 1]) / mult;
        f64 took = static_cast<f64>(performance.levelTime[i + 1] - performance.levelTime[i]) / mult;
        totalLazy += lazyTook;
        u32 noFrontiers = performance.numFrontiers[i];
        u32 noRealFrontiers = performance.numRealFrontiers[i];
        u32 config = performance.config[i];
        std::string configStr;
        switch (config)
        {
            case 0:
                configStr = "Top-K Queue";
                break;
            case 1:
                configStr = "Top-K Queue with Refill";
                break;
            case 2:
            configStr = "Bellman-Ford";
                break;
            default:
                break;
        };
        std::cout << std::fixed << "LEVEL: " << i << " - Took: " << took << " - No Virtual Frontiers: " << noFrontiers << " - No Real Frontiers: " << noRealFrontiers << " - Num Settled: " << performance.numSettled[i] << " - Config: " << configStr << " - No Relaxations: " << performance.numRelaxations[i] << " - Lazy Cost: " << lazyTook << std::endl;
        totalFrontiers += noFrontiers;
        totalRealFrontiers += noRealFrontiers;
        totalRelax += performance.numRelaxations[i];
    }
    std::cout << "Total lazy cost: " << totalLazy << std::endl;
    std::cout << "No levels: " << performance.noLevels << std::endl;
    std::cout << "No frontiers: " << totalFrontiers << std::endl;
    std::cout << "No real frontiers: " << totalRealFrontiers << std::endl;
    std::cout << "No relaxations: " << totalRelax << std::endl;
    #endif

    BellmanFordKernels::deallocatePerformanceHost(performance);
    // performance results

    gpuErrchk(cudaCtxResetPersistingL2Cache());
    gpuErrchk(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));

    gpuErrchk(cudaFree(d_N))
    gpuErrchk(cudaFree(d_VirtualRowPtrs))
    gpuErrchk(cudaFree(d_CSCColPtrs))
    gpuErrchk(cudaFree(d_Nonzeros))
    gpuErrchk(cudaFree(d_CSCNonzeros))
    gpuErrchk(cudaFree(d_VirtualToReal))
    gpuErrchk(cudaFree(d_RealPtrs))
    gpuErrchk(cudaFree(d_Distances))
    gpuErrchk(cudaFree(d_DistancesNext))
    gpuErrchk(cudaFree(d_TopkQueue))
    gpuErrchk(cudaFree(d_Frontier))
    gpuErrchk(cudaFree(d_FrontierInitialSize))
    gpuErrchk(cudaFree(d_FrontierNextSize))
    gpuErrchk(cudaFree(d_Delta))
    gpuErrchk(cudaFree(d_NoSettled))
    gpuErrchk(cudaFree(d_PullCont))

    delete csc;

    delete[] nonzeros;
    delete[] cscNonzeros;

    return result;
}

ShortestPathResult BellmanFord::bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingV2ParentPersisting(u32 source)
{
    i32 device = 0;
    gpuErrchk(cudaSetDevice(device))
    cudaDeviceProp prop;

    gpuErrchk(cudaGetDevice(&device))
    gpuErrchk(cudaGetDeviceProperties(&prop, device))

    std::cout << "Max L2 cache size for persisting access (MB): " << prop.persistingL2CacheMaxSize / (1024 * 1024) << std::endl;

    u32 n = csr->getN();
    u32 nnz = csr->getNNZ();

    u32 virtualN = csr->getVirtualN();
    u32* virtualRowPtrs = csr->getVirtualRowPtrs();
    u32* virtualToReal = csr->getVirtualToReal();
    u32* realPtrs = csr->getRealPtrs();

    u32x2* nonzeros = new u32x2[nnz];
    for (u32 i = 0; i < nnz; ++i)
    {
        nonzeros[i].x = csr->getCols()[i];
        nonzeros[i].y = csr->getVals()[i];
    }
    
    ShortestPathResult result;
    result.distances = new u32[n];
    std::fill(result.distances, result.distances + n, UNSIGNED_MAX);
    result.distances[source] = 0;

    auto kernelPtr = BellmanFordKernels::psteppingV2Parent;

    auto allocateSharedMemory = [](i32 blockSize) -> size_t
    {
        return 0;
    };

    gpuErrchk(cudaFuncSetAttribute(
        kernelPtr,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        0))

    size_t persistingBytes = std::min(static_cast<size_t>(PERSISTENT_CACHE_SIZE) * 1024 * 1024, static_cast<size_t>(prop.persistingL2CacheMaxSize));
    gpuErrchk(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persistingBytes));
    gpuErrchk(cudaDeviceGetLimit(&persistingBytes, cudaLimitPersistingL2CacheSize));
    u32 noVerticesPersisting = static_cast<u32>(std::min(static_cast<size_t>(n), persistingBytes / sizeof(u32)));

    i32 gridSize, blockSize;
    gpuErrchk(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
                                                &gridSize,
                                                &blockSize,
                                                kernelPtr,
                                                allocateSharedMemory,
                                                0))

    u32* d_N;
    u32* d_VirtualRowPtrs;
    u32x2* d_Nonzeros;
    u32* d_VirtualToReal;
    u32* d_RealPtrs;
    u32* d_Distances;
    u32* d_DistancesNext;
    u32x2* d_TopkQueue;
    u32* d_Frontier;
    u32* d_FrontierInitialSize;
    u32* d_FrontierNextSize;
    u32* d_Parents;

    u32* parents = new u32[n];
    std::fill(parents, parents + n, UNSIGNED_MAX);

    gpuErrchk(cudaMalloc(&d_N, sizeof(u32)))    
    gpuErrchk(cudaMalloc(&d_VirtualRowPtrs, sizeof(u32) * (virtualN + 1)))
    gpuErrchk(cudaMalloc(&d_Nonzeros, sizeof(u32x2) * nnz))
    gpuErrchk(cudaMalloc(&d_VirtualToReal, sizeof(u32) * virtualN))
    gpuErrchk(cudaMalloc(&d_RealPtrs, sizeof(u32) * (n + 1)))
    gpuErrchk(cudaMalloc(&d_Distances, sizeof(u32) * n))
    gpuErrchk(cudaMalloc(&d_DistancesNext, sizeof(u32) * n))
    gpuErrchk(cudaMalloc(&d_TopkQueue, sizeof(u32x2) * MAX_QUEUE_SIZE))
    gpuErrchk(cudaMalloc(&d_Frontier, sizeof(u32) * std::max(virtualN, n)))
    gpuErrchk(cudaMalloc(&d_FrontierInitialSize, sizeof(u32)))
    gpuErrchk(cudaMalloc(&d_FrontierNextSize, sizeof(u32)))
    gpuErrchk(cudaMalloc(&d_Parents, sizeof(u32) * n))

    gpuErrchk(cudaMemcpy(d_N, &n, sizeof(u32), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualRowPtrs, virtualRowPtrs, sizeof(u32) * (virtualN + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Nonzeros, nonzeros, sizeof(u32x2) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualToReal, virtualToReal, sizeof(u32) * virtualN, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_RealPtrs, realPtrs, sizeof(u32) * (n + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Distances, result.distances, sizeof(u32) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_DistancesNext, result.distances, sizeof(u32) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Parents, parents, sizeof(u32) * n, cudaMemcpyHostToDevice))
    delete[] parents;

    u32x2* topkQueue = new u32x2[MAX_QUEUE_SIZE];
    u32x2 reset = {UNSIGNED_MAX, UNSIGNED_MAX};
    std::fill(topkQueue, topkQueue + MAX_QUEUE_SIZE, reset);
    gpuErrchk(cudaMemcpy(d_TopkQueue, topkQueue, sizeof(u32x2) * MAX_QUEUE_SIZE, cudaMemcpyHostToDevice))
    delete[] topkQueue;

    std::vector<u32> initialFrontiers;
    for (u32 vid = realPtrs[source]; vid < realPtrs[source + 1]; ++vid)
    {
        initialFrontiers.emplace_back(vid);
    }
    gpuErrchk(cudaMemcpy(d_Frontier, initialFrontiers.data(), sizeof(u32) * initialFrontiers.size(), cudaMemcpyHostToDevice))
    u32 size = initialFrontiers.size();
    gpuErrchk(cudaMemcpy(d_FrontierInitialSize, &size, sizeof(u32), cudaMemcpyHostToDevice))

    // performance allocation
    auto d_Performance = BellmanFordKernels::allocatePerformanceDevice(n);
    // performance allocation

    // launch
    void* base = d_DistancesNext + n - noVerticesPersisting;
    u64 persistingWindowBytes = sizeof(u32) * noVerticesPersisting;

    cudaLaunchConfig_t launchConfig = {};
    launchConfig.gridDim = dim3(gridSize);
    launchConfig.blockDim = dim3(blockSize);
    launchConfig.dynamicSmemBytes = 0;
    launchConfig.stream = 0;

    cudaLaunchAttribute attrs[2];
    attrs[0].id = cudaLaunchAttributeCooperative;
    attrs[0].val.cooperative = 1;
    attrs[1].id = cudaLaunchAttributeAccessPolicyWindow;
    attrs[1].val.accessPolicyWindow.base_ptr = base;
    attrs[1].val.accessPolicyWindow.num_bytes = persistingWindowBytes;
    attrs[1].val.accessPolicyWindow.hitRatio = 1.0f;
    attrs[1].val.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attrs[1].val.accessPolicyWindow.missProp = cudaAccessPropertyNormal;

    launchConfig.attrs = attrs;
    launchConfig.numAttrs = 2;

    f64 start = omp_get_wtime();
    gpuErrchk(cudaLaunchKernelEx(
        &launchConfig,
        kernelPtr,
        d_N,
        d_VirtualRowPtrs,
        d_Nonzeros,
        d_VirtualToReal,
        d_RealPtrs,
        d_Distances,
        d_DistancesNext,
        d_TopkQueue,
        d_Frontier,
        d_FrontierInitialSize,
        d_FrontierNextSize,
        d_Parents,
        d_Performance))
    gpuErrchk(cudaPeekAtLastError())
    gpuErrchk(cudaDeviceSynchronize())
    result.time = omp_get_wtime() - start;

    gpuErrchk(cudaMemcpy(result.distances, d_Distances, sizeof(u32) * n, cudaMemcpyDeviceToHost))

    // performance results
    auto performance = BellmanFordKernels::getPerformanceToHost(d_Performance);

    #ifdef PROFILING
    u32 totalFrontiers = 0;
    u32 totalRealFrontiers = 0;
    u64 totalRelax = 0;
    u64 total = 0;
    for (u32 i = 0; i < performance.noLevels; ++i)
    {
        total += (performance.levelTime[i + 1] - performance.levelTime[i]);
    }
    f64 mult = static_cast<f64>(total) / (result.time * 1000);
    f64 totalLazy = 0;
    for (u32 i = 0; i < performance.noLevels; ++i)
    {
        f64 lazyTook = static_cast<f64>(performance.levelTime[i + 1] - performance.lazyCost[i + 1]) / mult;
        f64 took = static_cast<f64>(performance.levelTime[i + 1] - performance.levelTime[i]) / mult;
        totalLazy += lazyTook;
        u32 noFrontiers = performance.numFrontiers[i];
        u32 noRealFrontiers = performance.numRealFrontiers[i];
        u32 config = performance.config[i];
        std::string configStr;
        switch (config)
        {
            case 0:
                configStr = "Top-K Queue";
                break;
            case 1:
                configStr = "Top-K Queue with Refill";
                break;
            case 2:
            configStr = "Bellman-Ford";
                break;
            default:
                break;
        };
        std::cout << std::fixed << "LEVEL: " << i << " - Took: " << took << " - No Virtual Frontiers: " << noFrontiers << " - No Real Frontiers: " << noRealFrontiers << " - No Path Change: " << performance.numPathChange[i] << " - No Distance Change: " << performance.numDistanceChange[i] << " - Config: " << configStr << " - No Relaxations: " << performance.numRelaxations[i] << " - Lazy Cost: " << lazyTook << std::endl;
        totalFrontiers += noFrontiers;
        totalRealFrontiers += noRealFrontiers;
        totalRelax += performance.numRelaxations[i];
    }
    std::cout << "Total lazy cost: " << totalLazy << std::endl;
    std::cout << "No levels: " << performance.noLevels << std::endl;
    std::cout << "No frontiers: " << totalFrontiers << std::endl;
    std::cout << "No real frontiers: " << totalRealFrontiers << std::endl;
    std::cout << "No relaxations: " << totalRelax << std::endl;
    #endif

    BellmanFordKernels::deallocatePerformanceHost(performance);
    // performance results

    gpuErrchk(cudaCtxResetPersistingL2Cache());
    gpuErrchk(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));

    gpuErrchk(cudaFree(d_N))
    gpuErrchk(cudaFree(d_VirtualRowPtrs))
    gpuErrchk(cudaFree(d_Nonzeros))
    gpuErrchk(cudaFree(d_VirtualToReal))
    gpuErrchk(cudaFree(d_RealPtrs))
    gpuErrchk(cudaFree(d_Distances))
    gpuErrchk(cudaFree(d_DistancesNext))
    gpuErrchk(cudaFree(d_TopkQueue))
    gpuErrchk(cudaFree(d_Frontier))
    gpuErrchk(cudaFree(d_FrontierInitialSize))
    gpuErrchk(cudaFree(d_FrontierNextSize))
    gpuErrchk(cudaFree(d_Parents))

    delete[] nonzeros;

    return result;
}

ShortestPathResult BellmanFord::bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingV2QueueSizeAdjustmentPersisting(u32 source)
{
    i32 device = 0;
    gpuErrchk(cudaSetDevice(device))
    cudaDeviceProp prop;

    gpuErrchk(cudaGetDevice(&device))
    gpuErrchk(cudaGetDeviceProperties(&prop, device))

    std::cout << "Max L2 cache size for persisting access (MB): " << prop.persistingL2CacheMaxSize / (1024 * 1024) << std::endl;

    u32 n = csr->getN();
    u32 virtualN = csr->getVirtualN();
    u32 nnz = csr->getNNZ();
    u32* virtualRowPtrs = csr->getVirtualRowPtrs();
    u32* virtualToReal = csr->getVirtualToReal();
    u32* realPtrs = csr->getRealPtrs();
    u32* cols = csr->getCols();
    u32* vals = reinterpret_cast<u32*>(csr->getVals());

    u32x2* nonzeros = new u32x2[nnz];
    for (u32 i = 0; i < nnz; ++i)
    {
        nonzeros[i].x = cols[i];
        nonzeros[i].y = vals[i];
    }

    ShortestPathResult result;
    result.distances = new u32[n];
    std::fill(result.distances, result.distances + n, UNSIGNED_MAX);
    result.distances[source] = 0;

    auto kernelPtr = BellmanFordKernels::psteppingV2QueueSizeAdjustment;

    auto allocateSharedMemory = [](i32 blockSize) -> size_t
    {
        return 0;
    };

    gpuErrchk(cudaFuncSetAttribute(
        kernelPtr,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        0))

    size_t persistingBytes = std::min(static_cast<size_t>(PERSISTENT_CACHE_SIZE) * 1024 * 1024, static_cast<size_t>(prop.persistingL2CacheMaxSize));
    gpuErrchk(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persistingBytes));
    gpuErrchk(cudaDeviceGetLimit(&persistingBytes, cudaLimitPersistingL2CacheSize));
    u32 noVerticesPersisting = static_cast<u32>(std::min(static_cast<size_t>(n), persistingBytes / sizeof(u32)));

    i32 gridSize, blockSize;
    gpuErrchk(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
                                                &gridSize,
                                                &blockSize,
                                                kernelPtr,
                                                allocateSharedMemory,
                                                0))

    u32* d_N;
    u32* d_VirtualRowPtrs;
    u32x2* d_Nonzeros;
    u32* d_VirtualToReal;
    u32* d_RealPtrs;
    u32* d_Distances;
    u32* d_DistancesNext;
    u32x2* d_TopkQueue;
    u32* d_Frontier;
    u32* d_FrontierInitialSize;
    u32* d_FrontierNextSize;
    u32* d_ActiveSize;

    gpuErrchk(cudaMalloc(&d_N, sizeof(u32)))
    gpuErrchk(cudaMalloc(&d_VirtualRowPtrs, sizeof(u32) * (virtualN + 1)))
    gpuErrchk(cudaMalloc(&d_Nonzeros, sizeof(u32x2) * nnz))
    gpuErrchk(cudaMalloc(&d_VirtualToReal, sizeof(u32) * virtualN))
    gpuErrchk(cudaMalloc(&d_RealPtrs, sizeof(u32) * (n + 1)))
    gpuErrchk(cudaMalloc(&d_Distances, sizeof(u32) * n))
    gpuErrchk(cudaMalloc(&d_DistancesNext, sizeof(u32) * n))
    gpuErrchk(cudaMalloc(&d_TopkQueue, sizeof(u32x2) * ALLOCATION_SIZE))
    gpuErrchk(cudaMalloc(&d_Frontier, sizeof(u32) * virtualN))
    gpuErrchk(cudaMalloc(&d_FrontierInitialSize, sizeof(u32)))
    gpuErrchk(cudaMalloc(&d_FrontierNextSize, sizeof(u32)))
    gpuErrchk(cudaMalloc(&d_ActiveSize, sizeof(u32)))

    gpuErrchk(cudaMemcpy(d_N, &n, sizeof(u32), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualRowPtrs, virtualRowPtrs, sizeof(u32) * (virtualN + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Nonzeros, nonzeros, sizeof(u32x2) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualToReal, virtualToReal, sizeof(u32) * virtualN, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_RealPtrs, realPtrs, sizeof(u32) * (n + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Distances, result.distances, sizeof(u32) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_DistancesNext, result.distances, sizeof(u32) * n, cudaMemcpyHostToDevice))

    u32x2* topkQueue = new u32x2[ALLOCATION_SIZE];
    u32x2 reset = {UNSIGNED_MAX, UNSIGNED_MAX};
    std::fill(topkQueue, topkQueue + ALLOCATION_SIZE, reset);
    gpuErrchk(cudaMemcpy(d_TopkQueue, topkQueue, sizeof(u32x2) * ALLOCATION_SIZE, cudaMemcpyHostToDevice))
    delete[] topkQueue;

    std::vector<u32> initialFrontiers;
    for (u32 vid = realPtrs[source]; vid < realPtrs[source + 1]; ++vid)
    {
        initialFrontiers.emplace_back(vid);
    }
    gpuErrchk(cudaMemcpy(d_Frontier, initialFrontiers.data(), sizeof(u32) * initialFrontiers.size(), cudaMemcpyHostToDevice))
    u32 size = initialFrontiers.size();
    gpuErrchk(cudaMemcpy(d_FrontierInitialSize, &size, sizeof(u32), cudaMemcpyHostToDevice))

    // performance allocation
    auto d_Performance = BellmanFordKernels::allocatePerformanceDevice(n);
    // performance allocation

    // launch
    void* base = d_DistancesNext + n - noVerticesPersisting;
    u64 persistingWindowBytes = sizeof(u32) * noVerticesPersisting;

    cudaLaunchConfig_t launchConfig = {};
    launchConfig.gridDim = dim3(gridSize);
    launchConfig.blockDim = dim3(blockSize);
    launchConfig.dynamicSmemBytes = 0;
    launchConfig.stream = 0;

    cudaLaunchAttribute attrs[2];
    attrs[0].id = cudaLaunchAttributeCooperative;
    attrs[0].val.cooperative = 1;
    attrs[1].id = cudaLaunchAttributeAccessPolicyWindow;
    attrs[1].val.accessPolicyWindow.base_ptr = base;
    attrs[1].val.accessPolicyWindow.num_bytes = persistingWindowBytes;
    attrs[1].val.accessPolicyWindow.hitRatio = 1.0f;
    attrs[1].val.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attrs[1].val.accessPolicyWindow.missProp = cudaAccessPropertyNormal;

    launchConfig.attrs = attrs;
    launchConfig.numAttrs = 2;

    f64 start = omp_get_wtime();
    gpuErrchk(cudaLaunchKernelEx(
        &launchConfig,
        kernelPtr,
        d_N,
        d_VirtualRowPtrs,
        d_Nonzeros,
        d_VirtualToReal,
        d_RealPtrs,
        d_Distances,
        d_DistancesNext,
        d_TopkQueue,
        d_Frontier,
        d_FrontierInitialSize,
        d_FrontierNextSize,
        d_ActiveSize,
        d_Performance))
    gpuErrchk(cudaPeekAtLastError())
    gpuErrchk(cudaDeviceSynchronize())
    result.time = omp_get_wtime() - start;

    gpuErrchk(cudaMemcpy(result.distances, d_Distances, sizeof(u32) * n, cudaMemcpyDeviceToHost))

    // performance results
    auto performance = BellmanFordKernels::getPerformanceToHost(d_Performance);

    #ifdef PROFILING
    u32 totalFrontiers = 0;
    u32 totalRealFrontiers = 0;
    u64 totalRelax = 0;
    u64 total = 0;
    for (u32 i = 0; i < performance.noLevels; ++i)
    {
        total += (performance.levelTime[i + 1] - performance.levelTime[i]);
    }
    f64 mult = static_cast<f64>(total) / (result.time * 1000);
    f64 totalLazy = 0;
    for (u32 i = 0; i < performance.noLevels; ++i)
    {
        f64 lazyTook = static_cast<f64>(performance.levelTime[i + 1] - performance.lazyCost[i + 1]) / mult;
        f64 took = static_cast<f64>(performance.levelTime[i + 1] - performance.levelTime[i]) / mult;
        totalLazy += lazyTook;
        u32 noFrontiers = performance.numFrontiers[i];
        u32 noRealFrontiers = performance.numRealFrontiers[i];
        u32 config = performance.config[i];
        std::string configStr;
        switch (config)
        {
            case 0:
                configStr = "Top-K Queue";
                break;
            case 1:
                configStr = "Top-K Queue with Refill";
                break;
            case 2:
            configStr = "Bellman-Ford";
                break;
            default:
                break;
        };
        std::cout << std::fixed << "LEVEL: " << i << " - Took: " << took << " - No Virtual Frontiers: " << noFrontiers << " - No Real Frontiers: " << noRealFrontiers << " - Config: " << configStr << " - No Relaxations: " << performance.numRelaxations[i] << " - Lazy Cost: " << lazyTook << std::endl;
        totalFrontiers += noFrontiers;
        totalRealFrontiers += noRealFrontiers;
        totalRelax += performance.numRelaxations[i];
    }
    std::cout << "Total lazy cost: " << totalLazy << std::endl;
    std::cout << "No levels: " << performance.noLevels << std::endl;
    std::cout << "No frontiers: " << totalFrontiers << std::endl;
    std::cout << "No real frontiers: " << totalRealFrontiers << std::endl;
    std::cout << "No relaxations: " << totalRelax << std::endl;
    #endif

    BellmanFordKernels::deallocatePerformanceHost(performance);
    // performance results

    gpuErrchk(cudaCtxResetPersistingL2Cache());
    gpuErrchk(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));

    gpuErrchk(cudaFree(d_N))
    gpuErrchk(cudaFree(d_VirtualRowPtrs))
    gpuErrchk(cudaFree(d_Nonzeros))
    delete[] nonzeros;
    gpuErrchk(cudaFree(d_VirtualToReal))
    gpuErrchk(cudaFree(d_RealPtrs))
    gpuErrchk(cudaFree(d_Distances))
    gpuErrchk(cudaFree(d_DistancesNext))
    gpuErrchk(cudaFree(d_TopkQueue))
    gpuErrchk(cudaFree(d_Frontier))
    gpuErrchk(cudaFree(d_FrontierInitialSize))
    gpuErrchk(cudaFree(d_FrontierNextSize))
    gpuErrchk(cudaFree(d_ActiveSize))

    return result;
}

ShortestPathResult BellmanFord::bellmanFordIntFilteredLazyVirtualNotCoherent(u32 source)
{
    i32 device = 0;
    gpuErrchk(cudaSetDevice(device))

    u32 n = csr->getN();
    u32 virtualN = csr->getVirtualN();
    u32 nnz = csr->getNNZ();
    u32* virtualRowPtrs = csr->getVirtualRowPtrs();
    u32* virtualToReal = csr->getVirtualToReal();
    u32* realPtrs = csr->getRealPtrs();
    u32* cols = csr->getCols();
    u32* vals = reinterpret_cast<u32*>(csr->getVals());

    u32x2* nonzeros = new u32x2[nnz];
    for (u32 i = 0; i < nnz; ++i)
    {
        nonzeros[i].x = cols[i];
        nonzeros[i].y = vals[i];
    }

    ShortestPathResult result;
    result.distances = new u32[n];
    std::fill(result.distances, result.distances + n, UNSIGNED_MAX);
    result.distances[source] = 0;

    auto kernelPtr = BellmanFordKernels::integerBellmanFordFilteredLazyVirtualNotCoherent;

    auto allocateSharedMemory = [](i32 blockSize) -> size_t
    {
        return 0;
    };

    gpuErrchk(cudaFuncSetAttribute(
        kernelPtr,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        0))

    i32 gridSize, blockSize;
    gpuErrchk(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
                                                &gridSize,
                                                &blockSize,
                                                kernelPtr,
                                                allocateSharedMemory,
                                                0))

    u32* d_N;
    u32* d_VirtualRowPtrs;
    u32x2* d_Nonzeros;
    u32* d_VirtualToReal;
    u32* d_RealPtrs;
    u32* d_Distances;
    u32* d_DistancesNext;
    u32* d_Frontier;
    u32* d_FrontierInitialSize;
    u32* d_FrontierNextSize;

    gpuErrchk(cudaMalloc(&d_N, sizeof(u32)))
    gpuErrchk(cudaMalloc(&d_VirtualRowPtrs, sizeof(u32) * (virtualN + 1)))
    gpuErrchk(cudaMalloc(&d_Nonzeros, sizeof(u32x2) * nnz))
    gpuErrchk(cudaMalloc(&d_VirtualToReal, sizeof(u32) * virtualN))
    gpuErrchk(cudaMalloc(&d_RealPtrs, sizeof(u32) * (n + 1)))
    gpuErrchk(cudaMalloc(&d_Distances, sizeof(u32) * n))
    gpuErrchk(cudaMalloc(&d_DistancesNext, sizeof(u32) * n))
    gpuErrchk(cudaMalloc(&d_Frontier, sizeof(u32) * virtualN))
    gpuErrchk(cudaMalloc(&d_FrontierInitialSize, sizeof(u32)))
    gpuErrchk(cudaMalloc(&d_FrontierNextSize, sizeof(u32)))

    gpuErrchk(cudaMemcpy(d_N, &n, sizeof(u32), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualRowPtrs, virtualRowPtrs, sizeof(u32) * (virtualN + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Nonzeros, nonzeros, sizeof(u32x2) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualToReal, virtualToReal, sizeof(u32) * virtualN, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_RealPtrs, realPtrs, sizeof(u32) * (n + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Distances, result.distances, sizeof(u32) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_DistancesNext, result.distances, sizeof(u32) * n, cudaMemcpyHostToDevice))

    std::vector<u32> initialFrontiers;
    for (u32 vid = realPtrs[source]; vid < realPtrs[source + 1]; ++vid)
    {
        initialFrontiers.emplace_back(vid);
    }
    gpuErrchk(cudaMemcpy(d_Frontier, initialFrontiers.data(), sizeof(u32) * initialFrontiers.size(), cudaMemcpyHostToDevice))
    u32 size = initialFrontiers.size();
    gpuErrchk(cudaMemcpy(d_FrontierInitialSize, &size, sizeof(u32), cudaMemcpyHostToDevice))

    // performance allocation
    auto d_Performance = BellmanFordKernels::allocatePerformanceDevice(n);
    // performance allocation

    cudaLaunchConfig_t launchConfig = {};
    launchConfig.gridDim = dim3(gridSize);
    launchConfig.blockDim = dim3(blockSize);
    launchConfig.dynamicSmemBytes = 0;
    launchConfig.stream = 0;

    cudaLaunchAttribute attrs[1];

    attrs[0].id = cudaLaunchAttributeCooperative;
    attrs[0].val.cooperative = 1;

    launchConfig.attrs = attrs;
    launchConfig.numAttrs = 1;

    f64 start = omp_get_wtime();
    gpuErrchk(cudaLaunchKernelEx(
        &launchConfig,
        kernelPtr,
        d_N,
        d_VirtualRowPtrs,
        d_Nonzeros,
        d_VirtualToReal,
        d_RealPtrs,
        d_Distances,
        d_DistancesNext,
        d_Frontier,
        d_FrontierInitialSize,
        d_FrontierNextSize,
        d_Performance))
    gpuErrchk(cudaPeekAtLastError())
    gpuErrchk(cudaDeviceSynchronize())
    result.time = omp_get_wtime() - start;

    gpuErrchk(cudaMemcpy(result.distances, d_Distances, sizeof(u32) * n, cudaMemcpyDeviceToHost))

    // performance results
    auto performance = BellmanFordKernels::getPerformanceToHost(d_Performance);

    #ifdef PROFILING
    u32 totalFrontiers = 0;
    u64 totalRelax = 0;
    u64 total = 0;
    for (u32 i = 0; i < performance.noLevels; ++i)
    {
        total += (performance.levelTime[i + 1] - performance.levelTime[i]);
    }
    f64 mult = static_cast<f64>(total) / (result.time * 1000);
    f64 totalLazy = 0;
    for (u32 i = 0; i < performance.noLevels; ++i)
    {
        f64 lazyTook = static_cast<f64>(performance.levelTime[i + 1] - performance.lazyCost[i + 1]) / mult;
        f64 took = static_cast<f64>(performance.levelTime[i + 1] - performance.levelTime[i]) / mult;
        totalLazy += lazyTook;
        std::cout << std::fixed << "LEVEL: " << i << " - Took: " << took << " - No Frontiers: " << performance.numFrontiers[i] << " - No Relaxations: " << performance.numRelaxations[i] << " - Lazy Cost: " << lazyTook << std::endl;
        totalFrontiers += performance.numFrontiers[i];
        totalRelax += performance.numRelaxations[i];
    }
    std::cout << "Total lazy cost: " << totalLazy << std::endl;
    std::cout << "No levels: " << performance.noLevels << std::endl;
    std::cout << "No frontiers: " << totalFrontiers << std::endl;
    std::cout << "No relaxations: " << totalRelax << std::endl;
    #endif

    BellmanFordKernels::deallocatePerformanceHost(performance);
    // performance results

    gpuErrchk(cudaFree(d_N))
    gpuErrchk(cudaFree(d_VirtualRowPtrs))
    gpuErrchk(cudaFree(d_Nonzeros))
    delete[] nonzeros;
    gpuErrchk(cudaFree(d_VirtualToReal))
    gpuErrchk(cudaFree(d_RealPtrs))
    gpuErrchk(cudaFree(d_Distances))
    gpuErrchk(cudaFree(d_DistancesNext))
    gpuErrchk(cudaFree(d_Frontier))
    gpuErrchk(cudaFree(d_FrontierInitialSize))
    gpuErrchk(cudaFree(d_FrontierNextSize))

    return result;
}

ShortestPathResult BellmanFord::bellmanFordIntFilteredLazyVirtualHybridCoherent(u32 source)
{
    i32 device = 0;
    gpuErrchk(cudaSetDevice(device))

    u32 n = csr->getN();
    u32 virtualN = csr->getVirtualN();
    u32 nnz = csr->getNNZ();
    u32* virtualRowPtrs = csr->getVirtualRowPtrs();
    u32* virtualToReal = csr->getVirtualToReal();
    u32* realPtrs = csr->getRealPtrs();
    u32* cols = csr->getCols();
    u32* vals = reinterpret_cast<u32*>(csr->getVals());

    u32x2* nonzeros = new u32x2[nnz];
    for (u32 i = 0; i < nnz; ++i)
    {
        nonzeros[i].x = cols[i];
        nonzeros[i].y = vals[i];
    }

    ShortestPathResult result;
    result.distances = new u32[n];
    std::fill(result.distances, result.distances + n, UNSIGNED_MAX);
    result.distances[source] = 0;

    auto kernelPtr = BellmanFordKernels::integerBellmanFordFilteredLazyVirtualHybridCoherent;

    auto allocateSharedMemory = [](i32 blockSize) -> size_t
    {
        return 0;
    };

    gpuErrchk(cudaFuncSetAttribute(
        kernelPtr,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        0))

    i32 gridSize, blockSize;
    gpuErrchk(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
                                                &gridSize,
                                                &blockSize,
                                                kernelPtr,
                                                allocateSharedMemory,
                                                0))

    u32* d_N;
    u32* d_VirtualRowPtrs;
    u32x2* d_Nonzeros;
    u32* d_VirtualToReal;
    u32* d_RealPtrs;
    u32* d_Distances;
    u32* d_DistancesNext;
    u32* d_FrontierCoherent;
    u32* d_FrontierNotCoherent;
    u32* d_FrontierInitialCoherentSize;
    u32* d_FrontierInitialNotCoherentSize;
    u32* d_FrontierNextCoherentSize;
    u32* d_FrontierNextNotCoherentSize;

    gpuErrchk(cudaMalloc(&d_N, sizeof(u32)))
    gpuErrchk(cudaMalloc(&d_VirtualRowPtrs, sizeof(u32) * (virtualN + 1)))
    gpuErrchk(cudaMalloc(&d_Nonzeros, sizeof(u32x2) * nnz))
    gpuErrchk(cudaMalloc(&d_VirtualToReal, sizeof(u32) * virtualN))
    gpuErrchk(cudaMalloc(&d_RealPtrs, sizeof(u32) * (n + 1)))
    gpuErrchk(cudaMalloc(&d_Distances, sizeof(u32) * n))
    gpuErrchk(cudaMalloc(&d_DistancesNext, sizeof(u32) * n))
    gpuErrchk(cudaMalloc(&d_FrontierCoherent, sizeof(u32) * virtualN))
    gpuErrchk(cudaMalloc(&d_FrontierNotCoherent, sizeof(u32) * virtualN))
    gpuErrchk(cudaMalloc(&d_FrontierInitialCoherentSize, sizeof(u32)))
    gpuErrchk(cudaMalloc(&d_FrontierInitialNotCoherentSize, sizeof(u32)))
    gpuErrchk(cudaMalloc(&d_FrontierNextCoherentSize, sizeof(u32)))
    gpuErrchk(cudaMalloc(&d_FrontierNextNotCoherentSize, sizeof(u32)))

    gpuErrchk(cudaMemcpy(d_N, &n, sizeof(u32), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualRowPtrs, virtualRowPtrs, sizeof(u32) * (virtualN + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Nonzeros, nonzeros, sizeof(u32x2) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualToReal, virtualToReal, sizeof(u32) * virtualN, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_RealPtrs, realPtrs, sizeof(u32) * (n + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Distances, result.distances, sizeof(u32) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_DistancesNext, result.distances, sizeof(u32) * n, cudaMemcpyHostToDevice))

    u32 startPtr = realPtrs[source];
    u32 endPtr = realPtrs[source + 1];
    u8 sourceCoherent = (startPtr >> 31);
    startPtr &= (0x7FFFFFFF);
    endPtr &= (0x7FFFFFFF);
    if (sourceCoherent)
    {
        std::vector<u32> initialFrontiers;
        for (u32 vid = startPtr; vid < endPtr; ++vid)
        {
            initialFrontiers.emplace_back(vid);
        }
        gpuErrchk(cudaMemcpy(d_FrontierCoherent, initialFrontiers.data(), sizeof(u32) * initialFrontiers.size(), cudaMemcpyHostToDevice))
        u32 size = initialFrontiers.size();
        gpuErrchk(cudaMemcpy(d_FrontierInitialCoherentSize, &size, sizeof(u32), cudaMemcpyHostToDevice))

        gpuErrchk(cudaMemset(d_FrontierNotCoherent, 0, sizeof(u32) * virtualN))
        gpuErrchk(cudaMemset(d_FrontierInitialNotCoherentSize, 0, sizeof(u32)))
    }
    else
    {
        std::vector<u32> initialFrontiers;
        for (u32 vid = startPtr; vid < endPtr; ++vid)
        {
            initialFrontiers.emplace_back(vid);
        }
        gpuErrchk(cudaMemcpy(d_FrontierNotCoherent, initialFrontiers.data(), sizeof(u32) * initialFrontiers.size(), cudaMemcpyHostToDevice))
        u32 size = initialFrontiers.size();
        gpuErrchk(cudaMemcpy(d_FrontierInitialNotCoherentSize, &size, sizeof(u32), cudaMemcpyHostToDevice))

        gpuErrchk(cudaMemset(d_FrontierCoherent, 0, sizeof(u32) * virtualN))
        gpuErrchk(cudaMemset(d_FrontierInitialCoherentSize, 0, sizeof(u32)))
    }

    // performance allocation
    auto d_Performance = BellmanFordKernels::allocatePerformanceDevice(n);
    // performance allocation

    cudaLaunchConfig_t launchConfig = {};
    launchConfig.gridDim = dim3(gridSize);
    launchConfig.blockDim = dim3(blockSize);
    launchConfig.dynamicSmemBytes = 0;
    launchConfig.stream = 0;

    cudaLaunchAttribute attrs[1];

    attrs[0].id = cudaLaunchAttributeCooperative;
    attrs[0].val.cooperative = 1;

    launchConfig.attrs = attrs;
    launchConfig.numAttrs = 1;

    f64 start = omp_get_wtime();
    gpuErrchk(cudaLaunchKernelEx(
        &launchConfig,
        kernelPtr,
        d_N,
        d_VirtualRowPtrs,
        d_Nonzeros,
        d_VirtualToReal,
        d_RealPtrs,
        d_Distances,
        d_DistancesNext,
        d_FrontierCoherent,
        d_FrontierNotCoherent,
        d_FrontierInitialCoherentSize,
        d_FrontierInitialNotCoherentSize,        
        d_FrontierNextCoherentSize,
        d_FrontierNextNotCoherentSize,
        d_Performance))
    gpuErrchk(cudaPeekAtLastError())
    gpuErrchk(cudaDeviceSynchronize())
    result.time = omp_get_wtime() - start;

    gpuErrchk(cudaMemcpy(result.distances, d_Distances, sizeof(u32) * n, cudaMemcpyDeviceToHost))

    // performance results
    auto performance = BellmanFordKernels::getPerformanceToHost(d_Performance);

    #ifdef PROFILING
    u32 totalFrontiers = 0;
    u64 totalRelax = 0;
    u64 total = 0;
    for (u32 i = 0; i < performance.noLevels; ++i)
    {
        total += (performance.levelTime[i + 1] - performance.levelTime[i]);
    }
    f64 mult = static_cast<f64>(total) / (result.time * 1000);
    f64 totalLazy = 0;
    for (u32 i = 0; i < performance.noLevels; ++i)
    {
        f64 lazyTook = static_cast<f64>(performance.levelTime[i + 1] - performance.lazyCost[i + 1]) / mult;
        f64 took = static_cast<f64>(performance.levelTime[i + 1] - performance.levelTime[i]) / mult;
        totalLazy += lazyTook;
        std::cout << std::fixed << "LEVEL: " << i << " - Took: " << took << " - No Frontiers: " << performance.numFrontiers[i] << " - No Relaxations: " << performance.numRelaxations[i] << " - Lazy Cost: " << lazyTook << std::endl;
        totalFrontiers += performance.numFrontiers[i];
        totalRelax += performance.numRelaxations[i];
    }
    std::cout << "Total lazy cost: " << totalLazy << std::endl;
    std::cout << "No levels: " << performance.noLevels << std::endl;
    std::cout << "No frontiers: " << totalFrontiers << std::endl;
    std::cout << "No relaxations: " << totalRelax << std::endl;
    #endif

    BellmanFordKernels::deallocatePerformanceHost(performance);
    // performance results

    gpuErrchk(cudaFree(d_N))
    gpuErrchk(cudaFree(d_VirtualRowPtrs))
    gpuErrchk(cudaFree(d_Nonzeros))
    delete[] nonzeros;
    gpuErrchk(cudaFree(d_VirtualToReal))
    gpuErrchk(cudaFree(d_RealPtrs))
    gpuErrchk(cudaFree(d_Distances))
    gpuErrchk(cudaFree(d_DistancesNext))
    gpuErrchk(cudaFree(d_FrontierCoherent))
    gpuErrchk(cudaFree(d_FrontierNotCoherent))
    gpuErrchk(cudaFree(d_FrontierInitialCoherentSize))
    gpuErrchk(cudaFree(d_FrontierInitialNotCoherentSize))
    gpuErrchk(cudaFree(d_FrontierNextCoherentSize))
    gpuErrchk(cudaFree(d_FrontierNextNotCoherentSize))

    return result;
}
