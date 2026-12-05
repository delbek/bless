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

    ShortestPathResult bellmanFordIntFiltered(unsigned source);

    ShortestPathResult bellmanFordIntFilteredLazyVirtualFullCoherent(unsigned source);
    ShortestPathResult bellmanFordIntFilteredLazyVirtualFullCoherentSkipperPersisting(unsigned source);
    ShortestPathResult bellmanFordIntFilteredLazyVirtualFullCoherentLandmark(unsigned source, unsigned* vertices, unsigned k);
    unsigned* bellmanFordIntFilteredLazyVirtualFullCoherentAPSPSubgraph(unsigned* vertices, unsigned k);

    ShortestPathResult bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingPersisting(unsigned source);
    ShortestPathResult bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingChainedPersisting(unsigned source);
    ShortestPathResult bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingV2Persisting(unsigned source);
    std::vector<ShortestPathResult> bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingV2PersistingMultiSource(const std::vector<unsigned>& sources);
    ShortestPathResult bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingV2SwitchingPersisting(unsigned source);
    ShortestPathResult bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingV2ParentPersisting(unsigned source);
    ShortestPathResult bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingV2QueueSizeAdjustmentPersisting(unsigned source);

    ShortestPathResult bellmanFordIntFilteredLazyVirtualNotCoherent(unsigned source);
    ShortestPathResult bellmanFordIntFilteredLazyVirtualHybridCoherent(unsigned source);

private:
    CSR<V>* csr;
};

ShortestPathResult BellmanFord::bellmanFordIntFiltered(unsigned source)
{
    int device = 0;
    gpuErrchk(cudaSetDevice(device))

    unsigned n = csr->getN();
    unsigned nnz = csr->getNNZ();
    unsigned* rowPtrs = csr->getRowPtrs();
    unsigned* cols = csr->getCols();
    unsigned* vals = reinterpret_cast<unsigned*>(csr->getVals());

    ShortestPathResult result;
    result.distances = new unsigned[n];
    std::fill(result.distances, result.distances + n, UNSIGNED_MAX);
    result.distances[source] = 0;

    auto allocateSharedMemory = [](int blockSize) -> size_t
    {
        return 0;
    };

    void* kernelPtr = (void*)BellmanFordKernels::integerBellmanFordFiltered;

    gpuErrchk(cudaFuncSetAttribute(
        kernelPtr,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        0))

    int gridSize, blockSize;
    gpuErrchk(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
                                                &gridSize, 
                                                &blockSize, 
                                                kernelPtr,
                                                allocateSharedMemory,
                                                0))

    unsigned* d_RowPtrs;
    unsigned* d_Cols;
    unsigned* d_Vals;
    unsigned long long* d_Distances;
    unsigned* d_Frontier;
    unsigned* d_FrontierNext;
    unsigned* d_FrontierNextSize;

    gpuErrchk(cudaMalloc(&d_RowPtrs, sizeof(unsigned) * (n + 1)))
    gpuErrchk(cudaMalloc(&d_Cols, sizeof(unsigned) * nnz))
    gpuErrchk(cudaMalloc(&d_Vals, sizeof(unsigned) * nnz))
    gpuErrchk(cudaMalloc(&d_Distances, sizeof(unsigned long long) * n))
    gpuErrchk(cudaMalloc(&d_Frontier, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_FrontierNext, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_FrontierNextSize, sizeof(unsigned)))

    gpuErrchk(cudaMemcpy(d_RowPtrs, rowPtrs, sizeof(unsigned) * (n + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Cols, cols, sizeof(unsigned) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Vals, vals, sizeof(unsigned) * nnz, cudaMemcpyHostToDevice))
    unsigned long long* kernelDistances = new unsigned long long[n];
    std::fill(kernelDistances, kernelDistances + n, 0);
    for (unsigned i = 0; i < n; ++i)
    {
        kernelDistances[i] = (static_cast<unsigned long long>(result.distances[i]) << 32);
    }
    gpuErrchk(cudaMemcpy(d_Distances, kernelDistances, sizeof(unsigned long long) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Frontier, &source, sizeof(unsigned), cudaMemcpyHostToDevice))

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

    double start = omp_get_wtime();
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

    gpuErrchk(cudaMemcpy(kernelDistances, d_Distances, sizeof(unsigned long long) * n, cudaMemcpyDeviceToHost))
    for (unsigned i = 0; i < n; ++i)
    {
        result.distances[i] = static_cast<unsigned>(kernelDistances[i] >> 32);
    }
    delete[] kernelDistances;

    // performance results
    auto performance = BellmanFordKernels::getPerformanceToHost(d_Performance);

    #ifdef PROFILING
    unsigned totalFrontiers = 0;
    unsigned long long totalRelax = 0;
    unsigned long long total = 0;
    for (unsigned i = 0; i < performance.noLevels; ++i)
    {
        total += (performance.levelTime[i + 1] - performance.levelTime[i]);
    }
    double mult = static_cast<double>(total) / (result.time * 1000);
    for (unsigned i = 0; i < performance.noLevels; ++i)
    {
        double took = static_cast<double>(performance.levelTime[i + 1] - performance.levelTime[i]) / mult;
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

ShortestPathResult BellmanFord::bellmanFordIntFilteredLazyVirtualFullCoherent(unsigned source)
{
    int device = 0;
    gpuErrchk(cudaSetDevice(device))

    unsigned n = csr->getN();
    unsigned virtualN = csr->getVirtualN();
    unsigned nnz = csr->getNNZ();
    unsigned* virtualRowPtrs = csr->getVirtualRowPtrs();
    unsigned* virtualToReal = csr->getVirtualToReal();
    unsigned* realPtrs = csr->getRealPtrs();
    unsigned* cols = csr->getCols();
    unsigned* vals = reinterpret_cast<unsigned*>(csr->getVals());

    u32x2* nonzeros = new u32x2[nnz];
    for (unsigned i = 0; i < nnz; ++i)
    {
        nonzeros[i].x = cols[i];
        nonzeros[i].y = vals[i];
    }

    ShortestPathResult result;
    result.distances = new unsigned[n];
    std::fill(result.distances, result.distances + n, UNSIGNED_MAX);
    result.distances[source] = 0;

    auto kernelPtr = BellmanFordKernels::integerBellmanFordFilteredLazyVirtualFullCoherent;

    auto allocateSharedMemory = [](int blockSize) -> size_t
    {
        return 0;
    };

    gpuErrchk(cudaFuncSetAttribute(
        kernelPtr,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        0))

    int gridSize, blockSize;
    gpuErrchk(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
                                                &gridSize,
                                                &blockSize,
                                                kernelPtr,
                                                allocateSharedMemory,
                                                0))

    unsigned* d_N;
    unsigned* d_VirtualRowPtrs;
    u32x2* d_Nonzeros;
    unsigned* d_VirtualToReal;
    unsigned* d_RealPtrs;
    unsigned* d_Distances;
    unsigned* d_DistancesNext;
    unsigned* d_Frontier;
    unsigned* d_FrontierInitialSize;
    unsigned* d_FrontierNextSize;

    gpuErrchk(cudaMalloc(&d_N, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_VirtualRowPtrs, sizeof(unsigned) * (virtualN + 1)))
    gpuErrchk(cudaMalloc(&d_Nonzeros, sizeof(u32x2) * nnz))
    gpuErrchk(cudaMalloc(&d_VirtualToReal, sizeof(unsigned) * virtualN))
    gpuErrchk(cudaMalloc(&d_RealPtrs, sizeof(unsigned) * (n + 1)))
    gpuErrchk(cudaMalloc(&d_Distances, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_DistancesNext, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_Frontier, sizeof(unsigned) * virtualN))
    gpuErrchk(cudaMalloc(&d_FrontierInitialSize, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_FrontierNextSize, sizeof(unsigned)))

    gpuErrchk(cudaMemcpy(d_N, &n, sizeof(unsigned), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualRowPtrs, virtualRowPtrs, sizeof(unsigned) * (virtualN + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Nonzeros, nonzeros, sizeof(u32x2) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualToReal, virtualToReal, sizeof(unsigned) * virtualN, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_RealPtrs, realPtrs, sizeof(unsigned) * (n + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Distances, result.distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_DistancesNext, result.distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))

    std::vector<unsigned> initialFrontiers;
    for (unsigned vid = realPtrs[source]; vid < realPtrs[source + 1]; ++vid)
    {
        initialFrontiers.emplace_back(vid);
    }
    gpuErrchk(cudaMemcpy(d_Frontier, initialFrontiers.data(), sizeof(unsigned) * initialFrontiers.size(), cudaMemcpyHostToDevice))
    unsigned size = initialFrontiers.size();
    gpuErrchk(cudaMemcpy(d_FrontierInitialSize, &size, sizeof(unsigned), cudaMemcpyHostToDevice))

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

    double start = omp_get_wtime();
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

    gpuErrchk(cudaMemcpy(result.distances, d_Distances, sizeof(unsigned) * n, cudaMemcpyDeviceToHost))

    // performance results
    auto performance = BellmanFordKernels::getPerformanceToHost(d_Performance);

    #ifdef PROFILING
    unsigned totalFrontiers = 0;
    unsigned long long totalRelax = 0;
    unsigned long long total = 0;
    for (unsigned i = 0; i < performance.noLevels; ++i)
    {
        total += (performance.levelTime[i + 1] - performance.levelTime[i]);
    }
    double mult = static_cast<double>(total) / (result.time * 1000);
    double totalLazy = 0;
    for (unsigned i = 0; i < performance.noLevels; ++i)
    {
        double lazyTook = static_cast<double>(performance.levelTime[i + 1] - performance.lazyCost[i + 1]) / mult;
        double took = static_cast<double>(performance.levelTime[i + 1] - performance.levelTime[i]) / mult;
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

ShortestPathResult BellmanFord::bellmanFordIntFilteredLazyVirtualFullCoherentSkipperPersisting(unsigned source)
{
    int device = 0;
    gpuErrchk(cudaSetDevice(device))
    cudaDeviceProp prop;

    gpuErrchk(cudaGetDevice(&device))
    gpuErrchk(cudaGetDeviceProperties(&prop, device))

    std::cout << "Max L2 cache size for persisting access (MB): " << prop.persistingL2CacheMaxSize / (1024 * 1024) << std::endl;

    unsigned n = csr->getN();
    unsigned virtualN = csr->getVirtualN();
    unsigned nnz = csr->getNNZ();
    unsigned* virtualRowPtrs = csr->getVirtualRowPtrs();
    unsigned* virtualToReal = csr->getVirtualToReal();
    unsigned* realPtrs = csr->getRealPtrs();
    unsigned* cols = csr->getCols();
    unsigned* vals = reinterpret_cast<unsigned*>(csr->getVals());

    u32x2* nonzeros = new u32x2[nnz];
    for (unsigned i = 0; i < nnz; ++i)
    {
        nonzeros[i].x = cols[i];
        nonzeros[i].y = vals[i];
    }

    ShortestPathResult result;
    result.distances = new unsigned[n];
    std::fill(result.distances, result.distances + n, UNSIGNED_MAX);
    result.distances[source] = 0;

    auto kernelPtr = BellmanFordKernels::integerBellmanFordFilteredLazyVirtualFullCoherentSkipper;

    auto allocateSharedMemory = [](int blockSize) -> size_t
    {
        return 0;
    };

    gpuErrchk(cudaFuncSetAttribute(
        kernelPtr,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        0))

    unsigned long persistingBytes = std::min(static_cast<unsigned long>(PERSISTENT_CACHE_SIZE) * 1024 * 1024, static_cast<unsigned long>(prop.persistingL2CacheMaxSize));
    gpuErrchk(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persistingBytes));
    gpuErrchk(cudaDeviceGetLimit(&persistingBytes, cudaLimitPersistingL2CacheSize));
    unsigned noVerticesPersisting = static_cast<unsigned>(std::min(static_cast<unsigned long>(n), persistingBytes / sizeof(unsigned)));

    int gridSize, blockSize;
    gpuErrchk(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
                                                &gridSize,
                                                &blockSize,
                                                kernelPtr,
                                                allocateSharedMemory,
                                                0))

    unsigned* d_N;
    unsigned* d_VirtualRowPtrs;
    u32x2* d_Nonzeros;
    unsigned* d_VirtualToReal;
    unsigned* d_RealPtrs;
    unsigned* d_Thresholds;
    unsigned* d_Distances;
    unsigned* d_DistancesNext;
    unsigned* d_Frontier;
    unsigned* d_FrontierInitialSize;
    unsigned* d_FrontierNextSize;

    gpuErrchk(cudaMalloc(&d_N, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_VirtualRowPtrs, sizeof(unsigned) * (virtualN + 1)))
    gpuErrchk(cudaMalloc(&d_Nonzeros, sizeof(u32x2) * nnz))
    gpuErrchk(cudaMalloc(&d_VirtualToReal, sizeof(unsigned) * virtualN))
    gpuErrchk(cudaMalloc(&d_RealPtrs, sizeof(unsigned) * (n + 1)))
    gpuErrchk(cudaMalloc(&d_Thresholds, sizeof(unsigned) * virtualN))
    gpuErrchk(cudaMalloc(&d_Distances, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_DistancesNext, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_Frontier, sizeof(unsigned) * virtualN))
    gpuErrchk(cudaMalloc(&d_FrontierInitialSize, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_FrontierNextSize, sizeof(unsigned)))

    unsigned* thresholds = new unsigned[virtualN];
    std::fill(thresholds, thresholds + virtualN, UNSIGNED_MAX);

    gpuErrchk(cudaMemcpy(d_N, &n, sizeof(unsigned), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualRowPtrs, virtualRowPtrs, sizeof(unsigned) * (virtualN + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Nonzeros, nonzeros, sizeof(u32x2) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualToReal, virtualToReal, sizeof(unsigned) * virtualN, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_RealPtrs, realPtrs, sizeof(unsigned) * (n + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Thresholds, thresholds, sizeof(unsigned) * virtualN, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Distances, result.distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_DistancesNext, result.distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))

    delete[] thresholds;

    std::vector<unsigned> initialFrontiers;
    for (unsigned vid = realPtrs[source]; vid < realPtrs[source + 1]; ++vid)
    {
        initialFrontiers.emplace_back(vid);
    }
    gpuErrchk(cudaMemcpy(d_Frontier, initialFrontiers.data(), sizeof(unsigned) * initialFrontiers.size(), cudaMemcpyHostToDevice))
    unsigned size = initialFrontiers.size();
    gpuErrchk(cudaMemcpy(d_FrontierInitialSize, &size, sizeof(unsigned), cudaMemcpyHostToDevice))

    // performance allocation
    auto d_Performance = BellmanFordKernels::allocatePerformanceDevice(n);
    // performance allocation

    // launch
    void* base = d_DistancesNext + n - noVerticesPersisting;
    u64 persistingWindowBytes = sizeof(unsigned) * noVerticesPersisting;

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

    double start = omp_get_wtime();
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

    gpuErrchk(cudaMemcpy(result.distances, d_Distances, sizeof(unsigned) * n, cudaMemcpyDeviceToHost))

    // performance results
    auto performance = BellmanFordKernels::getPerformanceToHost(d_Performance);

    #ifdef PROFILING
    unsigned totalFrontiers = 0;
    unsigned long long totalRelax = 0;
    unsigned long long total = 0;
    for (unsigned i = 0; i < performance.noLevels; ++i)
    {
        total += (performance.levelTime[i + 1] - performance.levelTime[i]);
    }
    double mult = static_cast<double>(total) / (result.time * 1000);
    double totalLazy = 0;
    for (unsigned i = 0; i < performance.noLevels; ++i)
    {
        double lazyTook = static_cast<double>(performance.levelTime[i + 1] - performance.lazyCost[i + 1]) / mult;
        double took = static_cast<double>(performance.levelTime[i + 1] - performance.levelTime[i]) / mult;
        totalLazy += lazyTook;
        unsigned noFrontiers = performance.numFrontiers[i];
        unsigned noSkipped = performance.numSkipped[i];
        unsigned noUsefulWork = noFrontiers - noSkipped;
        double workSkipped = noUsefulWork == 0 ? 0 : static_cast<double>(noFrontiers) / noUsefulWork;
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

ShortestPathResult BellmanFord::bellmanFordIntFilteredLazyVirtualFullCoherentLandmark(unsigned source, unsigned* vertices, unsigned k)
{
    int device = 0;
    gpuErrchk(cudaSetDevice(device))

    unsigned n = csr->getN();
    unsigned virtualN = csr->getVirtualN();
    unsigned nnz = csr->getNNZ();
    unsigned* virtualRowPtrs = csr->getVirtualRowPtrs();
    unsigned* virtualToReal = csr->getVirtualToReal();
    unsigned* realPtrs = csr->getRealPtrs();
    unsigned* cols = csr->getCols();
    unsigned* vals = reinterpret_cast<unsigned*>(csr->getVals());

    u32x2* nonzeros = new u32x2[nnz];
    for (unsigned i = 0; i < nnz; ++i)
    {
        nonzeros[i].x = cols[i];
        nonzeros[i].y = vals[i];
    }

    ShortestPathResult result;
    result.distances = new unsigned[n];
    std::fill(result.distances, result.distances + n, UNSIGNED_MAX);

    unsigned* landmarks = this->bellmanFordIntFilteredLazyVirtualFullCoherentAPSPSubgraph(vertices, k);
    {
        auto kernelPtr = BellmanFordKernels::landmarkKernel;

        auto allocateSharedMemory = [](int blockSize) -> size_t
        {
            return 0;
        };

        gpuErrchk(cudaFuncSetAttribute(
            kernelPtr,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            0))

        int gridSize, blockSize;
        gpuErrchk(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
                                                    &gridSize,
                                                    &blockSize,
                                                    kernelPtr,
                                                    allocateSharedMemory,
                                                    0))

        unsigned* d_N;
        unsigned* d_K;
        unsigned* d_Source;
        unsigned* d_Landmarks;
        unsigned* d_Distances;

        gpuErrchk(cudaMalloc(&d_N, sizeof(unsigned)))
        gpuErrchk(cudaMalloc(&d_K, sizeof(unsigned)))
        gpuErrchk(cudaMalloc(&d_Source, sizeof(unsigned)))
        gpuErrchk(cudaMalloc(&d_Landmarks, sizeof(unsigned) * static_cast<u64>(k) * n))
        gpuErrchk(cudaMalloc(&d_Distances, sizeof(unsigned) * n))

        gpuErrchk(cudaMemcpy(d_N, &n, sizeof(unsigned), cudaMemcpyHostToDevice))
        gpuErrchk(cudaMemcpy(d_K, &k, sizeof(unsigned), cudaMemcpyHostToDevice))
        gpuErrchk(cudaMemcpy(d_Source, &source, sizeof(unsigned), cudaMemcpyHostToDevice))
        gpuErrchk(cudaMemcpy(d_Landmarks, landmarks, sizeof(unsigned) * static_cast<u64>(k) * n, cudaMemcpyHostToDevice))
        gpuErrchk(cudaMemcpy(d_Distances, result.distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))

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

        double start = omp_get_wtime();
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

        gpuErrchk(cudaMemcpy(result.distances, d_Distances, sizeof(unsigned) * n, cudaMemcpyDeviceToHost))

        gpuErrchk(cudaFree(d_N))
        gpuErrchk(cudaFree(d_K))
        gpuErrchk(cudaFree(d_Source))
        gpuErrchk(cudaFree(d_Landmarks))
        gpuErrchk(cudaFree(d_Distances))
    }
    delete[] landmarks;
    result.distances[source] = 0;

    auto kernelPtr = BellmanFordKernels::integerBellmanFordFilteredLazyVirtualFullCoherent;

    auto allocateSharedMemory = [](int blockSize) -> size_t
    {
        return 0;
    };

    gpuErrchk(cudaFuncSetAttribute(
        kernelPtr,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        0))

    int gridSize, blockSize;
    gpuErrchk(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
                                                &gridSize,
                                                &blockSize,
                                                kernelPtr,
                                                allocateSharedMemory,
                                                0))

    unsigned* d_N;
    unsigned* d_VirtualRowPtrs;
    u32x2* d_Nonzeros;
    unsigned* d_VirtualToReal;
    unsigned* d_RealPtrs;
    unsigned* d_Distances;
    unsigned* d_DistancesNext;
    unsigned* d_Frontier;
    unsigned* d_FrontierInitialSize;
    unsigned* d_FrontierNextSize;

    gpuErrchk(cudaMalloc(&d_N, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_VirtualRowPtrs, sizeof(unsigned) * (virtualN + 1)))
    gpuErrchk(cudaMalloc(&d_Nonzeros, sizeof(u32x2) * nnz))
    gpuErrchk(cudaMalloc(&d_VirtualToReal, sizeof(unsigned) * virtualN))
    gpuErrchk(cudaMalloc(&d_RealPtrs, sizeof(unsigned) * (n + 1)))
    gpuErrchk(cudaMalloc(&d_Distances, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_DistancesNext, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_Frontier, sizeof(unsigned) * virtualN))
    gpuErrchk(cudaMalloc(&d_FrontierInitialSize, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_FrontierNextSize, sizeof(unsigned)))

    gpuErrchk(cudaMemcpy(d_N, &n, sizeof(unsigned), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualRowPtrs, virtualRowPtrs, sizeof(unsigned) * (virtualN + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Nonzeros, nonzeros, sizeof(u32x2) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualToReal, virtualToReal, sizeof(unsigned) * virtualN, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_RealPtrs, realPtrs, sizeof(unsigned) * (n + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Distances, result.distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_DistancesNext, result.distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))

    std::vector<unsigned> initialFrontiers;
    for (unsigned vid = realPtrs[source]; vid < realPtrs[source + 1]; ++vid)
    {
        initialFrontiers.emplace_back(vid);
    }
    gpuErrchk(cudaMemcpy(d_Frontier, initialFrontiers.data(), sizeof(unsigned) * initialFrontiers.size(), cudaMemcpyHostToDevice))
    unsigned size = initialFrontiers.size();
    gpuErrchk(cudaMemcpy(d_FrontierInitialSize, &size, sizeof(unsigned), cudaMemcpyHostToDevice))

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

    double start = omp_get_wtime();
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

    gpuErrchk(cudaMemcpy(result.distances, d_Distances, sizeof(unsigned) * n, cudaMemcpyDeviceToHost))

    // performance results
    auto performance = BellmanFordKernels::getPerformanceToHost(d_Performance);

    #ifdef PROFILING
    unsigned totalFrontiers = 0;
    unsigned long long totalRelax = 0;
    unsigned long long total = 0;
    for (unsigned i = 0; i < performance.noLevels; ++i)
    {
        total += (performance.levelTime[i + 1] - performance.levelTime[i]);
    }
    double mult = static_cast<double>(total) / (result.time * 1000);
    double totalLazy = 0;
    for (unsigned i = 0; i < performance.noLevels; ++i)
    {
        double lazyTook = static_cast<double>(performance.levelTime[i + 1] - performance.lazyCost[i + 1]) / mult;
        double took = static_cast<double>(performance.levelTime[i + 1] - performance.levelTime[i]) / mult;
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

unsigned* BellmanFord::bellmanFordIntFilteredLazyVirtualFullCoherentAPSPSubgraph(unsigned* vertices, unsigned k)
{
    int device = 0;
    gpuErrchk(cudaSetDevice(device))

    unsigned n = csr->getN();
    unsigned virtualN = csr->getVirtualN();
    unsigned nnz = csr->getNNZ();
    unsigned* virtualRowPtrs = csr->getVirtualRowPtrs();
    unsigned* virtualToReal = csr->getVirtualToReal();
    unsigned* realPtrs = csr->getRealPtrs();
    unsigned* cols = csr->getCols();
    unsigned* vals = reinterpret_cast<unsigned*>(csr->getVals());

    u32x2* nonzeros = new u32x2[nnz];
    for (unsigned i = 0; i < nnz; ++i)
    {
        nonzeros[i].x = cols[i];
        nonzeros[i].y = vals[i];
    }

    auto kernelPtr = BellmanFordKernels::integerBellmanFordFilteredLazyVirtualFullCoherent;

    auto allocateSharedMemory = [](int blockSize) -> size_t
    {
        return 0;
    };

    gpuErrchk(cudaFuncSetAttribute(
        kernelPtr,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        0))

    int gridSize, blockSize;
    gpuErrchk(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
                                                &gridSize,
                                                &blockSize,
                                                kernelPtr,
                                                allocateSharedMemory,
                                                0))

    unsigned* d_N;
    unsigned* d_VirtualRowPtrs;
    u32x2* d_Nonzeros;
    unsigned* d_VirtualToReal;
    unsigned* d_RealPtrs;
    unsigned* d_Distances;
    unsigned* d_DistancesNext;
    unsigned* d_Frontier;
    unsigned* d_FrontierInitialSize;
    unsigned* d_FrontierNextSize;

    gpuErrchk(cudaMalloc(&d_N, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_VirtualRowPtrs, sizeof(unsigned) * (virtualN + 1)))
    gpuErrchk(cudaMalloc(&d_Nonzeros, sizeof(u32x2) * nnz))
    gpuErrchk(cudaMalloc(&d_VirtualToReal, sizeof(unsigned) * virtualN))
    gpuErrchk(cudaMalloc(&d_RealPtrs, sizeof(unsigned) * (n + 1)))
    gpuErrchk(cudaMalloc(&d_Distances, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_DistancesNext, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_Frontier, sizeof(unsigned) * virtualN))
    gpuErrchk(cudaMalloc(&d_FrontierInitialSize, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_FrontierNextSize, sizeof(unsigned)))

    gpuErrchk(cudaMemcpy(d_N, &n, sizeof(unsigned), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualRowPtrs, virtualRowPtrs, sizeof(unsigned) * (virtualN + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Nonzeros, nonzeros, sizeof(u32x2) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualToReal, virtualToReal, sizeof(unsigned) * virtualN, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_RealPtrs, realPtrs, sizeof(unsigned) * (n + 1), cudaMemcpyHostToDevice))

    // performance allocation
    auto d_Performance = BellmanFordKernels::allocatePerformanceDevice(n);
    // performance allocation

    unsigned* landmarks = new unsigned[static_cast<u64>(k) * n];
    double start = omp_get_wtime();
    for (unsigned i = 0; i < k; ++i)
    {
        unsigned source = vertices[i];
        unsigned* distances = (landmarks + static_cast<u64>(i) * n);
        std::fill(distances, distances + n, UNSIGNED_MAX);
        distances[source] = 0;

        gpuErrchk(cudaMemcpy(d_Distances, distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))
        gpuErrchk(cudaMemcpy(d_DistancesNext, distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))

        std::vector<unsigned> initialFrontiers;
        for (unsigned vid = realPtrs[source]; vid < realPtrs[source + 1]; ++vid)
        {
            initialFrontiers.emplace_back(vid);
        }
        gpuErrchk(cudaMemcpy(d_Frontier, initialFrontiers.data(), sizeof(unsigned) * initialFrontiers.size(), cudaMemcpyHostToDevice))
        unsigned size = initialFrontiers.size();
        gpuErrchk(cudaMemcpy(d_FrontierInitialSize, &size, sizeof(unsigned), cudaMemcpyHostToDevice))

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

        double start = omp_get_wtime();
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
        
        gpuErrchk(cudaMemcpy(distances, d_Distances, sizeof(unsigned) * n, cudaMemcpyDeviceToHost))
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

ShortestPathResult BellmanFord::bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingPersisting(unsigned source)
{
    int device = 0;
    gpuErrchk(cudaSetDevice(device))
    cudaDeviceProp prop;

    gpuErrchk(cudaGetDevice(&device))
    gpuErrchk(cudaGetDeviceProperties(&prop, device))

    std::cout << "Max L2 cache size for persisting access (MB): " << prop.persistingL2CacheMaxSize / (1024 * 1024) << std::endl;

    unsigned n = csr->getN();
    unsigned virtualN = csr->getVirtualN();
    unsigned nnz = csr->getNNZ();
    unsigned* virtualRowPtrs = csr->getVirtualRowPtrs();
    unsigned* virtualToReal = csr->getVirtualToReal();
    unsigned* realPtrs = csr->getRealPtrs();
    unsigned* cols = csr->getCols();
    unsigned* vals = reinterpret_cast<unsigned*>(csr->getVals());

    u32x2* nonzeros = new u32x2[nnz];
    for (unsigned i = 0; i < nnz; ++i)
    {
        nonzeros[i].x = cols[i];
        nonzeros[i].y = vals[i];
    }

    ShortestPathResult result;
    result.distances = new unsigned[n];
    std::fill(result.distances, result.distances + n, UNSIGNED_MAX);
    result.distances[source] = 0;

    auto kernelPtr = BellmanFordKernels::pstepping;

    auto allocateSharedMemory = [](int blockSize) -> size_t
    {
        return 0;
    };

    gpuErrchk(cudaFuncSetAttribute(
        kernelPtr,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        0))

    unsigned long persistingBytes = std::min(static_cast<unsigned long>(PERSISTENT_CACHE_SIZE) * 1024 * 1024, static_cast<unsigned long>(prop.persistingL2CacheMaxSize));
    gpuErrchk(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persistingBytes));
    gpuErrchk(cudaDeviceGetLimit(&persistingBytes, cudaLimitPersistingL2CacheSize));
    unsigned noVerticesPersisting = static_cast<unsigned>(std::min(static_cast<unsigned long>(n), persistingBytes / sizeof(unsigned)));

    int gridSize, blockSize;
    gpuErrchk(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
                                                &gridSize,
                                                &blockSize,
                                                kernelPtr,
                                                allocateSharedMemory,
                                                0))

    unsigned* d_N;
    unsigned* d_VirtualRowPtrs;
    u32x2* d_Nonzeros;
    unsigned* d_VirtualToReal;
    unsigned* d_RealPtrs;
    unsigned* d_Distances;
    unsigned* d_DistancesNext;
    u32x2* d_TopkQueue;
    unsigned* d_NoActiveVertices;
    unsigned* d_Frontier;
    unsigned* d_FrontierInitialSize;
    unsigned* d_FrontierNextSize;

    gpuErrchk(cudaMalloc(&d_N, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_VirtualRowPtrs, sizeof(unsigned) * (virtualN + 1)))
    gpuErrchk(cudaMalloc(&d_Nonzeros, sizeof(u32x2) * nnz))
    gpuErrchk(cudaMalloc(&d_VirtualToReal, sizeof(unsigned) * virtualN))
    gpuErrchk(cudaMalloc(&d_RealPtrs, sizeof(unsigned) * (n + 1)))
    gpuErrchk(cudaMalloc(&d_Distances, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_DistancesNext, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_TopkQueue, sizeof(u32x2) * MAX_QUEUE_SIZE))
    gpuErrchk(cudaMalloc(&d_NoActiveVertices, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_Frontier, sizeof(unsigned) * virtualN))
    gpuErrchk(cudaMalloc(&d_FrontierInitialSize, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_FrontierNextSize, sizeof(unsigned)))

    gpuErrchk(cudaMemcpy(d_N, &n, sizeof(unsigned), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualRowPtrs, virtualRowPtrs, sizeof(unsigned) * (virtualN + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Nonzeros, nonzeros, sizeof(u32x2) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualToReal, virtualToReal, sizeof(unsigned) * virtualN, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_RealPtrs, realPtrs, sizeof(unsigned) * (n + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Distances, result.distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_DistancesNext, result.distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))

    u32x2* topkQueue = new u32x2[MAX_QUEUE_SIZE];
    u32x2 reset = {UNSIGNED_MAX, UNSIGNED_MAX};
    std::fill(topkQueue, topkQueue + MAX_QUEUE_SIZE, reset);
    gpuErrchk(cudaMemcpy(d_TopkQueue, topkQueue, sizeof(u32x2) * MAX_QUEUE_SIZE, cudaMemcpyHostToDevice))
    delete[] topkQueue;

    gpuErrchk(cudaMemset(d_NoActiveVertices, 0, sizeof(unsigned)))

    std::vector<unsigned> initialFrontiers;
    for (unsigned vid = realPtrs[source]; vid < realPtrs[source + 1]; ++vid)
    {
        initialFrontiers.emplace_back(vid);
    }
    gpuErrchk(cudaMemcpy(d_Frontier, initialFrontiers.data(), sizeof(unsigned) * initialFrontiers.size(), cudaMemcpyHostToDevice))
    unsigned size = initialFrontiers.size();
    gpuErrchk(cudaMemcpy(d_FrontierInitialSize, &size, sizeof(unsigned), cudaMemcpyHostToDevice))

    // performance allocation
    auto d_Performance = BellmanFordKernels::allocatePerformanceDevice(n);
    // performance allocation

    // launch
    void* base = d_DistancesNext + n - noVerticesPersisting;
    u64 persistingWindowBytes = sizeof(unsigned) * noVerticesPersisting;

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

    double start = omp_get_wtime();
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

    gpuErrchk(cudaMemcpy(result.distances, d_Distances, sizeof(unsigned) * n, cudaMemcpyDeviceToHost))

    // performance results
    auto performance = BellmanFordKernels::getPerformanceToHost(d_Performance);

    #ifdef PROFILING
    unsigned totalFrontiers = 0;
    unsigned totalRealFrontiers = 0;
    unsigned long long totalRelax = 0;
    unsigned long long total = 0;
    for (unsigned i = 0; i < performance.noLevels; ++i)
    {
        total += (performance.levelTime[i + 1] - performance.levelTime[i]);
    }
    double mult = static_cast<double>(total) / (result.time * 1000);
    double totalLazy = 0;
    for (unsigned i = 0; i < performance.noLevels; ++i)
    {
        double lazyTook = static_cast<double>(performance.levelTime[i + 1] - performance.lazyCost[i + 1]) / mult;
        double took = static_cast<double>(performance.levelTime[i + 1] - performance.levelTime[i]) / mult;
        totalLazy += lazyTook;
        unsigned noFrontiers = performance.numFrontiers[i];
        unsigned noRealFrontiers = performance.numRealFrontiers[i];
        unsigned config = performance.config[i];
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

ShortestPathResult BellmanFord::bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingChainedPersisting(unsigned source)
{
    int device = 0;
    gpuErrchk(cudaSetDevice(device))
    cudaDeviceProp prop;

    gpuErrchk(cudaGetDevice(&device))
    gpuErrchk(cudaGetDeviceProperties(&prop, device))

    std::cout << "Max L2 cache size for persisting access (MB): " << prop.persistingL2CacheMaxSize / (1024 * 1024) << std::endl;

    unsigned n = csr->getN();
    unsigned virtualN = csr->getVirtualN();
    unsigned nnz = csr->getNNZ();
    unsigned* virtualRowPtrs = csr->getVirtualRowPtrs();
    unsigned* virtualToReal = csr->getVirtualToReal();
    unsigned* realPtrs = csr->getRealPtrs();
    unsigned* cols = csr->getCols();
    unsigned* vals = reinterpret_cast<unsigned*>(csr->getVals());

    u32x2* nonzeros = new u32x2[nnz];
    for (unsigned i = 0; i < nnz; ++i)
    {
        nonzeros[i].x = cols[i];
        nonzeros[i].y = vals[i];
    }

    ShortestPathResult result;
    result.distances = new unsigned[n];
    std::fill(result.distances, result.distances + n, UNSIGNED_MAX);
    result.distances[source] = 0;

    auto kernelPtr = BellmanFordKernels::psteppingChained;

    auto allocateSharedMemory = [](int blockSize) -> size_t
    {
        return 0;
    };

    gpuErrchk(cudaFuncSetAttribute(
        kernelPtr,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        0))

    unsigned long persistingBytes = std::min(static_cast<unsigned long>(PERSISTENT_CACHE_SIZE) * 1024 * 1024, static_cast<unsigned long>(prop.persistingL2CacheMaxSize));
    gpuErrchk(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persistingBytes));
    gpuErrchk(cudaDeviceGetLimit(&persistingBytes, cudaLimitPersistingL2CacheSize));
    unsigned noVerticesPersisting = static_cast<unsigned>(std::min(static_cast<unsigned long>(n), persistingBytes / sizeof(unsigned)));

    int gridSize, blockSize;
    gpuErrchk(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
                                                &gridSize,
                                                &blockSize,
                                                kernelPtr,
                                                allocateSharedMemory,
                                                0))

    unsigned* d_N;
    unsigned* d_VirtualRowPtrs;
    u32x2* d_Nonzeros;
    unsigned* d_VirtualToReal;
    unsigned* d_RealPtrs;
    unsigned* d_Distances;
    unsigned* d_DistancesNext;
    u32x2* d_TopkQueues;
    unsigned* d_NumEnqueued;
    unsigned* d_Frontier;
    unsigned* d_FrontierInitialSize;
    unsigned* d_FrontierNextSize;

    gpuErrchk(cudaMalloc(&d_N, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_VirtualRowPtrs, sizeof(unsigned) * (virtualN + 1)))
    gpuErrchk(cudaMalloc(&d_Nonzeros, sizeof(u32x2) * nnz))
    gpuErrchk(cudaMalloc(&d_VirtualToReal, sizeof(unsigned) * virtualN))
    gpuErrchk(cudaMalloc(&d_RealPtrs, sizeof(unsigned) * (n + 1)))
    gpuErrchk(cudaMalloc(&d_Distances, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_DistancesNext, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_TopkQueues, sizeof(u32x2) * MAX_QUEUE_SIZE * NUM_QUEUES))
    gpuErrchk(cudaMalloc(&d_NumEnqueued, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_Frontier, sizeof(unsigned) * virtualN))
    gpuErrchk(cudaMalloc(&d_FrontierInitialSize, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_FrontierNextSize, sizeof(unsigned)))

    gpuErrchk(cudaMemcpy(d_N, &n, sizeof(unsigned), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualRowPtrs, virtualRowPtrs, sizeof(unsigned) * (virtualN + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Nonzeros, nonzeros, sizeof(u32x2) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualToReal, virtualToReal, sizeof(unsigned) * virtualN, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_RealPtrs, realPtrs, sizeof(unsigned) * (n + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Distances, result.distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_DistancesNext, result.distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))

    u32x2* topkQueues = new u32x2[MAX_QUEUE_SIZE * NUM_QUEUES];
    u32x2 reset = {UNSIGNED_MAX, UNSIGNED_MAX};
    std::fill(topkQueues, topkQueues + MAX_QUEUE_SIZE * NUM_QUEUES, reset);
    gpuErrchk(cudaMemcpy(d_TopkQueues, topkQueues, sizeof(u32x2) * MAX_QUEUE_SIZE * NUM_QUEUES, cudaMemcpyHostToDevice))
    delete[] topkQueues;

    gpuErrchk(cudaMemset(d_NumEnqueued, 0, sizeof(unsigned)))

    std::vector<unsigned> initialFrontiers;
    for (unsigned vid = realPtrs[source]; vid < realPtrs[source + 1]; ++vid)
    {
        initialFrontiers.emplace_back(vid);
    }
    gpuErrchk(cudaMemcpy(d_Frontier, initialFrontiers.data(), sizeof(unsigned) * initialFrontiers.size(), cudaMemcpyHostToDevice))
    unsigned size = initialFrontiers.size();
    gpuErrchk(cudaMemcpy(d_FrontierInitialSize, &size, sizeof(unsigned), cudaMemcpyHostToDevice))

    // performance allocation
    auto d_Performance = BellmanFordKernels::allocatePerformanceDevice(n);
    // performance allocation

    // launch
    void* base = d_DistancesNext + n - noVerticesPersisting;
    u64 persistingWindowBytes = sizeof(unsigned) * noVerticesPersisting;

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

    double start = omp_get_wtime();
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

    gpuErrchk(cudaMemcpy(result.distances, d_Distances, sizeof(unsigned) * n, cudaMemcpyDeviceToHost))

    // performance results
    auto performance = BellmanFordKernels::getPerformanceToHost(d_Performance);

    #ifdef PROFILING
    unsigned totalFrontiers = 0;
    unsigned totalRealFrontiers = 0;
    unsigned long long totalRelax = 0;
    unsigned long long total = 0;
    for (unsigned i = 0; i < performance.noLevels; ++i)
    {
        total += (performance.levelTime[i + 1] - performance.levelTime[i]);
    }
    double mult = static_cast<double>(total) / (result.time * 1000);
    double totalLazy = 0;
    for (unsigned i = 0; i < performance.noLevels; ++i)
    {
        double lazyTook = static_cast<double>(performance.levelTime[i + 1] - performance.lazyCost[i + 1]) / mult;
        double took = static_cast<double>(performance.levelTime[i + 1] - performance.levelTime[i]) / mult;
        totalLazy += lazyTook;
        unsigned noFrontiers = performance.numFrontiers[i];
        unsigned noRealFrontiers = performance.numRealFrontiers[i];
        unsigned config = performance.config[i];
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

ShortestPathResult BellmanFord::bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingV2Persisting(unsigned source)
{
    int device = 0;
    gpuErrchk(cudaSetDevice(device))
    cudaDeviceProp prop;

    gpuErrchk(cudaGetDevice(&device))
    gpuErrchk(cudaGetDeviceProperties(&prop, device))

    std::cout << "Max L2 cache size for persisting access (MB): " << prop.persistingL2CacheMaxSize / (1024 * 1024) << std::endl;

    unsigned n = csr->getN();
    unsigned virtualN = csr->getVirtualN();
    unsigned nnz = csr->getNNZ();
    unsigned* virtualRowPtrs = csr->getVirtualRowPtrs();
    unsigned* virtualToReal = csr->getVirtualToReal();
    unsigned* realPtrs = csr->getRealPtrs();
    unsigned* cols = csr->getCols();
    unsigned* vals = reinterpret_cast<unsigned*>(csr->getVals());

    u32x2* nonzeros = new u32x2[nnz];
    for (unsigned i = 0; i < nnz; ++i)
    {
        nonzeros[i].x = cols[i];
        nonzeros[i].y = vals[i];
    }

    ShortestPathResult result;
    result.distances = new unsigned[n];
    std::fill(result.distances, result.distances + n, UNSIGNED_MAX);
    result.distances[source] = 0;

    auto kernelPtr = BellmanFordKernels::psteppingV2;

    auto allocateSharedMemory = [](int blockSize) -> size_t
    {
        return 0;
    };

    gpuErrchk(cudaFuncSetAttribute(
        kernelPtr,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        0))

    unsigned long persistingBytes = std::min(static_cast<unsigned long>(PERSISTENT_CACHE_SIZE) * 1024 * 1024, static_cast<unsigned long>(prop.persistingL2CacheMaxSize));
    gpuErrchk(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persistingBytes));
    gpuErrchk(cudaDeviceGetLimit(&persistingBytes, cudaLimitPersistingL2CacheSize));
    unsigned noVerticesPersisting = static_cast<unsigned>(std::min(static_cast<unsigned long>(n), persistingBytes / sizeof(unsigned)));

    int gridSize, blockSize;
    gpuErrchk(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
                                                &gridSize,
                                                &blockSize,
                                                kernelPtr,
                                                allocateSharedMemory,
                                                0))

    unsigned* d_N;
    unsigned* d_VirtualRowPtrs;
    u32x2* d_Nonzeros;
    unsigned* d_VirtualToReal;
    unsigned* d_RealPtrs;
    unsigned* d_Distances;
    unsigned* d_DistancesNext;
    u32x2* d_TopkQueue;
    unsigned* d_Frontier;
    unsigned* d_FrontierInitialSize;
    unsigned* d_FrontierNextSize;

    gpuErrchk(cudaMalloc(&d_N, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_VirtualRowPtrs, sizeof(unsigned) * (virtualN + 1)))
    gpuErrchk(cudaMalloc(&d_Nonzeros, sizeof(u32x2) * nnz))
    gpuErrchk(cudaMalloc(&d_VirtualToReal, sizeof(unsigned) * virtualN))
    gpuErrchk(cudaMalloc(&d_RealPtrs, sizeof(unsigned) * (n + 1)))
    gpuErrchk(cudaMalloc(&d_Distances, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_DistancesNext, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_TopkQueue, sizeof(u32x2) * MAX_QUEUE_SIZE))
    gpuErrchk(cudaMalloc(&d_Frontier, sizeof(unsigned) * virtualN))
    gpuErrchk(cudaMalloc(&d_FrontierInitialSize, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_FrontierNextSize, sizeof(unsigned)))

    gpuErrchk(cudaMemcpy(d_N, &n, sizeof(unsigned), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualRowPtrs, virtualRowPtrs, sizeof(unsigned) * (virtualN + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Nonzeros, nonzeros, sizeof(u32x2) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualToReal, virtualToReal, sizeof(unsigned) * virtualN, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_RealPtrs, realPtrs, sizeof(unsigned) * (n + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Distances, result.distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_DistancesNext, result.distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))

    u32x2* topkQueue = new u32x2[MAX_QUEUE_SIZE];
    u32x2 reset = {UNSIGNED_MAX, UNSIGNED_MAX};
    std::fill(topkQueue, topkQueue + MAX_QUEUE_SIZE, reset);
    gpuErrchk(cudaMemcpy(d_TopkQueue, topkQueue, sizeof(u32x2) * MAX_QUEUE_SIZE, cudaMemcpyHostToDevice))
    delete[] topkQueue;

    std::vector<unsigned> initialFrontiers;
    for (unsigned vid = realPtrs[source]; vid < realPtrs[source + 1]; ++vid)
    {
        initialFrontiers.emplace_back(vid);
    }
    gpuErrchk(cudaMemcpy(d_Frontier, initialFrontiers.data(), sizeof(unsigned) * initialFrontiers.size(), cudaMemcpyHostToDevice))
    unsigned size = initialFrontiers.size();
    gpuErrchk(cudaMemcpy(d_FrontierInitialSize, &size, sizeof(unsigned), cudaMemcpyHostToDevice))

    // performance allocation
    auto d_Performance = BellmanFordKernels::allocatePerformanceDevice(n);
    // performance allocation

    // launch
    void* base = d_DistancesNext + n - noVerticesPersisting;
    u64 persistingWindowBytes = sizeof(unsigned) * noVerticesPersisting;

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

    double start = omp_get_wtime();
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

    gpuErrchk(cudaMemcpy(result.distances, d_Distances, sizeof(unsigned) * n, cudaMemcpyDeviceToHost))

    // performance results
    auto performance = BellmanFordKernels::getPerformanceToHost(d_Performance);

    #ifdef PROFILING
    unsigned totalFrontiers = 0;
    unsigned totalRealFrontiers = 0;
    unsigned long long totalRelax = 0;
    unsigned long long total = 0;
    for (unsigned i = 0; i < performance.noLevels; ++i)
    {
        total += (performance.levelTime[i + 1] - performance.levelTime[i]);
    }
    double mult = static_cast<double>(total) / (result.time * 1000);
    double totalLazy = 0;
    for (unsigned i = 0; i < performance.noLevels; ++i)
    {
        double lazyTook = static_cast<double>(performance.levelTime[i + 1] - performance.lazyCost[i + 1]) / mult;
        double took = static_cast<double>(performance.levelTime[i + 1] - performance.levelTime[i]) / mult;
        totalLazy += lazyTook;
        unsigned noFrontiers = performance.numFrontiers[i];
        unsigned noRealFrontiers = performance.numRealFrontiers[i];
        unsigned config = performance.config[i];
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

std::vector<ShortestPathResult> BellmanFord::bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingV2PersistingMultiSource(const std::vector<unsigned>& sources)
{
    int device = 0;
    gpuErrchk(cudaSetDevice(device))
    cudaDeviceProp prop;

    gpuErrchk(cudaGetDevice(&device))
    gpuErrchk(cudaGetDeviceProperties(&prop, device))

    std::cout << "Max L2 cache size for persisting access (MB): " << prop.persistingL2CacheMaxSize / (1024 * 1024) << std::endl;

    unsigned n = csr->getN();
    unsigned* csrRowPtrs = csr->getRowPtrs();
    unsigned* cols = csr->getCols();
    unsigned* vals = reinterpret_cast<unsigned*>(csr->getVals());
    unsigned maxVirtualDegree = csr->getVirtualMaxDegree();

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

    std::vector<unsigned> rowPtrs(n + 1, 0);
    std::vector<unsigned> sinkRowPtrs(n + 1, 0);
    #pragma omp parallel for num_threads(omp_get_max_threads()) schedule(static, 4096)
    for (unsigned u = 0; u < n; ++u)
    {
        for (unsigned ptr = csrRowPtrs[u]; ptr < csrRowPtrs[u + 1]; ++ptr)
        {
            ++(cols[ptr] < sinkStart ? rowPtrs : sinkRowPtrs)[u + 1];
        }
    }
    for (unsigned u = 0; u < n; ++u)
    {
        rowPtrs[u + 1] += rowPtrs[u];
        sinkRowPtrs[u + 1] += sinkRowPtrs[u];
    }
    unsigned nnz = rowPtrs[n];
    unsigned noSinkEdges = sinkRowPtrs[n];

    std::vector<u32x2> edges(nnz);
    std::vector<unsigned> sinkSources(noSinkEdges);
    std::vector<u32x2> sinkEdges(noSinkEdges);
    u32 maxWeight = 0;
    #pragma omp parallel for num_threads(omp_get_max_threads()) schedule(static, 4096) reduction(max : maxWeight)
    for (unsigned u = 0; u < n; ++u)
    {
        unsigned mainPtr = rowPtrs[u];
        unsigned sinkPtr = sinkRowPtrs[u];
        for (unsigned ptr = csrRowPtrs[u]; ptr < csrRowPtrs[u + 1]; ++ptr)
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
    std::vector<unsigned> realPtrs(n + 1, 0);
    for (unsigned u = 0; u < n; ++u)
    {
        realPtrs[u + 1] = realPtrs[u] + (rowPtrs[u + 1] - rowPtrs[u] + maxVirtualDegree - 1) / maxVirtualDegree;
    }
    unsigned virtualN = realPtrs[n];
    std::vector<unsigned> virtualRowPtrs(virtualN + 1);
    std::vector<unsigned> virtualToReal(virtualN);
    #pragma omp parallel for num_threads(omp_get_max_threads()) schedule(static, 2048)
    for (unsigned u = 0; u < n; ++u)
    {
        for (unsigned vid = realPtrs[u]; vid < realPtrs[u + 1]; ++vid)
        {
            virtualToReal[vid] = u;
            virtualRowPtrs[vid] = rowPtrs[u] + (vid - realPtrs[u]) * maxVirtualDegree;
        }
    }
    virtualRowPtrs[virtualN] = nnz;

    std::vector<u32x4> virtualMeta(virtualN);
    #pragma omp parallel for num_threads(omp_get_max_threads()) schedule(static, 2048)
    for (unsigned vid = 0; vid < virtualN; ++vid)
    {
        unsigned rowStart = virtualRowPtrs[vid];
        unsigned rowEnd = virtualRowPtrs[vid + 1];
        unsigned realID = virtualToReal[vid];
        virtualMeta[vid] = {rowStart, rowEnd, realID, UNSIGNED_MAX};
    }
    //

    BellmanFordKernels::HubParameters hub;
    hub.vertex = UNSIGNED_MAX;
    hub.seed = UNSIGNED_MAX;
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

    auto allocateSharedMemory = [](int blockSize) -> size_t
    {
        return (blockSize / WARP_SIZE) * BellmanFordKernels::SHARED_BYTES_PER_WARP;
    };

    gpuErrchk(cudaFuncSetAttribute(
        kernelPtr,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        BellmanFordKernels::SHARED_MEMORY_CARVEOUT))


    unsigned noWords = (sinkStart + 63) / 64;
    unsigned paddedNoWords = ((noWords + 31) / 32) * 32;
    size_t bitmapBytes = sizeof(u64) * paddedNoWords;
    size_t persistingBytes = std::min(static_cast<size_t>(BellmanFordKernels::PERSISTENT_WINDOW_MIB) * 1024 * 1024, static_cast<size_t>(prop.persistingL2CacheMaxSize));
    gpuErrchk(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persistingBytes));
    gpuErrchk(cudaDeviceGetLimit(&persistingBytes, cudaLimitPersistingL2CacheSize));

    int gridSize, blockSize;
    gpuErrchk(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
                                                &gridSize,
                                                &blockSize,
                                                kernelPtr,
                                                allocateSharedMemory,
                                                0))

    std::cout << "Grid Size: " << gridSize << " - Block Size: " << blockSize << std::endl;
    unsigned* d_SinkStart;
    unsigned* d_NoSinkEdges;
    unsigned* d_SinkSources;
    u32x2* d_SinkEdges;
    u32x4* d_VirtualMeta;
    u32x2* d_Nonzeros;
    unsigned* d_RealPtrs;
    unsigned* d_Distances;
    u32x2* d_TopkQueue;
    unsigned* d_Frontier;
    unsigned* d_FrontierInitialSize;
    unsigned* d_FrontierNextSize;
    u64* d_DirtyVertices;
    u32x4* d_BigPushes;
    unsigned* d_BigPushCount;
    i32* d_VirtualMinKeys;
    i32* d_RealMinKeys;
    u32* d_ActiveCount;
    u32* d_FrontierCount;

    gpuErrchk(cudaMalloc(&d_SinkStart, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_NoSinkEdges, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_SinkSources, sizeof(unsigned) * std::max(noSinkEdges, 1u)))
    gpuErrchk(cudaMalloc(&d_SinkEdges, sizeof(u32x2) * std::max(noSinkEdges, 1u)))
    gpuErrchk(cudaMalloc(&d_VirtualMeta, sizeof(u32x4) * virtualN))
    gpuErrchk(cudaMalloc(&d_Nonzeros, sizeof(u32x2) * nnz))
    gpuErrchk(cudaMalloc(&d_RealPtrs, sizeof(unsigned) * (n + 1)))
    gpuErrchk(cudaMalloc(&d_TopkQueue, sizeof(u32x2) * BellmanFordKernels::TOPK_MAX_QUEUE_SIZE))
    gpuErrchk(cudaMemset(d_TopkQueue, 0xFF, sizeof(u32x2) * BellmanFordKernels::TOPK_MAX_QUEUE_SIZE)) // once: every solve leaves the queue empty
    gpuErrchk(cudaMalloc(&d_Frontier, sizeof(unsigned) * virtualN))
    gpuErrchk(cudaMalloc(&d_FrontierInitialSize, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_FrontierNextSize, sizeof(unsigned)))
    {
        char* pool;
        gpuErrchk(cudaMalloc(&pool, bitmapBytes + sizeof(unsigned) * n))
        d_DirtyVertices = reinterpret_cast<u64*>(pool);
        d_Distances = reinterpret_cast<unsigned*>(pool + bitmapBytes);
    }
    gpuErrchk(cudaMalloc(&d_BigPushes, sizeof(u32x4) * BellmanFordKernels::BIG_PUSH_CAPACITY))
    gpuErrchk(cudaMalloc(&d_BigPushCount, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_VirtualMinKeys, sizeof(i32) * virtualN))
    gpuErrchk(cudaMalloc(&d_RealMinKeys, sizeof(i32) * n))
    gpuErrchk(cudaMalloc(&d_ActiveCount, sizeof(u32)))
    gpuErrchk(cudaMalloc(&d_FrontierCount, sizeof(u32)))
    hub.virtualMinKeys = d_VirtualMinKeys;
    hub.realMinKeys = d_RealMinKeys;

    gpuErrchk(cudaMemcpy(d_SinkStart, &sinkStart, sizeof(unsigned), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_NoSinkEdges, &noSinkEdges, sizeof(unsigned), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_SinkSources, sinkSources.data(), sizeof(unsigned) * noSinkEdges, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_SinkEdges, sinkEdges.data(), sizeof(u32x2) * noSinkEdges, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualMeta, virtualMeta.data(), sizeof(u32x4) * virtualN, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_RealPtrs, realPtrs.data(), sizeof(unsigned) * (n + 1), cudaMemcpyHostToDevice))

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

    std::vector<unsigned> toHub;

    // launch
    auto solve = [&](unsigned source, bool report = false) -> double
    {
        hub.seed = toHub.empty() ? UNSIGNED_MAX : toHub[source];

        gpuErrchk(cudaMemset(d_Distances, 0xFF, sizeof(unsigned) * n))
        gpuErrchk(cudaMemset(d_Distances + source, 0, sizeof(unsigned)))


        std::vector<unsigned> initialFrontiers;
        for (unsigned vid = realPtrs[source]; vid < realPtrs[source + 1]; ++vid)
        {
            initialFrontiers.emplace_back(vid);
        }
        gpuErrchk(cudaMemcpy(d_Frontier, initialFrontiers.data(), sizeof(unsigned) * initialFrontiers.size(), cudaMemcpyHostToDevice))
        unsigned size = initialFrontiers.size();
        gpuErrchk(cudaMemcpy(d_FrontierInitialSize, &size, sizeof(unsigned), cudaMemcpyHostToDevice))
        gpuErrchk(cudaMemset(d_DirtyVertices, 0, sizeof(u64) * noWords))
        gpuErrchk(cudaMemset(d_BigPushCount, 0, sizeof(unsigned)))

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

        double start = omp_get_wtime();
        gpuErrchk(cudaLaunchKernelEx(
            &launchConfig,
            kernelPtr,
            d_SinkStart,
            d_NoSinkEdges,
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
        double time = omp_get_wtime() - start;

        // performance results
        auto performance = BellmanFordKernels::getPerformanceToHost(d_Performance);

        #ifdef PROFILING
        if (report)
        {
            unsigned totalFrontiers = 0;
            unsigned totalRealFrontiers = 0;
            unsigned long long totalRelax = 0;
            unsigned long long total = 0;
            for (unsigned i = 0; i < performance.noLevels; ++i)
            {
                total += (performance.levelTime[i + 1] - performance.levelTime[i]);
            }
            double mult = static_cast<double>(total) / (time * 1000);
            double totalLazy = 0;
            for (unsigned i = 0; i < performance.noLevels; ++i)
            {
                double lazyTook = static_cast<double>(performance.levelTime[i + 1] - performance.lazyCost[i + 1]) / mult;
                double took = static_cast<double>(performance.levelTime[i + 1] - performance.levelTime[i]) / mult;
                totalLazy += lazyTook;
                unsigned noFrontiers = performance.numFrontiers[i];
                unsigned noRealFrontiers = performance.numRealFrontiers[i];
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

        return time;
    };

    // hub setup
    if (nnz > 0 && boundBits >= BellmanFordKernels::MIN_BOUND_BITS)
    {
        std::vector<unsigned> samples(BellmanFordKernels::HUB_SAMPLES, 0);
        samples[0] = outHub;
        for (unsigned k = 1; k < BellmanFordKernels::HUB_SAMPLES; ++k)
        {
            u32 u;
            do
            {
                u = rand(0, n - 1, 42);
            } while (rowPtrs[u + 1] == rowPtrs[u]);
            samples[k] = u;
        }

        unsigned noCandidates = std::min(BellmanFordKernels::HUB_CANDIDATES, n);
        std::vector<unsigned> scores(noCandidates, 0);
        std::vector<unsigned> sampleDistances(noCandidates);
        for (unsigned sample: samples)
        {
            solve(sample);
            gpuErrchk(cudaMemcpy(sampleDistances.data(), d_Distances, sizeof(unsigned) * noCandidates, cudaMemcpyDeviceToHost))
            for (unsigned h = 0; h < noCandidates; ++h)
            {
                scores[h] += std::min(sampleDistances[h], BellmanFordKernels::HUB_SCORE_CAP);
            }
        }
        unsigned hubVertex = std::min_element(scores.begin(), scores.end()) - scores.begin();

        std::vector<unsigned> hubDistances(n);
        solve(hubVertex);
        gpuErrchk(cudaMemcpy(hubDistances.data(), d_Distances, sizeof(unsigned) * n, cudaMemcpyDeviceToHost))

        auto KEY = [&](const u32x2& edge) -> i32
        {
            unsigned hubDistance = hubDistances[edge.x];
            if (hubDistance == UNSIGNED_MAX) return BellmanFordKernels::NO_CUT;
            i64 key = (static_cast<i64>(edge.y) - hubDistance);
            if (key <= INT_MIN) return BellmanFordKernels::NO_CUT;
            if (key > INT_MAX) return INT_MAX;
            return static_cast<i32>(key);
        };

        #pragma omp parallel for num_threads(omp_get_max_threads()) schedule(static, 2048)
        for (unsigned u = 0; u < n; ++u)
        {
            unsigned degree = rowPtrs[u + 1] - rowPtrs[u];
            std::vector<std::pair<i32, u32x2>> keys;
            for (unsigned ptr = rowPtrs[u]; ptr < rowPtrs[u + 1]; ++ptr)
            {
                i32 key = KEY(edges[ptr]);
                keys.emplace_back(key, edges[ptr]);
            }
            std::stable_sort(keys.begin(), keys.end(), [](const auto& a, const auto& b)
            {
                return a.first > b.first;
            });
            for (unsigned i = 0; i < degree; ++i)
            {
                edges[rowPtrs[u] + i] = keys[i].second;
            }
            realMinKeys[u] = degree == 0 ? BellmanFordKernels::NO_CUT : keys[degree - 1].first;
        }

        #pragma omp parallel for num_threads(omp_get_max_threads()) schedule(static, 2048)
        for (unsigned vid = 0; vid < virtualN; ++vid)
        {
            i32 minKey = INT_MAX;
            for (unsigned i = virtualRowPtrs[vid]; i < virtualRowPtrs[vid + 1]; ++i)
            {
                minKey = std::min(minKey, KEY(edges[i]));
            }
            virtualMinKeys[vid] = minKey;
            virtualMeta[vid].w = static_cast<u32>(minKey);
        }

        std::vector<u32> bounds(nnz);
        bool overflow = false;
        #pragma omp parallel for num_threads(omp_get_max_threads()) schedule(static, 4096) reduction(|| : overflow)
        for (u64 i = 0; i < nnz; ++i)
        {
            unsigned hubDistance = hubDistances[edges[i].x];
            if (hubDistance != UNSIGNED_MAX && hubDistance > hub.noBound)
            {
                overflow = true;
            }
            bounds[i] = (hubDistance == UNSIGNED_MAX) ? hub.noBound : hubDistance;
        }
        if (overflow)
        {
            throw std::runtime_error("You need to quantize bounds to fit inside nonzeros for the given graph.");
        }

        uploadNonzeros(bounds);
        gpuErrchk(cudaMemcpy(d_VirtualMinKeys, virtualMinKeys.data(), sizeof(i32) * virtualN, cudaMemcpyHostToDevice))
        gpuErrchk(cudaMemcpy(d_VirtualMeta, virtualMeta.data(), sizeof(u32x4) * virtualN, cudaMemcpyHostToDevice))
        gpuErrchk(cudaMemcpy(d_RealMinKeys, realMinKeys.data(), sizeof(i32) * n, cudaMemcpyHostToDevice))
        hub.vertex = hubVertex;
        std::cout << "Hub: " << hubVertex << std::endl;

        #ifdef HEAVY_PREPROCESSING
        // d(v, hub)
        unsigned* d_HubRowPtrs;
        u32x2* d_HubEdges;
        unsigned* d_ToHub;
        unsigned* d_ToHubChanged;
        gpuErrchk(cudaMalloc(&d_HubRowPtrs, sizeof(unsigned) * (n + 1)))
        gpuErrchk(cudaMalloc(&d_HubEdges, sizeof(u32x2) * nnz))
        gpuErrchk(cudaMalloc(&d_ToHub, sizeof(unsigned) * n))
        gpuErrchk(cudaMalloc(&d_ToHubChanged, sizeof(unsigned) * 3))
        gpuErrchk(cudaMemcpy(d_HubRowPtrs, rowPtrs.data(), sizeof(unsigned) * (n + 1), cudaMemcpyHostToDevice))
        gpuErrchk(cudaMemcpy(d_HubEdges, edges.data(), sizeof(u32x2) * nnz, cudaMemcpyHostToDevice))
        gpuErrchk(cudaMemset(d_ToHub, 0xFF, sizeof(unsigned) * n))
        gpuErrchk(cudaMemset(d_ToHub + hubVertex, 0, sizeof(unsigned)))
        gpuErrchk(cudaMemset(d_ToHubChanged, 0, sizeof(unsigned) * 3))

        int toHubBlockSize = 256;
        int toHubBlocksPerSM = 0;
        gpuErrchk(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&toHubBlocksPerSM, BellmanFordKernels::allToHub, toHubBlockSize, 0))
        int toHubGridSize = toHubBlocksPerSM * prop.multiProcessorCount;
        void* toHubArgs[] = {&n, &d_HubRowPtrs, &d_HubEdges, &d_ToHub, &d_ToHubChanged};
        gpuErrchk(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(BellmanFordKernels::allToHub), toHubGridSize, toHubBlockSize, toHubArgs, 0, 0))
        gpuErrchk(cudaPeekAtLastError())
        gpuErrchk(cudaDeviceSynchronize())

        toHub.resize(n);
        gpuErrchk(cudaMemcpy(toHub.data(), d_ToHub, sizeof(unsigned) * n, cudaMemcpyDeviceToHost))
        gpuErrchk(cudaFree(d_HubRowPtrs))
        gpuErrchk(cudaFree(d_HubEdges))
        gpuErrchk(cudaFree(d_ToHub))
        gpuErrchk(cudaFree(d_ToHubChanged))
        #endif
    }
    // hub setup

    for (const auto& source: sources)
    {
        ShortestPathResult result;
        result.distances = new unsigned[n];
        result.time = solve(source, true);
        gpuErrchk(cudaMemcpy(result.distances, d_Distances, sizeof(unsigned) * n, cudaMemcpyDeviceToHost))
        results.emplace_back(result);
    }
    // launch

    gpuErrchk(cudaCtxResetPersistingL2Cache());
    gpuErrchk(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));

    gpuErrchk(cudaFree(d_SinkStart))
    gpuErrchk(cudaFree(d_NoSinkEdges))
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

    return results;
}

ShortestPathResult BellmanFord::bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingV2SwitchingPersisting(unsigned source)
{
    int device = 0;
    gpuErrchk(cudaSetDevice(device))
    cudaDeviceProp prop;

    gpuErrchk(cudaGetDevice(&device))
    gpuErrchk(cudaGetDeviceProperties(&prop, device))

    std::cout << "Max L2 cache size for persisting access (MB): " << prop.persistingL2CacheMaxSize / (1024 * 1024) << std::endl;

    unsigned n = csr->getN();
    unsigned nnz = csr->getNNZ();

    unsigned virtualN = csr->getVirtualN();
    unsigned* virtualRowPtrs = csr->getVirtualRowPtrs();
    unsigned* virtualToReal = csr->getVirtualToReal();
    unsigned* realPtrs = csr->getRealPtrs();

    CSR<unsigned>* csc = csr->getCSC();
    unsigned* cscColPtrs = csc->getRowPtrs();

    u32x2* nonzeros = new u32x2[nnz];
    u32x2* cscNonzeros = new u32x2[nnz];
    for (unsigned i = 0; i < nnz; ++i)
    {
        nonzeros[i].x = csr->getCols()[i];
        nonzeros[i].y = csr->getVals()[i];

        cscNonzeros[i].x = csc->getCols()[i];
        cscNonzeros[i].y = csc->getVals()[i];
    }
    
    ShortestPathResult result;
    result.distances = new unsigned[n];
    std::fill(result.distances, result.distances + n, UNSIGNED_MAX);
    result.distances[source] = 0;

    auto kernelPtr = BellmanFordKernels::psteppingV2Switching;

    auto allocateSharedMemory = [](int blockSize) -> size_t
    {
        return 0;
    };

    gpuErrchk(cudaFuncSetAttribute(
        kernelPtr,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        0))

    unsigned long persistingBytes = std::min(static_cast<unsigned long>(PERSISTENT_CACHE_SIZE) * 1024 * 1024, static_cast<unsigned long>(prop.persistingL2CacheMaxSize));
    gpuErrchk(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persistingBytes));
    gpuErrchk(cudaDeviceGetLimit(&persistingBytes, cudaLimitPersistingL2CacheSize));
    unsigned noVerticesPersisting = static_cast<unsigned>(std::min(static_cast<unsigned long>(n), persistingBytes / sizeof(unsigned)));

    int gridSize, blockSize;
    gpuErrchk(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
                                                &gridSize,
                                                &blockSize,
                                                kernelPtr,
                                                allocateSharedMemory,
                                                0))

    unsigned* d_N;
    unsigned* d_VirtualRowPtrs;
    u32x2* d_Nonzeros;
    unsigned* d_VirtualToReal;
    unsigned* d_RealPtrs;
    unsigned* d_CSCColPtrs;
    u32x2* d_CSCNonzeros;
    unsigned* d_Distances;
    unsigned* d_DistancesNext;
    u32x2* d_TopkQueue;
    unsigned* d_Frontier;
    unsigned* d_FrontierInitialSize;
    unsigned* d_FrontierNextSize;
    unsigned* d_Delta;
    unsigned* d_NoSettled;
    unsigned* d_PullCont;

    gpuErrchk(cudaMalloc(&d_N, sizeof(unsigned)))    
    gpuErrchk(cudaMalloc(&d_VirtualRowPtrs, sizeof(unsigned) * (virtualN + 1)))
    gpuErrchk(cudaMalloc(&d_Nonzeros, sizeof(u32x2) * nnz))
    gpuErrchk(cudaMalloc(&d_VirtualToReal, sizeof(unsigned) * virtualN))
    gpuErrchk(cudaMalloc(&d_RealPtrs, sizeof(unsigned) * (n + 1)))
    gpuErrchk(cudaMalloc(&d_CSCColPtrs, sizeof(unsigned) * (n + 1)))
    gpuErrchk(cudaMalloc(&d_CSCNonzeros, sizeof(u32x2) * nnz))
    gpuErrchk(cudaMalloc(&d_Distances, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_DistancesNext, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_TopkQueue, sizeof(u32x2) * MAX_QUEUE_SIZE))
    gpuErrchk(cudaMalloc(&d_Frontier, sizeof(unsigned) * std::max(virtualN, n)))
    gpuErrchk(cudaMalloc(&d_FrontierInitialSize, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_FrontierNextSize, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_Delta, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_NoSettled, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_PullCont, sizeof(unsigned)))

    gpuErrchk(cudaMemcpy(d_N, &n, sizeof(unsigned), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualRowPtrs, virtualRowPtrs, sizeof(unsigned) * (virtualN + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Nonzeros, nonzeros, sizeof(u32x2) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualToReal, virtualToReal, sizeof(unsigned) * virtualN, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_RealPtrs, realPtrs, sizeof(unsigned) * (n + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_CSCColPtrs, cscColPtrs, sizeof(unsigned) * (n + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_CSCNonzeros, cscNonzeros, sizeof(u32x2) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Distances, result.distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_DistancesNext, result.distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))

    gpuErrchk(cudaMemset(d_PullCont, 0, sizeof(unsigned)))

    u32x2* topkQueue = new u32x2[MAX_QUEUE_SIZE];
    u32x2 reset = {UNSIGNED_MAX, UNSIGNED_MAX};
    std::fill(topkQueue, topkQueue + MAX_QUEUE_SIZE, reset);
    gpuErrchk(cudaMemcpy(d_TopkQueue, topkQueue, sizeof(u32x2) * MAX_QUEUE_SIZE, cudaMemcpyHostToDevice))
    delete[] topkQueue;

    std::vector<unsigned> initialFrontiers;
    for (unsigned vid = realPtrs[source]; vid < realPtrs[source + 1]; ++vid)
    {
        initialFrontiers.emplace_back(vid);
    }
    gpuErrchk(cudaMemcpy(d_Frontier, initialFrontiers.data(), sizeof(unsigned) * initialFrontiers.size(), cudaMemcpyHostToDevice))
    unsigned size = initialFrontiers.size();
    gpuErrchk(cudaMemcpy(d_FrontierInitialSize, &size, sizeof(unsigned), cudaMemcpyHostToDevice))

    // performance allocation
    auto d_Performance = BellmanFordKernels::allocatePerformanceDevice(n);
    // performance allocation

    // launch
    void* base = d_DistancesNext + n - noVerticesPersisting;
    u64 persistingWindowBytes = sizeof(unsigned) * noVerticesPersisting;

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

    double start = omp_get_wtime();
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

    gpuErrchk(cudaMemcpy(result.distances, d_Distances, sizeof(unsigned) * n, cudaMemcpyDeviceToHost))

    // performance results
    auto performance = BellmanFordKernels::getPerformanceToHost(d_Performance);

    #ifdef PROFILING
    unsigned totalFrontiers = 0;
    unsigned totalRealFrontiers = 0;
    unsigned long long totalRelax = 0;
    unsigned long long total = 0;
    for (unsigned i = 0; i < performance.noLevels; ++i)
    {
        total += (performance.levelTime[i + 1] - performance.levelTime[i]);
    }
    double mult = static_cast<double>(total) / (result.time * 1000);
    double totalLazy = 0;
    for (unsigned i = 0; i < performance.noLevels; ++i)
    {
        double lazyTook = static_cast<double>(performance.levelTime[i + 1] - performance.lazyCost[i + 1]) / mult;
        double took = static_cast<double>(performance.levelTime[i + 1] - performance.levelTime[i]) / mult;
        totalLazy += lazyTook;
        unsigned noFrontiers = performance.numFrontiers[i];
        unsigned noRealFrontiers = performance.numRealFrontiers[i];
        unsigned config = performance.config[i];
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

ShortestPathResult BellmanFord::bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingV2ParentPersisting(unsigned source)
{
    int device = 0;
    gpuErrchk(cudaSetDevice(device))
    cudaDeviceProp prop;

    gpuErrchk(cudaGetDevice(&device))
    gpuErrchk(cudaGetDeviceProperties(&prop, device))

    std::cout << "Max L2 cache size for persisting access (MB): " << prop.persistingL2CacheMaxSize / (1024 * 1024) << std::endl;

    unsigned n = csr->getN();
    unsigned nnz = csr->getNNZ();

    unsigned virtualN = csr->getVirtualN();
    unsigned* virtualRowPtrs = csr->getVirtualRowPtrs();
    unsigned* virtualToReal = csr->getVirtualToReal();
    unsigned* realPtrs = csr->getRealPtrs();

    u32x2* nonzeros = new u32x2[nnz];
    for (unsigned i = 0; i < nnz; ++i)
    {
        nonzeros[i].x = csr->getCols()[i];
        nonzeros[i].y = csr->getVals()[i];
    }
    
    ShortestPathResult result;
    result.distances = new unsigned[n];
    std::fill(result.distances, result.distances + n, UNSIGNED_MAX);
    result.distances[source] = 0;

    auto kernelPtr = BellmanFordKernels::psteppingV2Parent;

    auto allocateSharedMemory = [](int blockSize) -> size_t
    {
        return 0;
    };

    gpuErrchk(cudaFuncSetAttribute(
        kernelPtr,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        0))

    unsigned long persistingBytes = std::min(static_cast<unsigned long>(PERSISTENT_CACHE_SIZE) * 1024 * 1024, static_cast<unsigned long>(prop.persistingL2CacheMaxSize));
    gpuErrchk(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persistingBytes));
    gpuErrchk(cudaDeviceGetLimit(&persistingBytes, cudaLimitPersistingL2CacheSize));
    unsigned noVerticesPersisting = static_cast<unsigned>(std::min(static_cast<unsigned long>(n), persistingBytes / sizeof(unsigned)));

    int gridSize, blockSize;
    gpuErrchk(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
                                                &gridSize,
                                                &blockSize,
                                                kernelPtr,
                                                allocateSharedMemory,
                                                0))

    unsigned* d_N;
    unsigned* d_VirtualRowPtrs;
    u32x2* d_Nonzeros;
    unsigned* d_VirtualToReal;
    unsigned* d_RealPtrs;
    unsigned* d_Distances;
    unsigned* d_DistancesNext;
    u32x2* d_TopkQueue;
    unsigned* d_Frontier;
    unsigned* d_FrontierInitialSize;
    unsigned* d_FrontierNextSize;
    unsigned* d_Parents;

    unsigned* parents = new unsigned[n];
    std::fill(parents, parents + n, UNSIGNED_MAX);

    gpuErrchk(cudaMalloc(&d_N, sizeof(unsigned)))    
    gpuErrchk(cudaMalloc(&d_VirtualRowPtrs, sizeof(unsigned) * (virtualN + 1)))
    gpuErrchk(cudaMalloc(&d_Nonzeros, sizeof(u32x2) * nnz))
    gpuErrchk(cudaMalloc(&d_VirtualToReal, sizeof(unsigned) * virtualN))
    gpuErrchk(cudaMalloc(&d_RealPtrs, sizeof(unsigned) * (n + 1)))
    gpuErrchk(cudaMalloc(&d_Distances, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_DistancesNext, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_TopkQueue, sizeof(u32x2) * MAX_QUEUE_SIZE))
    gpuErrchk(cudaMalloc(&d_Frontier, sizeof(unsigned) * std::max(virtualN, n)))
    gpuErrchk(cudaMalloc(&d_FrontierInitialSize, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_FrontierNextSize, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_Parents, sizeof(unsigned) * n))

    gpuErrchk(cudaMemcpy(d_N, &n, sizeof(unsigned), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualRowPtrs, virtualRowPtrs, sizeof(unsigned) * (virtualN + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Nonzeros, nonzeros, sizeof(u32x2) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualToReal, virtualToReal, sizeof(unsigned) * virtualN, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_RealPtrs, realPtrs, sizeof(unsigned) * (n + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Distances, result.distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_DistancesNext, result.distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Parents, parents, sizeof(unsigned) * n, cudaMemcpyHostToDevice))
    delete[] parents;

    u32x2* topkQueue = new u32x2[MAX_QUEUE_SIZE];
    u32x2 reset = {UNSIGNED_MAX, UNSIGNED_MAX};
    std::fill(topkQueue, topkQueue + MAX_QUEUE_SIZE, reset);
    gpuErrchk(cudaMemcpy(d_TopkQueue, topkQueue, sizeof(u32x2) * MAX_QUEUE_SIZE, cudaMemcpyHostToDevice))
    delete[] topkQueue;

    std::vector<unsigned> initialFrontiers;
    for (unsigned vid = realPtrs[source]; vid < realPtrs[source + 1]; ++vid)
    {
        initialFrontiers.emplace_back(vid);
    }
    gpuErrchk(cudaMemcpy(d_Frontier, initialFrontiers.data(), sizeof(unsigned) * initialFrontiers.size(), cudaMemcpyHostToDevice))
    unsigned size = initialFrontiers.size();
    gpuErrchk(cudaMemcpy(d_FrontierInitialSize, &size, sizeof(unsigned), cudaMemcpyHostToDevice))

    // performance allocation
    auto d_Performance = BellmanFordKernels::allocatePerformanceDevice(n);
    // performance allocation

    // launch
    void* base = d_DistancesNext + n - noVerticesPersisting;
    u64 persistingWindowBytes = sizeof(unsigned) * noVerticesPersisting;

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

    double start = omp_get_wtime();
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

    gpuErrchk(cudaMemcpy(result.distances, d_Distances, sizeof(unsigned) * n, cudaMemcpyDeviceToHost))

    // performance results
    auto performance = BellmanFordKernels::getPerformanceToHost(d_Performance);

    #ifdef PROFILING
    unsigned totalFrontiers = 0;
    unsigned totalRealFrontiers = 0;
    unsigned long long totalRelax = 0;
    unsigned long long total = 0;
    for (unsigned i = 0; i < performance.noLevels; ++i)
    {
        total += (performance.levelTime[i + 1] - performance.levelTime[i]);
    }
    double mult = static_cast<double>(total) / (result.time * 1000);
    double totalLazy = 0;
    for (unsigned i = 0; i < performance.noLevels; ++i)
    {
        double lazyTook = static_cast<double>(performance.levelTime[i + 1] - performance.lazyCost[i + 1]) / mult;
        double took = static_cast<double>(performance.levelTime[i + 1] - performance.levelTime[i]) / mult;
        totalLazy += lazyTook;
        unsigned noFrontiers = performance.numFrontiers[i];
        unsigned noRealFrontiers = performance.numRealFrontiers[i];
        unsigned config = performance.config[i];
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

ShortestPathResult BellmanFord::bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingV2QueueSizeAdjustmentPersisting(unsigned source)
{
    int device = 0;
    gpuErrchk(cudaSetDevice(device))
    cudaDeviceProp prop;

    gpuErrchk(cudaGetDevice(&device))
    gpuErrchk(cudaGetDeviceProperties(&prop, device))

    std::cout << "Max L2 cache size for persisting access (MB): " << prop.persistingL2CacheMaxSize / (1024 * 1024) << std::endl;

    unsigned n = csr->getN();
    unsigned virtualN = csr->getVirtualN();
    unsigned nnz = csr->getNNZ();
    unsigned* virtualRowPtrs = csr->getVirtualRowPtrs();
    unsigned* virtualToReal = csr->getVirtualToReal();
    unsigned* realPtrs = csr->getRealPtrs();
    unsigned* cols = csr->getCols();
    unsigned* vals = reinterpret_cast<unsigned*>(csr->getVals());

    u32x2* nonzeros = new u32x2[nnz];
    for (unsigned i = 0; i < nnz; ++i)
    {
        nonzeros[i].x = cols[i];
        nonzeros[i].y = vals[i];
    }

    ShortestPathResult result;
    result.distances = new unsigned[n];
    std::fill(result.distances, result.distances + n, UNSIGNED_MAX);
    result.distances[source] = 0;

    auto kernelPtr = BellmanFordKernels::psteppingV2QueueSizeAdjustment;

    auto allocateSharedMemory = [](int blockSize) -> size_t
    {
        return 0;
    };

    gpuErrchk(cudaFuncSetAttribute(
        kernelPtr,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        0))

    unsigned long persistingBytes = std::min(static_cast<unsigned long>(PERSISTENT_CACHE_SIZE) * 1024 * 1024, static_cast<unsigned long>(prop.persistingL2CacheMaxSize));
    gpuErrchk(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persistingBytes));
    gpuErrchk(cudaDeviceGetLimit(&persistingBytes, cudaLimitPersistingL2CacheSize));
    unsigned noVerticesPersisting = static_cast<unsigned>(std::min(static_cast<unsigned long>(n), persistingBytes / sizeof(unsigned)));

    int gridSize, blockSize;
    gpuErrchk(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
                                                &gridSize,
                                                &blockSize,
                                                kernelPtr,
                                                allocateSharedMemory,
                                                0))

    unsigned* d_N;
    unsigned* d_VirtualRowPtrs;
    u32x2* d_Nonzeros;
    unsigned* d_VirtualToReal;
    unsigned* d_RealPtrs;
    unsigned* d_Distances;
    unsigned* d_DistancesNext;
    u32x2* d_TopkQueue;
    unsigned* d_Frontier;
    unsigned* d_FrontierInitialSize;
    unsigned* d_FrontierNextSize;
    unsigned* d_ActiveSize;

    gpuErrchk(cudaMalloc(&d_N, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_VirtualRowPtrs, sizeof(unsigned) * (virtualN + 1)))
    gpuErrchk(cudaMalloc(&d_Nonzeros, sizeof(u32x2) * nnz))
    gpuErrchk(cudaMalloc(&d_VirtualToReal, sizeof(unsigned) * virtualN))
    gpuErrchk(cudaMalloc(&d_RealPtrs, sizeof(unsigned) * (n + 1)))
    gpuErrchk(cudaMalloc(&d_Distances, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_DistancesNext, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_TopkQueue, sizeof(u32x2) * ALLOCATION_SIZE))
    gpuErrchk(cudaMalloc(&d_Frontier, sizeof(unsigned) * virtualN))
    gpuErrchk(cudaMalloc(&d_FrontierInitialSize, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_FrontierNextSize, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_ActiveSize, sizeof(unsigned)))

    gpuErrchk(cudaMemcpy(d_N, &n, sizeof(unsigned), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualRowPtrs, virtualRowPtrs, sizeof(unsigned) * (virtualN + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Nonzeros, nonzeros, sizeof(u32x2) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualToReal, virtualToReal, sizeof(unsigned) * virtualN, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_RealPtrs, realPtrs, sizeof(unsigned) * (n + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Distances, result.distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_DistancesNext, result.distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))

    u32x2* topkQueue = new u32x2[ALLOCATION_SIZE];
    u32x2 reset = {UNSIGNED_MAX, UNSIGNED_MAX};
    std::fill(topkQueue, topkQueue + ALLOCATION_SIZE, reset);
    gpuErrchk(cudaMemcpy(d_TopkQueue, topkQueue, sizeof(u32x2) * ALLOCATION_SIZE, cudaMemcpyHostToDevice))
    delete[] topkQueue;

    std::vector<unsigned> initialFrontiers;
    for (unsigned vid = realPtrs[source]; vid < realPtrs[source + 1]; ++vid)
    {
        initialFrontiers.emplace_back(vid);
    }
    gpuErrchk(cudaMemcpy(d_Frontier, initialFrontiers.data(), sizeof(unsigned) * initialFrontiers.size(), cudaMemcpyHostToDevice))
    unsigned size = initialFrontiers.size();
    gpuErrchk(cudaMemcpy(d_FrontierInitialSize, &size, sizeof(unsigned), cudaMemcpyHostToDevice))

    // performance allocation
    auto d_Performance = BellmanFordKernels::allocatePerformanceDevice(n);
    // performance allocation

    // launch
    void* base = d_DistancesNext + n - noVerticesPersisting;
    u64 persistingWindowBytes = sizeof(unsigned) * noVerticesPersisting;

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

    double start = omp_get_wtime();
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

    gpuErrchk(cudaMemcpy(result.distances, d_Distances, sizeof(unsigned) * n, cudaMemcpyDeviceToHost))

    // performance results
    auto performance = BellmanFordKernels::getPerformanceToHost(d_Performance);

    #ifdef PROFILING
    unsigned totalFrontiers = 0;
    unsigned totalRealFrontiers = 0;
    unsigned long long totalRelax = 0;
    unsigned long long total = 0;
    for (unsigned i = 0; i < performance.noLevels; ++i)
    {
        total += (performance.levelTime[i + 1] - performance.levelTime[i]);
    }
    double mult = static_cast<double>(total) / (result.time * 1000);
    double totalLazy = 0;
    for (unsigned i = 0; i < performance.noLevels; ++i)
    {
        double lazyTook = static_cast<double>(performance.levelTime[i + 1] - performance.lazyCost[i + 1]) / mult;
        double took = static_cast<double>(performance.levelTime[i + 1] - performance.levelTime[i]) / mult;
        totalLazy += lazyTook;
        unsigned noFrontiers = performance.numFrontiers[i];
        unsigned noRealFrontiers = performance.numRealFrontiers[i];
        unsigned config = performance.config[i];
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

ShortestPathResult BellmanFord::bellmanFordIntFilteredLazyVirtualNotCoherent(unsigned source)
{
    int device = 0;
    gpuErrchk(cudaSetDevice(device))

    unsigned n = csr->getN();
    unsigned virtualN = csr->getVirtualN();
    unsigned nnz = csr->getNNZ();
    unsigned* virtualRowPtrs = csr->getVirtualRowPtrs();
    unsigned* virtualToReal = csr->getVirtualToReal();
    unsigned* realPtrs = csr->getRealPtrs();
    unsigned* cols = csr->getCols();
    unsigned* vals = reinterpret_cast<unsigned*>(csr->getVals());

    u32x2* nonzeros = new u32x2[nnz];
    for (unsigned i = 0; i < nnz; ++i)
    {
        nonzeros[i].x = cols[i];
        nonzeros[i].y = vals[i];
    }

    ShortestPathResult result;
    result.distances = new unsigned[n];
    std::fill(result.distances, result.distances + n, UNSIGNED_MAX);
    result.distances[source] = 0;

    auto kernelPtr = BellmanFordKernels::integerBellmanFordFilteredLazyVirtualNotCoherent;

    auto allocateSharedMemory = [](int blockSize) -> size_t
    {
        return 0;
    };

    gpuErrchk(cudaFuncSetAttribute(
        kernelPtr,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        0))

    int gridSize, blockSize;
    gpuErrchk(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
                                                &gridSize,
                                                &blockSize,
                                                kernelPtr,
                                                allocateSharedMemory,
                                                0))

    unsigned* d_N;
    unsigned* d_VirtualRowPtrs;
    u32x2* d_Nonzeros;
    unsigned* d_VirtualToReal;
    unsigned* d_RealPtrs;
    unsigned* d_Distances;
    unsigned* d_DistancesNext;
    unsigned* d_Frontier;
    unsigned* d_FrontierInitialSize;
    unsigned* d_FrontierNextSize;

    gpuErrchk(cudaMalloc(&d_N, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_VirtualRowPtrs, sizeof(unsigned) * (virtualN + 1)))
    gpuErrchk(cudaMalloc(&d_Nonzeros, sizeof(u32x2) * nnz))
    gpuErrchk(cudaMalloc(&d_VirtualToReal, sizeof(unsigned) * virtualN))
    gpuErrchk(cudaMalloc(&d_RealPtrs, sizeof(unsigned) * (n + 1)))
    gpuErrchk(cudaMalloc(&d_Distances, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_DistancesNext, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_Frontier, sizeof(unsigned) * virtualN))
    gpuErrchk(cudaMalloc(&d_FrontierInitialSize, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_FrontierNextSize, sizeof(unsigned)))

    gpuErrchk(cudaMemcpy(d_N, &n, sizeof(unsigned), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualRowPtrs, virtualRowPtrs, sizeof(unsigned) * (virtualN + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Nonzeros, nonzeros, sizeof(u32x2) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualToReal, virtualToReal, sizeof(unsigned) * virtualN, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_RealPtrs, realPtrs, sizeof(unsigned) * (n + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Distances, result.distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_DistancesNext, result.distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))

    std::vector<unsigned> initialFrontiers;
    for (unsigned vid = realPtrs[source]; vid < realPtrs[source + 1]; ++vid)
    {
        initialFrontiers.emplace_back(vid);
    }
    gpuErrchk(cudaMemcpy(d_Frontier, initialFrontiers.data(), sizeof(unsigned) * initialFrontiers.size(), cudaMemcpyHostToDevice))
    unsigned size = initialFrontiers.size();
    gpuErrchk(cudaMemcpy(d_FrontierInitialSize, &size, sizeof(unsigned), cudaMemcpyHostToDevice))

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

    double start = omp_get_wtime();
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

    gpuErrchk(cudaMemcpy(result.distances, d_Distances, sizeof(unsigned) * n, cudaMemcpyDeviceToHost))

    // performance results
    auto performance = BellmanFordKernels::getPerformanceToHost(d_Performance);

    #ifdef PROFILING
    unsigned totalFrontiers = 0;
    unsigned long long totalRelax = 0;
    unsigned long long total = 0;
    for (unsigned i = 0; i < performance.noLevels; ++i)
    {
        total += (performance.levelTime[i + 1] - performance.levelTime[i]);
    }
    double mult = static_cast<double>(total) / (result.time * 1000);
    double totalLazy = 0;
    for (unsigned i = 0; i < performance.noLevels; ++i)
    {
        double lazyTook = static_cast<double>(performance.levelTime[i + 1] - performance.lazyCost[i + 1]) / mult;
        double took = static_cast<double>(performance.levelTime[i + 1] - performance.levelTime[i]) / mult;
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

ShortestPathResult BellmanFord::bellmanFordIntFilteredLazyVirtualHybridCoherent(unsigned source)
{
    int device = 0;
    gpuErrchk(cudaSetDevice(device))

    unsigned n = csr->getN();
    unsigned virtualN = csr->getVirtualN();
    unsigned nnz = csr->getNNZ();
    unsigned* virtualRowPtrs = csr->getVirtualRowPtrs();
    unsigned* virtualToReal = csr->getVirtualToReal();
    unsigned* realPtrs = csr->getRealPtrs();
    unsigned* cols = csr->getCols();
    unsigned* vals = reinterpret_cast<unsigned*>(csr->getVals());

    u32x2* nonzeros = new u32x2[nnz];
    for (unsigned i = 0; i < nnz; ++i)
    {
        nonzeros[i].x = cols[i];
        nonzeros[i].y = vals[i];
    }

    ShortestPathResult result;
    result.distances = new unsigned[n];
    std::fill(result.distances, result.distances + n, UNSIGNED_MAX);
    result.distances[source] = 0;

    auto kernelPtr = BellmanFordKernels::integerBellmanFordFilteredLazyVirtualHybridCoherent;

    auto allocateSharedMemory = [](int blockSize) -> size_t
    {
        return 0;
    };

    gpuErrchk(cudaFuncSetAttribute(
        kernelPtr,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        0))

    int gridSize, blockSize;
    gpuErrchk(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
                                                &gridSize,
                                                &blockSize,
                                                kernelPtr,
                                                allocateSharedMemory,
                                                0))

    unsigned* d_N;
    unsigned* d_VirtualRowPtrs;
    u32x2* d_Nonzeros;
    unsigned* d_VirtualToReal;
    unsigned* d_RealPtrs;
    unsigned* d_Distances;
    unsigned* d_DistancesNext;
    unsigned* d_FrontierCoherent;
    unsigned* d_FrontierNotCoherent;
    unsigned* d_FrontierInitialCoherentSize;
    unsigned* d_FrontierInitialNotCoherentSize;
    unsigned* d_FrontierNextCoherentSize;
    unsigned* d_FrontierNextNotCoherentSize;

    gpuErrchk(cudaMalloc(&d_N, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_VirtualRowPtrs, sizeof(unsigned) * (virtualN + 1)))
    gpuErrchk(cudaMalloc(&d_Nonzeros, sizeof(u32x2) * nnz))
    gpuErrchk(cudaMalloc(&d_VirtualToReal, sizeof(unsigned) * virtualN))
    gpuErrchk(cudaMalloc(&d_RealPtrs, sizeof(unsigned) * (n + 1)))
    gpuErrchk(cudaMalloc(&d_Distances, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_DistancesNext, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_FrontierCoherent, sizeof(unsigned) * virtualN))
    gpuErrchk(cudaMalloc(&d_FrontierNotCoherent, sizeof(unsigned) * virtualN))
    gpuErrchk(cudaMalloc(&d_FrontierInitialCoherentSize, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_FrontierInitialNotCoherentSize, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_FrontierNextCoherentSize, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_FrontierNextNotCoherentSize, sizeof(unsigned)))

    gpuErrchk(cudaMemcpy(d_N, &n, sizeof(unsigned), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualRowPtrs, virtualRowPtrs, sizeof(unsigned) * (virtualN + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Nonzeros, nonzeros, sizeof(u32x2) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualToReal, virtualToReal, sizeof(unsigned) * virtualN, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_RealPtrs, realPtrs, sizeof(unsigned) * (n + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Distances, result.distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_DistancesNext, result.distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))

    unsigned startPtr = realPtrs[source];
    unsigned endPtr = realPtrs[source + 1];
    u8 sourceCoherent = (startPtr >> 31);
    startPtr &= (0x7FFFFFFF);
    endPtr &= (0x7FFFFFFF);
    if (sourceCoherent)
    {
        std::vector<unsigned> initialFrontiers;
        for (unsigned vid = startPtr; vid < endPtr; ++vid)
        {
            initialFrontiers.emplace_back(vid);
        }
        gpuErrchk(cudaMemcpy(d_FrontierCoherent, initialFrontiers.data(), sizeof(unsigned) * initialFrontiers.size(), cudaMemcpyHostToDevice))
        unsigned size = initialFrontiers.size();
        gpuErrchk(cudaMemcpy(d_FrontierInitialCoherentSize, &size, sizeof(unsigned), cudaMemcpyHostToDevice))

        gpuErrchk(cudaMemset(d_FrontierNotCoherent, 0, sizeof(unsigned) * virtualN))
        gpuErrchk(cudaMemset(d_FrontierInitialNotCoherentSize, 0, sizeof(unsigned)))
    }
    else
    {
        std::vector<unsigned> initialFrontiers;
        for (unsigned vid = startPtr; vid < endPtr; ++vid)
        {
            initialFrontiers.emplace_back(vid);
        }
        gpuErrchk(cudaMemcpy(d_FrontierNotCoherent, initialFrontiers.data(), sizeof(unsigned) * initialFrontiers.size(), cudaMemcpyHostToDevice))
        unsigned size = initialFrontiers.size();
        gpuErrchk(cudaMemcpy(d_FrontierInitialNotCoherentSize, &size, sizeof(unsigned), cudaMemcpyHostToDevice))

        gpuErrchk(cudaMemset(d_FrontierCoherent, 0, sizeof(unsigned) * virtualN))
        gpuErrchk(cudaMemset(d_FrontierInitialCoherentSize, 0, sizeof(unsigned)))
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

    double start = omp_get_wtime();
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

    gpuErrchk(cudaMemcpy(result.distances, d_Distances, sizeof(unsigned) * n, cudaMemcpyDeviceToHost))

    // performance results
    auto performance = BellmanFordKernels::getPerformanceToHost(d_Performance);

    #ifdef PROFILING
    unsigned totalFrontiers = 0;
    unsigned long long totalRelax = 0;
    unsigned long long total = 0;
    for (unsigned i = 0; i < performance.noLevels; ++i)
    {
        total += (performance.levelTime[i + 1] - performance.levelTime[i]);
    }
    double mult = static_cast<double>(total) / (result.time * 1000);
    double totalLazy = 0;
    for (unsigned i = 0; i < performance.noLevels; ++i)
    {
        double lazyTook = static_cast<double>(performance.levelTime[i + 1] - performance.lazyCost[i + 1]) / mult;
        double took = static_cast<double>(performance.levelTime[i + 1] - performance.levelTime[i]) / mult;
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
