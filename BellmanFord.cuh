#pragma once

#include <array>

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
    ShortestPathResult bellmanFordIntFilteredLazyVirtualFullCoherentLandmark(unsigned source, unsigned* vertices, unsigned k);
    unsigned* bellmanFordIntFilteredLazyVirtualFullCoherentAPSPSubgraph(unsigned* vertices, unsigned k);

    ShortestPathResult bellmanFordIntFilteredLazyVirtualFullCoherentSkipperPersisting(unsigned source);

    ShortestPathResult bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingPersisting(unsigned source);
    ShortestPathResult bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingChainedPersisting(unsigned source);
    ShortestPathResult bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingV2Persisting(unsigned source);
    ShortestPathResult bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingV2IndegreeAtomicPersisting(unsigned source);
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

    u64 persistingBytes = std::min(static_cast<u64>(28) * 1024 * 1024, static_cast<u64>(prop.persistingL2CacheMaxSize));
    gpuErrchk(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persistingBytes));
    gpuErrchk(cudaDeviceGetLimit(&persistingBytes, cudaLimitPersistingL2CacheSize));
    unsigned noVerticesPersisting = std::min(static_cast<u64>(n), persistingBytes / sizeof(unsigned));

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

    u64 persistingBytes = std::min(static_cast<u64>(28) * 1024 * 1024, static_cast<u64>(prop.persistingL2CacheMaxSize));
    gpuErrchk(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persistingBytes));
    gpuErrchk(cudaDeviceGetLimit(&persistingBytes, cudaLimitPersistingL2CacheSize));
    unsigned noVerticesPersisting = std::min(static_cast<u64>(n), persistingBytes / sizeof(unsigned));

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

    unsigned noWords = std::ceil(static_cast<double>(n) / 32);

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

    u64 persistingBytes = std::min(static_cast<u64>(28) * 1024 * 1024, static_cast<u64>(prop.persistingL2CacheMaxSize));
    gpuErrchk(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persistingBytes));
    gpuErrchk(cudaDeviceGetLimit(&persistingBytes, cudaLimitPersistingL2CacheSize));
    unsigned noVerticesPersisting = std::min(static_cast<u64>(n), persistingBytes / sizeof(unsigned));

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

    unsigned noWords = std::ceil(static_cast<double>(n) / 32);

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

    u64 persistingBytes = std::min(static_cast<u64>(28) * 1024 * 1024, static_cast<u64>(prop.persistingL2CacheMaxSize));
    gpuErrchk(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persistingBytes));
    gpuErrchk(cudaDeviceGetLimit(&persistingBytes, cudaLimitPersistingL2CacheSize));
    unsigned noVerticesPersisting = std::min(static_cast<u64>(n), persistingBytes / sizeof(unsigned));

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

    unsigned noWords = std::ceil(static_cast<double>(n) / 32);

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

    CudaEventTimer timer;
    timer.start();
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
    result.time = timer.stop();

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

ShortestPathResult BellmanFord::bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingV2IndegreeAtomicPersisting(unsigned source)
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

    auto indegrees = csr->computeIndegrees();
    unsigned cutoff = UNSIGNED_MAX;
    for (const auto& i: indegrees)
    {
        if (i.second >= INDEGREE_CUTOFF)
        {
            cutoff = i.first;
            std::cout << "Cutoff vertex: " << cutoff << std::endl;
            break;
        }
    }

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

    auto kernelPtr = BellmanFordKernels::psteppingV2IndegreeAtomic;

    auto allocateSharedMemory = [](int blockSize) -> size_t
    {
        return 0;
    };

    gpuErrchk(cudaFuncSetAttribute(
        kernelPtr,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        0))

    u64 persistingBytes = std::min(static_cast<u64>(28) * 1024 * 1024, static_cast<u64>(prop.persistingL2CacheMaxSize));
    gpuErrchk(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persistingBytes));
    gpuErrchk(cudaDeviceGetLimit(&persistingBytes, cudaLimitPersistingL2CacheSize));
    unsigned noVerticesPersisting = std::min(static_cast<u64>(n), persistingBytes / sizeof(unsigned));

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
    unsigned* d_Cutoff;

    unsigned noWords = std::ceil(static_cast<double>(n) / 32);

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
    gpuErrchk(cudaMalloc(&d_Cutoff, sizeof(unsigned)))

    gpuErrchk(cudaMemcpy(d_N, &n, sizeof(unsigned), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualRowPtrs, virtualRowPtrs, sizeof(unsigned) * (virtualN + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Nonzeros, nonzeros, sizeof(u32x2) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualToReal, virtualToReal, sizeof(unsigned) * virtualN, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_RealPtrs, realPtrs, sizeof(unsigned) * (n + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Distances, result.distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_DistancesNext, result.distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Cutoff, &cutoff, sizeof(unsigned), cudaMemcpyHostToDevice))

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

    CudaEventTimer timer;
    timer.start();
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
        d_Cutoff,
        d_Performance))
    gpuErrchk(cudaPeekAtLastError())
    gpuErrchk(cudaDeviceSynchronize())
    result.time = timer.stop();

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
    gpuErrchk(cudaFree(d_Cutoff))

    return result;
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
    unsigned noWords = std::ceil(static_cast<double>(n) / 32);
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

    u64 persistingBytes = std::min(static_cast<u64>(28) * 1024 * 1024, static_cast<u64>(prop.persistingL2CacheMaxSize));
    gpuErrchk(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persistingBytes));
    gpuErrchk(cudaDeviceGetLimit(&persistingBytes, cudaLimitPersistingL2CacheSize));
    unsigned noVerticesPersisting = std::min(static_cast<u64>(n), persistingBytes / sizeof(unsigned));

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

    CudaEventTimer timer;
    timer.start();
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
    result.time = timer.stop();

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
    unsigned noWords = std::ceil(static_cast<double>(n) / 32);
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

    u64 persistingBytes = std::min(static_cast<u64>(28) * 1024 * 1024, static_cast<u64>(prop.persistingL2CacheMaxSize));
    gpuErrchk(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persistingBytes));
    gpuErrchk(cudaDeviceGetLimit(&persistingBytes, cudaLimitPersistingL2CacheSize));
    unsigned noVerticesPersisting = std::min(static_cast<u64>(n), persistingBytes / sizeof(unsigned));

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

    CudaEventTimer timer;
    timer.start();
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
    result.time = timer.stop();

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

    u64 persistingBytes = std::min(static_cast<u64>(28) * 1024 * 1024, static_cast<u64>(prop.persistingL2CacheMaxSize));
    gpuErrchk(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persistingBytes));
    gpuErrchk(cudaDeviceGetLimit(&persistingBytes, cudaLimitPersistingL2CacheSize));
    unsigned noVerticesPersisting = std::min(static_cast<u64>(n), persistingBytes / sizeof(unsigned));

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

    unsigned noWords = std::ceil(static_cast<double>(n) / 32);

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

    CudaEventTimer timer;
    timer.start();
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
    result.time = timer.stop();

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
