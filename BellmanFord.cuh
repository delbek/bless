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
    ShortestPathResult bellmanFordIntFilteredLazy(unsigned source);
    ShortestPathResult bellmanFordIntFilteredLazyVirtual(unsigned source);

    ShortestPathResult bellmanFordIntFilteredLazyVirtualIndegreeCaching(unsigned source);
    ShortestPathResult bellmanFordIntFilteredLazyVirtualPartition(unsigned source, unsigned noParts, unsigned* parts);

private:
    CSR<V>* csr;
};

ShortestPathResult BellmanFord::bellmanFordIntFiltered(unsigned source)
{
    gpuErrchk(cudaSetDevice(0))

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
        #ifdef PROFILING
        std::cout << std::fixed << "LEVEL: " << i << " - Took: " << took << " - No Frontiers: " << performance.numFrontiers[i] << " - No Relaxations: " << performance.numRelaxations[i] << std::endl;
        #endif
        totalFrontiers += performance.numFrontiers[i];
        totalRelax += performance.numRelaxations[i];
    }
    std::cout << "No levels: " << performance.noLevels << std::endl;
    std::cout << "No frontiers: " << totalFrontiers << std::endl;
    std::cout << "No relaxations: " << totalRelax << std::endl;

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

ShortestPathResult BellmanFord::bellmanFordIntFilteredLazy(unsigned source)
{
    gpuErrchk(cudaSetDevice(0))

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

    void* kernelPtr = (void*)BellmanFordKernels::integerBellmanFordFilteredLazy;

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
    unsigned* d_RowPtrs;
    unsigned* d_Cols;
    unsigned* d_Vals;
    unsigned* d_Distances;
    unsigned* d_DistancesNext;
    unsigned* d_Frontier;
    unsigned* d_FrontierNextSize;

    gpuErrchk(cudaMalloc(&d_N, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_RowPtrs, sizeof(unsigned) * (n + 1)))
    gpuErrchk(cudaMalloc(&d_Cols, sizeof(unsigned) * nnz))
    gpuErrchk(cudaMalloc(&d_Vals, sizeof(unsigned) * nnz))
    gpuErrchk(cudaMalloc(&d_Distances, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_DistancesNext, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_Frontier, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_FrontierNextSize, sizeof(unsigned)))

    gpuErrchk(cudaMemcpy(d_N, &n, sizeof(unsigned), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_RowPtrs, rowPtrs, sizeof(unsigned) * (n + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Cols, cols, sizeof(unsigned) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Vals, vals, sizeof(unsigned) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Distances, result.distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_DistancesNext, result.distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Frontier, &source, sizeof(unsigned), cudaMemcpyHostToDevice))

    // performance allocation
    auto d_Performance = BellmanFordKernels::allocatePerformanceDevice(n);
    // performance allocation

    std::array<void*, 9> args =
    {
        (void*)&d_N,
        (void*)&d_RowPtrs,
        (void*)&d_Cols,
        (void*)&d_Vals,
        (void*)&d_Distances,
        (void*)&d_DistancesNext,
        (void*)&d_Frontier,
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

    gpuErrchk(cudaMemcpy(result.distances, d_Distances, sizeof(unsigned) * n, cudaMemcpyDeviceToHost))

    // performance results
    auto performance = BellmanFordKernels::getPerformanceToHost(d_Performance);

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
        #ifdef PROFILING
        std::cout << std::fixed << "LEVEL: " << i << " - Took: " << took << " - No Frontiers: " << performance.numFrontiers[i] << " - No Relaxations: " << performance.numRelaxations[i] << " - Lazy Cost: " << lazyTook << std::endl;
        #endif
        totalFrontiers += performance.numFrontiers[i];
        totalRelax += performance.numRelaxations[i];
    }
    std::cout << "Total lazy cost: " << totalLazy << std::endl;
    std::cout << "No levels: " << performance.noLevels << std::endl;
    std::cout << "No frontiers: " << totalFrontiers << std::endl;
    std::cout << "No relaxations: " << totalRelax << std::endl;

    BellmanFordKernels::deallocatePerformanceHost(performance);
    // performance results

    gpuErrchk(cudaFree(d_N))
    gpuErrchk(cudaFree(d_RowPtrs))
    gpuErrchk(cudaFree(d_Cols))
    gpuErrchk(cudaFree(d_Vals))
    gpuErrchk(cudaFree(d_Distances))
    gpuErrchk(cudaFree(d_DistancesNext))
    gpuErrchk(cudaFree(d_Frontier))
    gpuErrchk(cudaFree(d_FrontierNextSize))

    return result;
}

ShortestPathResult BellmanFord::bellmanFordIntFilteredLazyVirtual(unsigned source)
{
    gpuErrchk(cudaSetDevice(0))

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

    auto kernelFunc = BellmanFordKernels::integerBellmanFordFilteredLazyVirtual;
    void* kernelPtr = (void*)kernelFunc;

    auto allocateSharedMemory = [](int blockSize) -> size_t
    {
        return 0;
    };

    int gridSize, blockSize;
    gpuErrchk(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
                                                &gridSize,
                                                &blockSize,
                                                kernelPtr,
                                                allocateSharedMemory,
                                                0))

    //std::cout << "Grid Size: " << gridSize << " - Block Size: " << blockSize << " - No Warps: " << gridSize * blockSize / WARP_SIZE << std::endl;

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
        kernelFunc,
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
        #ifdef PROFILING
        std::cout << std::fixed << "LEVEL: " << i << " - Took: " << took << " - No Frontiers: " << performance.numFrontiers[i] << " - No Relaxations: " << performance.numRelaxations[i] << " - Lazy Cost: " << lazyTook << std::endl;
        #endif
        totalFrontiers += performance.numFrontiers[i];
        totalRelax += performance.numRelaxations[i];
    }
    std::cout << "Total lazy cost: " << totalLazy << std::endl;
    std::cout << "No levels: " << performance.noLevels << std::endl;
    std::cout << "No frontiers: " << totalFrontiers << std::endl;
    std::cout << "No relaxations: " << totalRelax << std::endl;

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

ShortestPathResult BellmanFord::bellmanFordIntFilteredLazyVirtualIndegreeCaching(unsigned source)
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

    auto kernelFunc = BellmanFordKernels::integerBellmanFordFilteredLazyVirtualIndegreeCaching;
    void* kernelPtr = (void*)kernelFunc;

    gpuErrchk(cudaGetDevice(&device))
    int maxSmemOptin = 0;
    gpuErrchk(cudaDeviceGetAttribute(&maxSmemOptin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device))

    gpuErrchk(cudaFuncSetAttribute(
        kernelPtr,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        maxSmemOptin))

    gpuErrchk(cudaFuncSetAttribute(
        kernelPtr,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100))

    gpuErrchk(cudaFuncSetAttribute(
        kernelPtr,
        cudaFuncAttributeNonPortableClusterSizeAllowed,
        1))

    auto allocateSharedMemory = [maxSmemOptin](int blockSize) -> size_t
    {
        return maxSmemOptin;
    };

    int gridSize, blockSize;
    gpuErrchk(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
                                                &gridSize,
                                                &blockSize,
                                                kernelPtr,
                                                allocateSharedMemory,
                                                0))

    cudaLaunchConfig_t clusterQueryConfig = {};
    clusterQueryConfig.gridDim = dim3(gridSize);
    clusterQueryConfig.blockDim = dim3(blockSize);
    clusterQueryConfig.dynamicSmemBytes = maxSmemOptin;

    int clusterSize;
    gpuErrchk(cudaOccupancyMaxPotentialClusterSize(&clusterSize, kernelFunc, &clusterQueryConfig))

    unsigned adjustedGridSize = (gridSize / clusterSize) * clusterSize;

    cudaLaunchAttribute clusterSizeAttr;
    clusterSizeAttr.id = cudaLaunchAttributeClusterDimension;
    clusterSizeAttr.val.clusterDim.x = clusterSize;
    clusterSizeAttr.val.clusterDim.y = 1;
    clusterSizeAttr.val.clusterDim.z = 1;
    clusterQueryConfig.gridDim = dim3(adjustedGridSize);
    clusterQueryConfig.attrs = &clusterSizeAttr;
    clusterQueryConfig.numAttrs = 1;

    int maxActiveClusters;
    gpuErrchk(cudaOccupancyMaxActiveClusters(&maxActiveClusters, kernelFunc, &clusterQueryConfig))

    gridSize = maxActiveClusters * clusterSize;
    //std::cout << "Cluster Size: " << clusterSize << " - Grid Size: " << gridSize << " - Block Size: " << blockSize << " - No Warps: " << gridSize * blockSize / WARP_SIZE << std::endl;

    unsigned noVerticesCached = std::min(static_cast<unsigned>(maxSmemOptin * clusterSize / 4), csr->getN());
    unsigned* idtocache = nullptr;
    unsigned* cachetoid = nullptr;
    csr->cacheVertices(noVerticesCached, idtocache, cachetoid);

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
    unsigned* d_idtocache;
    unsigned* d_cachetoid;
    unsigned* d_NoVerticesCached;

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
    gpuErrchk(cudaMalloc(&d_idtocache, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_cachetoid, sizeof(unsigned) * noVerticesCached))
    gpuErrchk(cudaMalloc(&d_NoVerticesCached, sizeof(unsigned)))

    gpuErrchk(cudaMemcpy(d_N, &n, sizeof(unsigned), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualRowPtrs, virtualRowPtrs, sizeof(unsigned) * (virtualN + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Nonzeros, nonzeros, sizeof(u32x2) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualToReal, virtualToReal, sizeof(unsigned) * virtualN, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_RealPtrs, realPtrs, sizeof(unsigned) * (n + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Distances, result.distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_DistancesNext, result.distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_idtocache, idtocache, sizeof(unsigned) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_cachetoid, cachetoid, sizeof(unsigned) * noVerticesCached, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_NoVerticesCached, &noVerticesCached, sizeof(unsigned), cudaMemcpyHostToDevice))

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
    launchConfig.dynamicSmemBytes = maxSmemOptin;
    launchConfig.stream = 0;

    cudaLaunchAttribute attrs[2];
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = clusterSize;
    attrs[0].val.clusterDim.y = 1;
    attrs[0].val.clusterDim.z = 1;

    attrs[1].id = cudaLaunchAttributeCooperative;
    attrs[1].val.cooperative = 1;

    launchConfig.attrs = attrs;
    launchConfig.numAttrs = 2;

    double start = omp_get_wtime();
    gpuErrchk(cudaLaunchKernelEx(
        &launchConfig,
        kernelFunc,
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
        d_idtocache,
        d_cachetoid,
        d_NoVerticesCached,
        d_Performance))
    gpuErrchk(cudaPeekAtLastError())
    gpuErrchk(cudaDeviceSynchronize())
    result.time = omp_get_wtime() - start;

    gpuErrchk(cudaMemcpy(result.distances, d_Distances, sizeof(unsigned) * n, cudaMemcpyDeviceToHost))

    // performance results
    auto performance = BellmanFordKernels::getPerformanceToHost(d_Performance);

    unsigned totalFrontiers = 0;
    unsigned long long totalRelax = 0;
    unsigned long long total = 0;
    for (unsigned i = 0; i < performance.noLevels; ++i)
    {
        total += (performance.levelTime[i + 1] - performance.levelTime[i]);
    }
    double mult = static_cast<double>(total) / (result.time * 1000);
    double totalLazy = 0;
    double totalCache = 0;
    for (unsigned i = 0; i < performance.noLevels; ++i)
    {
        double lazyTook = static_cast<double>(performance.levelTime[i + 1] - performance.lazyCost[i + 1]) / mult;
        double cacheTook = static_cast<double>(performance.lazyCost[i + 1] - performance.cacheCost[i + 1]) / mult;
        double took = static_cast<double>(performance.levelTime[i + 1] - performance.levelTime[i]) / mult;
        totalLazy += lazyTook;
        totalCache += cacheTook;
        #ifdef PROFILING
        std::cout << std::fixed << "LEVEL: " << i << " - Took: " << took << " - No Frontiers: " << performance.numFrontiers[i] << " - No Relaxations: " << performance.numRelaxations[i] << " - Lazy Cost: " << lazyTook << " - Caching Cost: " << cacheTook << std::endl;
        #endif
        totalFrontiers += performance.numFrontiers[i];
        totalRelax += performance.numRelaxations[i];
    }
    std::cout << "Total lazy cost: " << totalLazy << std::endl;
    std::cout << "Total cache cost: " << totalCache << std::endl;
    std::cout << "No levels: " << performance.noLevels << std::endl;
    std::cout << "No frontiers: " << totalFrontiers << std::endl;
    std::cout << "No relaxations: " << totalRelax << std::endl;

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
    gpuErrchk(cudaFree(d_idtocache))
    gpuErrchk(cudaFree(d_cachetoid))
    gpuErrchk(cudaFree(d_NoVerticesCached))
    delete[] idtocache;
    delete[] cachetoid;

    return result;
}

ShortestPathResult BellmanFord::bellmanFordIntFilteredLazyVirtualPartition(unsigned source, unsigned noParts, unsigned* parts)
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

    std::vector<unsigned> partPtrs(noParts + 1, 0);
    for (unsigned i = 0; i < n; ++i)
    {
        ++partPtrs[parts[i] + 1];
    }
    for (unsigned p = 0; p < noParts; ++p)
    {
        partPtrs[p + 1] += partPtrs[p];
    }

    unsigned maxPartSize = 0;
    for (unsigned p = 0; p < noParts; ++p)
    {
        maxPartSize = std::max(maxPartSize, partPtrs[p + 1] - partPtrs[p]);
    }

    auto kernelFunc = BellmanFordKernels::integerBellmanFordFilteredLazyVirtualPartition;
    void* kernelPtr = (void*)kernelFunc;

    gpuErrchk(cudaGetDevice(&device))
    int maxSmemOptin = 0;
    gpuErrchk(cudaDeviceGetAttribute(&maxSmemOptin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device))

    gpuErrchk(cudaFuncSetAttribute(
        kernelPtr,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        maxSmemOptin))

    gpuErrchk(cudaFuncSetAttribute(
        kernelPtr,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100))

    gpuErrchk(cudaFuncSetAttribute(
        kernelPtr,
        cudaFuncAttributeNonPortableClusterSizeAllowed,
        1))

    auto allocateSharedMemory = [maxSmemOptin](int blockSize) -> size_t
    {
        return maxSmemOptin;
    };

    int gridSize, blockSize;
    gpuErrchk(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
                                                &gridSize,
                                                &blockSize,
                                                kernelPtr,
                                                allocateSharedMemory,
                                                0))

    cudaLaunchConfig_t clusterQueryConfig = {};
    clusterQueryConfig.gridDim = dim3(gridSize);
    clusterQueryConfig.blockDim = dim3(blockSize);
    clusterQueryConfig.dynamicSmemBytes = maxSmemOptin;

    int clusterSize;
    gpuErrchk(cudaOccupancyMaxPotentialClusterSize(&clusterSize, kernelFunc, &clusterQueryConfig))

    unsigned adjustedGridSize = (gridSize / clusterSize) * clusterSize;

    cudaLaunchAttribute clusterSizeAttr;
    clusterSizeAttr.id = cudaLaunchAttributeClusterDimension;
    clusterSizeAttr.val.clusterDim.x = clusterSize;
    clusterSizeAttr.val.clusterDim.y = 1;
    clusterSizeAttr.val.clusterDim.z = 1;
    clusterQueryConfig.gridDim = dim3(adjustedGridSize);
    clusterQueryConfig.attrs = &clusterSizeAttr;
    clusterQueryConfig.numAttrs = 1;

    int maxActiveClusters;
    gpuErrchk(cudaOccupancyMaxActiveClusters(&maxActiveClusters, kernelFunc, &clusterQueryConfig))

    if (maxActiveClusters != noParts)
    {
        throw std::runtime_error("Number of parts must be equal to number of clusters");
    }

    unsigned maxSlotsPerBlock = (maxPartSize + clusterSize - 1) / clusterSize;
    unsigned requiredSmemBytes = maxSlotsPerBlock * sizeof(unsigned);
    if (requiredSmemBytes > maxSmemOptin)
    {
        throw std::runtime_error("Per part vertex cache does not fit into distributed shared memory.");
    }

    gridSize = noParts * clusterSize;
    //std::cout << "Cluster Size: " << clusterSize << " - Grid Size: " << gridSize << " - Block Size: " << blockSize << " - No Warps: " << gridSize * blockSize / WARP_SIZE << std::endl;

    unsigned* d_N;
    unsigned* d_VirtualN;
    unsigned* d_VirtualRowPtrs;
    u32x2* d_Nonzeros;
    unsigned* d_VirtualToReal;
    unsigned* d_RealPtrs;
    unsigned* d_Distances;
    unsigned* d_DistancesNext;
    unsigned* d_Frontiers;
    unsigned* d_FrontierInitialSizes;
    unsigned* d_FrontierNextSizes;
    u32x2* d_CutQueues;
    unsigned* d_CutQueueSizes;
    unsigned* d_Parts;
    unsigned* d_PartPtrs;

    gpuErrchk(cudaMalloc(&d_N, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_VirtualN, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_VirtualRowPtrs, sizeof(unsigned) * (virtualN + 1)))
    gpuErrchk(cudaMalloc(&d_Nonzeros, sizeof(u32x2) * nnz))
    gpuErrchk(cudaMalloc(&d_VirtualToReal, sizeof(unsigned) * virtualN))
    gpuErrchk(cudaMalloc(&d_RealPtrs, sizeof(unsigned) * (n + 1)))
    gpuErrchk(cudaMalloc(&d_Distances, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_DistancesNext, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_Frontiers, sizeof(unsigned) * virtualN * noParts))
    gpuErrchk(cudaMalloc(&d_FrontierInitialSizes, sizeof(unsigned) * noParts))
    gpuErrchk(cudaMalloc(&d_FrontierNextSizes, sizeof(unsigned) * noParts))
    gpuErrchk(cudaMalloc(&d_CutQueues, sizeof(u32x2) * n * noParts))
    gpuErrchk(cudaMalloc(&d_CutQueueSizes, sizeof(unsigned) * noParts))
    gpuErrchk(cudaMalloc(&d_Parts, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_PartPtrs, sizeof(unsigned) * (noParts + 1)))

    gpuErrchk(cudaMemcpy(d_N, &n, sizeof(unsigned), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualN, &virtualN, sizeof(unsigned), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualRowPtrs, virtualRowPtrs, sizeof(unsigned) * (virtualN + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Nonzeros, nonzeros, sizeof(u32x2) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualToReal, virtualToReal, sizeof(unsigned) * virtualN, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_RealPtrs, realPtrs, sizeof(unsigned) * (n + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Distances, result.distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_DistancesNext, result.distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Parts, parts, sizeof(unsigned) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_PartPtrs, partPtrs.data(), sizeof(unsigned) * (noParts + 1), cudaMemcpyHostToDevice))

    gpuErrchk(cudaMemset(d_CutQueueSizes, 0, sizeof(unsigned) * noParts))

    unsigned sourcePart = parts[source];
    std::vector<unsigned> initialFrontiers;
    for (unsigned vid = realPtrs[source]; vid < realPtrs[source + 1]; ++vid)
    {
        initialFrontiers.emplace_back(vid);
    }
    gpuErrchk(cudaMemcpy(d_Frontiers + sourcePart * virtualN, initialFrontiers.data(), sizeof(unsigned) * initialFrontiers.size(), cudaMemcpyHostToDevice))

    std::vector<unsigned> frontierInitialSizes(noParts, 0);
    frontierInitialSizes[sourcePart] = initialFrontiers.size();
    gpuErrchk(cudaMemcpy(d_FrontierInitialSizes, frontierInitialSizes.data(), sizeof(unsigned) * noParts, cudaMemcpyHostToDevice))

    // performance allocation
    auto d_Performance = BellmanFordKernels::allocatePerformanceDevice(n);
    // performance allocation

    cudaLaunchConfig_t launchConfig = {};
    launchConfig.gridDim = dim3(gridSize);
    launchConfig.blockDim = dim3(blockSize);
    launchConfig.dynamicSmemBytes = requiredSmemBytes;
    launchConfig.stream = 0;

    cudaLaunchAttribute attrs[2];
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = clusterSize;
    attrs[0].val.clusterDim.y = 1;
    attrs[0].val.clusterDim.z = 1;

    attrs[1].id = cudaLaunchAttributeCooperative;
    attrs[1].val.cooperative = 1;

    launchConfig.attrs = attrs;
    launchConfig.numAttrs = 2;

    double start = omp_get_wtime();
    gpuErrchk(cudaLaunchKernelEx(
        &launchConfig,
        kernelFunc,
        d_N,
        d_VirtualN,
        d_VirtualRowPtrs,
        d_Nonzeros,
        d_VirtualToReal,
        d_RealPtrs,
        d_Distances,
        d_DistancesNext,
        d_Frontiers,
        d_FrontierInitialSizes,
        d_FrontierNextSizes,
        d_CutQueues,
        d_CutQueueSizes,        
        d_Parts,
        d_PartPtrs,
        d_Performance))
    gpuErrchk(cudaPeekAtLastError())
    gpuErrchk(cudaDeviceSynchronize())
    result.time = omp_get_wtime() - start;

    gpuErrchk(cudaMemcpy(result.distances, d_Distances, sizeof(unsigned) * n, cudaMemcpyDeviceToHost))

    // performance results
    auto performance = BellmanFordKernels::getPerformanceToHost(d_Performance);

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
        double took = static_cast<double>(performance.levelTime[i + 1] - performance.levelTime[i]) / mult;
        double lazyTook = static_cast<double>(performance.levelTime[i + 1] - performance.lazyCost[i + 1]) / mult;
        totalLazy += lazyTook;
        #ifdef PROFILING
        std::cout << std::fixed << "LEVEL: " << i << " - Took: " << took << " - No Frontiers: " << performance.numFrontiers[i] << " - No Relaxations: " << performance.numRelaxations[i] << " - Lazy Cost: " << lazyTook << std::endl;
        #endif
        totalFrontiers += performance.numFrontiers[i];
        totalRelax += performance.numRelaxations[i];
    }
    std::cout << "Total lazy cost: " << totalLazy << std::endl;
    std::cout << "No levels: " << performance.noLevels << std::endl;
    std::cout << "No frontiers: " << totalFrontiers << std::endl;
    std::cout << "No relaxations: " << totalRelax << std::endl;

    BellmanFordKernels::deallocatePerformanceHost(performance);
    // performance results

    gpuErrchk(cudaFree(d_N))
    gpuErrchk(cudaFree(d_VirtualN))
    gpuErrchk(cudaFree(d_VirtualRowPtrs))
    gpuErrchk(cudaFree(d_Nonzeros))
    delete[] nonzeros;
    gpuErrchk(cudaFree(d_VirtualToReal))
    gpuErrchk(cudaFree(d_RealPtrs))
    gpuErrchk(cudaFree(d_Distances))
    gpuErrchk(cudaFree(d_DistancesNext))
    gpuErrchk(cudaFree(d_Frontiers))
    gpuErrchk(cudaFree(d_FrontierInitialSizes))
    gpuErrchk(cudaFree(d_FrontierNextSizes))
    gpuErrchk(cudaFree(d_CutQueues))
    gpuErrchk(cudaFree(d_CutQueueSizes))
    gpuErrchk(cudaFree(d_Parts))
    gpuErrchk(cudaFree(d_PartPtrs))

    return result;
}
