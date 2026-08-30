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

    ShortestPathResult bellmanFordIntFilteredLazy(unsigned source);
    ShortestPathResult bellmanFordIntFilteredLazyVirtual(unsigned source);
    ShortestPathResult bellmanFordIntFiltered(unsigned source);

private:
    CSR<V>* csr;
};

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
    BellmanFordKernels::BellmanFordPerformance* d_Performance;
    unsigned* d_BigFrontiers;
    unsigned long long* d_LazyCost;
    unsigned long long* d_LevelTime;
    gpuErrchk(cudaMalloc(&d_Performance, sizeof(BellmanFordKernels::BellmanFordPerformance)))
    gpuErrchk(cudaMalloc(&d_BigFrontiers, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_LazyCost, sizeof(unsigned long long) * n))
    gpuErrchk(cudaMalloc(&d_LevelTime, sizeof(unsigned long long) * n))

    BellmanFordKernels::BellmanFordPerformance hostPerformance;
    hostPerformance.noLevels = 0;
    hostPerformance.bigFrontiers = d_BigFrontiers;
    hostPerformance.lazyCost = d_LazyCost;
    hostPerformance.levelTime = d_LevelTime;
    gpuErrchk(cudaMemcpy(d_Performance, &hostPerformance, sizeof(BellmanFordKernels::BellmanFordPerformance), cudaMemcpyHostToDevice))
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
    gpuErrchk(cudaMemcpy(&hostPerformance, d_Performance, sizeof(BellmanFordKernels::BellmanFordPerformance), cudaMemcpyDeviceToHost))
    unsigned* bigFrontiers = new unsigned[hostPerformance.noLevels];
    gpuErrchk(cudaMemcpy(bigFrontiers, hostPerformance.bigFrontiers, sizeof(unsigned) * hostPerformance.noLevels, cudaMemcpyDeviceToHost))
    unsigned long long* lazyCost = new unsigned long long[hostPerformance.noLevels + 1];
    gpuErrchk(cudaMemcpy(lazyCost, hostPerformance.lazyCost, sizeof(unsigned long long) * (hostPerformance.noLevels + 1), cudaMemcpyDeviceToHost))
    unsigned long long* levelTime = new unsigned long long[hostPerformance.noLevels + 1];
    gpuErrchk(cudaMemcpy(levelTime, hostPerformance.levelTime, sizeof(unsigned long long) * (hostPerformance.noLevels + 1), cudaMemcpyDeviceToHost))

    unsigned totalFrontiers = 0;
    unsigned long long total = 0;
    for (unsigned i = 0; i < hostPerformance.noLevels; ++i)
    {
        total += (levelTime[i + 1] - levelTime[i]);
    }
    double mult = static_cast<double>(total) / (result.time * 1000);
    for (unsigned i = 0; i < hostPerformance.noLevels; ++i)
    {
        unsigned long long took = (levelTime[i + 1] - levelTime[i]);
        unsigned long long lazyTook = (levelTime[i + 1] - lazyCost[i + 1]);
        std::cout << "LEVEL: " << i << " - Took: " << static_cast<double>(took) / mult << " - Frontier: " << bigFrontiers[i] << " - Lazy Cost: " << static_cast<double>(lazyTook) / mult << std::endl;
        totalFrontiers += bigFrontiers[i];
    }

    std::cout << "TOTAL NUMBER OF FRONTIERS: " << totalFrontiers << std::endl;

    delete[] bigFrontiers;
    delete[] lazyCost;
    delete[] levelTime;
    gpuErrchk(cudaFree(d_Performance))
    gpuErrchk(cudaFree(d_BigFrontiers))
    gpuErrchk(cudaFree(d_LevelTime))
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

    ShortestPathResult result;
    result.distances = new unsigned[n];
    std::fill(result.distances, result.distances + n, UNSIGNED_MAX);
    result.distances[source] = 0;

    auto allocateSharedMemory = [](int blockSize) -> size_t
    {
        return 0;
    };

    void* kernelPtr = (void*)BellmanFordKernels::integerBellmanFordFilteredLazyVirtual;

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
    unsigned* d_Cols;
    unsigned* d_Vals;
    unsigned* d_VirtualToReal;
    unsigned* d_RealPtrs;
    unsigned* d_Distances;
    unsigned* d_DistancesNext;
    unsigned* d_FrontierBig;
    unsigned* d_FrontierSmall;
    unsigned* d_FrontierInitialSize;
    unsigned* d_FrontierBigNextSize;
    unsigned* d_FrontierSmallNextSize;
    unsigned* d_DirtyVertices;

    unsigned noWords = (n + 31) / 32;

    gpuErrchk(cudaMalloc(&d_N, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_VirtualRowPtrs, sizeof(unsigned) * (virtualN + 1)))
    gpuErrchk(cudaMalloc(&d_Cols, sizeof(unsigned) * nnz))
    gpuErrchk(cudaMalloc(&d_Vals, sizeof(unsigned) * nnz))
    gpuErrchk(cudaMalloc(&d_VirtualToReal, sizeof(unsigned) * virtualN))
    gpuErrchk(cudaMalloc(&d_RealPtrs, sizeof(unsigned) * (n + 1)))
    gpuErrchk(cudaMalloc(&d_Distances, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_DistancesNext, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_FrontierBig, sizeof(unsigned) * virtualN))
    gpuErrchk(cudaMalloc(&d_FrontierSmall, sizeof(unsigned) * virtualN))
    gpuErrchk(cudaMalloc(&d_FrontierInitialSize, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_FrontierBigNextSize, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_FrontierSmallNextSize, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_DirtyVertices, sizeof(unsigned) * noWords))

    gpuErrchk(cudaMemcpy(d_N, &n, sizeof(unsigned), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualRowPtrs, virtualRowPtrs, sizeof(unsigned) * (virtualN + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Cols, cols, sizeof(unsigned) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Vals, vals, sizeof(unsigned) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_VirtualToReal, virtualToReal, sizeof(unsigned) * virtualN, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_RealPtrs, realPtrs, sizeof(unsigned) * (n + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Distances, result.distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_DistancesNext, result.distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemset(d_DirtyVertices, 0, sizeof(unsigned) * noWords))

    std::vector<unsigned> initialFrontiers;
    for (unsigned vid = realPtrs[source]; vid < realPtrs[source + 1]; ++vid)
    {
        initialFrontiers.emplace_back(vid);
    }
    gpuErrchk(cudaMemcpy(d_FrontierBig, initialFrontiers.data(), sizeof(unsigned) * initialFrontiers.size(), cudaMemcpyHostToDevice))
    unsigned size = initialFrontiers.size();
    gpuErrchk(cudaMemcpy(d_FrontierInitialSize, &size, sizeof(unsigned), cudaMemcpyHostToDevice))

    // performance allocation
    BellmanFordKernels::BellmanFordPerformance* d_Performance;
    unsigned* d_BigFrontiers;
    unsigned* d_SmallFrontiers;
    unsigned long long* d_LazyCost;
    unsigned long long* d_LevelTime;
    gpuErrchk(cudaMalloc(&d_Performance, sizeof(BellmanFordKernels::BellmanFordPerformance)))
    gpuErrchk(cudaMalloc(&d_BigFrontiers, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_SmallFrontiers, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_LazyCost, sizeof(unsigned long long) * n))
    gpuErrchk(cudaMalloc(&d_LevelTime, sizeof(unsigned long long) * n))

    BellmanFordKernels::BellmanFordPerformance hostPerformance;
    hostPerformance.noLevels = 0;
    hostPerformance.bigFrontiers = d_BigFrontiers;
    hostPerformance.smallFrontiers = d_SmallFrontiers;
    hostPerformance.lazyCost = d_LazyCost;
    hostPerformance.levelTime = d_LevelTime;
    gpuErrchk(cudaMemcpy(d_Performance, &hostPerformance, sizeof(BellmanFordKernels::BellmanFordPerformance), cudaMemcpyHostToDevice))
    // performance allocation

    std::array<void*, 15> args =
    {
        (void*)&d_N,
        (void*)&d_VirtualRowPtrs,
        (void*)&d_Cols,
        (void*)&d_Vals,
        (void*)&d_VirtualToReal,
        (void*)&d_RealPtrs,
        (void*)&d_Distances,
        (void*)&d_DistancesNext,
        (void*)&d_FrontierBig,
        (void*)&d_FrontierSmall,
        (void*)&d_FrontierInitialSize,
        (void*)&d_FrontierBigNextSize,
        (void*)&d_FrontierSmallNextSize,
        (void*)&d_DirtyVertices,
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

    gpuErrchk(cudaMemcpy(result.distances, d_DistancesNext, sizeof(unsigned) * n, cudaMemcpyDeviceToHost))

    // performance results
    gpuErrchk(cudaMemcpy(&hostPerformance, d_Performance, sizeof(BellmanFordKernels::BellmanFordPerformance), cudaMemcpyDeviceToHost))
    unsigned* bigFrontiers = new unsigned[hostPerformance.noLevels];
    gpuErrchk(cudaMemcpy(bigFrontiers, hostPerformance.bigFrontiers, sizeof(unsigned) * hostPerformance.noLevels, cudaMemcpyDeviceToHost))
    unsigned* smallFrontiers = new unsigned[hostPerformance.noLevels];
    gpuErrchk(cudaMemcpy(smallFrontiers, hostPerformance.smallFrontiers, sizeof(unsigned) * hostPerformance.noLevels, cudaMemcpyDeviceToHost))
    unsigned long long* lazyCost = new unsigned long long[hostPerformance.noLevels + 1];
    gpuErrchk(cudaMemcpy(lazyCost, hostPerformance.lazyCost, sizeof(unsigned long long) * (hostPerformance.noLevels + 1), cudaMemcpyDeviceToHost))
    unsigned long long* levelTime = new unsigned long long[hostPerformance.noLevels + 1];
    gpuErrchk(cudaMemcpy(levelTime, hostPerformance.levelTime, sizeof(unsigned long long) * (hostPerformance.noLevels + 1), cudaMemcpyDeviceToHost))

    unsigned totalFrontiers = 0;
    unsigned long long total = 0;
    for (unsigned i = 0; i < hostPerformance.noLevels; ++i)
    {
        total += (levelTime[i + 1] - levelTime[i]);
    }
    double mult = static_cast<double>(total) / (result.time * 1000);
    for (unsigned i = 0; i < hostPerformance.noLevels; ++i)
    {
        unsigned long long took = (levelTime[i + 1] - levelTime[i]);
        unsigned long long lazyTook = (levelTime[i + 1] - lazyCost[i + 1]);
        std::cout << "LEVEL: " << i << " - Took: " << static_cast<double>(took) / mult << " - Big Frontier: " << bigFrontiers[i] << " - Small Frontier: " << smallFrontiers[i] << " - Lazy Cost: " << static_cast<double>(lazyTook) / mult << std::endl;
        totalFrontiers += (bigFrontiers[i] + smallFrontiers[i]);
    }

    std::cout << "TOTAL NUMBER OF FRONTIERS: " << totalFrontiers << std::endl; 

    delete[] bigFrontiers;
    delete[] smallFrontiers;
    delete[] levelTime;
    gpuErrchk(cudaFree(d_Performance))
    gpuErrchk(cudaFree(d_BigFrontiers))
    gpuErrchk(cudaFree(d_SmallFrontiers))
    gpuErrchk(cudaFree(d_LevelTime))
    // performance results

    gpuErrchk(cudaFree(d_N))
    gpuErrchk(cudaFree(d_VirtualRowPtrs))
    gpuErrchk(cudaFree(d_Cols))
    gpuErrchk(cudaFree(d_Vals))
    gpuErrchk(cudaFree(d_VirtualToReal))
    gpuErrchk(cudaFree(d_RealPtrs))
    gpuErrchk(cudaFree(d_Distances))
    gpuErrchk(cudaFree(d_DistancesNext))
    gpuErrchk(cudaFree(d_FrontierBig))
    gpuErrchk(cudaFree(d_FrontierSmall))
    gpuErrchk(cudaFree(d_FrontierInitialSize))
    gpuErrchk(cudaFree(d_FrontierBigNextSize))
    gpuErrchk(cudaFree(d_FrontierSmallNextSize))
    gpuErrchk(cudaFree(d_DirtyVertices))

    return result;
}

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
    BellmanFordKernels::BellmanFordPerformance* d_Performance;
    unsigned* d_BigFrontiers;
    unsigned long long* d_LevelTime;
    gpuErrchk(cudaMalloc(&d_Performance, sizeof(BellmanFordKernels::BellmanFordPerformance)))
    gpuErrchk(cudaMalloc(&d_BigFrontiers, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_LevelTime, sizeof(unsigned long long) * n))

    BellmanFordKernels::BellmanFordPerformance hostPerformance;
    hostPerformance.noLevels = 0;
    hostPerformance.bigFrontiers = d_BigFrontiers;
    hostPerformance.levelTime = d_LevelTime;
    gpuErrchk(cudaMemcpy(d_Performance, &hostPerformance, sizeof(BellmanFordKernels::BellmanFordPerformance), cudaMemcpyHostToDevice))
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
    gpuErrchk(cudaMemcpy(&hostPerformance, d_Performance, sizeof(BellmanFordKernels::BellmanFordPerformance), cudaMemcpyDeviceToHost))
    unsigned* bigFrontiers = new unsigned[hostPerformance.noLevels];
    gpuErrchk(cudaMemcpy(bigFrontiers, hostPerformance.bigFrontiers, sizeof(unsigned) * hostPerformance.noLevels, cudaMemcpyDeviceToHost))
    unsigned long long* levelTime = new unsigned long long[hostPerformance.noLevels + 1];
    gpuErrchk(cudaMemcpy(levelTime, hostPerformance.levelTime, sizeof(unsigned long long) * (hostPerformance.noLevels + 1), cudaMemcpyDeviceToHost))

    unsigned totalFrontiers = 0;
    unsigned long long total = 0;
    for (unsigned i = 0; i < hostPerformance.noLevels; ++i)
    {
        total += (levelTime[i + 1] - levelTime[i]);
    }
    double mult = static_cast<double>(total) / (result.time * 1000);
    for (unsigned i = 0; i < hostPerformance.noLevels; ++i)
    {
        unsigned long long took = (levelTime[i + 1] - levelTime[i]);
        std::cout << "LEVEL: " << i << " - Took: " << static_cast<double>(took) / mult << " - Frontier: " << bigFrontiers[i] << std::endl;
        totalFrontiers += bigFrontiers[i];
    }

    std::cout << "TOTAL NUMBER OF FRONTIERS: " << totalFrontiers << std::endl;

    delete[] bigFrontiers;
    delete[] levelTime;
    gpuErrchk(cudaFree(d_Performance))
    gpuErrchk(cudaFree(d_BigFrontiers))
    gpuErrchk(cudaFree(d_LevelTime))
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
