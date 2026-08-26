#pragma once

#include <array>

#include "Common.cuh"
#include "CSR.cuh"
#include "DeltaSteppingKernels.cuh"

class DeltaStepping
{
public:
    DeltaStepping(CSR<V>* csr)
    : csr(csr) {}
	DeltaStepping(const DeltaStepping& other) = delete;
	DeltaStepping(DeltaStepping&& other) noexcept = delete;
	DeltaStepping& operator=(const DeltaStepping& other) = delete;
	DeltaStepping& operator=(DeltaStepping&& other) noexcept = delete;
	~DeltaStepping() = default;

    ShortestPathResult nearFar(unsigned source);

private:
    CSR<V>* csr;
};

ShortestPathResult DeltaStepping::nearFar(unsigned source)
{
    gpuErrchk(cudaSetDevice(0))

    unsigned n = csr->getN();
    unsigned nnz = csr->getNNZ();
    unsigned* rowPtrs = csr->getRowPtrs();
    unsigned* cols = csr->getCols();
    unsigned* vals = reinterpret_cast<unsigned*>(csr->getVals());

    unsigned long long weightSum = 0;
    for (unsigned i = 0; i < nnz; ++i)
    {
        weightSum += vals[i];
    }
    double avgWeight = static_cast<double>(weightSum) / nnz;
    double avgDegree = static_cast<double>(nnz) / n;
    unsigned constant = 20;
    unsigned delta = static_cast<unsigned>(constant * std::max(1.0, std::round(avgWeight / avgDegree)));
    std::cout << "Starting delta: " << delta << std::endl;

    unsigned* deltaOffsets = csr->deltaOffsets(delta);

    ShortestPathResult result;
    result.distances = new unsigned[n];
    std::fill(result.distances, result.distances + n, UNSIGNED_MAX);
    result.distances[source] = 0;

    auto allocateSharedMemory = [](int blockSize) -> size_t
    {
        return 0;
    };

    void* kernelPtr = (void*)DeltaSteppingKernels::nearFarEdgeSep;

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

    std::cout << "Grid size: " << gridSize << " - Block size: " << blockSize << std::endl;
    std::cout << "No total warps: " << gridSize * blockSize / WARP_SIZE << std::endl;
    std::cout << "No warps per block: " << blockSize / WARP_SIZE << std::endl;

    unsigned* d_N;
    unsigned* d_RowPtrs;
    unsigned* d_Cols;
    unsigned* d_Vals;
    unsigned* d_Offsets;
    unsigned* d_Delta;
    unsigned* d_Distances;
    unsigned* d_DistancesNext;
    unsigned* d_Far;
    unsigned* d_Near;
    unsigned* d_Cont;
    unsigned* d_Frontier;
    unsigned* d_FrontierNextSize;
    DeltaSteppingKernels::DeltaSteppingPerformance* d_Performance;

    unsigned noWords = (n + 31) / 32;

    // data structure
    gpuErrchk(cudaMalloc(&d_N, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_RowPtrs, sizeof(unsigned) * (n + 1)))
    gpuErrchk(cudaMalloc(&d_Cols, sizeof(unsigned) * nnz))
    gpuErrchk(cudaMalloc(&d_Vals, sizeof(unsigned) * nnz))
    gpuErrchk(cudaMalloc(&d_Offsets, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_Delta, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_Distances, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_DistancesNext, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_Far, sizeof(unsigned) * noWords))
    gpuErrchk(cudaMalloc(&d_Near, sizeof(unsigned) * noWords))
    gpuErrchk(cudaMalloc(&d_Cont, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_Frontier, sizeof(unsigned) * n))
    gpuErrchk(cudaMalloc(&d_FrontierNextSize, sizeof(unsigned)))
    gpuErrchk(cudaMalloc(&d_Performance, sizeof(DeltaSteppingKernels::DeltaSteppingPerformance)))

    gpuErrchk(cudaMemcpy(d_N, &n, sizeof(unsigned), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_RowPtrs, rowPtrs, sizeof(unsigned) * (n + 1), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Cols, cols, sizeof(unsigned) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Vals, vals, sizeof(unsigned) * nnz, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Offsets, deltaOffsets, sizeof(unsigned) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Delta, &delta, sizeof(unsigned), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Distances, result.distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_DistancesNext, result.distances, sizeof(unsigned) * n, cudaMemcpyHostToDevice))

    gpuErrchk(cudaMemset(d_Far, 0, sizeof(unsigned) * noWords))
    gpuErrchk(cudaMemset(d_Near, 0, sizeof(unsigned) * noWords))

    unsigned idx = source / 32;
    unsigned value = (1 << (source % 32));
    gpuErrchk(cudaMemcpy(d_Frontier, &source, sizeof(unsigned), cudaMemcpyHostToDevice))
    gpuErrchk(cudaMemcpy(d_Near + idx, &value, sizeof(unsigned), cudaMemcpyHostToDevice))

    std::array<void*, 14> args =
    {
        (void*)&d_N,
        (void*)&d_RowPtrs,
        (void*)&d_Cols,
        (void*)&d_Vals,
        (void*)&d_Offsets,
        (void*)&d_Delta,
        (void*)&d_Distances,
        (void*)&d_DistancesNext,
        (void*)&d_Far,
        (void*)&d_Near,
        (void*)&d_Cont,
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

    DeltaSteppingKernels::DeltaSteppingPerformance performance;
    gpuErrchk(cudaMemcpy(&performance, d_Performance, sizeof(DeltaSteppingKernels::DeltaSteppingPerformance), cudaMemcpyDeviceToHost))
    std::cout << "No levels: " << performance.noLevels << std::endl;
    std::cout << "No frontiers: " << performance.noFrontiers << std::endl;
    gpuErrchk(cudaFree(d_Performance))

    gpuErrchk(cudaFree(d_N))
    gpuErrchk(cudaFree(d_RowPtrs))
    gpuErrchk(cudaFree(d_Cols))
    gpuErrchk(cudaFree(d_Vals))
    gpuErrchk(cudaFree(d_Offsets))
    gpuErrchk(cudaFree(d_Delta))
    gpuErrchk(cudaFree(d_Distances))
    gpuErrchk(cudaFree(d_DistancesNext))
    gpuErrchk(cudaFree(d_Far))
    gpuErrchk(cudaFree(d_Near))
    gpuErrchk(cudaFree(d_Cont))
    gpuErrchk(cudaFree(d_Frontier))
    gpuErrchk(cudaFree(d_FrontierNextSize))

    delete[] deltaOffsets;

    return result;
}
