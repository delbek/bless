#pragma once

#include <filesystem>
#include <unordered_set>

#include "Common.cuh"
#include "CSR.cuh"
#include "SuiteSparseMatrixDownloader.hpp"
#include "BellmanFord.cuh"
#include "DeltaStepping.cuh"

struct Matrix
{
    Matrix(std::string filename, std::string sourceFile, bool undirected, bool binary)
    : filename(filename),
      sourceFile(sourceFile),
      undirected(undirected),
      binary(binary) {}

    std::string filename;
    std::string sourceFile;
    bool undirected;
    bool binary;
};

class Benchmark
{
public:
    Benchmark() = default;
    Benchmark(const Benchmark& other) = delete;
    Benchmark(Benchmark&& other) noexcept = delete;
    Benchmark& operator=(const Benchmark& other) = delete;
    Benchmark& operator=(Benchmark&& other) noexcept = delete;
    ~Benchmark() = default;
    
    void main();
    void test();

private:
    double run(const Matrix& matrix);
};

void Benchmark::main()
{
    SuiteSparseDownloader downloader;
    SuiteSparseDownloader::MatrixFilter filter;

    filter.names = {
        "GAP-twitter"
    };

    std::vector<SuiteSparseDownloader::MatrixInfo> matrices = downloader.getMatrices(filter);
    downloader.downloadMatrices(DIRECTORY, matrices);

    std::cout << "************************************************************************************************************************" << std::endl;
    for (const auto& matrix: matrices)
    {
        std::cout << "Graph valid: " << matrix.isValid << std::endl;
        if (!matrix.isValid) continue;

        std::cout
            << "id: "               << matrix.id               << '\n'
            << "groupName: "        << matrix.groupName        << '\n'
            << "name: "             << matrix.name             << '\n'
            << "rows: "             << matrix.rows             << '\n'
            << "cols: "             << matrix.cols             << '\n'
            << "nonzeros: "         << matrix.nonzeros         << '\n'
            << "isReal: "           << (matrix.isReal ? "true" : "false") << '\n'
            << "isBinary: "         << (matrix.isBinary ? "true" : "false") << '\n'
            << "is2d3d: "           << (matrix.is2d3d ? "true" : "false") << '\n'
            << "isPosDef: "         << (matrix.isPosDef ? "true" : "false") << '\n'
            << "patternSymmetry: "  << (matrix.patternSymmetry ? "true" : "false")  << '\n'
            << "numericSymmetry: "  << (matrix.numericSymmetry ? "true" : "false")  << '\n'
            << "kind: "             << matrix.kind             << '\n'
            << "downloadLink: "     << matrix.downloadLink     << '\n'
            << "installationPath: " << matrix.installationPath << '\n'
            << "----------------------------------------" << std::endl;

        Matrix currentMatrix(matrix.installationPath, DIRECTORY + matrix.name + ".txt", matrix.numericSymmetry, matrix.isBinary);
        double time = run(currentMatrix);
        std::cout << "Time: " << time << " ms." << std::endl;
        std::cout << "************************************************************************************************************************" << std::endl;
    }
}

void Benchmark::test()
{
    SuiteSparseDownloader downloader;
    SuiteSparseDownloader::MatrixFilter filter;

    filter.names = {
        //"webbase-2001.mtx_weighted",
        "GAP-twitter",
        "GAP-kron",
        "com-Friendster.mtx_weighted"
        //"GAP-web",
        //"it-2004.mtx_weighted",
        //"GAP-urand"
    };

    std::vector<SuiteSparseDownloader::MatrixInfo> matrices;
    for (const auto& name: filter.names.value())
    {
        SuiteSparseDownloader::MatrixInfo matrix;
        matrix.name = name;
        matrix.isBinary = false;
        matrix.numericSymmetry = 0;
        matrix.installationPath = DIRECTORY + matrix.name + ".mtx";
        matrix.isValid = true;
        matrices.emplace_back(matrix);
    }

    std::cout << "************************************************************************************************************************" << std::endl;
    for (const auto& matrix: matrices)
    {
        std::cout << "Graph valid: " << matrix.isValid << std::endl;
        if (!matrix.isValid) continue;

        std::cout
            << "id: "               << matrix.id               << '\n'
            << "groupName: "        << matrix.groupName        << '\n'
            << "name: "             << matrix.name             << '\n'
            << "rows: "             << matrix.rows             << '\n'
            << "cols: "             << matrix.cols             << '\n'
            << "nonzeros: "         << matrix.nonzeros         << '\n'
            << "isReal: "           << (matrix.isReal ? "true" : "false") << '\n'
            << "isBinary: "         << (matrix.isBinary ? "true" : "false") << '\n'
            << "is2d3d: "           << (matrix.is2d3d ? "true" : "false") << '\n'
            << "isPosDef: "         << (matrix.isPosDef ? "true" : "false") << '\n'
            << "patternSymmetry: "  << (matrix.patternSymmetry ? "true" : "false")  << '\n'
            << "numericSymmetry: "  << (matrix.numericSymmetry ? "true" : "false")  << '\n'
            << "kind: "             << matrix.kind             << '\n'
            << "downloadLink: "     << matrix.downloadLink     << '\n'
            << "installationPath: " << matrix.installationPath << '\n'
            << "----------------------------------------" << std::endl;

        Matrix currentMatrix(matrix.installationPath, DIRECTORY + matrix.name + ".txt", matrix.numericSymmetry, matrix.isBinary);
        double time = run(currentMatrix);
        std::cout << "Time: " << time << " ms." << std::endl;
        std::cout << "************************************************************************************************************************" << std::endl;
    }
}

double Benchmark::run(const Matrix& matrix)
{
    // binary names
    std::string csrBinaryName = matrix.filename + "_csr.bin";
    //

    // csr
    double startCSR = omp_get_wtime();
    std::cout << "CSR construction started." << std::endl;
    CSR<V>* csr;
    if (std::filesystem::exists(std::filesystem::path(csrBinaryName)))
    {
        csr = new CSR<V>;
        csr->constructFromBinary(csrBinaryName);
    }
    else
    {
        csr = new CSR<V>(matrix.filename, matrix.undirected, matrix.binary);
        csr->saveToBinary(csrBinaryName);
    }
    double endCSR = omp_get_wtime();
    std::cout << "CSR construction completed in: " << endCSR - startCSR << " seconds." << std::endl;
    //
    
    //csr->createDirectedWeightedGraph(matrix.filename + "_weighted.mtx");

    unsigned* inverse = csr->degreeOrder();
    csr->sortAdjById();

    /*
    unsigned noParts = 7;
    unsigned* parts = csr->partition(noParts);
    unsigned* inverse = csr->partitionOrderWithDegreeSort(parts, noParts);
    */

    unsigned source = inverse[5000];

    csr->createVirtualGraph(128);

    BellmanFord bf(csr);
    DeltaStepping ds(csr);

    std::cout << "------------------------------------------" << std::endl;
    auto filtered = bf.bellmanFordIntFiltered(source);
    std::cout << "Filtered: " << filtered.time * 1000 << " milliseconds." << std::endl;

    std::cout << "------------------------------------------" << std::endl;
    auto filteredLazy = bf.bellmanFordIntFilteredLazy(source);
    std::cout << "Filtered Lazy: " << filteredLazy.time * 1000 << " milliseconds." << std::endl;

    std::cout << "------------------------------------------" << std::endl;
    auto filteredLazyVirtual = bf.bellmanFordIntFilteredLazyVirtual(source);
    std::cout << "Filtered Lazy Virtual: " << filteredLazyVirtual.time * 1000 << " milliseconds." << std::endl;

    /*
    std::cout << "------------------------------------------" << std::endl;
    auto filteredLazyVirtualIndegreeCaching = bf.bellmanFordIntFilteredLazyVirtualIndegreeCaching(source);
    std::cout << "Filtered Lazy Virtual Indegree Caching: " << filteredLazyVirtualIndegreeCaching.time * 1000 << " milliseconds." << std::endl;

    std::cout << "------------------------------------------" << std::endl;
    auto filteredLazyVirtualPartition = bf.bellmanFordIntFilteredLazyVirtualPartition(source, noParts, parts);
    std::cout << "Filtered Lazy Virtual Partition: " << filteredLazyVirtualPartition.time * 1000 << " milliseconds." << std::endl;

    std::cout << "------------------------------------------" << std::endl;
    auto nearFar = ds.nearFar(source);
    std::cout << "Near Far: " << nearFar.time * 1000 << " milliseconds." << std::endl;
    */

    std::cout << "------------------------------------------" << std::endl;

    verifyCorrectness(csr->getN(), filteredLazy.distances, filteredLazyVirtual.distances);
    /*
    verifyCorrectness(csr->getN(), filteredLazy.distances, filteredLazyVirtualIndegreeCaching.distances);
    verifyCorrectness(csr->getN(), filteredLazy.distances, filteredLazyVirtualPartition.distances);
    verifyCorrectness(csr->getN(), filteredLazy.distances, nearFar.distances);
    */

    unsigned visited = 0;
    for (unsigned i = 0; i < csr->getN(); ++i)
    {
        if (filteredLazy.distances[i] != UNSIGNED_MAX)
        {
            ++visited;
        }
    }
    std::cout << "Total visited: " << visited << std::endl;

    delete csr;
    //delete[] parts;
    
    delete[] filtered.distances;
    delete[] filteredLazy.distances;
    delete[] filteredLazyVirtual.distances;
    /*
    delete[] filteredLazyVirtualIndegreeCaching.distances;
    delete[] filteredLazyVirtualPartition.distances;
    delete[] nearFar.distances;
    */

    return 0;
}
