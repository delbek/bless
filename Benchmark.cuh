#pragma once

#include <filesystem>
#include <unordered_set>

#include "Common.cuh"
#include "CSR.cuh"
#include "SuiteSparseMatrixDownloader.hpp"
#include "BellmanFord.cuh"

struct Config
{
    Config(std::string directory, std::string matrixName)
    : directory(directory), matrixName(matrixName) {}

    std::string directory;
    std::string matrixName;
};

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
    
    void main(const Config& config);
    void test(const Config& config);
    std::vector<u32> constructSourceVertices(std::string filename, u32 n, u32* inversePermutation);

private:
    f64 run(const Matrix& matrix, const Config& config);
};

std::vector<u32> Benchmark::constructSourceVertices(std::string filename, u32 n, u32* inversePermutation)
{
    std::ifstream file(filename);
    if (!file.is_open())
    {
        throw std::runtime_error("Failed to open file from which to read source vertices.");
    }

    std::vector<u32> sources;

    u32 sourceVertex;
    while (file >> sourceVertex)
    {
        sources.emplace_back(inversePermutation[sourceVertex]);
    }
    file.close();

    return sources;
}

void Benchmark::main(const Config& config)
{
    SuiteSparseDownloader downloader;
    SuiteSparseDownloader::MatrixFilter filter;

    filter.names = {
        config.matrixName
    };

    std::vector<SuiteSparseDownloader::MatrixInfo> matrices = downloader.getMatrices(filter);
    downloader.downloadMatrices(config.directory, matrices);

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

        Matrix currentMatrix(matrix.installationPath, config.directory + matrix.name + ".txt", matrix.numericSymmetry, matrix.isBinary);
        f64 time = run(currentMatrix, config);
        std::cout << "Time: " << time << " ms." << std::endl;
        std::cout << "************************************************************************************************************************" << std::endl;
    }
}

void Benchmark::test(const Config& config)
{
    SuiteSparseDownloader downloader;
    SuiteSparseDownloader::MatrixFilter filter;

    filter.names = {
        //config.matrixName
        "com-Friendster.mtx_weighted",
        "GAP-twitter.mtx_weighted",
        "GAP-kron.mtx_weighted",
        "GAP-web.mtx_weighted",
        "mawi_201512020330.mtx_weighted",
        "it-2004.mtx_weighted",
        "uk-2005.mtx_weighted",
        "webbase-2001.mtx_weighted"
    };

    std::vector<SuiteSparseDownloader::MatrixInfo> matrices;
    for (const auto& name: filter.names.value())
    {
        SuiteSparseDownloader::MatrixInfo matrix{};
        matrix.name = name;
        matrix.isBinary = false;
        matrix.numericSymmetry = 0;
        matrix.installationPath = config.directory + matrix.name + ".mtx";
        matrix.isValid = true;
        matrices.emplace_back(matrix);
    }

    f64 avg = 0;
    u32 count = 0;

    std::cout << "************************************************************************************************************************" << std::endl;
    for (u32 i = 0; i < matrices.size(); ++i)
    {
        const auto& matrix = matrices[i];
        std::cout << "Graph valid: " << matrix.isValid << std::endl;
        if (!matrix.isValid) continue;

        ++count;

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

        Matrix currentMatrix(matrix.installationPath, config.directory + matrix.name + ".txt", matrix.numericSymmetry, matrix.isBinary);
        f64 time = run(currentMatrix, config);
        std::cout << "Time: " << time << " ms." << std::endl;
        avg += time;
        std::cout << "************************************************************************************************************************" << std::endl;
    }
    std::cout << "Average: " << avg / count << std::endl;
    std::cout << "************************************************************************************************************************" << std::endl;
}

f64 Benchmark::run(const Matrix& matrix, const Config& config)
{
    // binary names
    std::string csrBinaryName = matrix.filename + "_csr.bin";
    //

    // csr
    f64 start = omp_get_wtime();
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
    std::cout << "CSR construction completed in: " << omp_get_wtime() - start << " seconds." << std::endl;
    //
    
    //csr->createDirectedWeightedGraph(matrix.filename + "_weighted.mtx", 1, 255);
    
    start = omp_get_wtime();
    u32* inversePermutation;
    if (!LIGHTWEIGHT_PREPROCESSING)
    {
        inversePermutation = csr->bfsOrder();
    }
    else
    {
        inversePermutation = csr->naturalOrder();
    }
    std::cout << "Reordering completed in: " << omp_get_wtime() - start << " seconds." << std::endl;

    u32* permutation = new u32[csr->getN()];
    for (u32 old = 0; old < csr->getN(); ++old)
    {
        permutation[inversePermutation[old]] = old; // new -> old
    }
    std::vector<u32> sources = constructSourceVertices(matrix.sourceFile, csr->getN(), inversePermutation);
    if (sources.size() == 0)
    {
        throw std::runtime_error("No valid source was found.");
    }

    start = omp_get_wtime();
    csr->createVirtualGraph(32);
    std::cout << "Virtual graph constructed in: " << omp_get_wtime() - start << " seconds." << std::endl;

    BellmanFord bf(csr);
 
    std::cout << "------------------------------------------" << std::endl;

    auto results = bf.bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingV2PersistingMultiSource(sources);

    std::cout << "------------------------------------------" << std::endl;
    
    f64 average = 0;
    for (u32 s = 0; s < sources.size(); ++s)
    {
        u32 noVisited = 0;
        for (u32 i = 0; i < csr->getN(); ++i)
        {
            if (results[s].distances[i] != UNSIGNED_MAX)
            {
                ++noVisited;
            }
        }
        f64 landmarkTime = results[s].landmarkTook * 1000;
        f64 time = results[s].time * 1000;
        std::cout << "Source: " << permutation[sources[s]] << " - Visited: " << noVisited << " - Landmark Took: " << landmarkTime << " - Total: " << time << " milliseconds." << std::endl;
        delete[] results[s].distances;
        average += time;
    }
    average /= results.size();

    delete csr;
    delete[] inversePermutation;
    delete[] permutation;

    return average;
}
