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
    std::vector<unsigned> constructSourceVertices(std::string filename, unsigned n, unsigned* inversePermutation);

private:
    double run(const Matrix& matrix, const Config& config);
};

std::vector<unsigned> Benchmark::constructSourceVertices(std::string filename, unsigned n, unsigned* inversePermutation)
{
    std::ifstream file(filename);
    if (!file.is_open())
    {
        throw std::runtime_error("Failed to open file from which to read source vertices.");
    }

    std::vector<unsigned> sources;

    unsigned sourceVertex;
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
        double time = run(currentMatrix, config);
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
        "GAP-urand.mtx_weighted",
        "GAP-web.mtx_weighted",
        "mawi_201512020330.mtx_weighted",
        "it-2004.mtx_weighted",
        "nlpkkt240.mtx_weighted",
        "uk-2005.mtx_weighted"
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

    double avg = 0;
    unsigned count = 0;

    std::cout << "************************************************************************************************************************" << std::endl;
    for (unsigned i = 0; i < matrices.size(); ++i)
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
        double time = run(currentMatrix, config);
        std::cout << "Time: " << time << " ms." << std::endl;
        avg += time;
        std::cout << "************************************************************************************************************************" << std::endl;
    }
    std::cout << "Average: " << avg / count << std::endl;
    std::cout << "************************************************************************************************************************" << std::endl;
}

double Benchmark::run(const Matrix& matrix, const Config& config)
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
    
    //csr->createDirectedWeightedGraph(matrix.filename + "_weighted.mtx", 1, 255);
    
    unsigned* inversePermutation = csr->bfsOrder();
    unsigned* permutation = new unsigned[csr->getN()];
    for (unsigned old = 0; old < csr->getN(); ++old)
    {
        permutation[inversePermutation[old]] = old; // new -> old
    }
    std::vector<unsigned> sources = constructSourceVertices(matrix.sourceFile, csr->getN(), inversePermutation);
    if (sources.size() == 0)
    {
        throw std::runtime_error("No valid source was found.");
    }
    
    csr->sortAdjById();
    csr->createVirtualGraph(32);

    BellmanFord bf(csr);
 
    std::cout << "------------------------------------------" << std::endl;

    auto results = bf.bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingV2PersistingMultiSource(sources);

    std::cout << "------------------------------------------" << std::endl;

    /*
    for (unsigned i = 0; i < sources.size(); ++i)
    {
        verifyCorrectness(csr->getN(), reference[i].distances, results[i].distances);
    }
    */
    
    double average = 0;
    for (unsigned s = 0; s < sources.size(); ++s)
    {
        unsigned noVisited = 0;
        for (unsigned i = 0; i < csr->getN(); ++i)
        {
            if (results[s].distances[i] != UNSIGNED_MAX)
            {
                ++noVisited;
            }
        }
        double landmarkTime = results[s].landmarkTook * 1000;
        double time = results[s].time * 1000;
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
