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
        "mawi_201512012345"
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
        //"nlpkkt160.mtx_weighted",
        //"Freescale1.mtx_weighted",
        //"mawi_201512012345.mtx_weighted",
        //"com-LiveJournal.mtx_weighted",
        //"indochina-2004.mtx_weighted",
        //"soc-LiveJournal1.mtx_weighted",
        //"uk-2002.mtx_weighted",
        //"in-2004.mtx_weighted",
        //"hollywood-2009.mtx_weighted",
        //"arabic-2005.mtx_weighted",
        //"eu-2005.mtx_weighted",
        //"amazon-2008.mtx_weighted",
        //"com-Orkut.mtx_weighted",
        //"com-Youtube.mtx_weighted",
        //"wb-edu.mtx_weighted",
        //"patents.mtx_weighted",
        
        "com-Friendster.mtx_weighted",
        "GAP-twitter",
        "GAP-kron",
        "GAP-urand",
        "GAP-web",
        "mawi_201512020330",
        "it-2004.mtx_weighted",
        "nlpkkt240.mtx_weighted",
        "uk-2005.mtx_weighted"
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

    unsigned* inverse = csr->indegreeOrder();
    unsigned source = inverse[5000]; // 37457414
    csr->sortAdjById();

    csr->createVirtualGraph(128);

    BellmanFord bf(csr);
    DeltaStepping ds(csr);
 
    /*
    unsigned k = 512;
    std::cout << "No landmark vertices: " << k << std::endl;
    */

    /*
    double preprocessing = omp_get_wtime();
    unsigned* vertices = csr->findLandmarkVerticesCovering(k);
    unsigned* landmarks = bf.bellmanFordIntFilteredLazyVirtualFullCoherentAPSPSubgraph(vertices, k);
    csr->addShortcutEdges(landmarks, vertices, k);
    delete[] inverse;
    inverse = csr->indegreeOrder();
    source = inverse[source];
    csr->sortAdjById();
    csr->createVirtualGraph(128);
    delete[] vertices;
    delete[] landmarks;
    std::cout << "Preprocessing took: " << omp_get_wtime() - preprocessing << " seconds." << std::endl;
    */

    /*
    double preprocessing = omp_get_wtime();
    unsigned* vertices = csr->findLandmarkVerticesCovering(k);
    std::cout << "Preprocessing took: " << omp_get_wtime() - preprocessing << " seconds." << std::endl;
    std::cout << "------------------------------------------" << std::endl;
    auto filteredLandmark = bf.bellmanFordIntFilteredLazyVirtualFullCoherentLandmark(source, vertices, k);
    std::cout << "Filtered Lazy Virtual (Full Coherent) Landmark: " << filteredLandmark.time * 1000 << " milliseconds." << std::endl;
    delete[] vertices;
    */
    
    std::cout << "------------------------------------------" << std::endl;
    auto filtered = bf.bellmanFordIntFiltered(source);
    std::cout << "Filtered: " << filtered.time * 1000 << " milliseconds." << std::endl;

    /*
    std::cout << "------------------------------------------" << std::endl;
    auto filteredLazyVirtualFullCoherent = bf.bellmanFordIntFilteredLazyVirtualFullCoherent(source);
    std::cout << "Filtered Lazy Virtual (Full Coherent): " << filteredLazyVirtualFullCoherent.time * 1000 << " milliseconds." << std::endl;

    std::cout << "------------------------------------------" << std::endl;
    auto filteredLazyVirtualFullCoherentSkipperPersisting = bf.bellmanFordIntFilteredLazyVirtualFullCoherentSkipperPersisting(source);
    std::cout << "Filtered Lazy Virtual (Full Coherent) Skipper Persisting: " << filteredLazyVirtualFullCoherentSkipperPersisting.time * 1000 << " milliseconds." << std::endl;

    std::cout << "------------------------------------------" << std::endl;
    auto pstepping = bf.bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingPersisting(source);
    std::cout << "Filtered Lazy Virtual (Full Coherent) P-Stepping Persisting: " << pstepping.time * 1000 << " milliseconds." << std::endl;

    std::cout << "------------------------------------------" << std::endl;
    auto psteppingChained = bf.bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingChainedPersisting(source);
    std::cout << "Filtered Lazy Virtual (Full Coherent) P-Stepping Chained Persisting: " << psteppingChained.time * 1000 << " milliseconds." << std::endl;
    */

    std::cout << "------------------------------------------" << std::endl;
    auto psteppingV2 = bf.bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingV2Persisting(source);
    std::cout << "Filtered Lazy Virtual (Full Coherent) P-Stepping V2 Persisting: " << psteppingV2.time * 1000 << " milliseconds." << std::endl;

    std::cout << "------------------------------------------" << std::endl;
    auto psteppingV2IndegreeAtomic = bf.bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingV2IndegreeAtomicPersisting(source);
    std::cout << "Filtered Lazy Virtual (Full Coherent) P-Stepping V2 Indegree Atomic Persisting: " << psteppingV2IndegreeAtomic.time * 1000 << " milliseconds." << std::endl;

    /*
    std::cout << "------------------------------------------" << std::endl;
    auto psteppingV2Switching = bf.bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingV2SwitchingPersisting(source);
    std::cout << "Filtered Lazy Virtual (Full Coherent) P-Stepping V2 Switching Persisting: " << psteppingV2Switching.time * 1000 << " milliseconds." << std::endl;

    std::cout << "------------------------------------------" << std::endl;
    auto psteppingV2Parent = bf.bellmanFordIntFilteredLazyVirtualFullCoherentPSteppingV2ParentPersisting(source);
    std::cout << "Filtered Lazy Virtual (Full Coherent) P-Stepping V2 Parent Persisting: " << psteppingV2Parent.time * 1000 << " milliseconds." << std::endl;

    std::cout << "------------------------------------------" << std::endl;
    auto filteredLazyVirtualNotCoherent = bf.bellmanFordIntFilteredLazyVirtualNotCoherent(source);
    std::cout << "Filtered Lazy Virtual (Not Coherent): " << filteredLazyVirtualNotCoherent.time * 1000 << " milliseconds." << std::endl;

    std::cout << "------------------------------------------" << std::endl;
    csr->markCoherentVertices();
    auto filteredLazyVirtualHybridCoherent = bf.bellmanFordIntFilteredLazyVirtualHybridCoherent(source);
    std::cout << "Filtered Lazy Virtual (Hybrid Coherent): " << filteredLazyVirtualHybridCoherent.time * 1000 << " milliseconds." << std::endl;
    
    std::cout << "------------------------------------------" << std::endl;
    auto nearFar = ds.nearFar(source);
    std::cout << "Near Far: " << nearFar.time * 1000 << " milliseconds." << std::endl;
    */

    std::cout << "------------------------------------------" << std::endl;

    /*
    verifyCorrectness(csr->getN(), filtered.distances, filteredLandmark.distances);
    verifyCorrectness(csr->getN(), filtered.distances, filteredLazyVirtualFullCoherent.distances);
    verifyCorrectness(csr->getN(), filtered.distances, filteredLazyVirtualFullCoherentSkipperPersisting.distances);
    verifyCorrectness(csr->getN(), filtered.distances, pstepping.distances);
    verifyCorrectness(csr->getN(), filtered.distances, psteppingChained.distances);
    */
    verifyCorrectness(csr->getN(), filtered.distances, psteppingV2.distances);
    verifyCorrectness(csr->getN(), filtered.distances, psteppingV2IndegreeAtomic.distances);
    /*
    verifyCorrectness(csr->getN(), filtered.distances, psteppingV2Switching.distances);
    verifyCorrectness(csr->getN(), filtered.distances, psteppingV2Parent.distances);
    verifyCorrectness(csr->getN(), filtered.distances, filteredLazyVirtualNotCoherent.distances);
    verifyCorrectness(csr->getN(), filtered.distances, filteredLazyVirtualHybridCoherent.distances);
    verifyCorrectness(csr->getN(), filtered.distances, nearFar.distances);
    */

    unsigned visited = 0;
    for (unsigned i = 0; i < csr->getN(); ++i)
    {
        if (filtered.distances[i] != UNSIGNED_MAX)
        {
            ++visited;
        }
    }
    std::cout << "Total visited: " << visited << std::endl;

    delete csr;
    delete[] inverse;
    
    delete[] filtered.distances;
    /*
    delete[] filteredLandmark.distances;
    delete[] filteredLazyVirtualFullCoherent.distances;
    delete[] filteredLazyVirtualFullCoherentSkipperPersisting.distances;
    delete[] pstepping.distances;
    delete[] psteppingChained.distances;
    */
    delete[] psteppingV2.distances;
    delete[] psteppingV2IndegreeAtomic.distances;
    /*
    delete[] psteppingV2Switching.distances;
    delete[] psteppingV2Parent.distances;
    delete[] filteredLazyVirtualNotCoherent.distances;
    delete[] filteredLazyVirtualHybridCoherent.distances;
    delete[] nearFar.distances;
    */

    return 0;
}
