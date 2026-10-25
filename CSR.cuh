#pragma once

#include <fstream>
#include <string>
#include <vector>
#include <algorithm>
#include <iostream>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <numeric>
#include <stdexcept>
#include <queue>

// Gorder
#include "Graph.h"
// Gorder

template <class T>
class CSR
{
public:
	CSR() = default;
	CSR(std::string filename, bool undirected, bool binary);
	CSR(const CSR& other) = delete;
	CSR(CSR&& other) noexcept = delete;
	CSR& operator=(const CSR& other) = delete;
	CSR& operator=(CSR&& other) noexcept = delete;
	~CSR();

	void constructFromBinary(std::string filename);
    void saveToBinary(std::string filename);

	[[nodiscard]] inline unsigned& getN() {return m_N;}
	[[nodiscard]] inline unsigned& getNNZ() {return m_NNZ;}
	[[nodiscard]] inline unsigned*& getRowPtrs() {return m_RowPtrs;}
	[[nodiscard]] inline unsigned*& getCols() {return m_Cols;}
    [[nodiscard]] inline T*& getVals() {return m_Vals;}

	unsigned* outdegreeOrder(bool ascending = true);
	unsigned* indegreeOrder(bool ascending = true);
	void sortAdjByWeight(bool ascending = true);
	void sortAdjById(bool ascending = true);
	void sortAdjByIndegree(bool ascending = true);
	unsigned* deltaOffsets(unsigned delta);
	unsigned findPseudoPeripheralNode(CSR<T>* csr, unsigned noTrials, unsigned startNode);
	unsigned* partialRCM(unsigned cutoff);
	unsigned* gorder(unsigned windowSize);
	CSR<T>* symmetrize();
	std::vector<std::pair<unsigned, unsigned>> computeIndegrees();
	CSR<T>* getCSC();

	// for virtual graph
	[[nodiscard]] inline unsigned& getVirtualN() {return m_VirtualN;}
	[[nodiscard]] inline unsigned*& getVirtualRowPtrs() {return m_VirtualRowPtrs;}
	[[nodiscard]] inline unsigned*& getVirtualToReal() {return m_VirtualToReal;}
	[[nodiscard]] inline unsigned*& getRealPtrs() {return m_RealPtrs;}
	void createVirtualGraph(unsigned maxDegree);
	// for virtual graph

	unsigned* findLandmarkVerticesCovering(unsigned k);
	void addShortcutEdges(T* landmarks, unsigned* vertices, unsigned k);

	void markCoherentVertices();

	void createDirectedWeightedGraph(const std::string& filename);

private:
	bool permutationCheck(unsigned* inversePermutation);
	void applyPermutation(unsigned* inversePermutation);

private:
	unsigned m_N;
	unsigned m_NNZ;

	unsigned* m_RowPtrs;
	unsigned* m_Cols;
    T* m_Vals;

	// for virtual graph
	unsigned m_VirtualN;
	unsigned* m_VirtualRowPtrs;
	unsigned* m_VirtualToReal;
	unsigned* m_RealPtrs;
	// for virtual graph
};

template <class T>
CSR<T>::CSR(std::string filename, bool undirected, bool binary)
{
	std::ifstream file(filename);
	if (!file.is_open())
	{
		throw std::runtime_error("Failed to open file from which to construct CSR.");
	}

	while (file.peek() == '%')
	{
		file.ignore(2048, '\n');
	}

	unsigned noLines;

	file >> m_N >> m_N >> noLines;

	std::vector<std::vector<std::pair<unsigned, T>>> adjList(m_N);

	unsigned i, j;
	T value;
	m_NNZ = 0;
	double read;
	for (unsigned iter = 0; iter < noLines; ++iter)
	{
		file >> i >> j;
		if (!binary) file >> read;
		else read = 1;
		if (i == j || read == 0) continue;

		value = static_cast<T>(read);
		--i;
		--j;

		adjList[i].emplace_back(j, value);
		++m_NNZ;

		if (undirected)
		{
			++m_NNZ;
			adjList[j].emplace_back(i, value);
		}
	}
	file.close();

	std::cout << "Number of vertices: " << m_N << std::endl;
	std::cout << "Number of edges: " << m_NNZ << std::endl;
	std::cout << "Sparsity: " << std::fixed << static_cast<double>(m_NNZ) / (static_cast<double>(m_N) * static_cast<double>(m_N)) << std::endl;

	m_RowPtrs = new unsigned[m_N + 1];
	m_Cols = new unsigned[m_NNZ];
    m_Vals = new T[m_NNZ];
	m_VirtualRowPtrs = nullptr;
	m_VirtualToReal = nullptr;
	m_RealPtrs = nullptr;

	m_RowPtrs[0] = 0;
	for (unsigned i = 0; i < m_N; ++i)
	{
		m_RowPtrs[i + 1] = adjList[i].size();
	}

	for (unsigned i = 0; i < m_N; ++i)
	{
		m_RowPtrs[i + 1] += m_RowPtrs[i];
		for (unsigned nnz = 0; nnz < adjList[i].size(); ++nnz)
		{
			m_Cols[m_RowPtrs[i] + nnz] = adjList[i][nnz].first;
            m_Vals[m_RowPtrs[i] + nnz] = adjList[i][nnz].second;
		}
	}
}

template <class T>
CSR<T>::~CSR()
{
	delete[] m_RowPtrs;
	delete[] m_Cols;
    delete[] m_Vals;

	delete[] m_VirtualRowPtrs;
	delete[] m_VirtualToReal;
	delete[] m_RealPtrs;
}

template <class T>
void CSR<T>::saveToBinary(std::string filename)
{
    std::ofstream out(filename, std::ios::binary);

    out.write(reinterpret_cast<const char*>(&m_N), (sizeof(unsigned)));
    out.write(reinterpret_cast<const char*>(&m_NNZ), (sizeof(unsigned)));

    out.write(reinterpret_cast<const char*>(m_RowPtrs), (sizeof(unsigned) * (m_N + 1)));
    out.write(reinterpret_cast<const char*>(m_Cols), (sizeof(unsigned) * m_NNZ));
    out.write(reinterpret_cast<const char*>(m_Vals), (sizeof(T) * m_NNZ));

    out.close();
}

template <class T>
void CSR<T>::constructFromBinary(std::string filename)
{
    std::ifstream in(filename, std::ios::binary);

    in.read(reinterpret_cast<char*>(&m_N), sizeof(unsigned));
    in.read(reinterpret_cast<char*>(&m_NNZ), sizeof(unsigned));

    m_RowPtrs = new unsigned[m_N + 1];
    in.read(reinterpret_cast<char*>(m_RowPtrs), (sizeof(unsigned) * (m_N + 1)));

    m_Cols = new unsigned[m_NNZ];
    in.read(reinterpret_cast<char*>(m_Cols), (sizeof(unsigned) * m_NNZ));

    m_Vals = new T[m_NNZ];
    in.read(reinterpret_cast<char*>(m_Vals), (sizeof(T) * m_NNZ));

    in.close();

	std::cout << "Number of vertices: " << m_N << std::endl;
	std::cout << "Number of edges: " << m_NNZ << std::endl;
	std::cout << "Sparsity: " << std::fixed << static_cast<double>(m_NNZ) / (static_cast<double>(m_N) * static_cast<double>(m_N)) << std::endl;

	m_VirtualRowPtrs = nullptr;
	m_VirtualToReal = nullptr;
	m_RealPtrs = nullptr;
}

template <class T>
unsigned* CSR<T>::outdegreeOrder(bool ascending)
{
	unsigned* permutation = new unsigned[m_N];
	for (unsigned i = 0; i < m_N; ++i)
	{
		permutation[i] = i;
	}

	std::sort(permutation, permutation + m_N, [&](const auto& a, const auto& b)
	{
		unsigned aDegree = (m_RowPtrs[a + 1] - m_RowPtrs[a]);
		unsigned bDegree = (m_RowPtrs[b + 1] - m_RowPtrs[b]);
		return ascending ? (aDegree < bDegree) : (aDegree > bDegree);
	});

	unsigned* inversePermutation = new unsigned[m_N];
	for (unsigned i = 0; i < m_N; ++i)
	{
		inversePermutation[permutation[i]] = i;
	}
	applyPermutation(inversePermutation);

	delete[] permutation;
	return inversePermutation;
}

template <class T>
unsigned* CSR<T>::indegreeOrder(bool ascending)
{
	auto indegrees = std::move(this->computeIndegrees());

	unsigned* inversePermutation = new unsigned[m_N];

	std::sort(indegrees.begin(), indegrees.end(), [&](const auto& a, const auto& b)
	{
		return ascending ? (a.second < b.second) : (a.second > b.second);
	});

	for (unsigned i = 0; i < m_N; ++i)
	{
		inversePermutation[indegrees[i].first] = i;
	}
	applyPermutation(inversePermutation);

	return inversePermutation;
}

template <class T>
bool CSR<T>::permutationCheck(unsigned* inversePermutation)
{
	bool* check = new bool[m_N];
	std::fill(check, check + m_N, false);

	for (unsigned i = 0; i < m_N; ++i)
	{
		if (check[inversePermutation[i]] == true) return false;
		check[inversePermutation[i]] = true;
	}
	for (unsigned i = 0; i < m_N; ++i)
	{
		if (check[i] == false) return false;
	}
	delete[] check;
	
	return true;
}

template <class T>
void CSR<T>::applyPermutation(unsigned* inversePermutation)
{
	if (!permutationCheck(inversePermutation))
	{
		throw std::runtime_error("Permutation check has failed.");
	}

	unsigned* newRowPtrs = new unsigned[m_N + 1];
	std::fill(newRowPtrs, newRowPtrs + m_N + 1, 0);

	for (unsigned oldRow = 0; oldRow < m_N; ++oldRow)
	{
		unsigned newRow = inversePermutation[oldRow];
		newRowPtrs[newRow + 1] = m_RowPtrs[oldRow + 1] - m_RowPtrs[oldRow];
	}

	for (unsigned j = 0; j < m_N; ++j)
	{
		newRowPtrs[j + 1] += newRowPtrs[j];
	}

	unsigned* newCols = new unsigned[m_NNZ];
	T* newVals = new T[m_NNZ];

	for (unsigned oldRow = 0; oldRow < m_N; ++oldRow)
	{
		unsigned newRow = inversePermutation[oldRow];
		unsigned start = m_RowPtrs[oldRow];
		unsigned end = m_RowPtrs[oldRow + 1];

		for (unsigned nnz = start; nnz < end; ++nnz)
		{
			unsigned oldCol = m_Cols[nnz];
			unsigned newCol = inversePermutation[oldCol];
			T value = m_Vals[nnz];
			newCols[newRowPtrs[newRow] + (nnz - start)] = newCol;
			newVals[newRowPtrs[newRow] + (nnz - start)] = value;
		}
	}

	delete[] m_RowPtrs;
	delete[] m_Cols;
	delete[] m_Vals;

	m_RowPtrs = newRowPtrs;
	m_Cols = newCols;
	m_Vals = newVals;
}

template <class T>
void CSR<T>::sortAdjByWeight(bool ascending)
{
	#pragma omp parallel for num_threads(omp_get_max_threads()) schedule(dynamic, 2048)
	for (unsigned i = 0; i < m_N; ++i)
	{
		unsigned start = m_RowPtrs[i];
		unsigned end = m_RowPtrs[i + 1];
		std::vector<std::pair<unsigned, T>> adj(end - start); // move this outside the for, inside pragma omp parallel
		for (unsigned nnz = start; nnz < end; ++nnz)
		{
			adj[nnz - start] = {m_Cols[nnz], m_Vals[nnz]};
		}
		std::sort(adj.begin(), adj.end(), [&](const auto& a, const auto& b)
		{
			return ascending ? (a.second < b.second) : (a.second > b.second);
		});
		for (unsigned nnz = start; nnz < end; ++nnz)
		{
			m_Cols[nnz] = adj[nnz - start].first;
			m_Vals[nnz] = adj[nnz - start].second;
		}
	}
}

template <class T>
void CSR<T>::sortAdjById(bool ascending)
{
	#pragma omp parallel for num_threads(omp_get_max_threads()) schedule(dynamic, 2048)
	for (unsigned i = 0; i < m_N; ++i)
	{
		unsigned start = m_RowPtrs[i];
		unsigned end = m_RowPtrs[i + 1];
		std::vector<std::pair<unsigned, T>> adj(end - start); // move this outside the for, inside pragma omp parallel
		for (unsigned nnz = start; nnz < end; ++nnz)
		{
			adj[nnz - start] = {m_Cols[nnz], m_Vals[nnz]};
		}
		std::sort(adj.begin(), adj.end(), [&](const auto& a, const auto& b)
		{
			return ascending ? (a.first < b.first) : (a.first > b.first);
		});
		for (unsigned nnz = start; nnz < end; ++nnz)
		{
			m_Cols[nnz] = adj[nnz - start].first;
			m_Vals[nnz] = adj[nnz - start].second;
		}
	}
}

template <class T>
void CSR<T>::sortAdjByIndegree(bool ascending)
{
	auto indegrees = std::move(this->computeIndegrees());
	#pragma omp parallel for num_threads(omp_get_max_threads()) schedule(dynamic, 2048)
	for (unsigned i = 0; i < m_N; ++i)
	{
		unsigned start = m_RowPtrs[i];
		unsigned end = m_RowPtrs[i + 1];
		std::vector<std::pair<unsigned, T>> adj(end - start); // move this outside the for, inside pragma omp parallel
		for (unsigned nnz = start; nnz < end; ++nnz)
		{
			adj[nnz - start] = {m_Cols[nnz], m_Vals[nnz]};
		}
		std::sort(adj.begin(), adj.end(), [&](const auto& a, const auto& b)
		{
			return ascending ? (indegrees[a.first].second < indegrees[b.first].second) : (indegrees[a.first].second > indegrees[b.first].second);
		});
		for (unsigned nnz = start; nnz < end; ++nnz)
		{
			m_Cols[nnz] = adj[nnz - start].first;
			m_Vals[nnz] = adj[nnz - start].second;
		}
	}
}

template <class T>
unsigned* CSR<T>::deltaOffsets(unsigned delta)
{
	unsigned* offsets = new unsigned[m_N];
	
	for (unsigned i = 0; i < m_N; ++i)
	{
		unsigned start = m_RowPtrs[i];
		unsigned end = m_RowPtrs[i + 1];

		offsets[i] = end;
		for (unsigned nnz = start; nnz < end; ++nnz)
		{
			if (m_Vals[nnz] >= delta)
			{
				offsets[i] = nnz;
				break;
			}
		}
	}
	return offsets;
}

template <class T>
void CSR<T>::createVirtualGraph(unsigned maxDegree)
{
	if (m_VirtualRowPtrs != nullptr)
	{
		delete[] m_VirtualRowPtrs;
		delete[] m_VirtualToReal;
		delete[] m_RealPtrs;
	}

	m_VirtualN = 0;
	for (unsigned i = 0; i < m_N; ++i)
	{
		unsigned total = m_RowPtrs[i + 1] - m_RowPtrs[i];
		m_VirtualN += (total + maxDegree - 1) / maxDegree;
	}
	
	m_VirtualRowPtrs = new unsigned[m_VirtualN + 1]();
	m_VirtualToReal = new unsigned[m_VirtualN];
	m_RealPtrs = new unsigned[m_N + 1]();

	unsigned maxVirtual = 0;
	unsigned vid = 0;
	for (unsigned i = 0; i < m_N; ++i)
	{
		if (m_RowPtrs[i] == m_RowPtrs[i + 1])
		{
			m_RealPtrs[i + 1] = m_RealPtrs[i];
			continue;
		}
		m_VirtualToReal[vid] = i;
		unsigned startID = vid;
		unsigned total = 0;
		for (unsigned nnz = m_RowPtrs[i]; nnz < m_RowPtrs[i + 1]; ++nnz)
		{
			if (total == maxDegree)
			{
				total = 0;
				++vid;
				m_VirtualToReal[vid] = i;
			}
			++m_VirtualRowPtrs[vid + 1];
			++total;
		}
		++vid;
		unsigned noVirtual = vid - startID;
		maxVirtual = noVirtual > maxVirtual ? noVirtual : maxVirtual;
		m_RealPtrs[i + 1] = m_RealPtrs[i] + noVirtual;
	}

	std::cout << "Highest virtual vertices assigned to any real vertex: " << maxVirtual << std::endl;

	for (unsigned i = 0; i < m_VirtualN; ++i)
	{
		m_VirtualRowPtrs[i + 1] += m_VirtualRowPtrs[i];
	}

	std::cout << "Total number of virtual vertices: " << m_VirtualN << std::endl;
}

template <class T>
unsigned CSR<T>::findPseudoPeripheralNode(CSR<T>* csr, unsigned noTrials, unsigned startNode)
{
	unsigned* visited = new unsigned[csr->m_N];
	std::fill(visited, visited + csr->m_N, 0);
	
	unsigned* q = new unsigned[csr->m_N];

	unsigned maxLevel = 0;
	unsigned trial = 0;
	unsigned marker = 1;
	while (trial < noTrials)
	{
		++marker;

		unsigned qs = 0;
		unsigned qe = 0;

		q[qe++] = startNode;
		visited[startNode] = marker;

		unsigned levelStart = qs;
		unsigned levelEnd = qe;
		unsigned level = 0;
		
		while (qs < qe)
		{
			unsigned u = q[qs++];
			for (unsigned ptr = csr->m_RowPtrs[u]; ptr < csr->m_RowPtrs[u + 1]; ++ptr)
			{
				unsigned v = csr->m_Cols[ptr];
				if (visited[v] != marker)
				{
					visited[v] = marker;
					q[qe++] = v;
				}
			}

			if (qs == levelEnd && qs < qe)
			{
				++level;
				levelStart = qs;
				levelEnd = qe;
			}
		}
		if (level > maxLevel)
		{
			maxLevel = level;
			trial = 0;
		}
		else
		{
			trial++;
		}
		unsigned nextStart = q[levelStart + (rand() % (levelEnd - levelStart))];
		startNode = nextStart;
	}

	delete[] visited;
	delete[] q;

	return startNode;
}

template <class T>
unsigned* CSR<T>::partialRCM(unsigned cutoff)
{
	CSR* csr = this->symmetrize();
	
	unsigned* inversePermutation = new unsigned[m_N];

	unsigned* degrees = new unsigned[m_N];
	for (unsigned i = 0; i < m_N; ++i)
	{
		degrees[i] = csr->m_RowPtrs[i + 1] - csr->m_RowPtrs[i];
	}

	unsigned* visited = new unsigned[m_N];
	std::fill(visited, visited + m_N, 0);

	unsigned* q = new unsigned[m_N];
	unsigned* nbrs = new unsigned[m_N];

	auto compAsc = [&](unsigned v1, unsigned v2)
	{
		if (degrees[v1] < degrees[v2])
		{
			return true;
		}
		return false;
	};

	unsigned permuted = 0;
	for (unsigned i = 0; i < m_N; ++i)
	{
		if (visited[i] == 1) continue;
		
		unsigned start = this->findPseudoPeripheralNode(csr, 20, i);
		unsigned qs = 0;
		unsigned qe = 0;
		q[qe++] = start;
		visited[start] = 1;
		while (qs < qe)
		{
			unsigned u = q[qs++];
			if (u < cutoff)
			{
				inversePermutation[u] = permuted++;	
			}

			unsigned noNeigh = 0;
			for (unsigned ptr = csr->m_RowPtrs[u]; ptr < csr->m_RowPtrs[u + 1]; ++ptr)
			{
				unsigned v = csr->m_Cols[ptr];
				if (visited[v] == 0)
				{
					nbrs[noNeigh++] = v;
				  	visited[v] = 1;
				}
			}

			///*if (u < cutoff)*/ radixSort(noNeigh, nbrs, degrees);
			/*if (u < cutoff)*/ std::sort(nbrs, nbrs + noNeigh, compAsc);
			
			for (unsigned nbr = 0; nbr < noNeigh; ++nbr)
			{
			  	unsigned v = nbrs[nbr];
			  	q[qe++] = v;
			}
		}
	}

	delete[] degrees;
	delete[] visited;
	delete[] q;
	delete[] nbrs;
	delete csr;

	for (unsigned u = 0; u < cutoff; ++u)
	{
		inversePermutation[u] = cutoff - 1 - inversePermutation[u];
	}

	for (unsigned u = cutoff; u < m_N; ++u)
	{
		inversePermutation[u] = u;
	}

	applyPermutation(inversePermutation);

	return inversePermutation;
}

template <class T>
CSR<T>* CSR<T>::symmetrize()
{
    std::vector<std::vector<unsigned>> adj(m_N);
	for (unsigned i = 0; i < m_N; ++i)
	{
		for (unsigned nnz = m_RowPtrs[i]; nnz < m_RowPtrs[i + 1]; ++nnz)
		{
			unsigned j = m_Cols[nnz];
			adj[i].emplace_back(j);
			if (i != j)
			{
				adj[j].emplace_back(i);
			}

		}
	}

	unsigned nnz = 0;
	#pragma omp parallel num_threads(omp_get_max_threads())
	{
		unsigned tid = omp_get_thread_num();
		unsigned noThreads = omp_get_num_threads();
		unsigned chunkSize = m_N / noThreads + (m_N % noThreads != 0);

		unsigned s = tid * chunkSize;
		unsigned e = std::min(s + chunkSize, m_N);

		unsigned localNNZ = 0;
		for (unsigned i = s; i < e; ++i)
		{
			auto& list = adj[i];
			std::sort(list.begin(), list.end());
			list.erase(std::unique(list.begin(), list.end()), list.end());

			localNNZ += static_cast<unsigned>(list.size());
		}

		#pragma omp critical
		{
			nnz += localNNZ;
		}
	}

	CSR* csr = new CSR;
	csr->m_N = m_N;
	csr->m_NNZ = nnz;
	csr->m_RowPtrs = new unsigned[csr->m_N + 1];
	csr->m_Cols = new unsigned[csr->m_NNZ];
    csr->m_Vals = new T[csr->m_NNZ];
	csr->m_VirtualRowPtrs = nullptr;
	csr->m_VirtualToReal = nullptr;
	csr->m_RealPtrs = nullptr;

	csr->m_RowPtrs[0] = 0;
	for (unsigned i = 0; i < m_N; ++i)
	{
		csr->m_RowPtrs[i + 1] = csr->m_RowPtrs[i] + adj[i].size();
		std::copy(adj[i].begin(), adj[i].end(), csr->m_Cols + csr->m_RowPtrs[i]);
	}

    return csr;
}

template <class T>
unsigned* CSR<T>::gorder(unsigned windowSize)
{
	Gorder::Graph g;
	g.setFilename("gorder");
	g.readGraph(m_N, m_NNZ, m_RowPtrs, m_Cols);
	g.Transform();
	std::vector<long long int> order;
	g.GorderGreedy(order, windowSize);

	unsigned* inversePermutation = new unsigned[m_N];
	std::copy(order.data(), order.data() + m_N, inversePermutation);

	applyPermutation(inversePermutation);

	return inversePermutation;
}

template <class T>
CSR<T>* CSR<T>::getCSC() // sorted CSC output by id
{
	CSR* csc = new CSR;

	csc->m_N = m_N;
	csc->m_NNZ = m_NNZ;
	csc->m_RowPtrs = new unsigned[m_N + 1];
	csc->m_Cols = new unsigned[m_NNZ];
	csc->m_Vals = new T[m_NNZ];
	
	csc->m_VirtualRowPtrs = nullptr;
	csc->m_VirtualToReal = nullptr;
	csc->m_RealPtrs = nullptr;

	unsigned* colPtrs = csc->m_RowPtrs;
	unsigned* rows = csc->m_Cols;
	T* vals = csc->m_Vals;

	std::fill(colPtrs, colPtrs + m_N + 1, 0);
	for (unsigned i = 0; i < m_N; ++i)
	{
		for (unsigned nnz = m_RowPtrs[i]; nnz < m_RowPtrs[i + 1]; ++nnz)
		{
			unsigned j = m_Cols[nnz];
			++colPtrs[j + 1];
		}
	}

	for (unsigned j = 0; j < m_N; ++j)
	{
		colPtrs[j + 1] += colPtrs[j];
	}

	for (unsigned i = 0; i < m_N; ++i)
	{
		for (unsigned nnz = m_RowPtrs[i]; nnz < m_RowPtrs[i + 1]; ++nnz)
		{
			unsigned j = m_Cols[nnz];
			unsigned ptr = colPtrs[j]++;
			rows[ptr] = i;
			vals[ptr] = m_Vals[nnz];
		}
	}

	for (unsigned j = m_N; j > 0; --j)
	{
		colPtrs[j] = colPtrs[j - 1];
	}
	colPtrs[0] = 0;

	return csc;
}

template <class T>
unsigned* CSR<T>::findLandmarkVerticesCovering(unsigned k)
{
	if (k <= 1) throw std::runtime_error("k must be bigger than 1.");

	auto comp = [](const std::pair<unsigned, T>& a, const std::pair<unsigned, T>& b)
	{
        return a.second > b.second;
    };

	unsigned* vertices = new unsigned[k];

	unsigned singleton = this->findPseudoPeripheralNode(20, 0);
	vertices[0] = singleton;
	T* distances = new T[m_N];
	std::fill(distances, distances + m_N, UNSIGNED_MAX);
	for (unsigned i = 1; i < k; ++i)
	{
		unsigned source = vertices[i - 1];

		std::priority_queue<std::pair<unsigned, T>, std::vector<std::pair<unsigned, T>>, decltype(comp)> pq(comp);
		distances[source] = 0;
		pq.emplace(source, 0);

		while (!pq.empty())
		{
			auto pop = pq.top();
			pq.pop();

			T distance = pop.second;
			if (distances[pop.first] != distance)
			{
				continue;
			}

			for (unsigned nnz = m_RowPtrs[pop.first]; nnz < m_RowPtrs[pop.first + 1]; ++nnz)
			{
				unsigned dest = m_Cols[nnz];
				T newDistance = distance + m_Vals[nnz];
				if (newDistance < distances[dest])
				{
					distances[dest] = newDistance;
					pq.emplace(dest, newDistance);
				}
			}
		}

		unsigned max = 0;
		unsigned id = 0;
		for (unsigned j = 0; j < m_N; ++j)
		{
			if (distances[j] > max)
			{
				max = distances[j];
				id = j;
			}
		}
		vertices[i] = id;
	}
	delete[] distances;

	return vertices;
}

template <class T>
void CSR<T>::addShortcutEdges(T* landmarks, unsigned* vertices, unsigned k)
{
	std::vector<std::vector<std::pair<unsigned, T>>> adjList(m_N);

	for (unsigned i = 0; i < m_N; ++i)
	{
		for (unsigned nnz = m_RowPtrs[i]; nnz < m_RowPtrs[i + 1]; ++nnz)
		{
			adjList[i].emplace_back(m_Cols[nnz], m_Vals[nnz]);
		}
	}

	for (unsigned i = 0; i < k; ++i)
	{
		unsigned u = vertices[i];
		for (unsigned j = 0; j < k; ++j)
		{
			unsigned v = vertices[j];
			T weight = landmarks[i * static_cast<u64>(m_N) + v];
			if (u == v || weight == std::numeric_limits<T>::max()) continue;
			++m_NNZ;
			adjList[u].emplace_back(v, weight);
		}
	}

	delete[] m_RowPtrs;
	delete[] m_Cols;
	delete[] m_Vals;
	
	m_RowPtrs = new unsigned[m_N + 1];
	m_Cols = new unsigned[m_NNZ];
    m_Vals = new T[m_NNZ];

	m_RowPtrs[0] = 0;
	for (unsigned i = 0; i < m_N; ++i)
	{
		m_RowPtrs[i + 1] = adjList[i].size();
	}

	for (unsigned i = 0; i < m_N; ++i)
	{
		m_RowPtrs[i + 1] += m_RowPtrs[i];
		for (unsigned nnz = 0; nnz < adjList[i].size(); ++nnz)
		{
			m_Cols[m_RowPtrs[i] + nnz] = adjList[i][nnz].first;
            m_Vals[m_RowPtrs[i] + nnz] = adjList[i][nnz].second;
		}
	}
}

template <class T>
void CSR<T>::markCoherentVertices()
{
	if (m_RealPtrs == nullptr)
	{
		throw std::runtime_error("Virtual graph must be created before coherent vertices can be marked.");
	}
	auto indegrees = std::move(this->computeIndegrees());

	double mean = 0;
	for (unsigned i = 0; i < m_N; ++i)
	{
		mean += indegrees[i].second;
	}
	mean /= m_N;

	double indegreeHubThreshold = mean;
	unsigned markedCoherent = 0;
	for (unsigned i = 0; i < m_N; ++i)
	{
		if (indegrees[i].second > indegreeHubThreshold)
		{
			++markedCoherent;
			m_RealPtrs[i] |= (1u << 31);
		}
	}

	std::cout << "No vertices with coherent read: " << markedCoherent << std::endl;
	std::cout << "No vertices with not-coherent read: " << m_N - markedCoherent << std::endl;
}

template <class T>
std::vector<std::pair<unsigned, unsigned>> CSR<T>::computeIndegrees()
{
	std::vector<std::pair<unsigned, unsigned>> indegrees(m_N);
	for (unsigned i = 0; i < m_N; ++i)
	{
		indegrees[i] = {i, 0};
	}

	for (unsigned i = 0; i < m_N; ++i)
	{
		for (unsigned ptr = m_RowPtrs[i]; ptr < m_RowPtrs[i + 1]; ++ptr)
		{
			unsigned j = m_Cols[ptr];
			++indegrees[j].second;
		}
	}
	
	return indegrees;
}

template <class T>
void CSR<T>::createDirectedWeightedGraph(const std::string& filename)
{
	std::ofstream out(filename);
	std::string header = "%%MatrixMarket matrix coordinate integer general\n"
	"%-------------------------------------------------------------------------------\n"
	"% SuiteSparse Matrix Collection, Tim Davis\n"
	"% https://sparse.tamu.edu/GAP/GAP-twitter\n"
	"% name: GAP/GAP-twitter\n"
	"% [GAP benchmark: twitter]\n"
	"% id: 2852\n"
	"% date: 2017\n"
	"% author: H. Kwak, C. Lee, H. Park, S. Moon\n"
	"% ed: S. Beamer, K. Asanovic, D. Patterson\n"
	"% fields: name title A id date author ed kind aux notes\n"
	"% aux: sources\n"
	"% kind: directed weighted graph\n"
	"%-------------------------------------------------------------------------------";
	out << header << std::endl;
	out << m_N << ' ' << m_N << ' ' << m_NNZ << std::endl;
	for (unsigned i = 0; i < m_N; ++i)
	{
		for (unsigned nnz = m_RowPtrs[i]; nnz < m_RowPtrs[i + 1]; ++nnz)
		{
			out << i + 1 << ' ' << m_Cols[nnz] + 1 << ' ' << rand(1, 255) << std::endl;
		}
	}
	out.close();
}
