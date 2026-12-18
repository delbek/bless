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
#include <bit>
#include "Decl.cuh"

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

	[[nodiscard]] inline u32& getN() {return m_N;}
	[[nodiscard]] inline u32& getNNZ() {return m_NNZ;}
	[[nodiscard]] inline u32*& getRowPtrs() {return m_RowPtrs;}
	[[nodiscard]] inline u32*& getCols() {return m_Cols;}
    [[nodiscard]] inline T*& getVals() {return m_Vals;}

	u32* outdegreeOrder(bool ascending = true);
	u32* indegreeOrder(bool ascending = true);
	u32* bfsOrder();
	u32* naturalOrder();
	void sortAdjByWeight(bool ascending = true);
	void sortAdjById(bool ascending = true);
	void sortAdjByIndegree(bool ascending = true);
	u32* deltaOffsets(u32 delta);	
	u32* gorder(u32 windowSize);
	CSR<T>* symmetrize();
	std::vector<std::pair<u32, u32>> computeIndegrees();
	CSR<T>* getCSC();

	// for virtual graph
	[[nodiscard]] inline u32& getVirtualN() {return m_VirtualN;}
	[[nodiscard]] inline u32& getVirtualMaxDegree() {return m_VirtualMaxDegree;}
	[[nodiscard]] inline u32*& getVirtualRowPtrs() {return m_VirtualRowPtrs;}
	[[nodiscard]] inline u32*& getVirtualToReal() {return m_VirtualToReal;}
	[[nodiscard]] inline u32*& getRealPtrs() {return m_RealPtrs;}
	void createVirtualGraph(u32 maxDegree);
	// for virtual graph

	u32* findLandmarkVerticesCovering(u32 k);
	void addShortcutEdges(T* landmarks, u32* vertices, u32 k);

	void markCoherentVertices();
	void createDirectedWeightedGraph(const std::string& filename, u32 rangeLower, u32 rangeUpper, u32 seed = 42);

private:
	bool permutationCheck(u32* inversePermutation);
	void applyPermutation(u32* inversePermutation);

private:
	u32 m_N;
	u32 m_NNZ;

	u32* m_RowPtrs;
	u32* m_Cols;
    T* m_Vals;

	// for virtual graph
	u32 m_VirtualN;
	u32 m_VirtualMaxDegree;
	u32* m_VirtualRowPtrs;
	u32* m_VirtualToReal;
	u32* m_RealPtrs;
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

	u32 noLines;

	file >> m_N >> m_N >> noLines;

	std::vector<std::vector<std::pair<u32, T>>> adjList(m_N);

	u32 i, j;
	T value;
	m_NNZ = 0;
	f64 read;
	for (u32 iter = 0; iter < noLines; ++iter)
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
	std::cout << "Sparsity: " << std::fixed << static_cast<f64>(m_NNZ) / (static_cast<f64>(m_N) * static_cast<f64>(m_N)) << std::endl;

	m_RowPtrs = new u32[m_N + 1];
	m_Cols = new u32[m_NNZ];
    m_Vals = new T[m_NNZ];
	m_VirtualRowPtrs = nullptr;
	m_VirtualToReal = nullptr;
	m_RealPtrs = nullptr;

	m_RowPtrs[0] = 0;
	for (u32 i = 0; i < m_N; ++i)
	{
		m_RowPtrs[i + 1] = adjList[i].size();
	}

	for (u32 i = 0; i < m_N; ++i)
	{
		m_RowPtrs[i + 1] += m_RowPtrs[i];
		for (u32 nnz = 0; nnz < adjList[i].size(); ++nnz)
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

    out.write(reinterpret_cast<const i8*>(&m_N), (sizeof(u32)));
    out.write(reinterpret_cast<const i8*>(&m_NNZ), (sizeof(u32)));

    out.write(reinterpret_cast<const i8*>(m_RowPtrs), (sizeof(u32) * (m_N + 1)));
    out.write(reinterpret_cast<const i8*>(m_Cols), (sizeof(u32) * m_NNZ));
    out.write(reinterpret_cast<const i8*>(m_Vals), (sizeof(T) * m_NNZ));

    out.close();
}

template <class T>
void CSR<T>::constructFromBinary(std::string filename)
{
    std::ifstream in(filename, std::ios::binary);

    in.read(reinterpret_cast<i8*>(&m_N), sizeof(u32));
    in.read(reinterpret_cast<i8*>(&m_NNZ), sizeof(u32));

    m_RowPtrs = new u32[m_N + 1];
    in.read(reinterpret_cast<i8*>(m_RowPtrs), (sizeof(u32) * (m_N + 1)));

    m_Cols = new u32[m_NNZ];
    in.read(reinterpret_cast<i8*>(m_Cols), (sizeof(u32) * m_NNZ));

    m_Vals = new T[m_NNZ];
    in.read(reinterpret_cast<i8*>(m_Vals), (sizeof(T) * m_NNZ));

    in.close();

	std::cout << "Number of vertices: " << m_N << std::endl;
	std::cout << "Number of edges: " << m_NNZ << std::endl;
	std::cout << "Sparsity: " << std::fixed << static_cast<f64>(m_NNZ) / (static_cast<f64>(m_N) * static_cast<f64>(m_N)) << std::endl;

	m_VirtualRowPtrs = nullptr;
	m_VirtualToReal = nullptr;
	m_RealPtrs = nullptr;
}

template <class T>
u32* CSR<T>::outdegreeOrder(bool ascending)
{
	u32* permutation = new u32[m_N];
	for (u32 i = 0; i < m_N; ++i)
	{
		permutation[i] = i;
	}

	std::sort(permutation, permutation + m_N, [&](const auto& a, const auto& b)
	{
		u32 aDegree = (m_RowPtrs[a + 1] - m_RowPtrs[a]);
		u32 bDegree = (m_RowPtrs[b + 1] - m_RowPtrs[b]);
		return ascending ? (aDegree < bDegree) : (aDegree > bDegree);
	});

	u32* inversePermutation = new u32[m_N];
	for (u32 i = 0; i < m_N; ++i)
	{
		inversePermutation[permutation[i]] = i;
	}
	applyPermutation(inversePermutation);

	delete[] permutation;
	return inversePermutation;
}

template <class T>
u32* CSR<T>::indegreeOrder(bool ascending)
{
	auto indegrees = std::move(this->computeIndegrees());

	u32* inversePermutation = new u32[m_N];

	std::sort(indegrees.begin(), indegrees.end(), [&](const auto& a, const auto& b)
	{
		return ascending ? (a.second < b.second) : (a.second > b.second);
	});

	for (u32 i = 0; i < m_N; ++i)
	{
		inversePermutation[indegrees[i].first] = i;
	}
	applyPermutation(inversePermutation);

	return inversePermutation;
}

template <class T>
u32* CSR<T>::bfsOrder()
{
	auto indegrees = this->computeIndegrees();

	std::vector<u32> bfsOrder;
	u32 root = 0;
	u32 maxDegree = 0;
	for (u32 i = 0; i < m_N; ++i)
	{
		u32 degree = m_RowPtrs[i + 1] - m_RowPtrs[i];
		if (degree > maxDegree)
		{
			maxDegree = degree;
			root = i;
		}
	}
	std::vector<bool> visited(m_N, false);
	bfsOrder.reserve(m_N);
	bfsOrder.emplace_back(root);
	visited[root] = true;
	for (u32 head = 0; head < bfsOrder.size(); ++head)
	{
		u32 i = bfsOrder[head];
		u32 firstChild = bfsOrder.size();
		for (u32 nnz = m_RowPtrs[i]; nnz < m_RowPtrs[i + 1]; ++nnz)
		{
			u32 j = m_Cols[nnz];
			if (!visited[j])
			{
				visited[j] = true;
				bfsOrder.emplace_back(j);
			}
		}
		std::sort(bfsOrder.begin() + firstChild, bfsOrder.end(), [&](u32 a, u32 b)
		{
			return indegrees[a].second != indegrees[b].second ? indegrees[a].second > indegrees[b].second : a < b;
		});
	}

	u32* inversePermutation = new u32[m_N];
	std::fill(inversePermutation, inversePermutation + m_N, UNSIGNED_MAX);
	u32 position = 0;
	for (u32 i: bfsOrder)
	{
		inversePermutation[i] = position++;
	}
	for (u32 i = 0; i < m_N; ++i)
	{
		if (inversePermutation[i] == UNSIGNED_MAX)
		{
			inversePermutation[i] = position++;
		}
	}
	applyPermutation(inversePermutation);

	return inversePermutation;
}

template <class T>
u32* CSR<T>::naturalOrder()
{
	u32* inversePermutation = new u32[m_N];
	for (u32 i = 0; i < m_N; ++i)
	{
		inversePermutation[i] = i;
	}

	return inversePermutation;
}

template <class T>
bool CSR<T>::permutationCheck(u32* inversePermutation)
{
	bool* check = new bool[m_N];
	std::fill(check, check + m_N, false);

	for (u32 i = 0; i < m_N; ++i)
	{
		if (check[inversePermutation[i]] == true) return false;
		check[inversePermutation[i]] = true;
	}
	for (u32 i = 0; i < m_N; ++i)
	{
		if (check[i] == false) return false;
	}
	delete[] check;
	
	return true;
}

template <class T>
void CSR<T>::applyPermutation(u32* inversePermutation)
{
	if (!permutationCheck(inversePermutation))
	{
		throw std::runtime_error("Permutation check has failed.");
	}

	u32* newRowPtrs = new u32[m_N + 1];
	std::fill(newRowPtrs, newRowPtrs + m_N + 1, 0);

	for (u32 oldRow = 0; oldRow < m_N; ++oldRow)
	{
		u32 newRow = inversePermutation[oldRow];
		newRowPtrs[newRow + 1] = m_RowPtrs[oldRow + 1] - m_RowPtrs[oldRow];
	}

	for (u32 j = 0; j < m_N; ++j)
	{
		newRowPtrs[j + 1] += newRowPtrs[j];
	}

	u32* newCols = new u32[m_NNZ];
	T* newVals = new T[m_NNZ];

	for (u32 oldRow = 0; oldRow < m_N; ++oldRow)
	{
		u32 newRow = inversePermutation[oldRow];
		u32 start = m_RowPtrs[oldRow];
		u32 end = m_RowPtrs[oldRow + 1];

		for (u32 nnz = start; nnz < end; ++nnz)
		{
			u32 oldCol = m_Cols[nnz];
			u32 newCol = inversePermutation[oldCol];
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
	for (u32 i = 0; i < m_N; ++i)
	{
		u32 start = m_RowPtrs[i];
		u32 end = m_RowPtrs[i + 1];
		std::vector<std::pair<u32, T>> adj(end - start); // move this outside the for, inside pragma omp parallel
		for (u32 nnz = start; nnz < end; ++nnz)
		{
			adj[nnz - start] = {m_Cols[nnz], m_Vals[nnz]};
		}
		std::sort(adj.begin(), adj.end(), [&](const auto& a, const auto& b)
		{
			return ascending ? (a.second < b.second) : (a.second > b.second);
		});
		for (u32 nnz = start; nnz < end; ++nnz)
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
	for (u32 i = 0; i < m_N; ++i)
	{
		u32 start = m_RowPtrs[i];
		u32 end = m_RowPtrs[i + 1];
		std::vector<std::pair<u32, T>> adj(end - start); // move this outside the for, inside pragma omp parallel
		for (u32 nnz = start; nnz < end; ++nnz)
		{
			adj[nnz - start] = {m_Cols[nnz], m_Vals[nnz]};
		}
		std::sort(adj.begin(), adj.end(), [&](const auto& a, const auto& b)
		{
			return ascending ? (a.first < b.first) : (a.first > b.first);
		});
		for (u32 nnz = start; nnz < end; ++nnz)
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
	for (u32 i = 0; i < m_N; ++i)
	{
		u32 start = m_RowPtrs[i];
		u32 end = m_RowPtrs[i + 1];
		std::vector<std::pair<u32, T>> adj(end - start); // move this outside the for, inside pragma omp parallel
		for (u32 nnz = start; nnz < end; ++nnz)
		{
			adj[nnz - start] = {m_Cols[nnz], m_Vals[nnz]};
		}
		std::sort(adj.begin(), adj.end(), [&](const auto& a, const auto& b)
		{
			return ascending ? (indegrees[a.first].second < indegrees[b.first].second) : (indegrees[a.first].second > indegrees[b.first].second);
		});
		for (u32 nnz = start; nnz < end; ++nnz)
		{
			m_Cols[nnz] = adj[nnz - start].first;
			m_Vals[nnz] = adj[nnz - start].second;
		}
	}
}

template <class T>
u32* CSR<T>::deltaOffsets(u32 delta)
{
	u32* offsets = new u32[m_N];
	
	for (u32 i = 0; i < m_N; ++i)
	{
		u32 start = m_RowPtrs[i];
		u32 end = m_RowPtrs[i + 1];

		offsets[i] = end;
		for (u32 nnz = start; nnz < end; ++nnz)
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
void CSR<T>::createVirtualGraph(u32 maxDegree)
{
	if (m_VirtualRowPtrs != nullptr)
	{
		delete[] m_VirtualRowPtrs;
		delete[] m_VirtualToReal;
		delete[] m_RealPtrs;
	}

	m_VirtualN = 0;
	m_VirtualMaxDegree = maxDegree;
	for (u32 i = 0; i < m_N; ++i)
	{
		u32 total = m_RowPtrs[i + 1] - m_RowPtrs[i];
		m_VirtualN += (total + maxDegree - 1) / maxDegree;
	}
	
	m_VirtualRowPtrs = new u32[m_VirtualN + 1]();
	m_VirtualToReal = new u32[m_VirtualN];
	m_RealPtrs = new u32[m_N + 1]();

	u32 maxVirtual = 0;
	u32 outHubDegree = 0;
	u32 vid = 0;
	for (u32 i = 0; i < m_N; ++i)
	{
		outHubDegree = std::max(outHubDegree, m_RowPtrs[i + 1] - m_RowPtrs[i]);
		if (m_RowPtrs[i] == m_RowPtrs[i + 1])
		{
			m_RealPtrs[i + 1] = m_RealPtrs[i];
			continue;
		}
		m_VirtualToReal[vid] = i;
		u32 startID = vid;
		u32 total = 0;
		for (u32 nnz = m_RowPtrs[i]; nnz < m_RowPtrs[i + 1]; ++nnz)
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
		u32 noVirtual = vid - startID;
		maxVirtual = noVirtual > maxVirtual ? noVirtual : maxVirtual;
		m_RealPtrs[i + 1] = m_RealPtrs[i] + noVirtual;
	}

	std::cout << "Max out degree: " << outHubDegree << std::endl;
	std::cout << "Highest virtual vertices assigned to any real vertex: " << maxVirtual << std::endl;

	for (u32 i = 0; i < m_VirtualN; ++i)
	{
		m_VirtualRowPtrs[i + 1] += m_VirtualRowPtrs[i];
	}

	std::cout << "Total number of virtual vertices: " << m_VirtualN << std::endl;
}

template <class T>
CSR<T>* CSR<T>::symmetrize()
{
    std::vector<std::vector<u32>> adj(m_N);
	for (u32 i = 0; i < m_N; ++i)
	{
		for (u32 nnz = m_RowPtrs[i]; nnz < m_RowPtrs[i + 1]; ++nnz)
		{
			u32 j = m_Cols[nnz];
			adj[i].emplace_back(j);
			if (i != j)
			{
				adj[j].emplace_back(i);
			}

		}
	}

	u32 nnz = 0;
	#pragma omp parallel num_threads(omp_get_max_threads())
	{
		u32 tid = omp_get_thread_num();
		u32 noThreads = omp_get_num_threads();
		u32 chunkSize = m_N / noThreads + (m_N % noThreads != 0);

		u32 s = tid * chunkSize;
		u32 e = std::min(s + chunkSize, m_N);

		u32 localNNZ = 0;
		for (u32 i = s; i < e; ++i)
		{
			auto& list = adj[i];
			std::sort(list.begin(), list.end());
			list.erase(std::unique(list.begin(), list.end()), list.end());

			localNNZ += static_cast<u32>(list.size());
		}

		#pragma omp critical
		{
			nnz += localNNZ;
		}
	}

	CSR* csr = new CSR;
	csr->m_N = m_N;
	csr->m_NNZ = nnz;
	csr->m_RowPtrs = new u32[csr->m_N + 1];
	csr->m_Cols = new u32[csr->m_NNZ];
    csr->m_Vals = new T[csr->m_NNZ];
	csr->m_VirtualRowPtrs = nullptr;
	csr->m_VirtualToReal = nullptr;
	csr->m_RealPtrs = nullptr;

	csr->m_RowPtrs[0] = 0;
	for (u32 i = 0; i < m_N; ++i)
	{
		csr->m_RowPtrs[i + 1] = csr->m_RowPtrs[i] + adj[i].size();
		std::copy(adj[i].begin(), adj[i].end(), csr->m_Cols + csr->m_RowPtrs[i]);
	}

    return csr;
}

template <class T>
CSR<T>* CSR<T>::getCSC() // sorted CSC output by id
{
	CSR* csc = new CSR;

	csc->m_N = m_N;
	csc->m_NNZ = m_NNZ;
	csc->m_RowPtrs = new u32[m_N + 1];
	csc->m_Cols = new u32[m_NNZ];
	csc->m_Vals = new T[m_NNZ];
	
	csc->m_VirtualRowPtrs = nullptr;
	csc->m_VirtualToReal = nullptr;
	csc->m_RealPtrs = nullptr;

	u32* colPtrs = csc->m_RowPtrs;
	u32* rows = csc->m_Cols;
	T* vals = csc->m_Vals;

	std::fill(colPtrs, colPtrs + m_N + 1, 0);
	for (u32 i = 0; i < m_N; ++i)
	{
		for (u32 nnz = m_RowPtrs[i]; nnz < m_RowPtrs[i + 1]; ++nnz)
		{
			u32 j = m_Cols[nnz];
			++colPtrs[j + 1];
		}
	}

	for (u32 j = 0; j < m_N; ++j)
	{
		colPtrs[j + 1] += colPtrs[j];
	}

	for (u32 i = 0; i < m_N; ++i)
	{
		for (u32 nnz = m_RowPtrs[i]; nnz < m_RowPtrs[i + 1]; ++nnz)
		{
			u32 j = m_Cols[nnz];
			u32 ptr = colPtrs[j]++;
			rows[ptr] = i;
			vals[ptr] = m_Vals[nnz];
		}
	}

	for (u32 j = m_N; j > 0; --j)
	{
		colPtrs[j] = colPtrs[j - 1];
	}
	colPtrs[0] = 0;

	return csc;
}

template <class T>
u32* CSR<T>::findLandmarkVerticesCovering(u32 k)
{
	if (k <= 1) throw std::runtime_error("k must be bigger than 1.");

	auto comp = [](const std::pair<u32, T>& a, const std::pair<u32, T>& b)
	{
        return a.second > b.second;
    };

	u32* vertices = new u32[k];

	u32 singleton = this->findPseudoPeripheralNode(20, 0);
	vertices[0] = singleton;
	T* distances = new T[m_N];
	std::fill(distances, distances + m_N, UNSIGNED_MAX);
	for (u32 i = 1; i < k; ++i)
	{
		u32 source = vertices[i - 1];

		std::priority_queue<std::pair<u32, T>, std::vector<std::pair<u32, T>>, decltype(comp)> pq(comp);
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

			for (u32 nnz = m_RowPtrs[pop.first]; nnz < m_RowPtrs[pop.first + 1]; ++nnz)
			{
				u32 dest = m_Cols[nnz];
				T newDistance = distance + m_Vals[nnz];
				if (newDistance < distances[dest])
				{
					distances[dest] = newDistance;
					pq.emplace(dest, newDistance);
				}
			}
		}

		u32 max = 0;
		u32 id = 0;
		for (u32 j = 0; j < m_N; ++j)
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
void CSR<T>::addShortcutEdges(T* landmarks, u32* vertices, u32 k)
{
	std::vector<std::vector<std::pair<u32, T>>> adjList(m_N);

	for (u32 i = 0; i < m_N; ++i)
	{
		for (u32 nnz = m_RowPtrs[i]; nnz < m_RowPtrs[i + 1]; ++nnz)
		{
			adjList[i].emplace_back(m_Cols[nnz], m_Vals[nnz]);
		}
	}

	for (u32 i = 0; i < k; ++i)
	{
		u32 u = vertices[i];
		for (u32 j = 0; j < k; ++j)
		{
			u32 v = vertices[j];
			T weight = landmarks[i * static_cast<u64>(m_N) + v];
			if (u == v || weight == std::numeric_limits<T>::max()) continue;
			++m_NNZ;
			adjList[u].emplace_back(v, weight);
		}
	}

	delete[] m_RowPtrs;
	delete[] m_Cols;
	delete[] m_Vals;
	
	m_RowPtrs = new u32[m_N + 1];
	m_Cols = new u32[m_NNZ];
    m_Vals = new T[m_NNZ];

	m_RowPtrs[0] = 0;
	for (u32 i = 0; i < m_N; ++i)
	{
		m_RowPtrs[i + 1] = adjList[i].size();
	}

	for (u32 i = 0; i < m_N; ++i)
	{
		m_RowPtrs[i + 1] += m_RowPtrs[i];
		for (u32 nnz = 0; nnz < adjList[i].size(); ++nnz)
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

	f64 mean = 0;
	for (u32 i = 0; i < m_N; ++i)
	{
		mean += indegrees[i].second;
	}
	mean /= m_N;

	f64 indegreeHubThreshold = mean;
	u32 markedCoherent = 0;
	for (u32 i = 0; i < m_N; ++i)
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
std::vector<std::pair<u32, u32>> CSR<T>::computeIndegrees()
{
	std::vector<std::pair<u32, u32>> indegrees(m_N);
	for (u32 i = 0; i < m_N; ++i)
	{
		indegrees[i] = {i, 0};
	}

	for (u32 i = 0; i < m_N; ++i)
	{
		for (u32 ptr = m_RowPtrs[i]; ptr < m_RowPtrs[i + 1]; ++ptr)
		{
			u32 j = m_Cols[ptr];
			++indegrees[j].second;
		}
	}
	
	return indegrees;
}

template <class T>
void CSR<T>::createDirectedWeightedGraph(const std::string& filename, u32 rangeLower, u32 rangeUpper, u32 seed)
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
	out << header << '\n';
	out << m_N << ' ' << m_N << ' ' << m_NNZ << '\n';
	for (u32 i = 0; i < m_N; ++i)
	{
		for (u32 nnz = m_RowPtrs[i]; nnz < m_RowPtrs[i + 1]; ++nnz)
		{
			out << i + 1 << ' ' << m_Cols[nnz] + 1 << ' ' << rand(rangeLower, rangeUpper, seed) << '\n';
		}
	}
	out.close();
}
