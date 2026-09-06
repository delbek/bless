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

// metis
#include <metis.h>
// metis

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

	unsigned* degreeOrder(bool ascending = true);
	void sortAdjByWeight(bool ascending = true);
	void sortAdjById(bool ascending = true);
	void sortAdjByIndegree(bool ascending = true);
	unsigned* deltaOffsets(unsigned delta);

	// for virtual graph
	[[nodiscard]] inline unsigned& getVirtualN() {return m_VirtualN;}
	[[nodiscard]] inline unsigned*& getVirtualRowPtrs() {return m_VirtualRowPtrs;}
	[[nodiscard]] inline unsigned*& getVirtualToReal() {return m_VirtualToReal;}
	[[nodiscard]] inline unsigned*& getRealPtrs() {return m_RealPtrs;}
	void createVirtualGraph(unsigned maxDegree);
	// for virtual graph

	std::vector<std::pair<unsigned, unsigned>> computeIndegrees();
	void cacheVertices(unsigned cacheSize, unsigned*& idtocache, unsigned*& cachetoid);

	unsigned* partition(unsigned noParts);
	unsigned* partitionOrderWithDegreeSort(unsigned*& parts, unsigned noParts, bool ascending = true);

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
}

template <class T>
unsigned* CSR<T>::degreeOrder(bool ascending)
{
	std::vector<std::pair<unsigned, unsigned>> degrees(m_N);

	for (unsigned i = 0; i < m_N; ++i)
	{
		degrees[i].first = i;
		degrees[i].second = m_RowPtrs[i + 1] - m_RowPtrs[i];
	}
	std::sort(degrees.begin(), degrees.end(), [&](const auto& a, const auto& b)
	{
		return ascending ? (a.second < b.second) : (a.second > b.second);
	});

	unsigned* inversePermutation = new unsigned[m_N];

	for (unsigned i = 0; i < m_N; ++i)
	{
		inversePermutation[degrees[i].first] = i;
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
	m_VirtualN = 0;
	for (unsigned i = 0; i < m_N; ++i)
	{
		unsigned total = m_RowPtrs[i + 1] - m_RowPtrs[i];
		m_VirtualN += (total + maxDegree - 1) / maxDegree;
	}
	
	m_VirtualRowPtrs = new unsigned[m_VirtualN + 1]();
	m_VirtualToReal = new unsigned[m_VirtualN];
	m_RealPtrs = new unsigned[m_N + 1]();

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
		m_RealPtrs[i + 1] = m_RealPtrs[i] + vid - startID;
	}

	for (unsigned i = 0; i < m_VirtualN; ++i)
	{
		m_VirtualRowPtrs[i + 1] += m_VirtualRowPtrs[i];
	}

	std::cout << "Total number of virtual vertices: " << m_VirtualN << std::endl;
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
void CSR<T>::cacheVertices(unsigned cacheSize, unsigned*& idtocache, unsigned*& cachetoid)
{
	auto indegrees = std::move(this->computeIndegrees());

	std::sort(indegrees.begin(), indegrees.end(), [&](const auto& a, const auto& b)
	{
		return (a.second > b.second);
	});

	idtocache = new unsigned[m_N];
	cachetoid = new unsigned[cacheSize];
	for (unsigned i = 0; i < cacheSize; ++i)
	{
		idtocache[indegrees[i].first] = i;
		cachetoid[i] = indegrees[i].first;
	}
	for (unsigned i = cacheSize; i < m_N; ++i)
	{
		unsigned encoded = 0;
		encoded |= (1u << 31);
		idtocache[indegrees[i].first] = encoded;
	}
}

template <class T>
unsigned* CSR<T>::partition(unsigned noParts)
{
	idx_t nvtxs = static_cast<idx_t>(m_N);
	idx_t ncon = 1;

	std::vector<idx_t> xadj(m_N + 1);
	for (unsigned i = 0; i <= m_N; ++i)
	{
		xadj[i] = static_cast<idx_t>(m_RowPtrs[i]);
	}

	std::vector<idx_t> adjncy(m_NNZ);
	for (unsigned i = 0; i < m_NNZ; ++i)
	{
		adjncy[i] = static_cast<idx_t>(m_Cols[i]);
	}

	idx_t nparts = static_cast<idx_t>(noParts);

	idx_t options[METIS_NOPTIONS];
	METIS_SetDefaultOptions(options);
	options[METIS_OPTION_OBJTYPE] = METIS_OBJTYPE_CUT;

	idx_t edgecut = 0;
	std::vector<idx_t> part(m_N);

	int status = METIS_PartGraphKway(&nvtxs, &ncon, xadj.data(), adjncy.data(),
		nullptr, nullptr, nullptr, &nparts, nullptr, nullptr, options, &edgecut, part.data());

	if (status != METIS_OK)
	{
		throw std::runtime_error("METIS partitioning failed.");
	}

	std::cout << "METIS edge cut: " << edgecut << std::endl;

	unsigned* result = new unsigned[m_N];
	for (unsigned i = 0; i < m_N; ++i)
	{
		result[i] = static_cast<unsigned>(part[i]);
	}

	return result;
}

template <class T>
unsigned* CSR<T>::partitionOrderWithDegreeSort(unsigned*& parts, unsigned noParts, bool ascending)
{
	std::vector<unsigned> partPtrs(noParts + 1, 0);
	for (unsigned i = 0; i < m_N; ++i)
	{
		++partPtrs[parts[i] + 1];
	}
	for (unsigned i = 0; i < noParts; ++i)
	{
		partPtrs[i + 1] += partPtrs[i];
	}

	std::vector<unsigned> cursor(partPtrs.begin(), partPtrs.end() - 1);
	std::vector<std::pair<unsigned, unsigned>> permutation(m_N); // new -> old
	for (unsigned i = 0; i < m_N; ++i)
	{
		unsigned slot = cursor[parts[i]]++;
		permutation[slot] = {i, m_RowPtrs[i + 1] - m_RowPtrs[i]};
	}

	for (unsigned p = 0; p < noParts; ++p)
	{
		std::sort(permutation.begin() + partPtrs[p], permutation.begin() + partPtrs[p + 1], [&](const auto& a, const auto& b)
		{
			return ascending ? (a.second < b.second) : (a.second > b.second);
		});
	}

	unsigned* newParts = new unsigned[m_N];
	unsigned* inversePermutation = new unsigned[m_N];

	for (unsigned slot = 0; slot < m_N; ++slot)
	{
		inversePermutation[permutation[slot].first] = slot;
		newParts[slot] = parts[permutation[slot].first];
	}

	delete[] parts;
	parts = newParts;
	
	applyPermutation(inversePermutation);

	return inversePermutation;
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
