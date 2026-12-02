#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <random>
#include <shared_mutex>
#include <string>

#include <boost/dynamic_bitset.hpp>
#include <boost/unordered/unordered_map.hpp>

#include "graph_models/common/datatypes/tensor/tensor.h"
#include "graph_models/object_id.h"
#include "query/interruption_flag.h"
#include "storage/index/hnsw/hnsw_entry.h"
#include "storage/index/hnsw/hnsw_entry_flat_map.h"
#include "storage/index/hnsw/hnsw_heap.h"
#include "storage/index/hnsw/hnsw_metric.h"
#include "storage/index/hnsw/hnsw_node.h"
#include "storage/index/hnsw/hnsw_query_iterator.h"

namespace HNSW {
class HNSWIndex {
    friend class HNSWIndexManager;
    friend class HNSWQueryIterator;

public:
    struct HNSWIndexParams {
        uint64_t entry_point_id;  // entry id
        uint64_t dimensions;      // tensor dimensions
        uint64_t layers;          // current number of layers
        uint64_t M;               // max neighbors at construction
        uint64_t ef_construction; // max candidates at construction
    };

    const HNSWIndexParams& get_params() const
    {
        return params;
    };

    static constexpr char DATA_FILENAME[] = "hnsw.dat";

    // create a new index in memory
    // create a new index in memory
    static std::unique_ptr<HNSWIndex> create(
        const std::string& hnsw_index_name,
        uint64_t dimensions,
        uint64_t max_neighbors,
        uint64_t ef_construction,
        MetricFuncType metric_func
    );

    // load an index from disk
    static std::unique_ptr<HNSWIndex> load(const std::string& hnsw_index_name, MetricFuncType metric_func);

    // Create constructor
    HNSWIndex(HNSWIndexParams params, MetricFuncType metric_func);

    // Load constructor
    HNSWIndex(
        HNSWIndexParams params,
        MetricFuncType metric_func,
        std::vector<HNSWNode>&& node_storage,
        std::vector<std::vector<HNSWEntryFlatMap>>&& node_neighbors_at_layer,
        boost::dynamic_bitset<>&& node_tombstones
    );

    // find the the top num_neighbors from a pool of num_candidates
    HNSWHeap query(
        const tensor::Tensor<float>& query_tensor,
        uint64_t num_neighbors,
        uint64_t num_candidates,
        HNSWVisitedSet* visited_set,
        HNSWHeap* discarded_heap_ptr
    );

    // get an iterator that traverses all nodes in an ANN-manner
    std::unique_ptr<HNSWQueryIterator> query_iterator(
        InterruptionFlag interruption_requested,
        tensor::Tensor<float>&& query_tensor,
        uint64_t num_neighbors,
        uint64_t num_candidates
    );

    // resume the search (iterative querying) it is expected that the previous discarded_map will be the current entry points
    HNSWHeap resume_query(
        const tensor::Tensor<float>& query_tensor,
        uint64_t batch_size,
        const std::vector<Entry>& entry_points,
        HNSWVisitedSet* visted_set_ptr,
        HNSWHeap* discarded_heap_ptr
    );

    // index all { subject, object } pairs given a predicate (SPARQL)
    // returns total inserted elements
    uint_fast32_t index_predicate(const std::string& predicate);

    // index all { object, value } pairs given a key (MQL)
    // returns total inserted elements
    uint_fast32_t index_property(const std::string& key);

    // index all { node, value } pairs given a node property key (GQL)
    // returns total inserted elements
    //
    // The caller must have already routed the thread's QueryContext at the graph
    // it wants scanned, with load_projection for a projection or a cleared
    // active_projection for the base graph, and must keep that routing alive for
    // the whole call. GQLModel::get_key_value_node() resolves the B+Tree at plan
    // construction time and the iterator holds it by reference.
    uint_fast32_t index_node_property(const std::string& key);

    // width of the first tensor found under a node property key, 0 if the
    // property has no tensor values. Same context requirement as above. Lets a
    // caller size the index from the data instead of asking the user for it.
    static uint64_t probe_node_property_dimension(const std::string& key);

    // Reseed the layer generator so an index build is reproducible.
    //
    // Layer assignment is otherwise drawn from std::random_device, which makes
    // two builds over identical data return different neighbours whenever
    // several candidates tie on distance. Left alone the behaviour is unchanged,
    // so the RDF and Quad builders keep their current semantics.
    void set_level_seed(uint64_t seed)
    {
        level_generator.seed(static_cast<std::default_random_engine::result_type>(seed));
    }

    // index a single entry
    template<bool CheckTombstones>
    bool index_single(ObjectId ref_object_id, ObjectId tensor_object_id);

    // mark a single entry as deleted
    bool remove_single(ObjectId ref_object_id, ObjectId tensor_object_id);

    inline const HNSWNode& get_node(uint32_t node_id) const
    {
        assert(node_id < node_storage.size());
        return node_storage[node_id];
    }

    inline std::size_t size() const
    {
        return node_storage.size();
    }

    // ==================== Raw Embeddings Support (for GNN) ====================

    /**
     * @brief Index embeddings from raw float array (GNN tensor store).
     *
     * This method allows indexing node embeddings that are stored externally
     * (e.g., in FeatureMatrix) rather than in MDB's internal tensor storage.
     * The embeddings are copied into the index for efficient querying.
     *
     * @param embeddings Pointer to contiguous float array [num_nodes × dimensions]
     * @param num_nodes Number of nodes/embeddings to index
     * @param dim Embedding dimension (must match index dimensions)
     * @return Number of successfully indexed nodes
     */
    uint_fast32_t index_from_raw_embeddings(
        const float* embeddings,
        uint64_t num_nodes,
        uint64_t dim
    );

    /**
     * @brief Index embeddings using parallel construction (multi-threaded).
     *
     * Uses a thread pool to parallelize HNSW index construction:
     * - Norm computation is fully parallel
     * - Neighbor search is parallel (read-only graph access)
     * - Node connection is batched with fine-grained locking
     *
     * @param embeddings Pointer to contiguous float array [num_nodes × dimensions]
     * @param num_nodes Number of nodes/embeddings to index
     * @param dim Embedding dimension (must match index dimensions)
     * @param num_threads Number of worker threads (default: hardware_concurrency)
     * @return Number of successfully indexed nodes
     */
    uint_fast32_t index_from_raw_embeddings_parallel(
        const float* embeddings,
        uint64_t num_nodes,
        uint64_t dim,
        size_t num_threads
    );

    /**
     * @brief Compute and cache norms for all raw embeddings.
     * Called automatically during index_from_raw_embeddings[_parallel].
     */
    void compute_embedding_norms();

    /**
     * @brief Get the pre-computed squared norm for a node.
     * @param node_id Internal node ID
     * @return ||embedding||² for the node
     */
    inline float get_embedding_norm_sq(uint32_t node_id) const {
        assert(node_id < raw_embedding_norms_.size() && "node_id out of bounds in get_embedding_norm_sq");
        if (node_id >= raw_embedding_norms_.size()) {
            return 0.0f;  // Safe fallback in release builds
        }
        return raw_embedding_norms_[node_id];
    }

    /**
     * @brief Query using raw embeddings mode.
     *
     * Similar to query() but uses internal raw_embeddings_ storage instead
     * of looking up tensors via ObjectId.
     *
     * @param query_embedding Pointer to query vector (dim floats)
     * @param num_neighbors Number of results to return (k)
     * @param num_candidates Number of candidates to explore (ef)
     * @return Heap containing (distance, node_id) pairs
     */
    HNSWHeap query_raw(
        const float* query_embedding,
        uint64_t num_neighbors,
        uint64_t num_candidates
    );

    /**
     * @brief Check if index uses raw embeddings mode.
     * @return true if using raw embeddings, false if using ObjectId tensors
     */
    bool uses_raw_embeddings() const { return uses_raw_embeddings_; }

    /**
     * @brief Get embedding for a node in raw mode.
     * @param node_id Internal node ID
     * @return Pointer to embedding floats, or nullptr if out of bounds
     */
    inline const float* get_raw_embedding(uint32_t node_id) const {
        const size_t offset = static_cast<size_t>(node_id) * params.dimensions;
        // Runtime bounds check (works in Release builds)
        if (offset + params.dimensions > raw_embeddings_.size()) {
            return nullptr;  // Return null for invalid node_id
        }
        return raw_embeddings_.data() + offset;
    }

private:
    std::atomic<bool> has_changes { false };

    MetricFuncType metric_func;

    HNSWIndexParams params;

    // useful constants
    uint64_t M0;                // max neighbors per node at layer 0
    uint64_t Mi;                // max neighbors per node at layer i > 0
    double random_layer_factor; // normalization factor for random layer selection

    // used for generating levels
    std::random_device device;
    std::default_random_engine level_generator { device() };
    std::uniform_real_distribution<double> distribution { 0.0l, 1.0l };

    // main node storage
    std::vector<HNSWNode> node_storage;

    // node_neighbors_at_layer[i][j] is the map of neighbors for the node i at layer j
    // NOTE: This could be replaced with an array of node_ids, but the set_neighbors_at_layer we
    // would need to calculate the current-worst distance for each node in new_neighbors parameter.
    // This trade-off could be evaluated in the future.
    std::vector<std::vector<HNSWEntryFlatMap>> node_neighbors_at_layer;

    // inverse of node_storage for { subject, object } lookup
    boost::unordered_map<HNSWNode, uint32_t, HNSWNode::Hasher> hnsw_node2node_id;

    // deleted nodes
    boost::dynamic_bitset<> node_tombstones;

    // ==================== Raw Embeddings Storage (for GNN) ====================
    // When uses_raw_embeddings_ is true, embeddings are stored in raw_embeddings_
    // instead of being looked up via ObjectId from TensorManager.
    bool uses_raw_embeddings_ { false };
    std::vector<float> raw_embeddings_;  // Flat array: [node_0_dim_0, node_0_dim_1, ..., node_n_dim_d]

    // Pre-computed squared norms for raw embeddings (||v||² for each node)
    // Used to avoid redundant norm computation in cosine distance calculations
    std::vector<float> raw_embedding_norms_;

    // ==================== Vectors held during a bulk build ====================
    // While index_predicate, index_property or index_node_property runs, the
    // vector of every node it inserts is copied here, and the distances of the
    // build read it from here instead of from the tensor store.
    //
    // Each insertion measures its distance to hundreds of nodes inserted
    // before it, in no order of tensor id. The TensorManager keeps the first
    // tensors-static bytes of tensors.dat in memory and serves the rest
    // through a cache of 64 KB frames, so once the property lies past the
    // static part and does not fit in the frames, as a property written after
    // another one does, most of those reads miss and pread a whole block for
    // one vector of a kilobyte or so. Copied as its node is created, each
    // vector is read from the store once. The copy holds the floats
    // to_tensor<float> returned, so every distance, and the index, come out
    // the same. It is never written to hnsw.dat, and it is released when the
    // builder returns or throws.
    //
    // The vectors go in blocks because no builder knows how many nodes it will
    // insert: a vector grown by doubling would end with up to twice the room
    // it needs, and hold its old and new buffers at once while it grows. Each
    // block holds at least 32 MiB, the highest value glibc's malloc lets its
    // mapping threshold reach, so every block is mapped on its own and goes
    // back to the system when the build ends instead of staying resident
    // inside the heap. Pages of the last block that no vector reached are
    // never touched.
    struct BuildVectors {
        uint64_t first_node; // node id of the first vector copied
        uint64_t per_block;  // vectors in each block
        uint64_t count = 0;  // vectors copied so far
        std::vector<std::unique_ptr<float[]>> blocks;
    };
    std::unique_ptr<BuildVectors> build_vectors;

    static constexpr uint64_t BUILD_VECTORS_BLOCK_FLOATS = 8ULL * 1024 * 1024;

    // Holds build_vectors for the duration of a bulk builder.
    class BuildVectorsScope {
    public:
        explicit BuildVectorsScope(HNSWIndex& index);
        ~BuildVectorsScope();

        BuildVectorsScope(const BuildVectorsScope&) = delete;
        BuildVectorsScope& operator=(const BuildVectorsScope&) = delete;

    private:
        HNSWIndex& index;
    };

    // copy the vector of node_id, just created, into build_vectors
    void keep_build_vector(uint64_t node_id, const tensor::Tensor<float>& vector);

    // Puts in scratch the vector of node_id, from build_vectors when they hold
    // it and from the tensor store otherwise, and returns scratch. Callers
    // reuse scratch from one call to the next, so the copy path allocates
    // nothing.
    const tensor::Tensor<float>& vector_of(uint64_t node_id, tensor::Tensor<float>& scratch) const;

    // ==================== Thread Safety for Parallel Construction ====================
    // These are only used during parallel index construction
    mutable std::shared_mutex graph_mutex_;        // Protects graph structure (shared for reads, exclusive for writes)
    std::mutex entry_point_mutex_;                 // Protects entry point updates
    std::unique_ptr<std::mutex[]> node_locks_;     // Per-node locks for neighbor updates
    std::atomic<uint32_t> nodes_inserted_ { 0 };   // Progress counter for parallel construction

    // Search at layer using raw embeddings (internal helper)
    template<bool CheckTombstones>
    HNSWHeap search_at_layer_raw(
        const float* query_embedding,
        const std::vector<Entry>& entry_points,
        uint64_t num_neighbors,
        uint64_t layer,
        HNSWVisitedSet* visited_set_ptr,
        HNSWHeap* discarded_heap_ptr
    );

    // initialize constants for the index
    inline void init_constants()
    {
        M0 = 2 * params.M;
        Mi = params.M;
        random_layer_factor = 1.0l / std::log(static_cast<double>(params.M));
    }

    inline uint64_t create_new_node(ObjectId object_oid, ObjectId tensor_oid, uint64_t top_layer)
    {
        const uint32_t node_id = node_storage.size();
        // create node
        node_storage.emplace_back(object_oid, tensor_oid);

        // create node's neighbors
        auto neighbors = std::vector<HNSWEntryFlatMap>(top_layer + 1);
        node_neighbors_at_layer.emplace_back(std::move(neighbors));

        // create tombstone slot
        node_tombstones.push_back(false);

        // add to inverse lookup
        hnsw_node2node_id.emplace(node_storage.back(), node_id);

        return node_id;
    }

    // search the top num_neighbors at a layer given a query and a group of entry points
    template<bool CheckTombstones>
    HNSWHeap search_at_layer(
        const tensor::Tensor<float>& query_tensor,
        const std::vector<Entry>& entry_points,
        uint64_t num_neighbors,
        uint64_t layer,
        /* Arguments for resuming the iterative querying */
        // previously visited node_ids (iterative querying)
        HNSWVisitedSet* visited_set_ptr,
        // storage for discarded candidates (iterative querying)
        HNSWHeap* discarded_heap_ptr
    );

    // connect the node to the new neighbors (both ways) keeping the max edges limit
    void set_neighbors_at_layer(uint32_t node_id, uint64_t layer, const std::vector<Entry>& new_neighbors);

    // generate a random layer number
    inline uint64_t get_random_layer()
    {
        const double random_layer = -std::log(distribution(level_generator)) * random_layer_factor;
        return static_cast<uint64_t>(random_layer);
    }
};
} // namespace HNSW
