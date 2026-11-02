#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

#include <torch/torch.h>

#include "gnn/models/graphsage_model.h"
#include "gnn/projection/edge_orientation.h"
#include "gnn/storage/feature_matrix.h"
#include "gnn/storage/row_mapping.h"
#include "graph_models/object_id.h"

namespace GQL {
class ProjectionStorage;
}

namespace mdb::gnn {

/**
 * @brief Neighbour lists of a projection's nodes, asked for in ascending
 *        node-id order.
 *
 * Each list holds the neighbour ids in the order
 * EmbeddingWriter::lookup_neighbors_by_range() returns them (forward records
 * first, then reverse), so a keyed draw over it picks the same neighbours as
 * the extra-node sampler does over that function's lists.
 */
class OrderedNeighborScan {
public:
    virtual ~OrderedNeighborScan() = default;

    /// Start again from the smallest node id. Called once before each layer.
    virtual void rewind() = 0;

    /**
     * @brief Fill @p out with the neighbour ids of @p node_id.
     *
     * Between two rewind() calls, node ids must be strictly increasing; ids
     * the scan passes without being asked for are skipped.
     */
    virtual void neighbors(uint64_t node_id, std::vector<uint64_t>& out) = 0;
};

/**
 * @brief OrderedNeighborScan over the projection's edge B+Trees.
 *
 * One cursor over from_to_edge and one over to_from_edge, each moved forward
 * only, so a whole layer reads every record of each tree once, in key order,
 * instead of one range query per node. That works for every graph storage,
 * including CSR_HYBRID, whose per-node range query starts at the first leaf.
 * The cursors use the buffer manager, so the scan stays on the thread that
 * created it.
 */
class BptNeighborScan final : public OrderedNeighborScan {
public:
    BptNeighborScan(GQL::ProjectionStorage& storage, EdgeOrientation orientation);
    ~BptNeighborScan() override;

    void rewind() override;
    void neighbors(uint64_t node_id, std::vector<uint64_t>& out) override;

private:
    struct Cursor;
    std::unique_ptr<Cursor> forward_;
    std::unique_ptr<Cursor> reverse_;
};

/**
 * @brief Embeddings for every node of a projection, computed one layer at a
 *        time.
 *
 * For hop k from K-1 down to 0 (hop 0 next to the seeds, the one conv 0
 * reads), every node v gets
 *
 *     H_k[v] = apply_layer(k, H_{k+1}[v], mean of H_{k+1}[u] over u in S_k(v))
 *
 * with H_K the feature matrix and S_k(v) the keyed draw of fanouts[k]
 * neighbours of v, EmbeddingWriter::keyed_choose() with stream seed
 * EmbeddingWriter::keyed_stream_seed(seed, k, v), the draw the extra-node
 * sampler makes for v at hop k. H_0 is the embedding. Each node is computed
 * once per layer, so the work grows with the sum of the fanouts instead of
 * their product, and host memory holds chunks, never a row per node: the
 * intermediate layers live in scratch files indexed by feature-matrix row.
 *
 * Nodes are visited in ascending ObjectId order, which is how the edge
 * B+Trees are keyed. Each node's neighbour mean is summed in draw order by a
 * single worker, so the result does not depend on the number of threads; the
 * chunk size can change it within float rounding, through the matrix product.
 */
class LayerwiseInference {
public:
    enum class ScratchPrecision {
        FLOAT32,
        FLOAT16   ///< Half the scratch disk; the final layer is still float32
    };

    struct Config {
        /// Neighbours drawn per hop, fanouts[0] for the hop next to the seeds.
        /// A value at least the degree takes every neighbour (ALL_NEIGHBORS).
        std::vector<uint64_t> fanouts;
        uint64_t              seed       = 42;
        uint64_t              batch_size = 2048;  ///< Nodes per chunk
        uint64_t              threads    = 8;     ///< Gathering workers
        std::filesystem::path scratch_dir;
        ScratchPrecision      scratch_precision = ScratchPrecision::FLOAT32;
    };

    static constexpr uint64_t ALL_NEIGHBORS = UINT64_MAX;

    struct Result {
        uint64_t nodes              = 0;
        uint64_t embedding_dim      = 0;
        uint64_t layers             = 0;
        double   scan_ms            = 0.0;  ///< Scanning and drawing, calling thread
        double   gather_ms          = 0.0;  ///< Gathering and averaging, summed over workers
        double   compute_ms         = 0.0;  ///< Model layers, including device transfers
        double   write_ms           = 0.0;  ///< Scratch rows and sink calls
        double   total_ms           = 0.0;
        uint64_t peak_scratch_bytes = 0;
    };

    /// Receives each node's final embedding, on the calling thread.
    class Sink {
    public:
        virtual ~Sink() = default;
        /// @p position is the node's index in ascending ObjectId order.
        virtual void put(uint64_t position, ObjectId node, const float* embedding) = 0;
    };

    /**
     * @param model     Trained model; set to eval mode for the run. Every
     *                  reference must outlive the object.
     * @param features  [rows.size(), input_dim] FLOAT32 or FLOAT64 matrix,
     *                  indexed like @p rows.
     * @param rows      The projection's nodes and their feature rows.
     * @param scan      Neighbour lists in ascending node-id order.
     *
     * @throws std::invalid_argument when the fanouts, the features, the
     *         model or the sizes do not fit together.
     */
    LayerwiseInference(GraphSAGEModel&      model,
                       const FeatureMatrix& features,
                       const RowMapping&    rows,
                       OrderedNeighborScan& scan,
                       Config               config);

    /**
     * @brief Compute every embedding and hand it to @p sink.
     *
     * @throws std::runtime_error when a sampled neighbour has no feature row,
     *         or a scratch file cannot be created or written. Scratch files
     *         are removed on every exit.
     */
    Result run(Sink& sink);

private:
    GraphSAGEModel&      model_;
    const FeatureMatrix& features_;
    const RowMapping&    rows_;
    OrderedNeighborScan& scan_;
    Config               config_;
};

} // namespace mdb::gnn
