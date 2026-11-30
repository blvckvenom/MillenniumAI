#include "query/procedure/builtin/gnn_embed_procedure.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <torch/torch.h>

#include "query/procedure/procedure_context.h"

#include "gnn/models/graphsage_model.h"
#include "gnn/output/layerwise_inference.h"
#include "gnn/output/model_checkpoint.h"
#include "gnn/output/property_tensor_writer.h"
#include "gnn/output/written_export.h"
#include "gnn/projection/gnn_meta.h"
#include "gnn/sampling/sample_storage.h"
#include "gnn/storage/feature_matrix.h"
#include "gnn/storage/row_mapping.h"
#include "graph_models/gql/conversions.h"
#include "graph_models/gql/gql_object_id.h"
#include "graph_models/gql/projection/projection_manager.h"
#include "graph_models/gql/projection/projection_storage.h"
#include "query/procedure/builtin/gnn_procedure_utils.h"

namespace fs = std::filesystem;

namespace GQL::Procedures {

namespace {

// The fanouts option: a list of positive integers, -1 for a whole
// neighbourhood, in the order gnn_offline_sample reads its list.
std::vector<uint64_t> parse_fanouts_option(ObjectId value) {
    if (GQL_OID::get_type(value) != GQL_OID::Type::LIST) {
        throw std::runtime_error("gnn_embed: fanouts must be a list of integers");
    }
    std::vector<uint64_t> fanouts;
    for (const auto& item : Conversions::unpack_list(value)) {
        const auto type = GQL_OID::get_type(item);
        if (type != GQL_OID::Type::INT56_INLINE && type != GQL_OID::Type::INT64_EXTERN
            && type != GQL_OID::Type::INT64_TMP)
        {
            throw std::runtime_error("gnn_embed: fanouts must be a list of integers");
        }
        const int64_t f = Conversions::unpack_int(item);
        if (f == -1) {
            fanouts.push_back(mdb::gnn::LayerwiseInference::ALL_NEIGHBORS);
        } else if (f > 0) {
            fanouts.push_back(static_cast<uint64_t>(f));
        } else {
            throw std::runtime_error("gnn_embed: each fanout must be positive, or -1 for a "
                                     "whole neighbourhood; got " + std::to_string(f));
        }
    }
    if (fanouts.empty()) {
        throw std::runtime_error("gnn_embed: fanouts cannot be empty");
    }
    return fanouts;
}

// node_ids.npy and node_embeddings.npy, one row per node in ascending
// ObjectId order. The ids are the ObjectId values, as gnn_predict's export
// writes them.
class ExportSink final : public mdb::gnn::LayerwiseInference::Sink {
public:
    ExportSink(const fs::path& dir, uint64_t rows, uint64_t dim)
        : export_(dir, "node_ids.npy", "node_embeddings.npy", rows, dim) { }

    void put(uint64_t position, ObjectId node, const float* embedding) override {
        export_.put(position, node.get_value(), embedding);
    }

    void finish() { export_.finish(); }

private:
    mdb::gnn::WrittenExport export_;
};

// Each embedding as a tensor value of a node property of the projection: the
// records gnn_predict's writeProperty writes, so the property reads like any
// other node property and gnn_hnsw_create_property can index it. Nothing is
// kept per node; a rewrite leaves one record per node.
class PropertySink final : public mdb::gnn::LayerwiseInference::Sink {
public:
    PropertySink(GQL::ProjectionStorage& storage, const std::string& property, uint64_t dim)
        : writer_(storage, property), dim_(dim)
    {
        writer_.begin();
    }

    void put(uint64_t, ObjectId node, const float* embedding) override {
        const auto start = std::chrono::steady_clock::now();
        writer_.write(node, embedding, dim_);
        write_ms_ += ms_since(start);
    }

    /// Persists the records written so far: for the failure path, so the
    /// on-disk indexes match the catalog saved before the first record.
    void flush() { writer_.flush(); }

    /// Persists and checks both indexes; the count it returns is the one
    /// that can be reported as written.
    uint64_t finish() {
        const auto start = std::chrono::steady_clock::now();
        const uint64_t n = writer_.finish();
        write_ms_ += ms_since(start);
        return n;
    }

    uint64_t written() const { return writer_.written(); }
    double   write_ms() const { return write_ms_; }

private:
    static double ms_since(std::chrono::steady_clock::time_point start) {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - start).count();
    }

    mdb::gnn::PropertyTensorWriter writer_;
    uint64_t                       dim_;
    double                         write_ms_ = 0.0;
};

// One inference run, every output: each embedding goes to every sink.
class TeeSink final : public mdb::gnn::LayerwiseInference::Sink {
public:
    void add(mdb::gnn::LayerwiseInference::Sink& sink) { sinks_.push_back(&sink); }

    void put(uint64_t position, ObjectId node, const float* embedding) override {
        for (auto* sink : sinks_) {
            sink->put(position, node, embedding);
        }
    }

private:
    std::vector<mdb::gnn::LayerwiseInference::Sink*> sinks_;
};

} // namespace

void GnnEmbedProcedure::execute(ProcedureContext& ctx) {
    using namespace mdb::gnn;

    // ----- Argument parsing -----
    if (ctx.arguments.size() < 3 || ctx.arguments.size() > 4) {
        throw std::runtime_error(
            "gnn_embed requires 3-4 arguments.\n"
            "Usage: CALL gnn_embed(sampleName, featureName, checkpointPath [, options])");
    }

    auto sample_name    = ctx.get_string_argument(0);
    auto feature_name   = ctx.get_string_argument(1);
    auto checkpoint_arg = ctx.get_string_argument(2);
    validate_safe_name(sample_name,  "sampleName");
    validate_safe_name(feature_name, "featureName");

    std::vector<uint64_t> fanouts;  // empty = the sample's
    bool        nearest_first   = false;
    int64_t     seed            = 42;
    int64_t     threads         = 8;
    int64_t     batch_size      = 2048;
    std::string output_dir_name = "default";
    bool        do_export       = true;
    std::string write_property;
    std::string scratch_arg;
    auto        precision       = LayerwiseInference::ScratchPrecision::FLOAT32;

    if (ctx.arguments.size() == 4) {
        DictOptions opts(ctx.get_argument(3));
        if (auto v = opts.get_value("fanouts")) {
            fanouts = parse_fanouts_option(*v);
        }
        if (auto v = opts.get_bool("fanoutsNearestFirst")) {
            nearest_first = *v;
        }
        if (auto v = opts.get_int("seed")) {
            if (*v < 0) {
                throw std::runtime_error("gnn_embed: seed must be >= 0, got " + std::to_string(*v));
            }
            seed = *v;
        }
        if (auto v = opts.get_int("threads")) {
            if (*v < 1) {
                throw std::runtime_error("gnn_embed: threads must be >= 1, got " + std::to_string(*v));
            }
            threads = *v;
        }
        if (auto v = opts.get_int("batchSize")) {
            if (*v < 1) {
                throw std::runtime_error("gnn_embed: batchSize must be >= 1, got " + std::to_string(*v));
            }
            batch_size = *v;
        }
        if (auto v = opts.get_string("outputDir")) {
            validate_safe_name(*v, "outputDir");
            output_dir_name = *v;
        }
        if (auto v = opts.get_bool("export")) {
            do_export = *v;
        }
        if (auto v = opts.get_string("scratchDir")) {
            if (!fs::path(*v).is_absolute()) {
                throw std::runtime_error("gnn_embed: scratchDir must be an absolute path, got '"
                                         + *v + "'");
            }
            scratch_arg = *v;
        }
        if (auto v = opts.get_string("scratchPrecision")) {
            std::string p = *v;
            std::transform(p.begin(), p.end(), p.begin(), ::tolower);
            if (p == "float32") {
                precision = LayerwiseInference::ScratchPrecision::FLOAT32;
            } else if (p == "float16") {
                precision = LayerwiseInference::ScratchPrecision::FLOAT16;
            } else {
                throw std::runtime_error(
                    "gnn_embed: scratchPrecision must be 'float32' or 'float16', got '" + *v + "'");
            }
        }
        if (auto v = opts.get_string("writeProperty")) {
            write_property = *v;
            if (!write_property.empty()) validate_safe_name(write_property, "writeProperty");
        }
    }
    if (!do_export && write_property.empty()) {
        throw std::runtime_error(
            "gnn_embed: export:false without writeProperty leaves nothing to produce");
    }

    // ----- Sample, projection and gnn_meta -----
    auto db_folder    = get_db_folder();
    auto storage_path = SampleStorage::get_storage_path(db_folder, sample_name);
    if (!fs::is_directory(storage_path)) {
        throw std::runtime_error("gnn_embed: sample '" + sample_name + "' not found");
    }
    auto samples         = SampleStorage::open(storage_path);
    const auto& catalog  = samples.get_catalog();
    auto projection_name = catalog.projection_name;

    auto& proj_manager = GQL::ProjectionManager::get_instance();
    if (!proj_manager.projection_exists(projection_name)) {
        throw std::runtime_error(
            "gnn_embed: projection '" + projection_name + "' no longer exists");
    }
    auto proj_dir  = proj_manager.get_projection_dir(projection_name);
    auto meta_path = fs::path(proj_dir) / "gnn_meta.bin";
    if (!fs::exists(meta_path)) {
        throw std::runtime_error("gnn_embed: gnn_meta.bin not found at " + meta_path.string());
    }
    auto meta = GnnMeta::read(meta_path);

    // ----- Resolve checkpoint basename (relative or absolute), as gnn_predict does -----
    fs::path ckpt_basename;
    if (fs::path(checkpoint_arg).is_absolute()) {
        ckpt_basename = checkpoint_arg;
    } else {
        // Search all gnn_output subdirs for a matching checkpoint (first match wins)
        auto out_root = fs::path(proj_dir) / "gnn_output";
        if (fs::exists(out_root)) {
            for (const auto& sub : fs::directory_iterator(out_root)) {
                if (!sub.is_directory()) continue;
                auto cand = sub.path() / "checkpoints" / checkpoint_arg;
                if (ModelCheckpoint::exists(cand)) {
                    ckpt_basename = cand;
                    break;
                }
            }
        }
        if (ckpt_basename.empty()) {
            throw std::runtime_error(
                "gnn_embed: checkpoint '" + checkpoint_arg + "' not found in any "
                "output_dir under " + (fs::path(proj_dir) / "gnn_output").string());
        }
    }

    // ----- Peek checkpoint metadata, construct matching model -----
    auto peek_state = ModelCheckpoint::read_ckptmeta(
        fs::path(ckpt_basename.string() + ".ckptmeta"));

    GraphSAGEConfig gnn_config;
    gnn_config.input_dim   = peek_state.input_dim;
    gnn_config.hidden_dim  = peek_state.hidden_dim;
    gnn_config.num_classes = peek_state.num_classes;
    gnn_config.num_layers  = peek_state.num_layers;
    gnn_config.dropout     = peek_state.dropout;
    gnn_config.normalize   = peek_state.normalize;

    GraphSAGEModel model(gnn_config);
    auto loaded = ModelCheckpoint::load_weights(model, ckpt_basename);
    ModelCheckpoint::validate_compat(loaded, meta_path, projection_name);

    // ----- Fanouts, in hop order (fanouts[0] = the hop next to the seeds) -----
    if (fanouts.empty()) {
        fanouts = catalog.fanouts;  // the catalog already stores hop order
    } else if (!nearest_first) {
        std::reverse(fanouts.begin(), fanouts.end());
    }
    if (fanouts.size() != static_cast<size_t>(gnn_config.num_layers)) {
        throw std::runtime_error(
            "gnn_embed: " + std::to_string(fanouts.size()) + " fanouts for a model with "
            + std::to_string(gnn_config.num_layers) + " layers");
    }

    // ----- Features, rows and the edge B+Trees -----
    auto fm_path = fs::path(db_folder) / "gnn_features" / (feature_name + ".fmat");
    auto rm_path = fs::path(db_folder) / "gnn_features" / (feature_name + ".rmap");
    auto fm = FeatureMatrix::open(fm_path);
    auto rm = RowMapping::open(rm_path);
    if (fm.num_cols() != static_cast<uint64_t>(meta.feature_dim)) {
        throw std::runtime_error(
            "gnn_embed: feature_dim mismatch — projection gnn_meta.bin reports "
            + std::to_string(meta.feature_dim) + " but " + fm_path.string() + " has "
            + std::to_string(fm.num_cols()) + " columns");
    }
    // Layer 0 reads feature rows at random, one neighbour at a time.
    fm.advise_random_rows();

    GQL::ProjectionStorage proj_storage(proj_dir, db_folder);
    proj_storage.open();

    // The property sink first: it registers the key, creates the property
    // indexes when the projection has none and saves the catalog, all before
    // the edge scan opens its cursors.
    const auto hidden = static_cast<uint64_t>(gnn_config.hidden_dim);
    std::unique_ptr<PropertySink> property_sink;
    if (!write_property.empty()) {
        property_sink = std::make_unique<PropertySink>(proj_storage, write_property, hidden);
    }

    // The sample catalog does not record the orientation; gnn_predict assumes
    // UNDIRECTED as well, which is how the papers100M samples were built.
    BptNeighborScan scan(proj_storage, EdgeOrientation::UNDIRECTED);

    // ----- Run -----
    // Created even without the export: the default scratch lives under it.
    auto output_dir = fs::path(proj_dir) / "gnn_output" / output_dir_name;
    fs::create_directories(output_dir);

    LayerwiseInference::Config config;
    config.fanouts           = fanouts;
    config.seed              = static_cast<uint64_t>(seed);
    config.batch_size        = static_cast<uint64_t>(batch_size);
    config.threads           = static_cast<uint64_t>(threads);
    config.scratch_dir       = scratch_arg.empty() ? output_dir / "scratch" : fs::path(scratch_arg);
    config.scratch_precision = precision;

    TeeSink sinks;
    std::unique_ptr<ExportSink> export_sink;
    if (do_export) {
        export_sink = std::make_unique<ExportSink>(output_dir, rm.size(), hidden);
        sinks.add(*export_sink);
    }
    if (property_sink) {
        sinks.add(*property_sink);
    }

    LayerwiseInference engine(model, fm, rm, scan, config);
    LayerwiseInference::Result result;
    try {
        result = engine.run(sinks);
    } catch (const std::exception& e) {
        if (property_sink) {
            // The records that went in stay on disk under the catalog saved
            // before the first one; a re-run replaces them.
            try {
                property_sink->flush();
            } catch (...) {
                // keep the original error
            }
            throw std::runtime_error(
                "gnn_embed: failed after writing " + std::to_string(property_sink->written())
                + " of " + std::to_string(rm.size()) + " nodes to property '" + write_property
                + "': " + e.what());
        }
        throw;
    }
    if (export_sink) {
        export_sink->finish();
    }
    uint64_t nodes_written = 0;
    double   property_ms   = 0.0;
    if (property_sink) {
        nodes_written = property_sink->finish();
        property_ms   = property_sink->write_ms();
    }

    // ----- Yields -----
    ctx.yield("checkpointPath",   ctx.create_string(fs::absolute(ckpt_basename).string()));
    ctx.yield("nodesEmbedded",    ctx.create_int(static_cast<int64_t>(result.nodes)));
    ctx.yield("nodesWritten",     ctx.create_int(static_cast<int64_t>(nodes_written)));
    ctx.yield("embeddingDim",     ctx.create_int(static_cast<int64_t>(result.embedding_dim)));
    ctx.yield("numLayers",        ctx.create_int(static_cast<int64_t>(result.layers)));
    ctx.yield("exportDir",        ctx.create_string(
                                      do_export ? fs::absolute(output_dir).string() : std::string()));
    ctx.yield("totalMillis",      ctx.create_float(static_cast<float>(result.total_ms)));
    ctx.yield("scanMillis",       ctx.create_float(static_cast<float>(result.scan_ms)));
    ctx.yield("gatherMillis",     ctx.create_float(static_cast<float>(result.gather_ms)));
    ctx.yield("computeMillis",    ctx.create_float(static_cast<float>(result.compute_ms)));
    ctx.yield("writeMillis",      ctx.create_float(static_cast<float>(result.write_ms)));
    ctx.yield("propertyMillis",   ctx.create_float(static_cast<float>(property_ms)));
    ctx.yield("peakScratchBytes", ctx.create_int(static_cast<int64_t>(result.peak_scratch_bytes)));
    ctx.yield_row();
}

} // namespace GQL::Procedures
