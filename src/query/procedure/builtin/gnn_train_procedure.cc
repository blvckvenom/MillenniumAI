#include "query/procedure/builtin/gnn_train_procedure.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <thread>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include <torch/torch.h>

#ifdef GNN_CUDA_ENABLED
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAFunctions.h>
#endif

#include "gpu/gpu_device.h"   // detect_resources() for the dynamic-cache calibration

#include "misc/ablation_registry.h"
#include "query/procedure/procedure_context.h"

#include "gnn/models/graphsage_model.h"
#include "gnn/output/auto_checkpointer.h"
#include "gnn/output/embedding_writer.h"
#include "gnn/output/model_checkpoint.h"
#include "gnn/projection/gnn_meta.h"
#include "gnn/sampling/sample_catalog.h"
#include "gnn/sampling/sample_storage.h"
#include "gnn/storage/cache_stats_snapshot.h"
#include "gnn/storage/feature_matrix.h"
#include "gnn/storage/four_level_store.h"
#include "gnn/storage/row_mapping.h"
#include "gnn/storage/vram_calib_io.h"
#include "gnn/storage/feature_matrix.h"
#include "gnn/training/feature_label_integrity.h"
#include <cstdio>
#include <iostream>
#include "gnn/training/batch_assembler.h"
#include "gnn/training/label_store.h"
#include "gnn/training/mini_batch.h"
#include "gnn/training/npy_writer.h"
#include "gnn/training/split_store.h"
#include "gnn/training/training_loop.h"
#include "misc/available_ram.h"
#include "graph_models/gql/gql_model.h"
#include "graph_models/gql/projection/projection_manager.h"
#include "graph_models/gql/projection/projection_storage.h"
#include "query/procedure/builtin/gnn_procedure_utils.h"

namespace fs = std::filesystem;

namespace GQL::Procedures {

// =============================================================================
// Helper: write training_log.json
// =============================================================================

// CacheStatsSnapshot was moved to a public header so TrainingLoop can take it
// as a callback return type. Re-export under the GQL::Procedures namespace via
// using-alias to keep this file's internal references unqualified.
using CacheStatsSnapshot = mdb::gnn::CacheStatsSnapshot;

namespace {

// Thrown when the feature<->label integrity gate returns a FAILED verdict.
// A distinct type so the gate's catch can propagate the verdict while
// treating every other exception (e.g. a corrupt or unreadable fmat, which
// merely prevents RUNNING the check — gnn_train itself never reads the
// source fmat) as a non-fatal skip.
struct FeatureLabelIntegrityError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

} // namespace

static void write_training_log(
    const fs::path&                          output_dir,
    const std::string&                       model_name,
    const std::string&                       sample_name,
    const std::string&                       feature_name,
    const std::string&                       projection_name,
    const mdb::gnn::TrainingLoop::Config&    loop_config,
    const mdb::gnn::GraphSAGEConfig&         gnn_config,
    const mdb::gnn::TrainingLoop::Result&    result,
    double                                   test_accuracy,
    bool                                     exported_embeddings,
    const CacheStatsSnapshot&                cache_stats)
{
    std::ofstream f(output_dir / "training_log.json");
    if (!f.is_open()) {
        throw std::runtime_error(
            "gnn_train: cannot write training_log.json to: " + output_dir.string());
    }

    f << std::fixed << std::setprecision(6);
    f << "{\n";
    f << "  \"version\": 1,\n";
    f << "  \"model\": \"" << model_name << "\",\n";
    f << "  \"sample_name\": \"" << sample_name << "\",\n";
    f << "  \"feature_name\": \"" << feature_name << "\",\n";
    f << "  \"projection_name\": \"" << projection_name << "\",\n";

    // Hyperparameters
    f << "  \"hyperparameters\": {\n";
    f << "    \"input_dim\": " << gnn_config.input_dim << ",\n";
    f << "    \"hidden_dim\": " << gnn_config.hidden_dim << ",\n";
    f << "    \"num_classes\": " << gnn_config.num_classes << ",\n";
    f << "    \"num_layers\": " << gnn_config.num_layers << ",\n";
    f << "    \"dropout\": " << gnn_config.dropout << ",\n";
    f << "    \"normalize\": " << (gnn_config.normalize ? "true" : "false") << ",\n";
    f << "    \"learning_rate\": " << loop_config.learning_rate << ",\n";
    f << "    \"weight_decay\": " << loop_config.weight_decay << ",\n";
    f << "    \"epochs\": " << loop_config.epochs << ",\n";
    f << "    \"patience\": " << loop_config.patience << ",\n";
    f << "    \"tolerance\": " << loop_config.tolerance << ",\n";
    f << "    \"random_seed\": " << loop_config.random_seed << "\n";
    f << "  },\n";

    // Results
    f << "  \"results\": {\n";
    f << "    \"ran_epochs\": " << result.ran_epochs << ",\n";
    f << "    \"converged\": " << (result.converged ? "true" : "false") << ",\n";
    f << "    \"best_val_accuracy\": " << result.best_val_accuracy << ",\n";
    f << "    \"test_accuracy\": " << test_accuracy << ",\n";
    f << "    \"train_seconds\": " << result.train_seconds << ",\n";
    // Per-stage timing breakdown (sum across all train batches across all
    // epochs). Per-session, NOT accumulated across resume_from continuations.
    f << "    \"assemble_seconds\": " << result.assemble_seconds << ",\n";
    f << "    \"forward_seconds\": "  << result.forward_seconds  << ",\n";
    f << "    \"backward_seconds\": " << result.backward_seconds << "\n";
    f << "  },\n";

    // Per-epoch losses
    f << "  \"epoch_losses\": [";
    for (size_t i = 0; i < result.epoch_losses.size(); ++i) {
        if (i > 0) f << ", ";
        f << result.epoch_losses[i];
    }
    f << "],\n";

    f << "  \"exported_embeddings\": " << (exported_embeddings ? "true" : "false") << ",\n";

    // FourLevelStore cache statistics — DiskGNN cache hierarchy diagnostics.
    // l1_hit_ratio + l2_hit_ratio + (l3_reads + l4_reads) / total_requests = 1.0
    // when every requested node was resolved (note that l3 also accumulates
    // misses where the node was outside the projection — see four_level_store.cc).
    //
    // Byte-level fields are included for disk-traffic accounting comparable
    // to DiskGNN (SIGMOD 2025) Table 1, row "Disk access volume (GB)"
    // (= total_bytes_disk).
    f << "  \"cache_stats\": {\n";
    f << "    \"l1_hits\": "              << cache_stats.l1_hits              << ",\n";
    f << "    \"l2_hits\": "              << cache_stats.l2_hits              << ",\n";
    f << "    \"l3_reads\": "             << cache_stats.l3_reads             << ",\n";
    f << "    \"l4_reads\": "             << cache_stats.l4_reads             << ",\n";
    f << "    \"total_requests\": "       << cache_stats.total_requests       << ",\n";
    f << "    \"l1_hit_ratio\": "         << cache_stats.l1_hit_ratio()       << ",\n";
    f << "    \"l2_hit_ratio\": "         << cache_stats.l2_hit_ratio()       << ",\n";
    f << "    \"l1_bytes_served\": "      << cache_stats.l1_bytes_served      << ",\n";
    f << "    \"l2_bytes_served\": "      << cache_stats.l2_bytes_served      << ",\n";
    f << "    \"l3_bytes_wanted\": "      << cache_stats.l3_bytes_wanted      << ",\n";
    f << "    \"l3_bytes_disk\": "        << cache_stats.l3_bytes_disk        << ",\n";
    f << "    \"l4_bytes_wanted\": "      << cache_stats.l4_bytes_wanted      << ",\n";
    f << "    \"l4_bytes_disk\": "        << cache_stats.l4_bytes_disk        << ",\n";
    f << "    \"total_bytes_disk\": "     << cache_stats.total_bytes_disk()   << ",\n";
    f << "    \"l3_read_amplification\": "<< cache_stats.l3_read_amplification() << "\n";
    f << "  }\n";
    f << "}\n";

    if (!f) {
        throw std::runtime_error(
            "gnn_train: I/O error writing training_log.json to: " + output_dir.string());
    }
}

// =============================================================================
// Helper: export embeddings (hidden representations before classifier)
// =============================================================================

// splits.npy encodes the SplitType ordinal per row; pin the mapping the
// manifest documents so an enum reorder cannot silently change the file format.
static_assert(static_cast<int>(mdb::gnn::SplitType::TRAIN) == 0
              && static_cast<int>(mdb::gnn::SplitType::VALIDATION) == 1
              && static_cast<int>(mdb::gnn::SplitType::TEST) == 2,
              "splits.npy encoding (0=train 1=validation 2=test) must match SplitType");

// Sidecar of embeddings.npy: everything an external consumer (NumPy/PyTorch/
// DGL/PyG) needs to rebuild and evaluate the model without parsing any
// MillenniumDB-internal binary format. All values come from the live model
// config and sample catalog — nothing is assumed about dims or layer count.
static void write_export_manifest(
    const fs::path&                  output_dir,
    const mdb::gnn::SampleCatalog&   catalog,
    const mdb::gnn::GraphSAGEConfig& gnn_config,
    const std::string&               feature_name,
    int64_t                          num_rows)
{
    std::ofstream f(output_dir / "export_manifest.json");
    if (!f.is_open()) {
        throw std::runtime_error(
            "gnn_train: cannot write export_manifest.json to: " + output_dir.string());
    }

    f << std::fixed << std::setprecision(6);
    f << "{\n";
    f << "  \"format\": \"mdb-gnn-export\",\n";
    f << "  \"version\": 1,\n";

    f << "  \"model\": {\n";
    f << "    \"type\": \"graphsage_mean\",\n";
    f << "    \"input_dim\": " << gnn_config.input_dim << ",\n";
    f << "    \"hidden_dim\": " << gnn_config.hidden_dim << ",\n";
    f << "    \"num_classes\": " << gnn_config.num_classes << ",\n";
    f << "    \"num_layers\": " << gnn_config.num_layers << ",\n";
    f << "    \"dropout\": " << gnn_config.dropout << ",\n";
    f << "    \"normalize\": " << (gnn_config.normalize ? "true" : "false") << "\n";
    f << "  },\n";

    // Semantics the parameter shapes alone cannot convey. The weights live in
    // model.pt (LibTorch archive; open with torch.jit.load and read the named
    // parameters conv_0..conv_{L-1} plus classifier).
    f << "  \"forward\": {\n";
    f << "    \"layer_apply_order\": \"conv_{num_layers-1} first (consumes input features), "
         "conv_0 last (produces seed hidden states)\",\n";
    f << "    \"conv\": \"linear(concat(self, mean_neighbors)) — self half occupies the "
         "first in_dim columns of conv_k.weight\",\n";
    f << "    \"mean\": \"scatter-sum over incoming messages divided by "
         "clamp_min(in_degree, 1); a node with no sampled neighbors aggregates to zero\",\n";
    f << "    \"between_hidden_layers\": \"relu, then dropout (train only), then l2 "
         "row-normalize when normalize=true; nothing after the last conv\",\n";
    f << "    \"head\": \"classifier = linear(hidden_dim -> num_classes) applied to the "
         "last conv output with no activation in between (embeddings.npy rows are that "
         "pre-classifier hidden state)\"\n";
    f << "  },\n";

    f << "  \"sample\": {\n";
    f << "    \"projection_name\": \"" << catalog.projection_name << "\",\n";
    f << "    \"sample_name\": \"" << catalog.sample_name << "\",\n";
    f << "    \"feature_name\": \"" << feature_name << "\",\n";
    // Both fanout orders are spelled out so no consumer ever has to know which
    // convention the producing procedure call used.
    f << "    \"fanouts_hop_order\": [";
    for (size_t i = 0; i < catalog.fanouts.size(); ++i) {
        if (i > 0) f << ", ";
        f << catalog.fanouts[i];
    }
    f << "],\n";
    f << "    \"fanouts_dgl_order\": [";
    for (size_t i = catalog.fanouts.size(); i-- > 0;) {
        if (i + 1 < catalog.fanouts.size()) f << ", ";
        f << catalog.fanouts[i];
    }
    f << "],\n";
    f << "    \"fanout_convention\": \"fanouts_hop_order[0] samples the hop adjacent to "
         "the seeds (the catalog's storage order); fanouts_dgl_order is the same list "
         "reversed, as DGL/GraphBolt samplers expect it\",\n";
    f << "    \"batch_size\": " << catalog.batch_size << ",\n";
    f << "    \"random_seed\": " << catalog.random_seed << ",\n";
    f << "    \"total_batches\": " << catalog.total_batches << ",\n";
    f << "    \"train_batches\": " << catalog.train_batches << ",\n";
    f << "    \"validation_batches\": " << catalog.validation_batches << ",\n";
    f << "    \"test_batches\": " << catalog.test_batches << ",\n";
    f << "    \"sample_content_fp\": \"" << std::hex << catalog.sample_content_fp
      << std::dec << "\"\n";
    f << "  },\n";

    f << "  \"files\": {\n";
    f << "    \"embeddings.npy\": \"float32 [" << num_rows << ", " << gnn_config.hidden_dim
      << "] pre-classifier seed embeddings\",\n";
    f << "    \"seed_ids.npy\": \"int64 [" << num_rows << "] raw node ids as stored in the "
         "sample (projection ObjectId bits)\",\n";
    f << "    \"seed_rows.npy\": \"int64 [" << num_rows << "] feature-matrix row of each "
         "seed; -1 = node without a feature row\",\n";
    f << "    \"labels.npy\": \"int64 [" << num_rows << "] class label per seed; -1 = "
         "unlabeled\",\n";
    f << "    \"splits.npy\": \"int64 [" << num_rows << "] 0=train 1=validation 2=test\"\n";
    f << "  },\n";

    f << "  \"row_alignment\": \"rows across all five files are the seeds in batch order: "
         "batch 0 seeds, batch 1 seeds, ..., batch " << (catalog.total_batches - 1)
      << " seeds\"\n";
    f << "}\n";

    if (!f) {
        throw std::runtime_error(
            "gnn_train: I/O error writing export_manifest.json to: " + output_dir.string());
    }
}

static void export_embeddings(
    mdb::gnn::GraphSAGEModel&        model,
    mdb::gnn::BatchAssembler&        assembler,
    const mdb::gnn::SampleCatalog&   catalog,
    const mdb::gnn::GraphSAGEConfig& gnn_config,
    const std::string&               feature_name,
    const fs::path&                  output_dir)
{
    torch::NoGradGuard no_grad;
    model.eval();

    std::vector<torch::Tensor> all_embeddings;
    std::vector<torch::Tensor> all_seed_ids;
    std::vector<torch::Tensor> all_seed_rows;
    std::vector<torch::Tensor> all_labels;
    std::vector<torch::Tensor> all_splits;
    auto model_device = model.parameters().begin()->device();

    // Off, the export first redoes the pass it used to throw away: every
    // batch is assembled, moved to the device and embedded, its embeddings
    // kept on the host, and then assembled a second time for nothing. All of
    // it is dropped before the pass below, which writes the files, so the
    // output is the same and only the extra work (about three times the
    // assembling and twice the inference) is measured.
    static const bool single_pass = Ablation::flag("MDB_GNN_EXPORT_SINGLE_PASS", true);
    if (!single_pass) {
        std::vector<torch::Tensor> discarded;
        for (uint64_t bid = 0; bid < catalog.total_batches; ++bid) {
            auto mini = assembler.assemble(bid);
            if (!model_device.is_cpu()) {
                mini.features = mini.features.to(model_device);
                for (auto& ei : mini.edge_indices) {
                    ei = ei.to(model_device);
                }
                for (auto& ai : mini.active_indices_per_layer) {
                    ai = ai.to(model_device);
                }
            }
            auto emb = model.get_embeddings(
                mini.features,
                mini.edge_indices,
                mini.active_sizes_per_layer
            );
            discarded.push_back(emb.cpu());
            auto again = assembler.assemble(bid);  // assembled again and dropped
            (void) again;
        }
        discarded.clear();
    }

    // Single pass: assemble each batch, compute the seed embeddings, accumulate.
    // Embeddings are laid out batch 0 seeds, batch 1 seeds, ... batch N seeds.
    for (uint64_t bid = 0; bid < catalog.total_batches; ++bid) {
        auto mini = assembler.assemble(bid);

        // Row-aligned identity sidecars, captured on CPU before any device
        // moves. Labels are masked to the uniform -1 = "no usable label"
        // convention (without a LabelStore the assembler zero-fills them).
        all_seed_ids.push_back(mini.seed_ids);
        all_seed_rows.push_back(mini.seed_rows);
        all_labels.push_back(
            torch::where(mini.label_mask, mini.labels,
                         torch::full_like(mini.labels, -1)));
        all_splits.push_back(
            torch::full({static_cast<int64_t>(mini.num_seeds)},
                        static_cast<int64_t>(mini.split), torch::kInt64));

        if (!model_device.is_cpu()) {
            mini.features = mini.features.to(model_device);
            for (auto& ei : mini.edge_indices) {
                ei = ei.to(model_device);
            }
            for (auto& ai : mini.active_indices_per_layer) {
                ai = ai.to(model_device);
            }
        }
        auto emb = model.get_embeddings(
            mini.features,
            mini.edge_indices,
            mini.active_sizes_per_layer
        );
        all_embeddings.push_back(emb.cpu());
    }

    if (!all_embeddings.empty()) {
        auto combined = torch::cat(all_embeddings, /*dim=*/0);
        mdb::gnn::NpyWriter::write_float32(output_dir / "embeddings.npy", combined);
        mdb::gnn::NpyWriter::write_int64(output_dir / "seed_ids.npy",
                                         torch::cat(all_seed_ids, /*dim=*/0));
        mdb::gnn::NpyWriter::write_int64(output_dir / "seed_rows.npy",
                                         torch::cat(all_seed_rows, /*dim=*/0));
        mdb::gnn::NpyWriter::write_int64(output_dir / "labels.npy",
                                         torch::cat(all_labels, /*dim=*/0));
        mdb::gnn::NpyWriter::write_int64(output_dir / "splits.npy",
                                         torch::cat(all_splits, /*dim=*/0));
        write_export_manifest(output_dir, catalog, gnn_config, feature_name,
                              combined.size(0));
    }

    model.train();
}


// =============================================================================
// Helpers extracted from GnnTrainProcedure::execute()
// =============================================================================

namespace {

// All caller-tunable knobs of gnn_train with their documented defaults.
// Field names, option keys, and defaults are the procedure's public surface;
// parse_options_argument() fills them from the optional third CALL argument.
struct TrainOptions {
    std::string model_type       = "graphsage";
    int64_t     hidden_dim       = 256;
    double      dropout          = 0.5;
    uint64_t    epochs           = 50;
    double      lr               = 0.01;
    double      weight_decay     = 0.0;
    uint64_t    patience         = 5;
    double      tolerance        = 1e-4;
    bool        normalize        = false;
    int64_t     random_seed      = -1;
    std::string output_dir_name  = "default";
    bool        export_emb       = true;
    int64_t     sample_cache_mb  = -1;  // -1 = auto (RAM/4), 0 = disabled, >0 = MB
    std::string write_property;              // writeProperty option (empty = no write-back)
    // writeCoverage option: which nodes get the embedding property. 'all'
    // (the default, and the historical behaviour) writes every node in the
    // projection, inferring the non-seeds on the fly; 'seeds' writes only the
    // nodes that were sampling seeds, which under usePredefinedSplits is
    // exactly the labelled train/val/test set. 'all' is unaffordable on
    // graphs with hundreds of millions of nodes (ogbn-papers100M scale), and
    // EmbeddingWriter refuses it when the host cannot hold the result.
    mdb::gnn::EmbeddingWriter::Coverage write_coverage = mdb::gnn::EmbeddingWriter::Coverage::ALL;
    uint64_t    inference_batch_size = 0;    // 0 = EmbeddingWriter's default non-seed inference chunk size
    std::string resume_from;       // empty = fresh training
    bool        save_on_best_val = true;
    bool        save_final       = true;
    std::string profile_log_path = "";  // per-batch timing CSV (empty = disabled)
    // Read-only isolation bench: skip model forward/backward + validation;
    // run only the producer (read_sample + load_batch_features + assemble).
    // The per-epoch disk-traffic and epoch-time yields then measure the read
    // path's throughput unthrottled by compute, which tells a compute-paced
    // read path apart from one running at its own limit.
    bool        read_only_bench  = false;
    // Test-at-best-val: also evaluate the test split at the best-validation
    // epoch and yield testAccuracyAtBestVal. This is the protocol of DiskGNN
    // (SIGMOD 2025) §7.1: "we report the test accuracy at the epoch when
    // the highest validation accuracy is achieved".
    bool        track_test_at_best_val = false;
    // LR schedule: "cosine" = cosine decay (default), "" = constant lr
    // (opt out via lrSchedule:''). Cosine is the default because on a
    // 50-epoch GraphSAGE run over ogbn-papers100M it lifted test-at-best-val
    // accuracy by over a point (~0.640 -> ~0.654) with no measured downside;
    // constant lr stays available as the baseline for comparing against
    // systems trained without a schedule.
    std::string lr_schedule = "cosine";
    // Async batch prefetcher: overlaps each batch's assemble+host-to-device
    // transfer with the previous batch's model forward+backward via a
    // single-worker bounded-queue producer-consumer. Default true: measured
    // ~1.6× end-to-end training speedup on ogbn-papers100M with bit-identical
    // accuracy (the producer and the model use disjoint state).
    bool        use_async_prefetcher = true;
    // Split assemble_kernel and model.forward+backward onto separate CUDA
    // streams (c10::cuda::CUDAStream + at::cuda::CUDAEvent cross-stream sync).
    // Default false: measured neutral (~1.4% over the async prefetcher alone)
    // on a consumer 16 GB GPU — per-batch host-blocking syncs (loss.item())
    // consume the concurrency window a second stream would exploit, and the
    // assemble kernel is too small to contend for SMs — so it stays opt-in.
    bool        use_cuda_streams     = false;
    // Number of worker threads in AsyncBatchPrefetcher. Each worker owns a
    // private DirectIoReader and pinned host buffer so workers do not share
    // mutable I/O state. Default 0 = AUTO (host-adaptive, resolved below from
    // hardware_concurrency or MDB_GNN_PREFETCH_WORKERS env); explicit
    // prefetchNumWorkers (>=1) overrides.
    uint64_t    prefetch_num_workers = 0;
    // AsyncBatchPrefetcher shared-queue size. The prefetcher caps live workers
    // at min(prefetch_num_workers, this), so N>2 workers need a larger queue.
    // Default 2, matching DiskGNN (SIGMOD 2025) §6: "the sizes of all
    // shared queues are set to 2"; auto-raised to the worker count below
    // if the caller bumped workers but left this default.
    uint64_t    prefetch_queue_size = 2;

    // The three block-consumption toggles. apply_block_mode_override() reads
    // them from the options map itself; they are kept here only so declare()
    // can report what the call passed. Unset means the MDB_GNN_NO_* switches
    // decide.
    std::optional<bool> no_blocks;
    std::optional<bool> no_self_contained;
    std::optional<bool> no_packed_full;

    // Option keys present in the options map, so declare() can tell a value
    // the call passed from a default.
    std::set<std::string> passed_keys;

    // Parses the optional third CALL argument (an options map) into the
    // fields above, validating each value. Assumes the positional arguments
    // were already validated (ctx holds 2 or 3 arguments); fields keep their
    // defaults for keys the caller did not pass.
    void parse_options_argument(ProcedureContext& ctx);

    // Prints one "[OPTION] gnn_train.<key>=<value> source=call|default" line
    // per option, with the value the run uses. Call options leave no
    // [ABLATION] line, so without this a run's log could not show which
    // options it trained with. Assumes prefetch_num_workers was resolved and
    // make_loop_config() already raised the queue size. source=default means
    // only that the call omitted the key: an env switch may still have set
    // the value, and its own [ABLATION] line says so.
    void declare() const;

    // Builds the TrainingLoop configuration from the parsed options plus the
    // resolved output directory. Assumes prefetch_num_workers was already
    // resolved (non-zero); auto-raises prefetch_queue_size to the worker
    // count in place, so call it before reading that field again.
    mdb::gnn::TrainingLoop::Config make_loop_config(const fs::path& output_dir);
};

void TrainOptions::parse_options_argument(ProcedureContext& ctx) {
    using namespace mdb::gnn;

    if (ctx.arguments.size() == 3) {
        DictOptions opts(ctx.get_argument(2));

        for (const char* key : {
                 "model", "hiddenDim", "dropout", "epochs", "lr", "weightDecay",
                 "patience", "tolerance", "sampleCacheMb", "useAsyncPrefetcher",
                 "useCudaStreams", "prefetchNumWorkers", "prefetchQueueSize",
                 "normalize", "randomSeed", "outputDir", "exportEmbeddings",
                 "writeProperty", "writeCoverage", "inferenceBatchSize",
                 "resumeFrom", "saveOnBestVal", "saveFinal", "profileLog",
                 "readOnlyBench", "trackTestAtBestVal", "lrSchedule",
                 "noBlocks", "noSelfContained", "noPackedFull"}) {
            if (opts.get_value(key)) passed_keys.insert(key);
        }
        no_blocks         = opts.get_bool("noBlocks");
        no_self_contained = opts.get_bool("noSelfContained");
        no_packed_full    = opts.get_bool("noPackedFull");

        if (auto v = opts.get_string("model")) {
            std::string m = *v;
            std::transform(m.begin(), m.end(), m.begin(), ::tolower);
            if (m != "graphsage") {
                throw std::runtime_error(
                    "Unsupported model: '" + *v + "'. Currently only 'graphsage' is supported.");
            }
            model_type = m;
        }
        if (auto v = opts.get_int("hiddenDim")) {
            if (*v <= 0) throw std::runtime_error("hiddenDim must be positive, got: " + std::to_string(*v));
            hidden_dim = *v;
        }
        if (auto v = opts.get_double("dropout")) {
            if (*v < 0.0 || *v >= 1.0) throw std::runtime_error("dropout must be in [0, 1), got: " + std::to_string(*v));
            dropout = *v;
        }
        if (auto v = opts.get_int("epochs")) {
            if (*v <= 0) throw std::runtime_error("epochs must be positive, got: " + std::to_string(*v));
            epochs = static_cast<uint64_t>(*v);
        }
        if (auto v = opts.get_double("lr")) {
            if (*v <= 0.0) throw std::runtime_error("lr must be positive, got: " + std::to_string(*v));
            lr = *v;
        }
        if (auto v = opts.get_double("weightDecay")) {
            if (*v < 0.0) throw std::runtime_error("weightDecay must be non-negative, got: " + std::to_string(*v));
            weight_decay = *v;
        }
        if (auto v = opts.get_int("patience")) {
            if (*v <= 0) throw std::runtime_error("patience must be positive, got: " + std::to_string(*v));
            patience = static_cast<uint64_t>(*v);
        }
        if (auto v = opts.get_double("tolerance")) {
            if (*v < 0.0) throw std::runtime_error("tolerance must be non-negative, got: " + std::to_string(*v));
            tolerance = *v;
        }
        // Deserialized-sample cache budget (train hot path): -1 auto, 0 off, >0 MB.
        if (auto v = opts.get_int("sampleCacheMb")) {
            sample_cache_mb = *v;
        }
        // Opt-in async batch prefetcher (producer-consumer overlap of assemble
        // + transfer with model forward+backward).
        if (auto v = opts.get_bool("useAsyncPrefetcher")) {
            use_async_prefetcher = *v;
        }
        // Opt-in CUDA streams for overlapping assemble_kernel with model
        // forward+backward on separate GPU streams.
        if (auto v = opts.get_bool("useCudaStreams")) {
            use_cuda_streams = *v;
        }
        // Multi-worker AsyncBatchPrefetcher: each worker has its own
        // DirectIoReader + pinned buffer to avoid shared mutable I/O state.
        if (auto v = opts.get_int("prefetchNumWorkers")) {
            if (*v < 1) {
                throw std::runtime_error(
                    "prefetchNumWorkers must be >= 1, got: " +
                    std::to_string(*v));
            }
            prefetch_num_workers = static_cast<uint64_t>(*v);
        }
        // The AsyncBatchPrefetcher caps the live worker count at
        // min(prefetchNumWorkers, prefetchQueueSize), so N>2 workers require a
        // larger queue. Expose the queue size; default stays 2 (see the
        // DiskGNN SIGMOD 2025 §6 note on the config default above).
        // Auto-raised to prefetchNumWorkers below if the caller bumped workers
        // but left the queue at the default.
        if (auto v = opts.get_int("prefetchQueueSize")) {
            if (*v < 1) {
                throw std::runtime_error(
                    "prefetchQueueSize must be >= 1, got: " +
                    std::to_string(*v));
            }
            prefetch_queue_size = static_cast<uint64_t>(*v);
        }
        if (auto v = opts.get_bool("normalize")) {
            normalize = *v;
        }
        if (auto v = opts.get_int("randomSeed")) {
            random_seed = *v;
        }
        if (auto v = opts.get_string("outputDir")) {
            if (v->empty()) throw std::runtime_error("outputDir cannot be empty.");
            validate_safe_name(*v, "outputDir");
            output_dir_name = *v;
        }
        if (auto v = opts.get_bool("exportEmbeddings")) {
            export_emb = *v;
        }
        if (auto v = opts.get_string("writeProperty")) {
            write_property = *v;
            if (write_property.empty()) {
                throw std::runtime_error("writeProperty must be a non-empty string");
            }
            validate_safe_name(write_property, "writeProperty");
        }
        // Node set the write-back covers. Case-insensitive, mirroring the
        // `model` option's parse.
        if (auto v = opts.get_string("writeCoverage")) {
            std::string c = *v;
            std::transform(c.begin(), c.end(), c.begin(), ::tolower);
            if (c == "all") {
                write_coverage = EmbeddingWriter::Coverage::ALL;
            } else if (c == "seeds") {
                write_coverage = EmbeddingWriter::Coverage::SEEDS;
            } else {
                throw std::runtime_error(
                    "writeCoverage must be 'all' or 'seeds', got: '" + *v + "'");
            }
        }
        if (auto v = opts.get_int("inferenceBatchSize")) {
            if (*v <= 0) {
                throw std::runtime_error(
                    "inferenceBatchSize must be positive, got: "
                    + std::to_string(*v));
            }
            inference_batch_size = static_cast<uint64_t>(*v);
        }
        if (auto v = opts.get_string("resumeFrom")) {
            resume_from = *v;
            // Empty string is allowed (= fresh training); non-empty paths validated at load time
        }
        if (auto v = opts.get_bool("saveOnBestVal")) {
            save_on_best_val = *v;
        }
        if (auto v = opts.get_bool("saveFinal")) {
            save_final = *v;
        }
        // Per-batch profile CSV path. Empty disables.
        if (auto v = opts.get_string("profileLog")) {
            profile_log_path = *v;
        }
        // Read-only isolation bench: skip compute + validation.
        if (auto v = opts.get_bool("readOnlyBench")) {
            read_only_bench = *v;
        }
        // Test-at-best-val: also evaluate the test split at the
        // best-validation epoch and report it as testAccuracyAtBestVal
        // (the DiskGNN SIGMOD 2025 §7.1 protocol). Default off; the
        // final-epoch testAccuracy yield is unchanged either way.
        if (auto v = opts.get_bool("trackTestAtBestVal")) {
            track_test_at_best_val = *v;
        }
        // LR schedule: "cosine" anneals lr -> ~0 over the run.
        if (auto v = opts.get_string("lrSchedule")) {
            lr_schedule = *v;
            if (!lr_schedule.empty() && lr_schedule != "cosine") {
                throw std::runtime_error(
                    "lrSchedule must be '' or 'cosine', got: '" + lr_schedule + "'");
            }
        }
    }
}

void TrainOptions::declare() const {
    auto line = [this](const char* key, const std::string& value) {
        std::cerr << "[OPTION] gnn_train." << key << '=' << value << " source="
                  << (passed_keys.count(key) ? "call" : "default") << '\n';
    };
    auto b = [](bool v) { return std::string(v ? "true" : "false"); };
    auto d = [](double v) {
        std::ostringstream os;
        os << std::setprecision(10) << v;
        return os.str();
    };
    auto toggle = [&b](const std::optional<bool>& v) {
        return v.has_value() ? b(*v) : std::string("unset");
    };
    line("model", model_type);
    line("hiddenDim", std::to_string(hidden_dim));
    line("dropout", d(dropout));
    line("epochs", std::to_string(epochs));
    line("lr", d(lr));
    line("weightDecay", d(weight_decay));
    line("patience", std::to_string(patience));
    line("tolerance", d(tolerance));
    line("sampleCacheMb", std::to_string(sample_cache_mb));
    line("useAsyncPrefetcher", b(use_async_prefetcher));
    line("useCudaStreams", b(use_cuda_streams));
    line("prefetchNumWorkers", std::to_string(prefetch_num_workers));
    line("prefetchQueueSize", std::to_string(prefetch_queue_size));
    line("normalize", b(normalize));
    line("randomSeed", std::to_string(random_seed));
    line("outputDir", output_dir_name);
    line("exportEmbeddings", b(export_emb));
    line("writeProperty", write_property);
    line("writeCoverage",
         write_coverage == mdb::gnn::EmbeddingWriter::Coverage::SEEDS ? "seeds" : "all");
    line("inferenceBatchSize", std::to_string(inference_batch_size));
    line("resumeFrom", resume_from);
    line("saveOnBestVal", b(save_on_best_val));
    line("saveFinal", b(save_final));
    line("profileLog", profile_log_path);
    line("readOnlyBench", b(read_only_bench));
    line("trackTestAtBestVal", b(track_test_at_best_val));
    line("lrSchedule", lr_schedule);
    line("noBlocks", toggle(no_blocks));
    line("noSelfContained", toggle(no_self_contained));
    line("noPackedFull", toggle(no_packed_full));
}

mdb::gnn::TrainingLoop::Config TrainOptions::make_loop_config(const fs::path& output_dir) {
    using namespace mdb::gnn;

    TrainingLoop::Config loop_config;
    loop_config.epochs        = epochs;
    loop_config.learning_rate = lr;
    loop_config.weight_decay  = weight_decay;
    loop_config.tolerance     = tolerance;
    loop_config.patience      = patience;
    loop_config.random_seed   = random_seed;
    loop_config.use_async_prefetcher = use_async_prefetcher;
    loop_config.use_cuda_streams     = use_cuda_streams;
    loop_config.prefetch_num_workers = static_cast<unsigned>(prefetch_num_workers);
    // The prefetcher caps live workers at min(workers, queue). If the caller
    // raised workers but left the queue at the default 2, auto-raise the queue
    // so the requested workers are actually honored.
    if (prefetch_queue_size < prefetch_num_workers) {
        prefetch_queue_size = prefetch_num_workers;
    }
    loop_config.prefetch_queue_size = static_cast<size_t>(prefetch_queue_size);
    loop_config.output_dir    = output_dir.string();
    loop_config.profile_log_path = profile_log_path;  // per-batch timing CSV
    loop_config.read_only_bench  = read_only_bench;   // read-only isolation bench
    loop_config.track_test_at_best_val = track_test_at_best_val;  // test-at-best-val protocol
    loop_config.lr_schedule = lr_schedule;                        // "" | "cosine"

    // Off, every batch reads label_mask.any() and its loss back to the host,
    // two syncs per batch, as the loop did before it kept the loss on the
    // device. The epoch losses are the same; only the syncs differ.
    static const bool defer_loss_sync = Ablation::flag("MDB_GNN_DEFER_LOSS_SYNC", true);
    loop_config.defer_loss_sync = defer_loss_sync;

    // Training batches between CUDA caching-allocator reclaims. 0 turns off
    // both the periodic reclaim and the one at the end of each epoch, which
    // is how training ran before either existed. A negative value means 0
    // too, so it cannot wrap to an enormous period.
#ifdef GNN_CUDA_ENABLED
    static const long empty_cache_every = Ablation::number("MDB_GNN_EMPTY_CACHE_EVERY", 100);
    loop_config.empty_cache_every_n_batches =
        empty_cache_every > 0 ? static_cast<uint64_t>(empty_cache_every) : 0;
#else
    // Declared inert rather than silently ignored: without CUDA there is no
    // caching allocator, and both arms of an A/B over this switch are the
    // same code path.
    static const bool empty_cache_declared = [] {
        Ablation::inert("MDB_GNN_EMPTY_CACHE_EVERY", "built without CUDA");
        return true;
    }();
    (void) empty_cache_declared;
#endif

    return loop_config;
}

// Validates the CALL argument count and extracts the two mandatory
// positional STRING arguments into sample_name / feature_name.
// Assumes nothing was parsed yet; throws with usage guidance on any
// violation. On return both out-params are non-empty, filesystem-safe names.
void parse_positional_arguments(
    ProcedureContext& ctx,
    std::string&      sample_name,
    std::string&      feature_name)
{
    if (ctx.arguments.size() < 2 || ctx.arguments.size() > 3) {
        throw std::runtime_error(
            "gnn_train requires 2-3 arguments.\n\n"
            "Usage: CALL gnn_train(sampleName, featureName [, options])\n"
            "Example: CALL gnn_train('my_sample', 'node_features', "
            "{model: 'graphsage', epochs: 50, lr: 0.01})");
    }

    // Parse sampleName
    try {
        sample_name = ctx.get_string_argument(0);
    } catch (const std::exception& e) {
        throw std::runtime_error(
            "Invalid sampleName parameter: " + std::string(e.what()) + "\n\n"
            "The first parameter must be a STRING.\n"
            "Example: CALL gnn_train('my_sample', 'node_features')");
    }
    if (sample_name.empty()) {
        throw std::runtime_error("sampleName cannot be empty.");
    }
    validate_safe_name(sample_name, "sampleName");

    // Parse featureName
    try {
        feature_name = ctx.get_string_argument(1);
    } catch (const std::exception& e) {
        throw std::runtime_error(
            "Invalid featureName parameter: " + std::string(e.what()) + "\n\n"
            "The second parameter must be a STRING.\n"
            "Example: CALL gnn_train('my_sample', 'node_features')");
    }
    if (feature_name.empty()) {
        throw std::runtime_error("featureName cannot be empty.");
    }
    validate_safe_name(feature_name, "featureName");
}

// On-disk inputs gnn_train reads directly, resolved and validated by
// validate_train_inputs() before anything is opened.
struct TrainInputPaths {
    fs::path fmat_path;     // <feature>.fmat  — original feature matrix
    fs::path rmap_path;     // <feature>.rmap  — node <-> row mapping
    fs::path storage_path;  // <db>/samples/<sample> directory
};

// Verifies the feature is registered in the catalog and that the feature
// matrix, row mapping, pre-built FourLevelStore metadata, and sample
// directory all exist on disk. Assumes db_folder points at an open database;
// throws with a remediation hint naming the missing piece. Read-only.
TrainInputPaths validate_train_inputs(
    const std::string& db_folder,
    const std::string& sample_name,
    const std::string& feature_name)
{
    using namespace mdb::gnn;

    // Validate feature name is registered in catalog
    const auto& names = gql_model.catalog.gnn_feature_names;
    if (std::find(names.begin(), names.end(), feature_name) == names.end()) {
        throw std::runtime_error(
            format_not_found_error("feature", feature_name, names,
                "Import with: mdb import data.gql <db> --with-tensors features.npy"));
    }

    // Validate FeatureMatrix and RowMapping files exist
    auto fmat_path = fs::path(db_folder) / "gnn_features" / (feature_name + ".fmat");
    auto rmap_path = fs::path(db_folder) / "gnn_features" / (feature_name + ".rmap");
    if (!fs::exists(fmat_path)) {
        throw std::runtime_error("FeatureMatrix not found at: " + fmat_path.string());
    }
    if (!fs::exists(rmap_path)) {
        throw std::runtime_error("RowMapping not found at: " + rmap_path.string());
    }

    // Validate the FourLevelStore metadata exists. gnn_train is DiskGNN-faithful
    // and requires the hierarchical feature store to be pre-built. There is no
    // silent fallback to a plain mmap: if the store is missing, tell the user
    // how to build it.
    auto store_meta_path =
        fs::path(db_folder) / "gnn_features" / (feature_name + "_store.meta");
    if (!fs::exists(store_meta_path)) {
        throw std::runtime_error(
            "gnn_train requires a pre-built FourLevelStore (DiskGNN feature store).\n"
            "Store metadata not found at: " + store_meta_path.string() + "\n"
            "Run: CALL gnn_build_feature_store('" + sample_name + "', '"
            + feature_name + "', {gpu_budget_mb: <N>, cpu_budget_mb: <M>})\n"
            "before calling gnn_train.");
    }

    // Validate sample exists
    auto storage_path = SampleStorage::get_storage_path(db_folder, sample_name);
    if (!fs::is_directory(storage_path)) {
        std::vector<std::string> available;
        auto samples_root = fs::path(db_folder) / "samples";
        if (fs::exists(samples_root)) {
            for (const auto& entry : fs::directory_iterator(samples_root)) {
                if (entry.is_directory()) {
                    available.push_back(entry.path().filename().string());
                }
            }
        }
        throw std::runtime_error(
            format_not_found_error("sample", sample_name, available,
                "CALL gnn_offline_sample('projection', 'name', [fanouts])"));
    }

    return TrainInputPaths{std::move(fmat_path), std::move(rmap_path),
                           std::move(storage_path)};
}

// Resolve prefetchNumWorkers when unset (sentinel 0). The DEFAULT is 1
// (single worker) to preserve REPRODUCIBILITY: the multi-worker prefetcher
// delivers batches in a timing-dependent order, so N>1 training is NOT
// bit-reproducible across runs at a fixed seed (measured on the cora
// dataset: testAcc wobbles 0.8796<->0.8870 at N=4; features ARE
// bit-identical, it is the batch ORDER that varies the SGD trajectory).
// Multi-worker is a SPEED opt-in (measured 4.32x producer speedup at N=8
// with the sample on NVMe) enabled via the prefetchNumWorkers param or the env
// MDB_GNN_PREFETCH_WORKERS (a number, or "auto" = clamp(cores-4, 2, 8);
// beyond that the NVMe, not the CPU, is the limit). Making it the safe
// default requires in-order batch delivery
// in AsyncBatchPrefetcher (a reorder buffer) — deferred. The OOM-safe cache
// cap below still applies whenever N>1, so explicit multi-worker no longer
// needs a manual sampleCacheMb to avoid the documented N>1 OOM.
// Assumes it runs once per call, before any cache budget is derived from the
// worker count; returns the input unchanged when it is already non-zero.
uint64_t resolve_prefetch_worker_count(uint64_t prefetch_num_workers) {
    if (prefetch_num_workers == 0) {
        unsigned auto_n = 1;
        // text() and not number(): the knob takes either a count or the word
        // "auto", so the parse has to stay here and stays byte-for-byte what it
        // was. What the registry adds is the record that the process saw this
        // value, which is what a reproducibility claim about N>1 rests on.
        {
            const std::string s = Ablation::text("MDB_GNN_PREFETCH_WORKERS", "");
            if (s.empty()) {
                // Unset: keep the reproducible single-worker default.
            } else if (s == "auto") {
                unsigned hw = std::thread::hardware_concurrency();
                unsigned a = (hw > 6u) ? (hw - 4u) : 2u;
                auto_n = std::clamp<unsigned>(a, 2u, 8u);
            } else {
                try { long v = std::stol(s); if (v >= 1) auto_n = static_cast<unsigned>(v); }
                catch (...) { /* keep 1 */ }
            }
        }
        prefetch_num_workers = auto_n;
        if (auto_n > 1) {
            std::cerr << "[gnn_train] prefetchNumWorkers (env) -> " << prefetch_num_workers
                      << " (multi-worker: faster but NOT bit-reproducible)\n";
        }
    }

    return prefetch_num_workers;
}

// Applies the deserialized-sample cache budget and the skip-edge-ids read
// optimization to the opened SampleStorage, and returns the auto cache
// budget in bytes so the caller can reuse it for the struct cache.
// Assumes prefetch_num_workers is already resolved (non-zero). Logs the
// chosen budget to stderr.
// Auto RAM-cache budget (shared by the sample cache + struct cache below):
// -1 = auto, 0 = disabled, >0 = explicit MB. When auto AND multi-worker, cap
// the explicit cache at the validated-safe 2 GB. N workers hold in-flight
// pinned + combined buffers, and the kernel needs page-cache headroom for the
// (>> RAM) reordered.fmat + packed_slim, so the naive MemAvailable/4 applied
// at BOTH cache sites (= MemAvailable/2) OOMs at N>1 (observed as the
// process being killed during the validation phase, when eval buffers
// stack on top of both caches). The kernel page cache still uses the rest of RAM for the
// feature working set automatically, so the small explicit cap costs little.
size_t configure_sample_cache(
    mdb::gnn::SampleStorage& samples,
    int64_t                  sample_cache_mb,
    uint64_t                 prefetch_num_workers)
{
    size_t auto_cache_budget_bytes = static_cast<size_t>(get_mem_available() / 4);
    if (prefetch_num_workers > 1) {
        auto_cache_budget_bytes =
            std::min<size_t>(auto_cache_budget_bytes, 2048ULL * 1024 * 1024);
    }

    // Deserialized-sample cache (train hot path): keep sample structure
    // RAM-resident across epochs so epochs 2..N skip the per-batch disk read +
    // deserialize that the cost model identified as the dominant train cost.
    {
        size_t budget = (sample_cache_mb < 0)
            ? auto_cache_budget_bytes
            : static_cast<size_t>(sample_cache_mb) * 1024ULL * 1024ULL;
        samples.set_sample_cache_budget_bytes(budget);
        std::cerr << "[gnn_train] sample cache budget = "
                  << (budget / (1024 * 1024)) << " MB ("
                  << (sample_cache_mb < 0 ? "auto" : "explicit")
                  << ", workers=" << prefetch_num_workers << ")\n";
    }

    // Training never consumes sample edge_ids (only src/dst indices feed
    // build_edge_indices). Skip them on read — ~half the per-batch sample read
    // I/O on deep-fanout samples where edge_ids are ~50% of the bytes.
    // Switched off, every sample is deserialized whole, edge_ids included,
    // which is the storage's own default; the trained model is the same
    // because nothing on the training path reads them.
    static const bool skip_edge_ids = Ablation::flag("MDB_GNN_SKIP_EDGE_IDS", true);
    samples.set_skip_edge_ids_on_read(skip_edge_ids);

    return auto_cache_budget_bytes;
}

// Everything gnn_train needs from the projection that backs the sample:
// its directory, GNN metadata, and the optional label / split stores
// (null when the projection was built without labelProperty / splitProperty).
struct ProjectionTrainingData {
    std::string                           proj_dir;
    fs::path                              meta_path;  // <proj_dir>/gnn_meta.bin
    mdb::gnn::GnnMeta                     meta;
    std::unique_ptr<mdb::gnn::LabelStore> labels;
    std::unique_ptr<mdb::gnn::SplitStore> splits;
};

// Resolves the projection directory and loads gnn_meta.bin plus the optional
// labels.bin / splits.bin stores. Assumes projection_name came from the
// sample catalog; throws when the projection no longer exists or was created
// without GNN config. Read-only.
ProjectionTrainingData open_projection_training_data(
    const std::string& projection_name,
    const std::string& sample_name)
{
    using namespace mdb::gnn;

    // Projection directory (for GnnMeta, labels, splits)
    auto& proj_manager = GQL::ProjectionManager::get_instance();
    if (!proj_manager.projection_exists(projection_name)) {
        throw std::runtime_error(
            "Projection '" + projection_name + "' referenced by sample '"
            + sample_name + "' no longer exists.");
    }
    std::string proj_dir = proj_manager.get_projection_dir(projection_name);

    // GnnMeta (written by graph_project with GNN config)
    auto meta_path = fs::path(proj_dir) / "gnn_meta.bin";
    if (!fs::exists(meta_path)) {
        throw std::runtime_error(
            "GNN metadata not found at: " + meta_path.string() + "\n"
            "The projection '" + projection_name + "' was not created with GNN config.\n"
            "Recreate with: CALL graph_project(name, nodes, rels, {gnn: {featureName: ...}})");
    }
    auto meta = GnnMeta::read(meta_path);

    // Labels (conditional — written by graph_project when labelProperty is set)
    std::unique_ptr<LabelStore> labels;
    auto labels_path = fs::path(proj_dir) / "labels.bin";
    if (fs::exists(labels_path)) {
        labels = std::make_unique<LabelStore>(LabelStore::open(labels_path));
    }

    // Splits (conditional — written by graph_project when splitProperty is set)
    std::unique_ptr<SplitStore> splits;
    auto splits_path = fs::path(proj_dir) / "splits.bin";
    if (fs::exists(splits_path)) {
        splits = std::make_unique<SplitStore>(SplitStore::open(splits_path));
    }

    return ProjectionTrainingData{std::move(proj_dir), std::move(meta_path),
                                  std::move(meta), std::move(labels),
                                  std::move(splits)};
}

// Consistency guard: labels.bin and splits.bin must agree on row indexing
// (both indexed by rmap row). If labels.bin was built against an older
// rmap and the rmap was later rewritten, TRAIN rows in splits.bin will
// map to -1 labels — model trains on noise. Scan first N rmap rows and
// verify the invariant; abort with remediation hint if violated.
// Assumes both pointers may be null (the check only runs when both stores
// exist); reads the stores, mutates nothing.
void check_label_split_row_alignment(
    mdb::gnn::LabelStore* labels,
    mdb::gnn::SplitStore* splits)
{
    using namespace mdb::gnn;

    if (labels && splits) {
        constexpr uint64_t SCAN_LIMIT = 100000;
        const uint64_t scan_n = std::min<uint64_t>(SCAN_LIMIT, splits->num_nodes());
        uint64_t train_seen = 0;
        uint64_t train_with_label = 0;
        for (uint64_t r = 0; r < scan_n; ++r) {
            if (splits->get(r) == SplitStore::TRAIN) {
                train_seen++;
                if (labels->get(r) >= 0) train_with_label++;
            }
        }
        if (train_seen >= 16 && train_with_label * 4 < train_seen) {
            throw std::runtime_error(
                "gnn_train: labels.bin appears mis-indexed against rmap. "
                "Scanned " + std::to_string(scan_n) + " rmap rows, found " +
                std::to_string(train_seen) + " marked TRAIN but only " +
                std::to_string(train_with_label) + " have a valid (non -1) label. "
                "Likely cause: rmap was rewritten after labels.bin was built. "
                "Fix: regenerate labels.bin + splits.bin against the current rmap "
                "or rebuild the projection "
                "with graph_project."
            );
        }
    }
}

// Feature<->label integrity gate. The labels<->splits guard above only
// verifies labels are PRESENT for TRAIN rows; it cannot detect a
// node_features.fmat whose feature ROWS are misaligned to node identity
// (fmat[r] holding the wrong node's features). That failure mode trains
// on wrong-features + correct-label, which converges but silently caps
// accuracy at a fraction of baseline, invariant to all graph/model
// choices — so it is undetectable from the loss curve alone. This check
// fits per-class feature centroids on a strided sample of TRAIN nodes and
// aborts if nearest-centroid accuracy is no better than chance (features
// carry no label signal). Source-independent. Opt out via env
// MDB_GNN_SKIP_INTEGRITY=1.
// Assumes it runs once per call (the MDB_GNN_SKIP_INTEGRITY ablation switch
// must be consulted exactly once per gnn_train invocation); reads the source
// fmat, mutates nothing. Throws only on a FAILED verdict — any error that
// merely prevents RUNNING the check is a logged skip.
void run_feature_label_integrity_gate(
    const std::string&       db_folder,
    const std::string&       feature_name,
    mdb::gnn::LabelStore*    labels,
    mdb::gnn::SplitStore*    splits,
    const mdb::gnn::GnnMeta& meta)
{
    using namespace mdb::gnn;

    // The accepted list is exactly the three spellings the old condition
    // compared against, so "TRUE" or "2" still leave the guard armed. The
    // difference is that they are now reported as unrecognised rather than
    // silently reading as "do not skip", which for a data-integrity gate is
    // the difference between a deliberate opt-out and a mistyped one.
    const std::string skip_raw
        = Ablation::choice("MDB_GNN_SKIP_INTEGRITY", "0", {"0", "1", "true", "yes"});
    const bool skip_integrity = (skip_raw != "0");
    auto fmat_path = fs::path(db_folder) / "gnn_features" / (feature_name + ".fmat");
    if (!skip_integrity && labels && splits && meta.feature_dim > 0 &&
        meta.num_classes >= 2 && fs::exists(fmat_path)) {
        try {
            auto fm = FeatureMatrix::open(fmat_path);
            if (fm.dtype() == GnnDtype::FLOAT32 &&
                fm.num_cols() == static_cast<size_t>(meta.feature_dim)) {
                const size_t   D    = static_cast<size_t>(meta.feature_dim);
                const uint64_t N    = std::min(splits->num_nodes(), labels->num_nodes());
                const uint64_t WANT = 20000;
                const uint64_t stride = std::max<uint64_t>(1, N / (WANT * 3));
                std::vector<uint64_t> rows;
                rows.reserve(WANT);
                for (uint64_t r = 0; r < N && rows.size() < WANT; r += stride) {
                    if (splits->get(r) == SplitStore::TRAIN && labels->get(r) >= 0)
                        rows.push_back(r);
                }
                if (rows.size() >= 200) {
                    std::vector<float>   feat(rows.size() * D);
                    fm.extract_rows(rows, feat.data());
                    std::vector<int64_t> lab(rows.size());
                    for (size_t i = 0; i < rows.size(); ++i)
                        lab[i] = labels->get(rows[i]);
                    auto res = FeatureLabelIntegrity::check(
                        feat.data(), rows.size(), D, lab.data(), meta.num_classes);
                    if (res.ran && !res.passed) {
                        char buf[512];
                        std::snprintf(buf, sizeof(buf),
                            "gnn_train: feature<->label INTEGRITY CHECK FAILED "
                            "(nearest-centroid acc %.4f <= threshold %.4f, chance %.4f, "
                            "on %zu TRAIN nodes). The feature store carries no label "
                            "signal: node_features.fmat rows are misaligned to node "
                            "identity (a node's features do not predict its label). "
                            "Rebuild features so fmat[r] == the source features for node r "
                            "(via graph_project / re-import). Bypass with "
                            "MDB_GNN_SKIP_INTEGRITY=1.",
                            res.accuracy, res.threshold, res.chance, res.num_scored);
                        throw FeatureLabelIntegrityError(buf);
                    }
                }
            }
        } catch (const FeatureLabelIntegrityError&) {
            throw;  // integrity failure — propagate
        } catch (const std::exception& e) {
            // Non-fatal: could not run the check (e.g. fmat open issue). Warn, do not block.
            std::cerr << "[gnn_train] feature-label integrity check skipped: "
                      << e.what() << "\n";
        }
    }
}

// Builds the GraphSAGE configuration from the sample catalog (layer count)
// and the projection's GNN metadata (dims), validating both. Assumes meta
// was already read; throws on an empty fanout list or non-positive dims.
mdb::gnn::GraphSAGEConfig build_gnn_config(
    const mdb::gnn::SampleCatalog& catalog,
    const mdb::gnn::GnnMeta&       meta,
    int64_t                        hidden_dim,
    double                         dropout,
    bool                           normalize)
{
    using namespace mdb::gnn;

    // Infer num_layers from sample catalog fanouts
    int64_t num_layers = static_cast<int64_t>(catalog.num_layers());
    if (num_layers < 1) {
        throw std::runtime_error(
            "Sample catalog has 0 layers (fanouts empty). Cannot train a GNN model.");
    }

    GraphSAGEConfig gnn_config;
    gnn_config.input_dim   = static_cast<int64_t>(meta.feature_dim);
    gnn_config.hidden_dim  = hidden_dim;
    gnn_config.num_classes = static_cast<int64_t>(meta.num_classes);
    gnn_config.num_layers  = num_layers;
    gnn_config.dropout     = dropout;
    gnn_config.normalize   = normalize;

    if (gnn_config.input_dim <= 0) {
        throw std::runtime_error(
            "Invalid feature_dim=" + std::to_string(meta.feature_dim)
            + " in GNN metadata. Must be positive.");
    }
    if (gnn_config.num_classes <= 0) {
        throw std::runtime_error(
            "Invalid num_classes=" + std::to_string(meta.num_classes)
            + " in GNN metadata. Must be positive.");
    }

    return gnn_config;
}

// feature_dim contract guard: the projection's gnn_meta.bin and the feature
// store's store.meta are two independent sources of feature_dim. If they
// disagree (projection re-imported / rebuilt with a different feature width
// but the feature store not rebuilt), the model is sized to meta.feature_dim
// while assemble() emits store.feature_dim()-wide rows -> an opaque torch
// shape error mid-forward. Fail early with a clear remediation message.
// Assumes the FourLevelStore was just opened; reads only, throws on mismatch.
void check_feature_dim_contract(
    const mdb::gnn::FourLevelStore& feature_store,
    const mdb::gnn::GnnMeta&        meta,
    const std::string&              sample_name,
    const std::string&              feature_name)
{
    if (feature_store.feature_dim() != static_cast<uint64_t>(meta.feature_dim)) {
        throw std::runtime_error(
            "gnn_train: feature_dim mismatch — projection gnn_meta.bin reports "
            + std::to_string(meta.feature_dim) + " but the feature store reports "
            + std::to_string(feature_store.feature_dim())
            + ". The feature store is stale for this projection. Rebuild it: "
              "CALL gnn_build_feature_store('" + sample_name + "', '"
            + feature_name + "', {force:true}).");
    }
}

// Per-call override of the block-consumption mode so the three modes
// (online rebuild, baked blocks read alongside the sample, self-contained
// blocks) can be measured within one server session. The ctor already
// ran its env/auto detection; we only override it when the caller explicitly
// passed at least one of noBlocks / noSelfContained / noPackedFull, so the
// default path (no params) is byte-identical to today. Toggles the caller
// did NOT pass keep their MDB_GNN_NO_* env default (same "1" semantics as
// BatchAssembler::init_blocks_) instead of resetting to false, so a partial
// per-call override cannot silently cancel an env pin set on the server.
// The override re-runs the SAME eligibility logic, so it can never force
// an unsafe (unservable) mode.
// Assumes the assembler's constructor already ran its env/auto block-mode
// detection; mutates only the assembler's block-consumption mode, and only
// when the caller passed at least one of the three toggles.
void apply_block_mode_override(
    ProcedureContext&         ctx,
    mdb::gnn::BatchAssembler& assembler)
{
    if (ctx.arguments.size() == 3) {
        DictOptions block_opts(ctx.get_argument(2));
        auto nb  = block_opts.get_bool("noBlocks");
        auto nsc = block_opts.get_bool("noSelfContained");
        auto npf = block_opts.get_bool("noPackedFull");
        if (nb.has_value() || nsc.has_value() || npf.has_value()) {
            // Only the value "1" turns a block switch on in this override.
            auto env_on = [](const std::string& value) { return value == "1"; };
            assembler.set_block_mode_override(
                nb.value_or(env_on(Ablation::watch("MDB_GNN_NO_BLOCKS", "0"))),
                nsc.value_or(env_on(Ablation::watch("MDB_GNN_NO_SELF_CONTAINED", "0"))),
                npf.value_or(env_on(Ablation::watch("MDB_GNN_NO_PACKED_FULL", "0"))));
        }
    }
}

// Builds the identifying TrainingState fields shared by every checkpoint of
// this run (model dims, projection identity, gnn_meta hash, creation time).
// Assumes meta_path exists (validated earlier); reads it to hash it.
mdb::gnn::TrainingState build_base_training_state(
    const mdb::gnn::GraphSAGEConfig& gnn_config,
    const std::string&               model_type,
    const std::string&               projection_name,
    const fs::path&                  meta_path)
{
    mdb::gnn::TrainingState base_state;
    base_state.input_dim          = gnn_config.input_dim;
    base_state.hidden_dim         = gnn_config.hidden_dim;
    base_state.num_classes        = gnn_config.num_classes;
    base_state.num_layers         = gnn_config.num_layers;
    base_state.dropout            = gnn_config.dropout;
    base_state.normalize          = gnn_config.normalize;
    base_state.model_type         = model_type;   // "graphsage"
    base_state.projection_name    = projection_name;
    base_state.gnn_meta_hash      = mdb::gnn::ModelCheckpoint::compute_gnn_meta_hash(meta_path);
    base_state.creation_time_unix =
        static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::system_clock::now().time_since_epoch()).count());

    return base_state;
}

// Loads the checkpoint named by resume_from (relative names resolve against
// <output_dir>/checkpoints), validates it against this projection, and seeds
// loop_config + base_state with the loaded epoch/patience/best-val/losses and
// original creation/total-time. Returns the epoch training resumes from
// (0 when resume_from is empty = fresh training). Assumes model and optimizer
// are freshly constructed; both are overwritten with the loaded parameters.
uint64_t resume_training_from_checkpoint(
    const std::string&              resume_from,
    const fs::path&                 output_dir,
    mdb::gnn::GraphSAGEModel&       model,
    torch::optim::Adam&             optimizer,
    const fs::path&                 meta_path,
    const std::string&              projection_name,
    mdb::gnn::TrainingLoop::Config& loop_config,
    mdb::gnn::TrainingState&        base_state)
{
    uint64_t resumed_from_epoch = 0;
    if (!resume_from.empty()) {
        fs::path resume_basename;
        fs::path resume_input(resume_from);
        if (resume_input.is_absolute()) {
            resume_basename = resume_input;
        } else {
            resume_basename = output_dir / "checkpoints" / resume_from;
        }

        auto loaded = mdb::gnn::ModelCheckpoint::load_full(
            model, optimizer, resume_basename);
        mdb::gnn::ModelCheckpoint::validate_compat(
            loaded, meta_path, projection_name);

        loop_config.start_epoch     = loaded.epoch;
        loop_config.start_patience  = loaded.patience_counter;
        loop_config.start_best_val  = loaded.best_val_accuracy;
        loop_config.seed_losses     = loaded.epoch_losses;
        resumed_from_epoch          = loaded.epoch;

        // Preserve original creation time + accumulate total time
        base_state.creation_time_unix      = loaded.creation_time_unix;
        base_state.total_training_time_sec = loaded.total_training_time_sec;
    }

    return resumed_from_epoch;
}

// Outcome of the optional embedding write-back; all-zero / empty when
// writeProperty was not set (then no write happened and no coverage applies).
struct EmbeddingWriteBack {
    uint64_t    nodes_written  = 0;
    uint64_t    nodes_inferred = 0;
    double      inference_ms   = 0.0;
    double      write_ms       = 0.0;
    std::string write_coverage_str;
};

// Opens ProjectionStorage for the EmbeddingWriter, which needs topology
// access (on-the-fly k-hop inference for nodes that were never seeds) and
// property write access (persisting embeddings as tensor properties).
// Under 'all' coverage the fanouts are taken from the SampleCatalog so the
// non-seed inference sampling depth matches the original offline sampling;
// under 'seeds' they are left empty and non-seed inference never runs.
// Orientation is NOT persisted in the SampleCatalog, and gnn_train never
// sets Config::orientation, so non-seed inference falls back to the
// UNDIRECTED default when build_adjacency_cache_ selects its directions:
// for samples built with NATURAL or REVERSE orientation the non-seed
// inference neighborhoods differ from the training-time neighborhoods.
// Assumes training finished (model holds the final weights) and the
// projection still exists; writes tensor properties into the projection.
EmbeddingWriteBack write_embeddings_to_projection(
    const TrainOptions&            opt,
    mdb::gnn::GraphSAGEModel&      model,
    mdb::gnn::BatchAssembler&      assembler,
    mdb::gnn::SampleStorage&       samples,
    const mdb::gnn::RowMapping&    rm,
    const mdb::gnn::SampleCatalog& catalog,
    const fs::path&                fmat_path,
    const std::string&             proj_dir,
    const std::string&             db_folder)
{
    using namespace mdb::gnn;

    uint64_t nodes_written  = 0;
    uint64_t nodes_inferred = 0;
    double   inference_ms   = 0.0;
    double   write_ms       = 0.0;
    // Coverage the write-back actually ran under; empty when writeProperty was
    // not set, since then no write happened and no coverage applies.
    std::string write_coverage_str;

    if (!opt.write_property.empty()) {
        write_coverage_str =
            opt.write_coverage == EmbeddingWriter::Coverage::SEEDS ? "seeds" : "all";

        EmbeddingWriter::Config wconfig;
        wconfig.property_name      = opt.write_property;
        wconfig.coverage           = opt.write_coverage;
        // On-the-fly k-hop inference for non-seed nodes is what makes 'all'
        // coverage expensive; 'seeds' leaves the fanouts empty so that phase
        // is skipped outright and only the pre-computed seed embeddings are
        // written.
        if (opt.write_coverage == EmbeddingWriter::Coverage::ALL) {
            wconfig.fanouts        = catalog.fanouts;
        }
        wconfig.feature_matrix_path = fmat_path;
        if (opt.inference_batch_size > 0) {
            wconfig.batch_size = opt.inference_batch_size;
        }

        GQL::ProjectionStorage proj_storage(proj_dir, db_folder);
        proj_storage.open();

        EmbeddingWriter writer(
            model,
            assembler,
            samples,
            rm,
            catalog,
            proj_storage,
            wconfig
        );
        auto wresult = writer.write_all();

        nodes_written  = wresult.nodes_written;
        nodes_inferred = wresult.nodes_inferred;
        inference_ms   = wresult.inference_ms;
        write_ms       = wresult.write_ms;
    }

    return EmbeddingWriteBack{nodes_written, nodes_inferred, inference_ms,
                              write_ms, write_coverage_str};
}

// Absolute checkpoint paths (no extension) the run produced; a path is empty
// when its checkpoint kind was disabled or (best) never improved.
struct CheckpointPaths {
    std::string best_checkpoint_str;
    std::string final_checkpoint_str;
};

// Saves the final_model checkpoint from the finished run's state and resolves
// the yieldable best/final checkpoint paths. Assumes loop.train() completed
// (result is final) and autockpt already handled per-epoch best_model saves.
CheckpointPaths finalize_checkpoints(
    mdb::gnn::AutoCheckpointer&               autockpt,
    const mdb::gnn::AutoCheckpointer::Policy& ac_policy,
    const fs::path&                           ckpt_dir,
    const mdb::gnn::TrainingState&            base_state,
    const mdb::gnn::TrainingLoop::Config&     loop_config,
    const mdb::gnn::TrainingLoop::Result&     result,
    const TrainOptions&                       opt)
{
    mdb::gnn::TrainingState final_state  = base_state;
    final_state.epoch                    = loop_config.start_epoch + result.ran_epochs;
    final_state.patience_counter         = 0;  // exhausted / reset at end
    final_state.best_val_accuracy        = static_cast<float>(result.best_val_accuracy);
    final_state.epoch_losses             = result.epoch_losses;
    final_state.total_training_time_sec  = base_state.total_training_time_sec + result.train_seconds;

    autockpt.save_final(final_state);

    std::string best_checkpoint_str;
    if (opt.save_on_best_val && autockpt.best_val_seen() > 0.0) {
        best_checkpoint_str =
            std::filesystem::absolute(ckpt_dir / ac_policy.best_basename).string();
    }
    std::string final_checkpoint_str;
    if (opt.save_final) {
        final_checkpoint_str =
            std::filesystem::absolute(ckpt_dir / ac_policy.final_basename).string();
    }

    return CheckpointPaths{std::move(best_checkpoint_str),
                           std::move(final_checkpoint_str)};
}

// Print total disk traffic so the user sees, directly in the server
// terminal (alongside the per-epoch lines from training_loop.cc), the
// number comparable to DiskGNN's (SIGMOD 2025) Table 1 row
// "Disk access volume (GB)".
// Assumes the snapshot was taken after training/eval/export completed.
void print_feature_store_disk_traffic(const CacheStatsSnapshot& cache_stats) {
    constexpr double GB = 1024.0 * 1024.0 * 1024.0;
    double total_gb = static_cast<double>(cache_stats.total_bytes_disk()) / GB;
    double l3_gb    = static_cast<double>(cache_stats.l3_bytes_disk)      / GB;
    double l4_gb    = static_cast<double>(cache_stats.l4_bytes_disk)      / GB;
    std::cout << "[gnn_train] disk traffic total="
              << std::fixed << std::setprecision(2) << total_gb << " GB"
              << " (l3=" << l3_gb << ", l4=" << l4_gb << ")"
              << "  l3_amplification=" << std::setprecision(3)
              << cache_stats.l3_read_amplification() << "x\n";
}

// Emits the training / cache / write-back / checkpoint YIELD columns in the
// order the procedure has always produced them. Column names are the
// procedure's public surface. Assumes all results are final; does NOT call
// yield_row() — the caller finishes the row after the calibration yields.
void yield_training_columns(
    ProcedureContext&                     ctx,
    const std::string&                    model_type,
    const mdb::gnn::TrainingLoop::Result& result,
    double                                test_accuracy,
    const CacheStatsSnapshot&             cache_stats,
    const EmbeddingWriteBack&             write_back,
    const std::string&                    best_checkpoint_str,
    const std::string&                    final_checkpoint_str,
    uint64_t                              resumed_from_epoch)
{
    ctx.yield("modelName",       ctx.create_string(model_type));
    ctx.yield("ranEpochs",       ctx.create_int(static_cast<int64_t>(result.ran_epochs)));
    ctx.yield("didConverge",     ctx.create_bool(result.converged));
    ctx.yield("bestValAccuracy", ctx.create_float(static_cast<float>(result.best_val_accuracy)));
    ctx.yield("testAccuracy",    ctx.create_float(static_cast<float>(test_accuracy)));
    // Test accuracy at the best-validation epoch (the DiskGNN SIGMOD 2025
    // §7.1 protocol). -1.0 when trackTestAtBestVal was off (the loop never
    // captured it).
    ctx.yield("testAccuracyAtBestVal", ctx.create_float(static_cast<float>(result.test_accuracy_at_best_val)));
    ctx.yield("bestValEpoch",    ctx.create_int(static_cast<int64_t>(result.best_val_epoch)));
    ctx.yield("trainSeconds",    ctx.create_float(static_cast<float>(result.train_seconds)));
    // Per-stage cumulative timings for diagnosing the async-prefetcher and
    // pipeline-overlap behavior. assemble + forward + backward should sum to
    // approximately the train phase wall time (excluding eval). assembleSeconds
    // is the upper bound on what the async prefetcher can hide behind compute.
    ctx.yield("assembleSeconds", ctx.create_float(static_cast<float>(result.assemble_seconds)));
    ctx.yield("forwardSeconds",  ctx.create_float(static_cast<float>(result.forward_seconds)));
    ctx.yield("backwardSeconds", ctx.create_float(static_cast<float>(result.backward_seconds)));
    ctx.yield("l1HitRatio",      ctx.create_float(static_cast<float>(cache_stats.l1_hit_ratio())));
    ctx.yield("l2HitRatio",      ctx.create_float(static_cast<float>(cache_stats.l2_hit_ratio())));
    ctx.yield("l3Reads",         ctx.create_int(static_cast<int64_t>(cache_stats.l3_reads)));
    ctx.yield("l4Reads",         ctx.create_int(static_cast<int64_t>(cache_stats.l4_reads)));
    // Byte-level disk-traffic surface, comparable to DiskGNN's (SIGMOD 2025)
    // Table 1 row "Disk access volume (GB)".
    ctx.yield("l3BytesDisk",
              ctx.create_int(static_cast<int64_t>(cache_stats.l3_bytes_disk)));
    ctx.yield("l4BytesDisk",
              ctx.create_int(static_cast<int64_t>(cache_stats.l4_bytes_disk)));
    ctx.yield("totalBytesDisk",
              ctx.create_int(static_cast<int64_t>(cache_stats.total_bytes_disk())));
    ctx.yield("l3ReadAmplification",
              ctx.create_float(static_cast<float>(cache_stats.l3_read_amplification())));
    ctx.yield("nodesWritten",    ctx.create_int(static_cast<int64_t>(write_back.nodes_written)));
    ctx.yield("nodesInferred",   ctx.create_int(static_cast<int64_t>(write_back.nodes_inferred)));
    ctx.yield("inferenceMillis", ctx.create_float(static_cast<float>(write_back.inference_ms)));
    ctx.yield("writeMillis",     ctx.create_float(static_cast<float>(write_back.write_ms)));
    ctx.yield("writeCoverage",   ctx.create_string(write_back.write_coverage_str));
    ctx.yield("bestCheckpointPath",  ctx.create_string(best_checkpoint_str));
    ctx.yield("finalCheckpointPath", ctx.create_string(final_checkpoint_str));
    ctx.yield("resumedFromEpoch",    ctx.create_int(static_cast<int64_t>(resumed_from_epoch)));
    ctx.yield("effectivePrefetchWorkers",
              ctx.create_int(static_cast<int64_t>(result.effective_prefetch_workers)));
}

// Dynamic-cache calibration: from the measured peak VRAM, recommend the
// max-safe L1 cache for this machine+workload. l1_resident = the GPU-resident
// bytes of the current cache (data portion of the .bin); reserve = peak - L1;
// recommended L1 = total_vram - reserve - margin. Yielded + logged + persisted
// to <feature>_vram_calib.txt so a later build can auto-size to it.
// Assumes calib_peak_vram was measured around loop.train() (0 on CPU-only
// builds, which makes this yield zeros and skip the persist). Writes
// <feature>_vram_calib.txt and yields peakVramMb / recommendedL1CacheMb.
void yield_vram_calibration(
    ProcedureContext&               ctx,
    const mdb::gnn::GraphSAGEModel& model,
    const std::string&              db_folder,
    const std::string&              feature_name,
    uint64_t                        calib_peak_vram)
{
    const int64_t  in_dim    = model.config().input_dim;
    const uint64_t row_bytes = static_cast<uint64_t>(in_dim) * 4ull;  // float32
    uint64_t l1_resident = 0;
    std::error_code calib_ec;
    auto gpu_cache_path = std::filesystem::path(db_folder) / "gnn_features"
                        / (feature_name + "_gpu_cache.bin");
    auto fsz = std::filesystem::file_size(gpu_cache_path, calib_ec);
    if (!calib_ec && fsz > 32 && row_bytes > 0) {
        const uint64_t n = (fsz - 32) / (8 + row_bytes);  // hdr + n*(8 oid + row)
        l1_resident = n * row_bytes;
    }
    const uint64_t peak_mb = calib_peak_vram >> 20;
    uint64_t recommended_l1_mb = 0, reserve_mb = 0, total_vram_mb = 0;
    if (calib_peak_vram > 0) {
        const auto res = mdb::gpu::detect_resources();
        const uint64_t total_vram = res.gpu.total_vram;
        total_vram_mb = total_vram >> 20;
        const uint64_t reserve =
            calib_peak_vram > l1_resident ? calib_peak_vram - l1_resident : calib_peak_vram;
        reserve_mb = reserve >> 20;
        // 1280 MB headroom. 512 MB left the auto-sized L1 at the VRAM
        // ceiling: at the ~5.4 GB recommendation on a 16 GB device the
        // cold-start epoch still hit transient CUDA OOMs (which fall back to
        // a per-batch path that zero-fills the affected batches). 1280 MB
        // covers the cold-start allocation spike plus run-to-run measurement
        // noise, keeping the auto-applied L1 OOM-free.
        const uint64_t margin = 1280ull * 1024 * 1024;
        const long long rec =
            static_cast<long long>(total_vram) - static_cast<long long>(reserve)
            - static_cast<long long>(margin);
        recommended_l1_mb = rec > 0 ? (static_cast<uint64_t>(rec) >> 20) : 0;
        std::cerr << "[gnn_train] VRAM calib (measured): peak=" << peak_mb
                  << "MB L1=" << (l1_resident >> 20) << "MB reserve=" << reserve_mb
                  << "MB total_vram=" << total_vram_mb
                  << "MB => recommended l1CacheMb=" << recommended_l1_mb << "\n";
        // Persist via the shared calib format (single source of truth with
        // the autoCache reader in gnn_build_feature_store) — byte-identical
        // to the prior inline layout.
        mdb::gnn::write_vram_calib(
            std::filesystem::path(db_folder) / "gnn_features"
                / (feature_name + "_vram_calib.txt"),
            mdb::gnn::VramCalib{recommended_l1_mb, peak_mb, reserve_mb,
                                total_vram_mb});
    }
    ctx.yield("peakVramMb", ctx.create_int(static_cast<int64_t>(peak_mb)));
    ctx.yield("recommendedL1CacheMb",
              ctx.create_int(static_cast<int64_t>(recommended_l1_mb)));
}

} // namespace

// =============================================================================
// Procedure execution
// =============================================================================

void GnnTrainProcedure::execute(ProcedureContext& ctx) {
    using namespace mdb::gnn;

    // =========================================================================
    // Step 1: Parse arguments
    // =========================================================================
    std::string sample_name;
    std::string feature_name;
    parse_positional_arguments(ctx, sample_name, feature_name);

    // =========================================================================
    // Step 2: Parse options
    // =========================================================================
    TrainOptions opt;
    opt.parse_options_argument(ctx);

    // =========================================================================
    // Step 3: Validate inputs exist
    // =========================================================================
    std::string db_folder = get_db_folder();
    auto paths = validate_train_inputs(db_folder, sample_name, feature_name);

    // =========================================================================
    // Step 4: Open data sources
    //
    // The original FeatureMatrix is intentionally NOT opened here: features
    // are served exclusively through FourLevelStore below, which reads from
    // its own reordered .fmat / _cpu_cache.bin / packed_slim files. The
    // RowMapping is still required because BatchAssembler uses it for label
    // lookups (labels.bin is indexed by the ORIGINAL row indices).
    // =========================================================================
    auto rm = RowMapping::open(paths.rmap_path);
    auto samples = SampleStorage::open(paths.storage_path);

    opt.prefetch_num_workers =
        resolve_prefetch_worker_count(opt.prefetch_num_workers);

    // Shared by the sample cache here and the assembler struct cache below.
    size_t auto_cache_budget_bytes = configure_sample_cache(
        samples, opt.sample_cache_mb, opt.prefetch_num_workers);

    const auto& catalog = samples.get_catalog();
    std::string projection_name = catalog.projection_name;

    auto proj_data = open_projection_training_data(projection_name, sample_name);
    const std::string& proj_dir  = proj_data.proj_dir;
    const fs::path&    meta_path = proj_data.meta_path;
    const GnnMeta&     meta      = proj_data.meta;
    auto&              labels    = proj_data.labels;
    auto&              splits    = proj_data.splits;

    check_label_split_row_alignment(labels.get(), splits.get());
    run_feature_label_integrity_gate(
        db_folder, feature_name, labels.get(), splits.get(), meta);

    // =========================================================================
    // Step 5: Configure model and training
    // =========================================================================
    GraphSAGEConfig gnn_config =
        build_gnn_config(catalog, meta, opt.hidden_dim, opt.dropout, opt.normalize);

    // Reproducibility seed
    if (opt.random_seed >= 0) {
        torch::manual_seed(static_cast<uint64_t>(opt.random_seed));
    }

    GraphSAGEModel model(gnn_config);

    // =========================================================================
    // Step 6: Create output directory
    // =========================================================================
    auto output_dir = fs::path(proj_dir) / "gnn_output" / opt.output_dir_name;
    fs::create_directories(output_dir);

    // =========================================================================
    // Step 7: Open FourLevelStore and create BatchAssembler in full mode
    //
    // FourLevelStore reads the hierarchical feature store built by
    // gnn_build_feature_store: L1 (GPU) + L2 (CPU pinned) + L3 (disk reordered)
    // + L4 (packed slim per-batch). Its stats counters let us verify that all
    // four tiers are exercised during training — this is the DiskGNN contract.
    // =========================================================================
    mdb::gnn::FourLevelStore feature_store(db_folder, feature_name, samples);
    check_feature_dim_contract(feature_store, meta, sample_name, feature_name);

    BatchAssembler assembler(feature_store, samples, labels.get(), splits.get(), rm);
    apply_block_mode_override(ctx, assembler);

    // Structural per-batch cache: reuse the index/label build across epochs
    // (the cost model showed build_active_indices + build_edge_indices dominate
    // the assemble worker cost; the feature gather is cheap when L1-resident).
    // Same budget knob/policy as the sample cache.
    {
        size_t budget = (opt.sample_cache_mb < 0)
            ? auto_cache_budget_bytes
            : static_cast<size_t>(opt.sample_cache_mb) * 1024ULL * 1024ULL;
        assembler.set_struct_cache_budget_bytes(budget);
    }

    // =========================================================================
    // Step 8: Run training
    // =========================================================================
    TrainingLoop::Config loop_config = opt.make_loop_config(output_dir);
    opt.declare();

    // =========================================================================
    // Step 8a: Build base TrainingState (identifying fields) for checkpoints
    // =========================================================================
    mdb::gnn::TrainingState base_state = build_base_training_state(
        gnn_config, opt.model_type, projection_name, meta_path);

    torch::optim::Adam optimizer(
        model.parameters(),
        torch::optim::AdamOptions(opt.lr).weight_decay(opt.weight_decay)
    );

    // =========================================================================
    // Step 8b: Resume from checkpoint if requested
    // =========================================================================
    uint64_t resumed_from_epoch = resume_training_from_checkpoint(
        opt.resume_from, output_dir, model, optimizer, meta_path,
        projection_name, loop_config, base_state);

    // =========================================================================
    // Step 8c: Construct AutoCheckpointer and wire its callback
    // =========================================================================
    mdb::gnn::AutoCheckpointer::Policy ac_policy;
    ac_policy.save_on_best_val = opt.save_on_best_val;
    ac_policy.save_final       = opt.save_final;

    auto ckpt_dir = output_dir / "checkpoints";
    mdb::gnn::AutoCheckpointer autockpt(
        model, optimizer, ckpt_dir, base_state, ac_policy);

    // Wire cumulative L3+L4 disk-bytes provider so the training loop can
    // compute per-epoch deltas inline. Returns a single uint64_t (not a
    // struct) to keep TrainingLoop::Config ABI stable across translation
    // units. Captured by reference — feature_store outlives the lambda.
    loop_config.cumulative_disk_bytes_provider =
        [&feature_store]() -> uint64_t {
            const auto& s = feature_store.get_stats();
            return s.l3_bytes_disk.load() + s.l4_bytes_disk.load();
        };

    loop_config.on_epoch_end = [&autockpt](const mdb::gnn::TrainingLoop::EpochEvent& e) {
        autockpt.on_epoch_end(e);
    };

    TrainingLoop loop(model, assembler, catalog, optimizer, loop_config);

    // Dynamic-cache calibration (measured): baseline the peak-VRAM counter at the
    // already-loaded cache, run train(), then read the peak. reserve = peak - L1
    // is the workload's non-cache VRAM demand on THIS machine — used below to
    // recommend the max-safe L1 cache size. Zero on CPU-only builds.
    uint64_t calib_peak_vram = 0;
#ifdef GNN_CUDA_ENABLED
    const bool calib_on = torch::cuda::is_available();
    c10::DeviceIndex calib_dev = 0;
    if (calib_on) {
        calib_dev = c10::cuda::current_device();
        c10::cuda::CUDACachingAllocator::resetPeakStats(calib_dev);
    }
#endif
    auto result = loop.train();
#ifdef GNN_CUDA_ENABLED
    if (calib_on) {
        calib_peak_vram = static_cast<uint64_t>(
            c10::cuda::CUDACachingAllocator::getDeviceStats(calib_dev)
                .allocated_bytes[0].peak);
    }
#endif

    // =========================================================================
    // Step 8d: Finalize checkpoint
    // =========================================================================
    CheckpointPaths ckpt_paths = finalize_checkpoints(
        autockpt, ac_policy, ckpt_dir, base_state, loop_config, result, opt);

    // =========================================================================
    // Step 9: Evaluate on test set
    // =========================================================================
    double test_accuracy = -1.0;
    if (labels && catalog.test_batches > 0) {
        test_accuracy = loop.evaluate(
            catalog.train_batches + catalog.validation_batches,
            catalog.test_batches);
    }

    // =========================================================================
    // Step 10: Save final model checkpoint
    // =========================================================================
    {
        torch::serialize::OutputArchive archive;
        model.save(archive);
        archive.save_to((output_dir / "model.pt").string());
    }

    // =========================================================================
    // Step 11: Export embeddings
    // =========================================================================
    bool did_export_emb = false;
    if (opt.export_emb) {
        export_embeddings(model, assembler, catalog, gnn_config, feature_name, output_dir);
        did_export_emb = true;
    }

    // =========================================================================
    // Step 11.5: Write embeddings to projection (if writeProperty is set)
    // =========================================================================
    EmbeddingWriteBack write_back = write_embeddings_to_projection(
        opt, model, assembler, samples, rm, catalog,
        paths.fmat_path, proj_dir, db_folder);

    // =========================================================================
    // Step 11.6: Snapshot FourLevelStore cache statistics
    //
    // Snapshot the atomic counters once after training/eval/export are done
    // so the JSON log and the YIELD row report consistent values. This is
    // the DiskGNN diagnostic surface — without it, the four-level cache
    // hierarchy is invisible to the user.
    // =========================================================================
    auto cache_stats = CacheStatsSnapshot::from(feature_store.get_stats());
    print_feature_store_disk_traffic(cache_stats);

    // =========================================================================
    // Step 12: Write training log
    // =========================================================================
    write_training_log(
        output_dir, opt.model_type, sample_name, feature_name,
        projection_name, loop_config, gnn_config, result,
        test_accuracy, did_export_emb, cache_stats);

    // =========================================================================
    // Step 13: Yield results
    // =========================================================================
    yield_training_columns(
        ctx, opt.model_type, result, test_accuracy, cache_stats, write_back,
        ckpt_paths.best_checkpoint_str, ckpt_paths.final_checkpoint_str,
        resumed_from_epoch);
    yield_vram_calibration(ctx, model, db_folder, feature_name, calib_peak_vram);
    // Address-table fast-path telemetry: whether the v2 addr_table path
    // was active during training and its mean load latency in microseconds.
    ctx.yield("useAddrTablesEffective",
              ctx.create_bool(result.addr_tables_used_ever));
    ctx.yield("addrTableLoadUs",
              ctx.create_double(result.addr_table_load_us_mean));
    ctx.yield_row();
}

} // namespace GQL::Procedures
