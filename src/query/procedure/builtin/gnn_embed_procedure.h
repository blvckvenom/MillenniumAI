#pragma once

#include "query/procedure/procedure.h"

namespace GQL::Procedures {

/**
 * @brief Embeddings for every node of a projection, from a saved checkpoint,
 *        computed one layer at a time.
 *
 * Takes gnn_predict's arguments. The sample supplies the projection, the
 * default fanouts and the base of a relative checkpoint path; its batches
 * and its feature store are not read. Each node is computed once per layer
 * (LayerwiseInference), so the cost grows with the sum of the fanouts rather
 * than their product, and the result streams, in ascending ObjectId order,
 * to node_ids.npy and node_embeddings.npy under
 * <projection>/gnn_output/<outputDir>/ and, with writeProperty, into a
 * tensor node property of the projection, the records gnn_predict writes.
 */
class GnnEmbedProcedure : public Procedure {
public:
    std::string name() const override { return "gnn_embed"; }
    std::string qualified_name() const override { return "gnn_embed"; }
    std::string description() const override {
        return "Compute the embedding of every node of a projection from a checkpoint, "
               "one layer at a time, export them as node_ids.npy and node_embeddings.npy "
               "and/or write them back as a tensor node property.";
    }

    std::vector<Parameter> parameters() const override {
        return {
            Parameter("sampleName",     ParamType::STRING, true,
                "Sample whose projection and fanouts the embeddings use"),
            Parameter("featureName",    ParamType::STRING, true,
                "Registered feature name (must match checkpoint)"),
            Parameter("checkpointPath", ParamType::STRING, true,
                "Checkpoint basename (relative or absolute, no extension)"),
            Parameter("options",        ParamType::ANY,    false,
                "Options: {fanouts, fanoutsNearestFirst, seed, threads, batchSize, "
                "outputDir, export, writeProperty, scratchDir, scratchPrecision}"),
        };
    }

    std::vector<YieldField> yield_fields() const override {
        return {
            YieldField{"checkpointPath",   YieldType::STRING, "Absolute path of the loaded checkpoint"},
            YieldField{"nodesEmbedded",    YieldType::INT,    "Nodes with an embedding: every row of the feature matrix"},
            YieldField{"nodesWritten",     YieldType::INT,    "Nodes whose embedding was written to the property (0 without writeProperty)"},
            YieldField{"embeddingDim",     YieldType::INT,    "Hidden dimension = embedding dim"},
            YieldField{"numLayers",        YieldType::INT,    "Layers computed"},
            YieldField{"exportDir",        YieldType::STRING, "Directory holding node_ids.npy and node_embeddings.npy (empty without export)"},
            YieldField{"totalMillis",      YieldType::FLOAT,  "Wall-clock time of the layer-wise inference"},
            YieldField{"scanMillis",       YieldType::FLOAT,  "Edge scans and neighbour draws, calling thread"},
            YieldField{"gatherMillis",     YieldType::FLOAT,  "Row gathers and neighbour means, summed over workers"},
            YieldField{"computeMillis",    YieldType::FLOAT,  "Model layers, including device transfers"},
            YieldField{"writeMillis",      YieldType::FLOAT,  "Scratch rows, export rows and property records"},
            YieldField{"propertyMillis",   YieldType::FLOAT,  "Property records alone: tensor store, both indexes and the final check"},
            YieldField{"peakScratchBytes", YieldType::INT,    "Largest total size of the live scratch files"},
        };
    }

    void execute(ProcedureContext& ctx) override;
};

} // namespace GQL::Procedures
