#pragma once

#include "graph_models/gql/projection/index_set.h"
#include "graph_models/gql/projection/native_projection_builder.h"

namespace GQL::Projection {

// The streams the classic (non-serialised) scan must feed. Without the gate
// the scan feeds every stream, which is what it always did: four of the six
// edge streams are then compressed and written inside the emitter's critical
// section for indexes a preset such as GNN_MINIMAL never builds, and they
// occupy scratch disk until the storage destructor. With the gate the feed set
// is the preset's index mask: a stream is fed iff its index is built.
inline ProjectionIndex classic_feed_mask(IndexSet preset, bool gate) {
    return gate ? project_index_mask_for(preset)
                : project_index_mask_for(IndexSet::ALL);
}

}  // namespace GQL::Projection
