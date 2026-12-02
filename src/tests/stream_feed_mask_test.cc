// The classic scan feeds every record stream whatever the preset builds; the
// gate restricts it to the streams whose index the preset keeps. This pins the
// mapping for the presets that exist, and that the gate off feeds everything.
#include <gtest/gtest.h>

#include "graph_models/gql/projection/index_set.h"
#include "graph_models/gql/projection/native_projection_builder.h"
#include "graph_models/gql/projection/stream_feed_mask.h"

namespace {

using GQL::IndexSet;
using GQL::ProjectionIndex;
using GQL::has_flag;
using GQL::Projection::classic_feed_mask;

TEST(StreamFeedMask, GateOffFeedsEveryStream) {
    const ProjectionIndex m = classic_feed_mask(IndexSet::GNN_MINIMAL, /*gate=*/false);
    EXPECT_TRUE(has_flag(m, ProjectionIndex::EDGE_DIRECTION));
    EXPECT_TRUE(has_flag(m, ProjectionIndex::EDGE_N1_N2));
    EXPECT_TRUE(has_flag(m, ProjectionIndex::EDGE_LABEL));
    EXPECT_TRUE(has_flag(m, ProjectionIndex::FROM_TO_EDGE));
    EXPECT_EQ(m, GQL::project_index_mask_for(IndexSet::ALL));
}

TEST(StreamFeedMask, GnnMinimalKeepsTopologyAndNodeLabelsOnly) {
    const ProjectionIndex m = classic_feed_mask(IndexSet::GNN_MINIMAL, /*gate=*/true);
    EXPECT_TRUE(has_flag(m, ProjectionIndex::NODES));
    EXPECT_TRUE(has_flag(m, ProjectionIndex::FROM_TO_EDGE));
    EXPECT_TRUE(has_flag(m, ProjectionIndex::TO_FROM_EDGE));
    EXPECT_TRUE(has_flag(m, ProjectionIndex::NODE_LABEL));
    EXPECT_TRUE(has_flag(m, ProjectionIndex::LABEL_NODE));
    EXPECT_FALSE(has_flag(m, ProjectionIndex::EDGE_DIRECTION));
    EXPECT_FALSE(has_flag(m, ProjectionIndex::EDGE_FROM_TO));
    EXPECT_FALSE(has_flag(m, ProjectionIndex::EDGE_N1_N2));
    EXPECT_FALSE(has_flag(m, ProjectionIndex::EDGE_LABEL));
    EXPECT_FALSE(has_flag(m, ProjectionIndex::LABEL_EDGE));
}

TEST(StreamFeedMask, AllPresetIsUnchangedByTheGate) {
    EXPECT_EQ(classic_feed_mask(IndexSet::ALL, true),
              classic_feed_mask(IndexSet::ALL, false));
}

}  // namespace
