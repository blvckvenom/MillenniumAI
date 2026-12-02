// Pins the two deduplication primitives every B+Tree build site uses:
// the prefix comparison (same_dedup_key) and the sorted-run filter that
// owns the previous-kept-record state and reports observe-width repeats.
#include <gtest/gtest.h>

#include "graph_models/gql/projection/record_dedup.h"
#include "graph_models/gql/projection/sorted_run_filter.h"

namespace {

using GQL::Projection::DedupKeyWidth;
using GQL::Projection::full_record_width;
using GQL::Projection::same_dedup_key;
using GQL::Projection::SortedRunFilter;

TEST(RecordDedup, FullWidthDistinguishesByEdgeId) {
    Record<3> a{1, 2, 10};
    Record<3> b{1, 2, 11};
    EXPECT_FALSE(same_dedup_key<3>(a, b, full_record_width<3>()));
    EXPECT_TRUE(same_dedup_key<3>(a, a, full_record_width<3>()));
}

TEST(RecordDedup, WidthTwoIgnoresEdgeId) {
    Record<3> a{1, 2, 10};
    Record<3> b{1, 2, 11};
    Record<3> c{1, 3, 10};
    EXPECT_TRUE(same_dedup_key<3>(a, b, DedupKeyWidth{2}));
    EXPECT_FALSE(same_dedup_key<3>(a, c, DedupKeyWidth{2}));
}

TEST(RecordDedup, WidthAboveNClampsToN) {
    Record<2> a{1, 2};
    Record<2> b{1, 2};
    EXPECT_TRUE(same_dedup_key<2>(a, b, DedupKeyWidth{7}));
}

TEST(SortedRunFilter, DefaultKeepsEveryDistinctRecord) {
    SortedRunFilter<3> f;
    EXPECT_TRUE(f.accept({1, 2, 10}));
    EXPECT_TRUE(f.accept({1, 2, 11}));   // same (from,to), different edge_id: kept
    EXPECT_TRUE(f.accept({1, 3, 10}));
    EXPECT_EQ(f.unique_count(), 3u);
    EXPECT_FALSE(f.stats().observe_repeat);  // observe defaults to full width
}

TEST(SortedRunFilter, ExactDuplicateIsDropped) {
    SortedRunFilter<3> f;
    EXPECT_TRUE(f.accept({1, 2, 10}));
    EXPECT_FALSE(f.accept({1, 2, 10}));
    EXPECT_EQ(f.unique_count(), 1u);
}

TEST(SortedRunFilter, IdentityTwoCollapsesTheRun) {
    SortedRunFilter<3> f({DedupKeyWidth{2}, DedupKeyWidth{2}});
    EXPECT_TRUE(f.accept({1, 2, 10}));
    EXPECT_FALSE(f.accept({1, 2, 11}));  // dropped: same (from,to)
    EXPECT_FALSE(f.accept({1, 2, 12}));
    EXPECT_TRUE(f.accept({1, 3, 10}));
    EXPECT_EQ(f.unique_count(), 2u);
    EXPECT_FALSE(f.stats().observe_repeat);  // nothing kept ever repeated on (from,to)
}

TEST(SortedRunFilter, ObserveReportsParallelEdgesWithoutDropping) {
    SortedRunFilter<3> f({full_record_width<3>(), DedupKeyWidth{2}});
    EXPECT_TRUE(f.accept({1, 2, 10}));
    EXPECT_TRUE(f.accept({1, 2, 11}));   // kept, and it repeats (1,2) among kept
    EXPECT_TRUE(f.accept({1, 3, 10}));
    EXPECT_EQ(f.unique_count(), 3u);
    EXPECT_TRUE(f.stats().observe_repeat);
}

TEST(SortedRunFilter, ObserveComparesAgainstPreviousKeptRecord) {
    // (1,2,10) kept; (1,2,10) exact duplicate dropped; (1,2,11) must still be
    // seen as an observe repeat of the kept (1,2,10), not of the dropped copy.
    SortedRunFilter<3> f({full_record_width<3>(), DedupKeyWidth{2}});
    EXPECT_TRUE(f.accept({1, 2, 10}));
    EXPECT_FALSE(f.accept({1, 2, 10}));
    EXPECT_TRUE(f.accept({1, 2, 11}));
    EXPECT_TRUE(f.stats().observe_repeat);
}

TEST(SortedRunFilter, EmptyStreamHasZeroStats) {
    SortedRunFilter<1> f;
    EXPECT_EQ(f.unique_count(), 0u);
    EXPECT_FALSE(f.stats().observe_repeat);
}

}  // namespace
