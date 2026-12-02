// The tournament tree must emit exactly the sequence a min-heap over the same
// fronts emits: same records, same order, for random front counts and lengths,
// including empty fronts, a single front, k not a power of two, and equal keys
// across fronts.
#include <algorithm>
#include <queue>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "graph_models/gql/projection/loser_tree.h"

namespace {

using Rec3 = Record<3>;
using GQL::Projection::LoserTree;

std::vector<Rec3> merge_with_heap(const std::vector<std::vector<Rec3>>& runs) {
    struct Cmp {
        bool operator()(const std::pair<Rec3, size_t>& a, const std::pair<Rec3, size_t>& b) const {
            return !(a.first < b.first);
        }
    };
    std::priority_queue<std::pair<Rec3, size_t>, std::vector<std::pair<Rec3, size_t>>, Cmp> pq;
    std::vector<size_t> pos(runs.size(), 0);
    for (size_t i = 0; i < runs.size(); ++i) {
        if (!runs[i].empty()) { pq.push({runs[i][0], i}); pos[i] = 1; }
    }
    std::vector<Rec3> out;
    while (!pq.empty()) {
        auto [r, i] = pq.top();
        pq.pop();
        out.push_back(r);
        if (pos[i] < runs[i].size()) pq.push({runs[i][pos[i]++], i});
    }
    return out;
}

std::vector<Rec3> merge_with_tree(const std::vector<std::vector<Rec3>>& runs) {
    LoserTree<3> tree(runs.size());
    std::vector<size_t> pos(runs.size(), 0);
    for (size_t i = 0; i < runs.size(); ++i) {
        if (runs[i].empty()) {
            tree.set_exhausted(i);
        } else {
            tree.set(i, runs[i][0]);
            pos[i] = 1;
        }
    }
    tree.build();
    std::vector<Rec3> out;
    while (!tree.empty()) {
        const size_t i = tree.top();
        out.push_back(tree.top_key());
        if (pos[i] < runs[i].size()) tree.replace_top(runs[i][pos[i]++]);
        else tree.exhaust_top();
    }
    return out;
}

TEST(LoserTree, MatchesTheHeapOnRandomFronts) {
    std::mt19937_64 rng(3);
    for (int trial = 0; trial < 300; ++trial) {
        const size_t k = 1 + rng() % 40;
        std::vector<std::vector<Rec3>> runs(k);
        for (auto& run : runs) {
            const size_t n = rng() % 50;                    // some fronts empty
            for (size_t j = 0; j < n; ++j) run.push_back({rng() % 7, rng() % 7, rng() % 3});
            std::sort(run.begin(), run.end());
        }
        EXPECT_EQ(merge_with_tree(runs), merge_with_heap(runs)) << "trial " << trial << " k=" << k;
    }
}

TEST(LoserTree, EveryFrontCountUpToSixtyFour) {
    std::mt19937_64 rng(9);
    for (size_t k = 1; k <= 64; ++k) {
        std::vector<std::vector<Rec3>> runs(k);
        for (auto& run : runs) {
            const size_t n = 1 + rng() % 20;
            for (size_t j = 0; j < n; ++j) run.push_back({rng() % 1000, 0, 0});
            std::sort(run.begin(), run.end());
        }
        EXPECT_EQ(merge_with_tree(runs), merge_with_heap(runs)) << "k=" << k;
    }
}

TEST(LoserTree, SingleFrontAndAllEmpty) {
    std::vector<std::vector<Rec3>> one{{{1, 2, 3}, {4, 5, 6}}};
    EXPECT_EQ(merge_with_tree(one), one[0]);
    std::vector<std::vector<Rec3>> none(5);
    EXPECT_TRUE(merge_with_tree(none).empty());
}

}  // namespace
