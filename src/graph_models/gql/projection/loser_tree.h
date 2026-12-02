#pragma once

#include <cstddef>
#include <utility>
#include <vector>

#include "storage/index/record.h"

namespace GQL::Projection {

// Tournament (loser) tree over k sorted fronts, Knuth, The Art of Computer
// Programming vol. 3, section 5.4.1. Each replacement of the winner replays
// one leaf-to-root path: ceil(log2 k) comparisons and no element moves,
// against about twice that for a pop and a push on a binary heap of
// (record, run) pairs. Exhausted fronts hold a sentinel that loses to every
// live record. Ties are broken by front index so the tree is deterministic;
// equal records are identical values, so the merged sequence does not depend
// on which front supplies them.
template<std::size_t N>
class LoserTree {
public:
    explicit LoserTree(std::size_t k)
        : k_(k == 0 ? 1 : k), keys_(k_), alive_(k_, false), tree_(k_, k_) {}

    void set(std::size_t i, const Record<N>& r) { keys_[i] = r; alive_[i] = true; }
    void set_exhausted(std::size_t i) { alive_[i] = false; }

    // Plays every leaf up once. Call after the initial set / set_exhausted.
    void build() {
        for (std::size_t i = 0; i < k_; ++i) tree_[i] = k_;   // k_: no player yet
        winner_ = k_;
        for (std::size_t i = 0; i < k_; ++i) play_up_(i);
    }

    bool empty() const { return winner_ == k_ || !alive_[winner_]; }
    std::size_t top() const { return winner_; }
    const Record<N>& top_key() const { return keys_[winner_]; }

    void replace_top(const Record<N>& r) { keys_[winner_] = r; alive_[winner_] = true; replay_(); }
    void exhaust_top() { alive_[winner_] = false; replay_(); }

private:
    // a beats b when b is the empty slot, or a is alive and b is not, or both
    // are alive and a's key is smaller (index breaks ties).
    bool beats_(std::size_t a, std::size_t b) const {
        if (b == k_) return true;
        if (!alive_[a]) return false;
        if (!alive_[b]) return true;
        if (keys_[a] < keys_[b]) return true;
        if (keys_[b] < keys_[a]) return false;
        return a < b;
    }

    // Internal node j in [1, k_) holds the loser of the match played there;
    // the overall winner is winner_. Leaf i hangs below node (i + k_) / 2.
    // The first player to reach an empty node waits there.
    void play_up_(std::size_t leaf) {
        std::size_t cur = leaf;
        std::size_t node = (leaf + k_) / 2;
        while (node >= 1) {
            if (tree_[node] == k_) { tree_[node] = cur; return; }
            if (!beats_(cur, tree_[node])) std::swap(cur, tree_[node]);
            if (node == 1) break;
            node /= 2;
        }
        winner_ = cur;
    }

    void replay_() {
        std::size_t cur = winner_;
        std::size_t node = (cur + k_) / 2;
        while (node >= 1) {
            if (!beats_(cur, tree_[node])) std::swap(cur, tree_[node]);
            if (node == 1) break;
            node /= 2;
        }
        winner_ = cur;
    }

    std::size_t k_;
    std::vector<Record<N>> keys_;
    std::vector<bool> alive_;
    std::vector<std::size_t> tree_;
    std::size_t winner_ = 0;
};

}  // namespace GQL::Projection
