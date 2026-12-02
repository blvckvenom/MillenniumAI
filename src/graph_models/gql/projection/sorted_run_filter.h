#pragma once

// Deduplication state for one sorted record stream, shared by every
// B+Tree build site in the classic and radix backends.
//
// A build streams records in sorted order and keeps the first record of
// every run of equal keys. Each site used to own the same three variables
// (the previous kept record, whether one exists, how many were kept) and
// the same comparison. This object owns them once, so what "the same
// record" means is defined in one place and the backends cannot disagree.
//
// Two widths, both counted in leading fields:
//   identity  what makes two records the same record. A record equal to
//             the previous kept record on this prefix is dropped.
//   observe   a prefix on which repeats among KEPT records are reported,
//             without changing what is kept. On an edge index, observe = 2
//             asks "did two kept records share (from, to)?", which is the
//             parallel-edge question that detect_parallel_edges otherwise
//             answers by rescanning the finished index.
// When identity is at most observe the report stays false, because any
// such repeat was dropped before it could be observed.
//
// The comparison is against the previous KEPT record. After a total sort
// every member of a run equals the run's first record, so this is
// equivalent to comparing against the previous seen record and needs no
// extra state.

#include <cstddef>

#include "graph_models/gql/projection/record_dedup.h"
#include "storage/index/record.h"

namespace GQL::Projection {

struct IndexBuildStats {
    std::size_t unique_count   = 0;      ///< records kept (written to the index)
    bool        observe_repeat = false;  ///< two consecutive kept records agreed on the observe prefix
};

template <std::size_t N>
class SortedRunFilter {
public:
    struct Widths {
        DedupKeyWidth identity = full_record_width<N>();
        DedupKeyWidth observe  = full_record_width<N>();
    };

    explicit SortedRunFilter(Widths widths = Widths{}) noexcept : widths_(widths) {}

    /// True when `r` must be written: it starts a new identity run.
    /// False when it repeats the previous kept record on the identity prefix.
    bool accept(const Record<N>& r) noexcept {
        if (has_prev_ && same_dedup_key<N>(r, prev_, widths_.identity)) {
            return false;
        }
        if (has_prev_ && same_dedup_key<N>(r, prev_, widths_.observe)) {
            stats_.observe_repeat = true;
        }
        prev_     = r;
        has_prev_ = true;
        ++stats_.unique_count;
        return true;
    }

    const IndexBuildStats& stats() const noexcept { return stats_; }
    std::size_t unique_count() const noexcept { return stats_.unique_count; }

private:
    Widths          widths_;
    Record<N>       prev_{};
    bool            has_prev_ = false;
    IndexBuildStats stats_;
};

}  // namespace GQL::Projection
