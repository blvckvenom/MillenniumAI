#pragma once

#include <array>
#include <memory>

#include "query/executor/binding_iter.h"
#include "storage/index/bplus_tree/bplus_tree.h"
#include "query/executor/binding_iter/scan_ranges/scan_range.h"

template <std::size_t N>
class IndexScan : public BindingIter {
public:
    IndexScan(
        BPlusTree<N>&                               bpt,
        std::array<std::unique_ptr<ScanRange>, N>&& ranges
    ) :
        ranges (std::move(ranges)),
        bpt    (bpt) { }

    void print(std::ostream& os, int indent, bool stats) const override;

    void _begin(Binding& parent_binding) override;
    bool _next() override;
    void _reset() override;
    void assign_nulls() override;

    // statistics
    uint_fast32_t bpt_searches = 0;
    std::array<std::unique_ptr<ScanRange>, N> ranges;

private:
    BPlusTree<N>& bpt;
    BptIter<N> it;

    // The per-component bounds of the current search. The B+Tree serves the
    // lexicographic interval [min_ids, max_ids], which is wider than the box
    // the ranges describe whenever a fixed component follows a free one (an
    // edge index searched by edge and destination with the source free
    // returns the edge's tuple whatever its destination). _next() keeps only
    // the records inside the box.
    std::array<uint64_t, N> min_ids;
    std::array<uint64_t, N> max_ids;

    Binding* parent_binding;
};
