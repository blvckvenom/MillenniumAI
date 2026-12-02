#pragma once

#include <atomic>
#include <cstdint>
#include <vector>

#include "graph_models/object_id.h"
#include "query/var_id.h"
#include "storage/file_id.h"

// Bytes held by the directories of distinct hashes. One budget is shared by
// every hash of every query, so the directories of all of them together stay
// within its limit whatever the number of workers or of DISTINCTs in a plan.
class DistinctHashDirectoryBudget {
public:
    explicit DistinctHashDirectoryBudget(uint64_t limit) :
        limit (limit)
    { }

    DistinctHashDirectoryBudget(const DistinctHashDirectoryBudget&) = delete;
    DistinctHashDirectoryBudget& operator=(const DistinctHashDirectoryBudget&) = delete;

    // Takes the bytes if they fit within the limit with everything already
    // held, and otherwise takes nothing and returns false.
    bool try_charge(uint64_t bytes);

    // Takes the bytes even past the limit.
    void charge(uint64_t bytes);

    void release(uint64_t bytes);

    uint64_t in_use() const
    {
        return used.load(std::memory_order_relaxed);
    }

    const uint64_t limit;

private:
    std::atomic<uint64_t> used { 0 };
};

class DistinctBindingHash {
public:
    static constexpr auto DEFAULT_GLOBAL_DEPTH = 8;

    // A directory entry is the number of a bucket, below 2^global_depth. The
    // bucket number is also its page in the temporary file, and private pages
    // are numbered with 32 bits.
    using BucketNumber = uint32_t;

    // The directory has an entry for each suffix of global_depth hash bits. A
    // bucket that overflows splits until its depth passes the bits its rows
    // share, and a bucket of rows of 255 to 509 values overflows with its
    // second row: n such rows take the directory to about 2 log2(n) bits, so
    // 100,000 of them would need some 2^33 entries. The directory is heap
    // memory outside the buffers the server is sized with, and several queries
    // can hold one at once, so each has a cap of its own, half the default
    // buffer of versioned pages: 2^27 entries, 512 MiB, and 768 MiB while it
    // doubles and the old half is still held. A DISTINCT that needs more is
    // refused with an error instead of taking the machine's memory.
    static constexpr uint_fast8_t MAX_GLOBAL_DEPTH = 27;

    static constexpr uint64_t MAX_DIRECTORY_ENTRIES = uint64_t { 1 } << MAX_GLOBAL_DEPTH;

    static constexpr uint64_t MAX_DIRECTORY_BYTES = MAX_DIRECTORY_ENTRIES * sizeof(BucketNumber);

    // Every DISTINCT operator and every DISTINCT aggregate owns a directory
    // until its plan is destroyed, so one query can hold many, and each worker
    // runs a query: capped one by one, k of them could take k times the cap.
    // All directories of the process share one budget instead, the size of the
    // default buffer of versioned pages, so that with every worker busy they
    // add at most 1 GiB to what the server was sized with. One directory alone
    // can still double up to its own cap, holding both halves while it copies.
    static constexpr uint64_t SHARED_DIRECTORY_BUDGET = uint64_t { 1024 } * 1024 * 1024;

    static_assert(MAX_DIRECTORY_BYTES == uint64_t { 512 } * 1024 * 1024);
    static_assert(MAX_DIRECTORY_BYTES + MAX_DIRECTORY_BYTES / 2 <= SHARED_DIRECTORY_BUDGET);

    // The page that holds a bucket is numbered by the bucket, and the size of
    // a temporary file counts its pages up to the highest one plus one in 32
    // bits: a bucket number of 2^32 - 1 would make that count wrap to zero.
    static_assert(MAX_GLOBAL_DEPTH < 8 * sizeof(BucketNumber));

    // The budget all the hashes of the process share.
    static DistinctHashDirectoryBudget& shared_budget();

    explicit DistinctBindingHash(uint_fast32_t tuple_size);

    // For tests: a smaller cap on the depth and a budget of their own, so
    // that a guard that stops working fails a test without taking gigabytes.
    DistinctBindingHash(
        uint_fast32_t                tuple_size,
        uint_fast8_t                 max_global_depth,
        DistinctHashDirectoryBudget& budget
    );

    // A copy would release the directory and its charge twice.
    DistinctBindingHash(const DistinctBindingHash&) = delete;
    DistinctBindingHash& operator=(const DistinctBindingHash&) = delete;

    ~DistinctBindingHash();

    // Clears all stored tuples and shrinks the directory back to its first size
    void reset();

    bool is_in(const std::vector<ObjectId>& tuple);

    // returns true if tuple is present, insert it otherwise
    bool is_in_or_insert(const std::vector<ObjectId>& tuple);

private:
    uint_fast8_t global_depth = DEFAULT_GLOBAL_DEPTH;

    const uint_fast8_t max_global_depth;

    uint_fast32_t tuple_size;

    // Charged with the bytes of the directory for as long as it is held.
    DistinctHashDirectoryBudget& budget;

    const TmpFileId buckets_file_id;

    // array of size 2^global_depth
    BucketNumber* dir = nullptr;

    // Doubles the directory, or throws before changing anything when the
    // bigger one passes the budget or cannot be allocated.
    void duplicate_dirs();
};
