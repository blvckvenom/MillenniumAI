#include "distinct_binding_hash.h"

#include <cassert>
#include <cmath>
#include <cstring>
#include <string>

#include "graph_models/object_id.h"
#include "macros/likely.h"
#include "query/exceptions.h"
#include "query/query_context.h"
#include "storage/index/hash/distinct_binding_hash/distinct_binding_hash_bucket.h"
#include "system/buffer_manager.h"
#include "third_party/hashes/hash_function_wrapper.h"

namespace {

// Every tuple is kept whole in one bucket of one page, and a tuple wider than
// a bucket would make the hash split buckets without end. Such a tuple, like
// a DISTINCT row of more columns than a bucket holds, is refused while the
// plan is built, before the hash takes its temporary file.
uint_fast32_t fitting_one_bucket(uint_fast32_t tuple_size)
{
    if (tuple_size > DistinctBindingHashBucket::MAX_TUPLE_SIZE) {
        throw NotSupportedException(
            "keeping distinct rows of " + std::to_string(tuple_size) + " values, more than the "
            + std::to_string(DistinctBindingHashBucket::MAX_TUPLE_SIZE)
            + " that one bucket of the distinct hash holds"
        );
    }
    return tuple_size;
}

std::string in_units(uint64_t bytes)
{
    if (bytes % (1024 * 1024) == 0) {
        return std::to_string(bytes / (1024 * 1024)) + " MiB";
    }
    if (bytes % 1024 == 0) {
        return std::to_string(bytes / 1024) + " KiB";
    }
    return std::to_string(bytes) + " bytes";
}

std::string directory_past_its_cap(uint_fast32_t tuple_size, uint_fast8_t max_global_depth)
{
    const uint64_t entries = uint64_t { 1 } << max_global_depth;
    return "a DISTINCT over too many rows of " + std::to_string(tuple_size)
         + " values: telling them apart needs a hash directory of more than "
         + std::to_string(entries) + " entries, the "
         + in_units(entries * sizeof(DistinctBindingHash::BucketNumber))
         + " the distinct hash may take";
}

std::string directories_past_their_budget(uint_fast32_t tuple_size, uint64_t bytes, uint64_t limit)
{
    return "a DISTINCT over too many rows of " + std::to_string(tuple_size)
         + " values: growing its hash directory to " + in_units(bytes)
         + " would take the directories of all running DISTINCTs past the " + in_units(limit)
         + " they may hold together";
}

// A maximum depth below the first one would refuse the directory every hash
// starts with, and one above the cap would pass it.
uint_fast8_t checked_max_depth(uint_fast8_t max_global_depth)
{
    if (max_global_depth < DistinctBindingHash::DEFAULT_GLOBAL_DEPTH
        || max_global_depth > DistinctBindingHash::MAX_GLOBAL_DEPTH)
    {
        throw LogicException(
            "a distinct hash cannot cap its depth at " + std::to_string(max_global_depth)
        );
    }
    return max_global_depth;
}

} // namespace

bool DistinctHashDirectoryBudget::try_charge(uint64_t bytes)
{
    uint64_t current = used.load(std::memory_order_relaxed);
    do {
        if (bytes > limit || current > limit - bytes) {
            return false;
        }
    } while (!used.compare_exchange_weak(current, current + bytes, std::memory_order_relaxed));
    return true;
}


void DistinctHashDirectoryBudget::charge(uint64_t bytes)
{
    used.fetch_add(bytes, std::memory_order_relaxed);
}


void DistinctHashDirectoryBudget::release(uint64_t bytes)
{
    [[maybe_unused]] const uint64_t before = used.fetch_sub(bytes, std::memory_order_relaxed);
    assert(before >= bytes && "a distinct hash released more directory bytes than it held");
}


DistinctHashDirectoryBudget& DistinctBindingHash::shared_budget()
{
    static DistinctHashDirectoryBudget budget(SHARED_DIRECTORY_BUDGET);
    return budget;
}


DistinctBindingHash::DistinctBindingHash(uint_fast32_t tuple_size) :
    DistinctBindingHash(tuple_size, MAX_GLOBAL_DEPTH, shared_budget())
{ }


DistinctBindingHash::DistinctBindingHash(
    uint_fast32_t                tuple_size,
    uint_fast8_t                 max_global_depth,
    DistinctHashDirectoryBudget& budget
) :
    max_global_depth (checked_max_depth(max_global_depth)),
    tuple_size       (fitting_one_bucket(tuple_size)),
    budget           (budget),
    buckets_file_id  (buffer_manager.get_tmp_file_id())
{
    // create directory with 2^global_depth empty buckets
    const uint64_t dir_size = uint64_t { 1 } << global_depth;
    const uint64_t dir_bytes = dir_size * sizeof(BucketNumber);
    // The first directory is a kilobyte, taken while the plan is built and
    // before the query runs; it is charged without a check so that a refusal
    // only ever comes while the query runs, where every session reports an
    // execution error. Growing it is what the budget can refuse.
    budget.charge(dir_bytes);
    try {
        dir = new BucketNumber[dir_size];
        for (uint64_t i = 0; i < dir_size; ++i) {
            DistinctBindingHashBucket bucket(buckets_file_id, i, tuple_size);
            *bucket.tuple_count = 0;
            *bucket.local_depth = DEFAULT_GLOBAL_DEPTH;
            dir[i] = i;
            bucket.page.make_dirty();
        }
    } catch (...) {
        // The destructor does not run for an object that was never built.
        delete[] dir;
        budget.release(dir_bytes);
        buffer_manager.remove_tmp(buckets_file_id);
        throw;
    }
}


DistinctBindingHash::~DistinctBindingHash() {
    delete[] dir;
    budget.release((uint64_t { 1 } << global_depth) * sizeof(BucketNumber));
    buffer_manager.remove_tmp(buckets_file_id);
}


bool DistinctBindingHash::is_in(const std::vector<ObjectId>& tuple) {
    assert(tuple.size() == tuple_size);

    uint64_t hash = HashFunctionWrapper(tuple.data(), tuple.size() * sizeof(ObjectId));

    // global_depth must be <= 64
    auto mask = 0xFFFF'FFFF'FFFF'FFFF >> (64 - global_depth);
    auto suffix = hash & mask;
    auto bucket_number = dir[suffix];
    auto bucket = DistinctBindingHashBucket(buckets_file_id, bucket_number, tuple_size);

    return bucket.is_in(tuple, hash);
}


bool DistinctBindingHash::is_in_or_insert(const std::vector<ObjectId>& tuple) {
    assert(tuple.size() == tuple_size);

    uint64_t hash = HashFunctionWrapper(tuple.data(), tuple.size() * sizeof(ObjectId));

    // After a bucket split, need to try insert again.
    while (true) {
        // global_depth must be <= 64
        auto mask = 0xFFFF'FFFF'FFFF'FFFF >> (64 - global_depth);
        auto suffix = hash & mask;
        auto bucket_number = dir[suffix];
        auto bucket = DistinctBindingHashBucket(buckets_file_id, bucket_number, tuple_size);

        bool need_split;
        bool is_in = bucket.is_in_or_insert(tuple, hash, &need_split);
        if (need_split) {
            // A row splits its bucket once for every low hash bit it shares
            // with the rows there, and each split can double the directory,
            // so a timeout or a cancel of the query stops the splits.
            if (MDB_unlikely(get_query_ctx().thread_info.interruption_requested)) {
                throw InterruptedException();
            }
            if (*bucket.local_depth < global_depth) {
                // new_bucket_number = 2^local_depth + bucket_number
                const uint64_t new_bucket_number = bucket_number | (uint64_t { 1 } << *bucket.local_depth);
                ++(*bucket.local_depth);
                const auto new_mask = 0xFFFF'FFFF'FFFF'FFFF >> (64 - (*bucket.local_depth));
                DistinctBindingHashBucket new_bucket(buckets_file_id, new_bucket_number, tuple_size);
                *new_bucket.tuple_count = 0;
                (*new_bucket.local_depth) = (*bucket.local_depth);

                // redistribute keys between buckets `0|bucket_number` and `1|bucket_number`
                bucket.redistribute(new_bucket, new_mask, new_bucket_number);

                // update dirs having `new_bucket_number` suffix and point to the new_bucket
                const uint64_t update_dir_count = uint64_t { 1 } << (global_depth - *bucket.local_depth);
                for (uint64_t i = 0; i < update_dir_count; ++i) {
                    dir[(i << *bucket.local_depth) | new_bucket_number] = new_bucket_number;
                }

            } else {
                // Refused before anything changes, so the hash stays whole.
                if (global_depth == max_global_depth) {
                    throw QueryExecutionException(directory_past_its_cap(tuple_size, max_global_depth));
                }
                assert(suffix == bucket_number && "EXTENDIBLE HASH INCONSISTENCY: suffix != bucket_number");
                assert(*bucket.local_depth == global_depth && "EXTENDIBLE HASH INCONSISTENCY: *bucket.local_depth != global_depth");

                // The bigger directory comes first, since the budget can
                // refuse it. Its new half points at the same buckets as the
                // old half, so the hash is still whole if what follows throws.
                duplicate_dirs();

                // new_bucket_number = 2^local_depth + bucket_number
                const uint64_t new_bucket_number = bucket_number | (uint64_t { 1 } << (global_depth - 1));
                DistinctBindingHashBucket new_bucket(buckets_file_id, new_bucket_number, tuple_size);
                *new_bucket.tuple_count = 0;
                ++(*bucket.local_depth);
                *new_bucket.local_depth = *bucket.local_depth;

                // redistribute keys between buckets `0|bucket_number` and `1|bucket_number`
                const auto new_mask = 0xFFFF'FFFF'FFFF'FFFF >> (64 - global_depth);
                bucket.redistribute(new_bucket, new_mask, new_bucket_number);

                // update dir for `1|bucket_number`
                dir[new_bucket_number] = new_bucket_number;
            }
        }
        else {
            return is_in;
        }
    }
}


void DistinctBindingHash::duplicate_dirs() {
    const uint64_t old_dir_size = uint64_t { 1 } << global_depth;
    const uint64_t new_dir_size = old_dir_size * 2;
    const uint64_t new_dir_bytes = new_dir_size * sizeof(BucketNumber);

    // Both directories are held while the entries are copied, so both are
    // charged until the old one is gone.
    if (!budget.try_charge(new_dir_bytes)) {
        throw QueryExecutionException(directories_past_their_budget(tuple_size, new_dir_bytes, budget.limit));
    }
    BucketNumber* new_dir;
    try {
        new_dir = new BucketNumber[new_dir_size];
    } catch (...) {
        budget.release(new_dir_bytes);
        throw;
    }

    std::memcpy(
        new_dir,
        dir,
        old_dir_size * sizeof(BucketNumber)
    );
    // new pointers should still point to old buckets (no need to create all buckets at once when duplicating)
    std::memcpy(
        &new_dir[old_dir_size],
        dir,
        old_dir_size * sizeof(BucketNumber)
    );

    delete[](dir);
    budget.release(old_dir_size * sizeof(BucketNumber));
    dir = new_dir;
    ++global_depth;
}


void DistinctBindingHash::reset() {
    // A GROUP BY resets the hash of a DISTINCT aggregate at every group, and
    // a timeout or a cancel stops a long run of them here, before anything
    // changes.
    if (MDB_unlikely(get_query_ctx().thread_info.interruption_requested)) {
        throw InterruptedException();
    }

    // The directory goes back to its first size: what a past group grew is
    // returned to the budget instead of being held, and walked, for the rest
    // of the plan. The buckets past the first ones stay in the temporary file
    // and are made empty again when a split takes them.
    const uint64_t first_size = uint64_t { 1 } << DEFAULT_GLOBAL_DEPTH;
    if (global_depth != DEFAULT_GLOBAL_DEPTH) {
        auto first_dir = new BucketNumber[first_size];
        for (uint64_t i = 0; i < first_size; ++i) {
            first_dir[i] = i;
        }
        // It is smaller than the directory it replaces, so it is taken
        // without a check.
        budget.charge(first_size * sizeof(BucketNumber));
        delete[] dir;
        budget.release((uint64_t { 1 } << global_depth) * sizeof(BucketNumber));
        dir = first_dir;
        global_depth = DEFAULT_GLOBAL_DEPTH;
    }

    for (uint64_t i = 0; i < first_size; ++i) {
        DistinctBindingHashBucket bucket(buckets_file_id, i, tuple_size);
        *bucket.tuple_count = 0;
        *bucket.local_depth = DEFAULT_GLOBAL_DEPTH;
        bucket.page.make_dirty();
    }
}
