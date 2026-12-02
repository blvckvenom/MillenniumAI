#pragma once

#include <cstdint>
#include <vector>

#include "graph_models/object_id.h"
#include "query/var_id.h"
#include "storage/file_id.h"
#include "storage/page/private_page.h"

class DistinctBindingHashBucket {

friend class DistinctBindingHash;

public:
    // A bucket is one page: its tuples from the start, then one hash per
    // tuple, then the tuple count and the local depth, a byte each. The space
    // kept for those two is a byte and a pointer's size, more than they use.
    static constexpr uint_fast32_t TRAILER_SIZE = sizeof(uint8_t) + sizeof(uint8_t*);

    // Tuples of tuple_size values that one bucket holds. The count is a byte,
    // so a bucket never holds more than a byte counts; only tuples without
    // values would fit more.
    static constexpr uint_fast32_t capacity(uint_fast32_t tuple_size)
    {
        const uint_fast32_t fit = (PPage::SIZE - TRAILER_SIZE)
                                / (sizeof(uint64_t) + tuple_size * sizeof(ObjectId));
        return fit < UINT8_MAX ? fit : UINT8_MAX;
    }

    // The most values one tuple can hold: one such tuple and its hash fill a
    // bucket. A wider tuple fits no bucket, and the hash would split buckets
    // forever trying to make room for it.
    static constexpr uint_fast32_t MAX_TUPLE_SIZE =
        (PPage::SIZE - TRAILER_SIZE - sizeof(uint64_t)) / sizeof(ObjectId);

    DistinctBindingHashBucket(TmpFileId file_id, uint_fast32_t bucket_number, uint_fast32_t tuple_size);
    ~DistinctBindingHashBucket();

    bool is_in(const std::vector<ObjectId>& tuple, uint64_t hash);
    bool is_in_or_insert(const std::vector<ObjectId>& tuple, uint64_t hash, bool* const need_split);

private:
    // Takes the capacity already checked by the public constructor.
    DistinctBindingHashBucket(
        TmpFileId file_id,
        uint_fast32_t bucket_number,
        uint_fast32_t tuple_size,
        uint_fast32_t max_tuples
    );

    PPage& page;

    const uint_fast32_t tuple_size;
    const uint_fast32_t max_tuples;

    ObjectId* const tuples;
    uint64_t* const hashes; // each tuple is (hash1, hash2)
    uint8_t*  const tuple_count;
    uint8_t*  const local_depth;

    void redistribute(DistinctBindingHashBucket& other, uint64_t mask, uint64_t other_suffix);
};

static_assert(DistinctBindingHashBucket::capacity(DistinctBindingHashBucket::MAX_TUPLE_SIZE) == 1);
static_assert(DistinctBindingHashBucket::capacity(DistinctBindingHashBucket::MAX_TUPLE_SIZE + 1) == 0);
