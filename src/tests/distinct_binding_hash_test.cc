#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "graph_models/object_id.h"
#include "query/exceptions.h"
#include "query/query_context.h"
#include "storage/index/hash/distinct_binding_hash/distinct_binding_hash.h"
#include "storage/index/hash/distinct_binding_hash/distinct_binding_hash_bucket.h"
#include "system/system.h"

namespace fs = std::filesystem;

namespace {

constexpr uint64_t KIB = 1024;
constexpr uint64_t MIB = 1024 * 1024;

// The directory every hash starts with: 256 entries of 4 bytes.
constexpr uint64_t FIRST_DIRECTORY = KIB;

// The hash keeps its buckets in private pages of the buffer manager that a
// System sets up, so each test builds one in its own database folder.
class DistinctBindingHashTest : public ::testing::Test {
protected:
    const fs::path db = fs::temp_directory_path() / "mdb_distinct_binding_hash_test";

    void SetUp() override
    {
        fs::remove_all(db);
        fs::create_directories(db);
    }

    void TearDown() override
    {
        fs::remove_all(db);
    }
};

std::vector<ObjectId> tuple_of(uint_fast32_t size, uint64_t last)
{
    std::vector<ObjectId> tuple(size, ObjectId(7));
    tuple.back() = ObjectId(last);
    return tuple;
}

} // namespace

TEST(DistinctBindingHashBucketLayout, WidestTupleFillsOneBucket)
{
    using Bucket = DistinctBindingHashBucket;
    // One tuple and its hash, after the bytes kept for the count and the depth.
    EXPECT_LE(
        Bucket::TRAILER_SIZE + sizeof(uint64_t) + Bucket::MAX_TUPLE_SIZE * sizeof(ObjectId),
        PPage::SIZE
    );
    EXPECT_GT(
        Bucket::TRAILER_SIZE + sizeof(uint64_t) + (Bucket::MAX_TUPLE_SIZE + 1) * sizeof(ObjectId),
        PPage::SIZE
    );
    EXPECT_EQ(Bucket::capacity(Bucket::MAX_TUPLE_SIZE), 1u);
    EXPECT_EQ(Bucket::capacity(Bucket::MAX_TUPLE_SIZE + 1), 0u);
    // The count is a byte.
    EXPECT_EQ(Bucket::capacity(0), uint_fast32_t { UINT8_MAX });
    EXPECT_LE(Bucket::capacity(1), uint_fast32_t { UINT8_MAX });
}

TEST_F(DistinctBindingHashTest, WidestTuplesKeepEveryDistinctRow)
{
    System system(db.string(), 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 1);
    const auto width = DistinctBindingHashBucket::MAX_TUPLE_SIZE;
    auto& shared = DistinctBindingHash::shared_budget();
    const uint64_t held_before = shared.in_use();
    {
        DistinctBindingHash hash(width);

        // One tuple per bucket, so the 300 rows split buckets and grow the directory.
        for (uint64_t i = 0; i < 300; i++) {
            EXPECT_FALSE(hash.is_in_or_insert(tuple_of(width, i))) << i;
        }
        for (uint64_t i = 0; i < 300; i++) {
            EXPECT_TRUE(hash.is_in_or_insert(tuple_of(width, i))) << i;
            EXPECT_TRUE(hash.is_in(tuple_of(width, i))) << i;
        }
        EXPECT_FALSE(hash.is_in(tuple_of(width, 300)));
        EXPECT_GT(shared.in_use(), held_before + FIRST_DIRECTORY);
    }
    EXPECT_EQ(shared.in_use(), held_before);
}

TEST(DistinctHashDirectoryBudgetTest, TakesOnlyWhatFits)
{
    DistinctHashDirectoryBudget budget(100);
    EXPECT_TRUE(budget.try_charge(60));
    EXPECT_FALSE(budget.try_charge(41));
    EXPECT_EQ(budget.in_use(), 60u);
    EXPECT_TRUE(budget.try_charge(40));
    EXPECT_EQ(budget.in_use(), 100u);
    // A request larger than the limit itself, which a sum would wrap past.
    budget.release(100);
    EXPECT_FALSE(budget.try_charge(UINT64_MAX));
    EXPECT_EQ(budget.in_use(), 0u);
}

TEST_F(DistinctBindingHashTest, TupleWiderThanABucketIsRefused)
{
    System system(db.string(), 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 1);
    EXPECT_THROW(DistinctBindingHash(DistinctBindingHashBucket::MAX_TUPLE_SIZE + 1), NotSupportedException);
    EXPECT_THROW(DistinctBindingHash(1024), NotSupportedException);
}

// A hash that is not built holds nothing of the budget.
TEST_F(DistinctBindingHashTest, HashThatIsNotBuiltHoldsNoBudget)
{
    System system(db.string(), 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 1);
    DistinctHashDirectoryBudget budget(MIB);
    const auto max_depth = DistinctBindingHash::MAX_GLOBAL_DEPTH;
    EXPECT_THROW(
        DistinctBindingHash(DistinctBindingHashBucket::MAX_TUPLE_SIZE + 1, max_depth, budget),
        NotSupportedException
    );
    EXPECT_THROW(DistinctBindingHash(1, max_depth + 1, budget), LogicException);
    EXPECT_THROW(DistinctBindingHash(1, DistinctBindingHash::DEFAULT_GLOBAL_DEPTH - 1, budget), LogicException);
    EXPECT_EQ(budget.in_use(), 0u);
    {
        DistinctBindingHash hash(1, max_depth, budget);
        EXPECT_EQ(budget.in_use(), FIRST_DIRECTORY);
    }
    EXPECT_EQ(budget.in_use(), 0u);
}

TEST_F(DistinctBindingHashTest, BucketWithoutRoomForATupleIsRefused)
{
    System system(db.string(), 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 1);
    // A caller that skips the hash's own check still cannot build a bucket
    // that would split forever.
    EXPECT_THROW(
        DistinctBindingHashBucket(TmpFileId(0), 0, DistinctBindingHashBucket::MAX_TUPLE_SIZE + 1),
        LogicException
    );
}

namespace {

// Inserts rows of the widest kind until the hash refuses one, and returns how
// many it kept. The rows are always the same, so two hashes given them grow
// their directories alike, and there are at most 5000 of them, so that a
// test whose guards all stopped working still ends.
uint64_t insert_until_refused(DistinctBindingHash& hash, std::string& error)
{
    const auto width = DistinctBindingHashBucket::MAX_TUPLE_SIZE;
    uint64_t kept = 0;
    try {
        for (; kept < 5000; kept++) {
            if (hash.is_in_or_insert(tuple_of(width, kept))) {
                ADD_FAILURE() << "row " << kept << " was found before it was inserted";
            }
        }
    } catch (const QueryExecutionException& e) {
        error = e.what();
    }
    return kept;
}

} // namespace

// Rows that fill a bucket each split it once for every low hash bit they
// share with another row, so their directory grows with about the square of
// their number. The hash refuses them once its directory would pass its cap,
// while the first rows still fit. The test sets a small cap, and a budget of
// its own stops a cap that no longer works within a few MiB.
TEST_F(DistinctBindingHashTest, DirectoryPastItsCapIsRefused)
{
    System system(db.string(), 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 1);
    const auto width = DistinctBindingHashBucket::MAX_TUPLE_SIZE;
    DistinctHashDirectoryBudget budget(4 * MIB);

    uint64_t kept = 0;
    std::string error;
    {
        DistinctBindingHash hash(width, 16, budget);
        kept = insert_until_refused(hash, error);
        // The refusal left the hash whole.
        for (uint64_t i = 0; i < kept; i++) {
            EXPECT_TRUE(hash.is_in(tuple_of(width, i))) << i;
        }
        EXPECT_EQ(budget.in_use(), 256 * KIB);
    }
    EXPECT_NE(
        error.find("DISTINCT over too many rows of 509 values: telling them apart needs a hash "
                   "directory of more than 65536 entries, the 256 KiB the distinct hash may take"),
        std::string::npos
    ) << error;
    EXPECT_GT(kept, 100u);
    EXPECT_EQ(budget.in_use(), 0u);
}

// All the hashes of the process charge one budget for their directories, so
// what one holds is not there for another. A refusal leaves each hash
// charged with just the directory it holds, a hash gives it all back when it
// is destroyed, and the same rows then fit again.
TEST_F(DistinctBindingHashTest, DirectoriesShareOneBudget)
{
    System system(db.string(), 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 1);
    const auto width = DistinctBindingHashBucket::MAX_TUPLE_SIZE;
    // A directory doubling from 2^12 entries to 2^13 holds 16 KiB and 32 KiB
    // at once; from 2^13 to 2^14 it would hold 96 KiB. The cap of 2^20
    // entries, 4 MiB, is out of the budget's reach and stops the test early
    // if the budget no longer refuses anything.
    DistinctHashDirectoryBudget budget(64 * KIB);
    const uint_fast8_t max_depth = 20;

    uint64_t alone = 0;
    std::string error;
    std::string second_error;
    {
        DistinctBindingHash first(width, max_depth, budget);
        alone = insert_until_refused(first, error);
        EXPECT_EQ(budget.in_use(), 32 * KIB);

        // With the first one's 32 KiB held, the second stops at 16 KiB.
        DistinctBindingHash second(width, max_depth, budget);
        const uint64_t shared = insert_until_refused(second, second_error);
        EXPECT_LE(shared, alone);
        EXPECT_EQ(budget.in_use(), 48 * KIB);
    }
    EXPECT_NE(
        error.find("DISTINCT over too many rows of 509 values: growing its hash directory to 64 KiB "
                   "would take the directories of all running DISTINCTs past the 64 KiB they may "
                   "hold together"),
        std::string::npos
    ) << error;
    EXPECT_NE(second_error.find("growing its hash directory to 32 KiB"), std::string::npos) << second_error;
    EXPECT_GT(alone, 50u);
    EXPECT_EQ(budget.in_use(), 0u);

    {
        DistinctBindingHash again(width, max_depth, budget);
        for (uint64_t i = 0; i < alone; i++) {
            EXPECT_FALSE(again.is_in_or_insert(tuple_of(width, i))) << i;
        }
        EXPECT_EQ(budget.in_use(), 32 * KIB);
    }
    EXPECT_EQ(budget.in_use(), 0u);
}

// A GROUP BY resets the hash of a DISTINCT aggregate at each group: the rows
// of the past group are gone, and the directory they grew goes back to the
// budget instead of being walked at every later group.
TEST_F(DistinctBindingHashTest, ResetGivesTheDirectoryBack)
{
    System system(db.string(), 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 1);
    const auto width = DistinctBindingHashBucket::MAX_TUPLE_SIZE;
    DistinctHashDirectoryBudget budget(16 * MIB);
    DistinctBindingHash hash(width, DistinctBindingHash::MAX_GLOBAL_DEPTH, budget);

    for (int round = 0; round < 2; round++) {
        for (uint64_t i = 0; i < 300; i++) {
            EXPECT_FALSE(hash.is_in_or_insert(tuple_of(width, i))) << round << " " << i;
        }
        for (uint64_t i = 0; i < 300; i++) {
            EXPECT_TRUE(hash.is_in(tuple_of(width, i))) << round << " " << i;
        }
        EXPECT_GT(budget.in_use(), FIRST_DIRECTORY);
        hash.reset();
        EXPECT_EQ(budget.in_use(), FIRST_DIRECTORY);
        for (uint64_t i = 0; i < 300; i++) {
            EXPECT_FALSE(hash.is_in(tuple_of(width, i))) << round << " " << i;
        }
    }

    // A reset the query's timeout or cancel stops changes nothing.
    EXPECT_FALSE(hash.is_in_or_insert(tuple_of(width, 0)));
    auto& interruption = get_query_ctx().thread_info.interruption_requested;
    interruption = true;
    EXPECT_THROW(hash.reset(), InterruptedException);
    interruption = false;
    EXPECT_TRUE(hash.is_in(tuple_of(width, 0)));
}

// Each split of a full bucket can double the directory, and one row can need
// many splits; the query's timeout or cancel stops them.
TEST_F(DistinctBindingHashTest, SplitsStopWhenTheQueryIsInterrupted)
{
    System system(db.string(), 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 1);
    const auto width = DistinctBindingHashBucket::MAX_TUPLE_SIZE;
    DistinctBindingHash hash(width);

    // Rows land in empty buckets until one finds its bucket full, and the 256
    // buckets the hash starts with hold one such row each: the 257th row at
    // the latest needs a split.
    auto& interruption = get_query_ctx().thread_info.interruption_requested;
    interruption = true;
    EXPECT_THROW(
        {
            for (uint64_t i = 0; i < 1000; i++) {
                hash.is_in_or_insert(tuple_of(width, i));
            }
        },
        InterruptedException
    );
    interruption = false;
}
