#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <vector>

#include "graph_models/object_id.h"
#include "query/exceptions.h"
#include "storage/index/lists/list_offset.h"
#include "storage/index/lists/tmp_lists.h"
#include "system/system.h"

namespace fs = std::filesystem;

namespace {

constexpr uint64_t MIB = 1024 * 1024;

// The temporary lists use the buffer manager that a System sets up, so each
// test builds one in its own database folder.
class TmpListsTest : public ::testing::Test {
protected:
    const fs::path db = fs::temp_directory_path() / "mdb_tmp_lists_test";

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

} // namespace

TEST_F(TmpListsTest, ListsReadBackWhole)
{
    System system(db.string(), 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 1);
    TmpLists lists;

    // 1000 values take more than one page, so the list is read across a page end.
    std::vector<ObjectId> wide;
    for (uint64_t i = 1; i <= 1000; i++) {
        wide.emplace_back(i);
    }
    const uint64_t empty_at = lists.insert({});
    const uint64_t wide_at = lists.insert(wide);

    std::vector<ObjectId> out;
    lists.get(out, empty_at);
    EXPECT_TRUE(out.empty());
    lists.get(out, wide_at);
    ASSERT_EQ(out.size(), wide.size());
    for (size_t i = 0; i < wide.size(); i++) {
        EXPECT_EQ(out[i].id, wide[i].id);
    }
}

TEST_F(TmpListsTest, ForgedOffsetIsRefused)
{
    System system(db.string(), 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 1);
    TmpLists lists;
    lists.insert({ ObjectId(1), ObjectId(2) });

    std::vector<ObjectId> out;
    EXPECT_THROW(lists.get(out, 1000), LogicException);
    // Only four bytes are left after this offset, fewer than a size takes.
    EXPECT_THROW(lists.get(out, 20), LogicException);
    EXPECT_TRUE(out.empty());
}

TEST_F(TmpListsTest, ForgedSizeIsRefused)
{
    System system(db.string(), 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 1);
    TmpLists lists;
    // The first element, read at offset 8, is taken for a size, and this one is huge.
    lists.insert({ ObjectId(0x7FFF'FFFF'FFFF'FFFFUL), ObjectId(1), ObjectId(2) });

    std::vector<ObjectId> out;
    EXPECT_THROW(lists.get(out, 8), LogicException);
    EXPECT_TRUE(out.empty());
}

TEST_F(TmpListsTest, SingleElementListReadsBack)
{
    System system(db.string(), 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 1);
    TmpLists lists;
    const uint64_t one_at = lists.insert({ ObjectId(42) });
    const uint64_t pair_at = lists.insert({ ObjectId(7), ObjectId(8) });

    std::vector<ObjectId> one;
    lists.get(one, one_at);
    ASSERT_EQ(one.size(), 1u);
    EXPECT_EQ(one[0].id, 42u);

    // The list after it starts right where the single element ends.
    std::vector<ObjectId> pair;
    lists.get(pair, pair_at);
    ASSERT_EQ(pair.size(), 2u);
    EXPECT_EQ(pair[0].id, 7u);
    EXPECT_EQ(pair[1].id, 8u);
}

// A list ends at its offset plus 8 bytes of size plus 8 bytes per element, and
// the end may not lie beyond LIST_OFFSET_MASK.
TEST(TmpListFits, EndAtLargestOffsetIsAccepted)
{
    EXPECT_TRUE(tmp_list_fits(LIST_OFFSET_MASK - 8, 0));
    EXPECT_TRUE(tmp_list_fits(LIST_OFFSET_MASK - 8 - 3 * 8, 3));
}

TEST(TmpListFits, OneByteMoreIsRefused)
{
    EXPECT_FALSE(tmp_list_fits(LIST_OFFSET_MASK - 7, 0));
    EXPECT_FALSE(tmp_list_fits(LIST_OFFSET_MASK - 7 - 3 * 8, 3));
}

TEST(TmpListFits, LargestSizeAtOffsetZeroIsAccepted)
{
    // The largest size that fits from offset zero, and one element more, which does not.
    constexpr uint64_t largest_size = (LIST_OFFSET_MASK - 8) / 8;
    EXPECT_TRUE(tmp_list_fits(0, largest_size));
    EXPECT_FALSE(tmp_list_fits(0, largest_size + 1));
}

TEST(TmpListFits, OffsetsAndSizesBeyondTheBitsAreRefused)
{
    EXPECT_FALSE(tmp_list_fits(LIST_OFFSET_MASK, 0));
    EXPECT_FALSE(tmp_list_fits(LIST_OFFSET_MASK + 1, 0));
    EXPECT_FALSE(tmp_list_fits(0, UINT64_MAX));
}
