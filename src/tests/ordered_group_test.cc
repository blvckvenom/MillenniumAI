#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <set>

#include "query/exceptions.h"
#include "query/var_id.h"
#include "storage/ordered_group/ordered_group.h"
#include "system/system.h"

namespace fs = std::filesystem;

namespace {

constexpr uint64_t MIB = 1024 * 1024;

// The group takes its temporary files from the buffer manager that a System
// sets up, so each test builds one in its own database folder.
class OrderedGroupTest : public ::testing::Test {
protected:
    const fs::path db = fs::temp_directory_path() / "mdb_ordered_group_test";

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

std::set<VarId> vars(uint64_t count)
{
    std::set<VarId> result;
    for (uint64_t i = 0; i < count; i++) {
        result.insert(VarId(i));
    }
    return result;
}

} // namespace

TEST(OrderedGroupLayout, WidestRowFillsOnePage)
{
    EXPECT_LE(sizeof(uint64_t) + OrderedGroupPage::MAX_TUPLE_SIZE * sizeof(ObjectId), PPage::SIZE);
    EXPECT_GT(sizeof(uint64_t) + (OrderedGroupPage::MAX_TUPLE_SIZE + 1) * sizeof(ObjectId), PPage::SIZE);
}

TEST_F(OrderedGroupTest, RowWiderThanAPageIsRefused)
{
    System system(db.string(), 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 1);
    const auto widest = OrderedGroupPage::MAX_TUPLE_SIZE;
    // The grouping variables and the variables kept besides, each counted once.
    EXPECT_NO_THROW((void) OrderedGroup(vars(1), vars(widest)));
    EXPECT_THROW((void) OrderedGroup(vars(1), vars(widest + 1)), NotSupportedException);
    EXPECT_THROW((void) OrderedGroup(vars(widest + 1), vars(1)), NotSupportedException);
}
