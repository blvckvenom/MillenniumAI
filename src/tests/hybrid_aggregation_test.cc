#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <set>

#include "query/exceptions.h"
#include "query/executor/binding_iter/aggregation/hybrid_aggregation.h"
#include "query/executor/binding_iter/aggregation/sparql/agg_avg.h"
#include "query/executor/binding_iter/empty_binding_iter.h"
#include "query/var_id.h"
#include "system/system.h"

namespace fs = std::filesystem;

namespace {

constexpr uint64_t MIB = 1024 * 1024;

// The aggregation spills to an ordered group that takes its temporary files
// from the buffer manager a System sets up, so each test builds one in its own
// database folder.
class HybridAggregationTest : public ::testing::Test {
protected:
    const fs::path db = fs::temp_directory_path() / "mdb_hybrid_aggregation_test";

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

// count AVG aggregations, the ones with the widest state, over no expression:
// building the aggregation evaluates none of them.
std::map<VarId, std::unique_ptr<Agg>> averages(uint64_t count)
{
    std::map<VarId, std::unique_ptr<Agg>> result;
    for (uint64_t i = 0; i < count; i++) {
        result.emplace(VarId(i), std::make_unique<SPARQL::AggAvg>(VarId(i), nullptr));
    }
    return result;
}

void build(uint64_t count)
{
    HybridAggregation aggregation(std::make_unique<EmptyBindingIter>(), averages(count), {}, {});
}

} // namespace

TEST_F(HybridAggregationTest, StatesWiderThanTheBufferAreRefused)
{
    System system(db.string(), 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 1);
    const auto state = SPARQL::AggAvg(VarId(0), nullptr).get_uagg()->get_offset();
    const auto fitting = HybridAggregation::BUFFER_SIZE / state;
    EXPECT_NO_THROW(build(fitting));
    EXPECT_THROW(build(fitting + 1), NotSupportedException);
}
