// A buffer that sorts its spills before writing them: every spill file holds
// ascending records, the flag says so, the multiset is intact, clear() and the
// destructor wait for the worker, and the switch off keeps unsorted spills.
// Ablation::flag is memoised per process, so the off case runs as a separate
// CTest entry filtered on its own suite name.
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "graph_models/gql/projection/spill_codec.h"
#include "graph_models/gql/projection/streaming_record_buffer.h"

namespace fs = std::filesystem;

namespace {

using Rec3 = Record<3>;

std::vector<Rec3> read_spill(const std::string& path, size_t count) {
    std::vector<Rec3> v(count);
    GQL::SpillReader r(path);
    size_t got = 0;
    auto* dst = reinterpret_cast<uint8_t*>(v.data());
    const size_t want = count * sizeof(Rec3);
    while (got < want && !r.eof()) {
        const size_t n = r.read(dst + got, want - got);
        if (n == 0) break;
        got += n;
    }
    v.resize(got / sizeof(Rec3));
    return v;
}

struct SortedSpillEnv : ::testing::Test {
    void SetUp() override { setenv("MDB_PROJECTION_SORTED_SPILL", "1", 1); }
};

TEST_F(SortedSpillEnv, EverySpillIsSortedAndFlagged) {
    const std::string tmp = (fs::temp_directory_path() / "mdb_sorted_spill_a").string();
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    // 4 KB threshold: 170 records per spill, many spills.
    GQL::StreamingRecordBuffer<3> buf(tmp + "/s", 4096);
    std::mt19937_64 rng(11);
    std::vector<Rec3> all;
    for (int i = 0; i < 5000; ++i) {
        Rec3 r{rng() % 1000, rng() % 1000, rng()};
        all.push_back(r);
        buf.push_back(r);
    }
    buf.finalize();
    ASSERT_GT(buf.get_spill_paths().size(), 10u);
    std::vector<Rec3> back;
    for (size_t i = 0; i < buf.get_spill_paths().size(); ++i) {
        EXPECT_TRUE(buf.spill_is_sorted(i));
        auto v = read_spill(buf.get_spill_paths()[i], buf.get_spill_counts()[i]);
        EXPECT_EQ(v.size(), buf.get_spill_counts()[i]);
        EXPECT_TRUE(std::is_sorted(v.begin(), v.end())) << "spill " << i;
        back.insert(back.end(), v.begin(), v.end());
    }
    std::sort(all.begin(), all.end());
    std::sort(back.begin(), back.end());
    EXPECT_EQ(all, back);
    fs::remove_all(tmp);
}

TEST_F(SortedSpillEnv, IterationStillReturnsEveryRecord) {
    const std::string tmp = (fs::temp_directory_path() / "mdb_sorted_spill_it").string();
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    GQL::StreamingRecordBuffer<3> buf(tmp + "/s", 4096);
    for (uint64_t i = 0; i < 3000; ++i) buf.push_back({3000 - i, i, 1});
    buf.begin_iteration();
    size_t n = 0;
    while (buf.has_next()) { (void) buf.next(); ++n; }
    EXPECT_EQ(n, 3000u);
    EXPECT_EQ(buf.size(), 3000u);
    fs::remove_all(tmp);
}

TEST_F(SortedSpillEnv, ClearAndDestructorWaitForTheWorker) {
    const std::string tmp = (fs::temp_directory_path() / "mdb_sorted_spill_b").string();
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    {
        GQL::StreamingRecordBuffer<3> buf(tmp + "/s", 4096);
        for (uint64_t i = 0; i < 20000; ++i) buf.push_back({20000 - i, i, 0});
        buf.clear();                          // must not race the worker
        EXPECT_EQ(buf.get_spill_paths().size(), 0u);
        for (uint64_t i = 0; i < 2000; ++i) buf.push_back({i, i, 0});
        buf.finalize();
        EXPECT_GT(buf.get_spill_paths().size(), 0u);
    }                                         // destructor joins and removes files
    size_t left = 0;
    for (const auto& e : fs::directory_iterator(tmp)) { (void) e; ++left; }
    EXPECT_EQ(left, 0u);
    fs::remove_all(tmp);
}

TEST(SortedSpillOff, SwitchOffKeepsUnsortedSpills) {
    setenv("MDB_PROJECTION_SORTED_SPILL", "0", 1);
    const std::string tmp = (fs::temp_directory_path() / "mdb_sorted_spill_c").string();
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    GQL::StreamingRecordBuffer<3> buf(tmp + "/s", 4096);
    for (uint64_t i = 0; i < 2000; ++i) buf.push_back({2000 - i, i, 0});   // descending
    buf.finalize();
    ASSERT_GT(buf.get_spill_paths().size(), 0u);
    EXPECT_FALSE(buf.spill_is_sorted(0));
    auto v = read_spill(buf.get_spill_paths()[0], buf.get_spill_counts()[0]);
    EXPECT_FALSE(std::is_sorted(v.begin(), v.end()));
    fs::remove_all(tmp);
}

}  // namespace
