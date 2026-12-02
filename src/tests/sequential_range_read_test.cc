// sequential_range_read_test.cc
//
// Unit tests for the sequential file-range reader that copies a whole sidecar
// section (the symmetric slice's ROW_PTR and COL_IDX) without faulting it in
// through the MADV_RANDOM mapping. The contract under test is byte identity:
// whatever the alignment of the range, the block size or the number of
// buffers, the bytes handed out are exactly the bytes of the file.

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include <unistd.h>

#include <gtest/gtest.h>

#include "gnn/projection/sequential_range_read.h"

namespace mdb::gnn {
namespace {

class SequentialRangeReadTest : public ::testing::Test {
protected:
    void SetUp() override {
        // The working directory (the build tree) rather than the temp
        // directory: tmpfs may refuse O_DIRECT, and the direct path is the one
        // production takes on the data disk.
        dir_ = std::filesystem::current_path()
             / ("seq_range_read_" + std::to_string(::getpid()) + "_"
                + ::testing::UnitTest::GetInstance()->current_test_info()->name());
        std::filesystem::create_directories(dir_);
        // An odd size so the last block is partial under every alignment.
        bytes_.resize(3 * 1024 * 1024 + 4096 * 3 + 777);
        std::mt19937_64 rng(42);
        for (auto& b : bytes_) b = static_cast<std::uint8_t>(rng());
        path_ = (dir_ / "slice.bin").string();
        std::ofstream f(path_, std::ios::binary);
        f.write(reinterpret_cast<const char*>(bytes_.data()),
                static_cast<std::streamsize>(bytes_.size()));
    }
    void TearDown() override {
        std::error_code ec;
        std::filesystem::remove_all(dir_, ec);
    }

    std::filesystem::path     dir_;
    std::string               path_;
    std::vector<std::uint8_t> bytes_;
};

// Reads [off, off+len) with `nbuf` buffers of `buf_bytes` and checks every byte.
void expect_stream_matches(const std::string& path,
                           const std::vector<std::uint8_t>& bytes,
                           std::uint64_t off, std::uint64_t len,
                           std::size_t nbuf, std::size_t buf_bytes) {
    std::vector<void*> raw(nbuf, nullptr);
    std::vector<std::uint8_t*> bufs(nbuf, nullptr);
    for (std::size_t i = 0; i < nbuf; ++i) {
        ASSERT_EQ(::posix_memalign(&raw[i], kSequentialReadAlign, buf_bytes), 0);
        bufs[i] = static_cast<std::uint8_t*>(raw[i]);
    }
    std::vector<std::uint8_t> out(len, 0xAB);
    std::vector<int> waits(nbuf, 0);
    std::string err;
    SequentialReadStats st;
    const bool ok = stream_file_range(
        path, off, len, bufs.data(), nbuf, buf_bytes,
        [&](std::size_t i) { waits[i] += 1; },
        [&](std::size_t i, const std::uint8_t* data, std::size_t n,
            std::uint64_t range_off) {
            ASSERT_GE(data, bufs[i]);
            ASSERT_LE(data + n, bufs[i] + buf_bytes);
            ASSERT_LE(range_off + n, len);
            std::memcpy(out.data() + range_off, data, n);
        },
        &st, &err);
    for (void* p : raw) std::free(p);
    ASSERT_TRUE(ok) << err;
    EXPECT_EQ(0, std::memcmp(out.data(), bytes.data() + off, len))
        << "off=" << off << " len=" << len << " buf=" << buf_bytes;
    EXPECT_GE(st.file_bytes, len);
    ::testing::Test::RecordProperty("direct", st.direct ? "yes" : "no");
    EXPECT_GE(st.reads, 1u);
}

TEST_F(SequentialRangeReadTest, UnalignedRangesMatchTheFile) {
    const std::uint64_t n = bytes_.size();
    // Offsets shaped like the slice's: header 64 + ROW_PTR 8*(N+1).
    const std::uint64_t offsets[] = {0, 64, 64 + 8 * 1001, 4096, 4095, 123457};
    for (std::uint64_t off : offsets) {
        for (std::size_t buf : {std::size_t(4096), std::size_t(8192),
                                std::size_t(1) << 20}) {
            expect_stream_matches(path_, bytes_, off, n - off, 2, buf);
            expect_stream_matches(path_, bytes_, off, 1, 1, buf);
            expect_stream_matches(path_, bytes_, off, (n - off) / 3, 3, buf);
        }
    }
}

TEST_F(SequentialRangeReadTest, BuffersCycleAndAreWaitedForBeforeReuse) {
    const std::size_t buf = 4096;
    std::vector<void*> raw(2, nullptr);
    std::uint8_t* bufs[2];
    for (int i = 0; i < 2; ++i) {
        ASSERT_EQ(::posix_memalign(&raw[i], kSequentialReadAlign, buf), 0);
        bufs[i] = static_cast<std::uint8_t*>(raw[i]);
    }
    std::vector<std::size_t> order;
    std::vector<std::size_t> waited;
    const bool ok = stream_file_range(
        path_, 0, 5 * buf, bufs, 2, buf,
        [&](std::size_t i) { waited.push_back(i); },
        [&](std::size_t i, const std::uint8_t*, std::size_t, std::uint64_t) {
            order.push_back(i);
        },
        nullptr, nullptr);
    for (void* p : raw) std::free(p);
    ASSERT_TRUE(ok);
    EXPECT_EQ(order, (std::vector<std::size_t>{0, 1, 0, 1, 0}));
    EXPECT_EQ(waited, order);  // every fill is preceded by a wait on that buffer
}

TEST_F(SequentialRangeReadTest, ReadFileRangeCopiesToAnyAlignment) {
    const std::uint64_t off = 64 + 8 * 4097;
    const std::uint64_t len = bytes_.size() - off;
    std::vector<std::uint8_t> backing(len + 3, 0);
    std::uint8_t* dst = backing.data() + 3;  // deliberately unaligned
    std::string err;
    SequentialReadStats st;
    ASSERT_TRUE(read_file_range(path_, off, len, dst, 64 * 1024, &st, &err)) << err;
    EXPECT_EQ(0, std::memcmp(dst, bytes_.data() + off, len));
}

TEST_F(SequentialRangeReadTest, RangePastEndOfFileFails) {
    std::vector<std::uint8_t> out(4096);
    std::string err;
    EXPECT_FALSE(read_file_range(path_, bytes_.size() - 10, 100, out.data(),
                                 4096, nullptr, &err));
    EXPECT_FALSE(err.empty());
}

TEST_F(SequentialRangeReadTest, MissingFileFails) {
    std::vector<std::uint8_t> out(16);
    std::string err;
    EXPECT_FALSE(read_file_range((dir_ / "absent.bin").string(), 0, 16, out.data(),
                                 4096, nullptr, &err));
    EXPECT_FALSE(err.empty());
}

TEST_F(SequentialRangeReadTest, UnalignedBuffersAreRejected) {
    void* raw = nullptr;
    ASSERT_EQ(::posix_memalign(&raw, kSequentialReadAlign, 2 * 4096), 0);
    std::uint8_t* bufs[1] = {static_cast<std::uint8_t*>(raw) + 1};
    std::string err;
    EXPECT_FALSE(stream_file_range(
        path_, 0, 16, bufs, 1, 4096, RangeBufferWait{},
        [](std::size_t, const std::uint8_t*, std::size_t, std::uint64_t) {},
        nullptr, &err));
    std::free(raw);
    EXPECT_FALSE(err.empty());
}

TEST_F(SequentialRangeReadTest, EmptyRangeSucceedsWithoutReading) {
    std::string err;
    EXPECT_TRUE(read_file_range(path_, 5, 0, nullptr, 4096, nullptr, &err));
}

}  // namespace
}  // namespace mdb::gnn
