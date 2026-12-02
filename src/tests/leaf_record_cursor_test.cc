// Pins what LeafRecordCursor does with each encoding on synthetic pages,
// including the case that broke on papers100M: a v1 page whose value_count
// is 514 starts with byte 0x02 and used to be mistaken for a v2 page.
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "storage/index/bplus_tree/leaf_record_cursor.h"

namespace {

using BPT::LeafEncoding;
using BPT::LeafRecordCursor;

class TempLeaf {
public:
    explicit TempLeaf(const std::string& tag)
        : path_((std::filesystem::temp_directory_path()
                 / ("leaf_record_cursor_test_" + tag + "_" + std::to_string(++counter_) + ".leaf")).string()) {}
    ~TempLeaf() { std::filesystem::remove(path_); }
    void write(const std::vector<char>& bytes) {
        std::ofstream out(path_, std::ios::binary | std::ios::trunc);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    }
    const std::string& path() const { return path_; }

private:
    static inline int counter_ = 0;
    std::string       path_;
};

// Builds one v1 page for N=3 with `count` records, using the bitset of the
// real papers100M page 1481 (0xfe, 0xf0, 0xfc: 17 redundant byte positions,
// 7 stored per record). Returns the page and the records it encodes.
struct V1Page {
    std::vector<char>         bytes;
    std::vector<Record<3>>    records;
};

V1Page make_v1_page(uint32_t count, uint32_t next_leaf) {
    constexpr std::size_t N = 3;
    const std::array<unsigned char, N> bitset{0xfe, 0xf0, 0xfc};
    bool is_redundant[N * 8] = {};
    std::size_t redundant_count = 0;
    for (std::size_t i = 0; i < N; ++i)
        for (int bit = 0; bit < 8; ++bit)
            if ((bitset[i] >> bit) & 1u) { is_redundant[i * 8 + bit] = true; ++redundant_count; }
    // Field 0 keeps bytes 1..7 constant, field 1 bytes 4..7, field 2 bytes 2..7.
    const uint64_t f0_hi = 0x2dfcf0fe00ULL << 16;   // arbitrary constant high bytes
    const uint64_t f1_hi = 0x0000001100000000ULL;
    const uint64_t f2_hi = 0x0000000000220000ULL;
    V1Page p;
    for (uint32_t r = 0; r < count; ++r) {
        p.records.push_back({f0_hi | (r & 0xffu), f1_hi | (r * 7u), f2_hi | (r & 0xffffu)});
    }
    p.bytes.assign(4096, 0);
    unsigned char* b = reinterpret_cast<unsigned char*>(p.bytes.data());
    std::memcpy(b, &count, 4);
    std::memcpy(b + 4, &next_leaf, 4);
    std::memcpy(b + 8, bitset.data(), N);
    unsigned char* redundant = b + 8 + N;
    unsigned char* recs      = redundant + redundant_count;
    // redundant byte values come from record 0 (they are constant by construction)
    unsigned char first[N * 8];
    std::memcpy(first, p.records[0].data(), sizeof(first));
    std::size_t k = 0;
    for (std::size_t i = 0; i < N * 8; ++i) if (is_redundant[i]) redundant[k++] = first[i];
    const std::size_t rec_bytes = N * 8 - redundant_count;
    if (8 + N + redundant_count + rec_bytes * count > 4096) throw std::logic_error("page too small for the test");
    for (uint32_t r = 0; r < count; ++r) {
        unsigned char raw[N * 8];
        std::memcpy(raw, p.records[r].data(), sizeof(raw));
        std::size_t u = 0;
        for (std::size_t i = 0; i < N * 8; ++i) if (!is_redundant[i]) recs[r * rec_bytes + u++] = raw[i];
    }
    return p;
}

std::vector<Record<3>> drain(LeafRecordCursor<3>& c) {
    std::vector<Record<3>> out;
    Record<3> r;
    while (c.next(r)) out.push_back(r);
    return out;
}

TEST(LeafRecordCursor, BitsetModeDecodesThePageThatStartsWith0x02) {
    // 514 records: value_count bytes are 02 02 00 00, the papers100M page 1481 shape.
    V1Page page = make_v1_page(514, 1482);
    ASSERT_EQ(static_cast<unsigned char>(page.bytes[0]), 0x02);
    TempLeaf f("v1_514");
    f.write(page.bytes);
    LeafRecordCursor<3> c(f.path(), LeafEncoding::BITSET);
    const auto got = drain(c);
    ASSERT_EQ(got.size(), 514u);
    EXPECT_EQ(got, page.records);
    EXPECT_EQ(c.pages_read(), 1u);
}

TEST(LeafRecordCursor, SniffModeMistakesThatSamePageForV2AndSaysSo) {
    V1Page page = make_v1_page(514, 1482);
    TempLeaf f("v1_514_sniff");
    f.write(page.bytes);
    LeafRecordCursor<3> c(f.path(), LeafEncoding::SNIFF);
    Record<3> r;
    try {
        c.next(r);
        FAIL() << "sniff accepted a v1 page whose byte 0 is 0x02";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("page 0"), std::string::npos);
        EXPECT_NE(std::string(e.what()).find("sniff"), std::string::npos);
    }
}

TEST(LeafRecordCursor, SniffModeStillDecodesAnOrdinaryV1Page) {
    // 100 records: byte 0 is 0x64, no ambiguity.
    V1Page page = make_v1_page(100, 1);
    TempLeaf f("v1_100");
    f.write(page.bytes);
    LeafRecordCursor<3> c(f.path(), LeafEncoding::SNIFF);
    EXPECT_EQ(drain(c), page.records);
}

TEST(LeafRecordCursor, DeltaVarintModeRejectsAV1Page) {
    V1Page page = make_v1_page(100, 1);
    TempLeaf f("v1_as_v2");
    f.write(page.bytes);
    LeafRecordCursor<3> c(f.path(), LeafEncoding::DELTA_VARINT);
    Record<3> r;
    EXPECT_THROW(c.next(r), std::runtime_error);
}

TEST(LeafRecordCursor, SniffModeRefusesAV3Header) {
    std::vector<char> page(4096, 0);
    page[0] = 3; page[1] = 3; page[2] = 0; page[3] = 0;
    TempLeaf f("v3");
    f.write(page);
    LeafRecordCursor<3> c(f.path(), LeafEncoding::SNIFF);
    Record<3> r;
    try {
        c.next(r);
        FAIL() << "a v3 header was decoded as records";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("CSR_HYBRID"), std::string::npos);
    }
}

TEST(LeafRecordCursor, BitsetModeDoesNotApplyTheV3GuessToA771RecordPage) {
    // value_count 771 is bytes 03 03 00 00: the v3 shape, but the caller
    // said BITSET, so it is decoded as the v1 page it is. 771 records of
    // 7 stored bytes do not fit a page, so use the smallest count with the
    // same first two bytes that does: none exists below 4096/7, hence this
    // test only checks that the guess is not consulted by decoding a
    // 3-record page (bytes 03 00 00 00) in both modes and comparing.
    V1Page page = make_v1_page(3, 1);
    TempLeaf f("v1_3");
    f.write(page.bytes);
    LeafRecordCursor<3> a(f.path(), LeafEncoding::BITSET);
    LeafRecordCursor<3> b(f.path(), LeafEncoding::SNIFF);
    EXPECT_EQ(drain(a), page.records);
    EXPECT_EQ(drain(b), page.records);
}

TEST(LeafRecordCursor, TrailingPartialPageIsAnError) {
    V1Page page = make_v1_page(10, 1);
    std::vector<char> bytes(page.bytes);                       // one full page
    bytes.insert(bytes.end(), page.bytes.begin(), page.bytes.begin() + 904);  // plus 904 bytes
    TempLeaf f("partial");
    f.write(bytes);
    LeafRecordCursor<3> c(f.path(), LeafEncoding::BITSET);
    Record<3> r;
    for (int i = 0; i < 10; ++i) ASSERT_TRUE(c.next(r));      // the full page decodes
    try {
        c.next(r);
        FAIL() << "a trailing partial page was accepted";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("904-byte partial page"), std::string::npos);
    }
}

TEST(LeafRecordCursor, MissingFileThrowsOnConstruction) {
    EXPECT_THROW(LeafRecordCursor<3>("/nonexistent/dir/x.leaf", LeafEncoding::BITSET),
                 std::runtime_error);
}

}  // namespace
