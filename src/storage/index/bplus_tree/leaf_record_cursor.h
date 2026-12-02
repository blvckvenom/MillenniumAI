#pragma once

// Streams the records of a projection or base-graph B+Tree .leaf file
// without a BufferManager, in file order.
//
// Two record-stream encodings are supported and the caller names which one
// the file uses (LeafEncoding), the same way the B+Tree reader learns it
// from the projection catalog:
//   BITSET        legacy redundant-byte-bitset v1 page, decoded inline;
//   DELTA_VARINT  delta + LEB128-varint v2 page, decoded by BPTLeafV2<N>
//                 in read mode, whose header check rejects anything else.
//
// A third mode, SNIFF, guesses per page from byte 0 (0x02 means v2) and
// exists only for mdb_leaf_dump, whose callers do not pass a format. The
// guess is not exact: a v1 page has no format byte, its byte 0 is the low
// byte of value_count, so any v1 page holding 2, 258, 514, ... records
// looks like a v2 page. On the papers100M to_from_edge index 882 of the
// 2,807,260 pages start with 0x02 and page 1481 (514 records) is the first
// that SNIFF decodes wrongly. Tools that know the format must say so.
//
// A third encoding exists and is NOT a record stream: a v3 CSR_HYBRID leaf
// stores an offset table, a src table and a delta-varint dst stream, and
// carries format_version = 3 at byte 0 (see bpt_leaf_csr_format.h, header
// layout). Decoding one as v1 would read its header bytes 0..3 as a
// value_count and fabricate records, so the cursor detects it positively and
// refuses.
//
// The v1 layout, mirrored from BPTLeafV1<N>::set_record():
//   bytes 0..3    value_count (uint32 LE)
//   bytes 4..7    next_leaf   (uint32 LE)
//   bytes 8..8+N  bitset[N]: bit i*8+b marks byte i of the N*8-byte record
//                 as redundant (constant across the page, stored once)
//   next redundant_count bytes   the redundant byte values, in order
//   remaining bytes              records[value_count], each holding only
//                                the non-redundant byte positions
//
// Callers that need a pull interface (a merge over two files) use next();
// mdb_leaf_dump is the same loop printing each record.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "storage/index/bplus_tree/bplus_tree_leaf_v2.h"
#include "storage/index/record.h"
#include "storage/page/page.h"

namespace BPT {

enum class LeafEncoding : uint8_t {
    BITSET,        ///< v1 pages only; never inspects byte 0
    DELTA_VARINT,  ///< v2 pages only; BPTLeafV2's header check is the guard
    SNIFF,         ///< guess per page from byte 0; ambiguous, see the file comment
};

inline const char* leaf_encoding_name(LeafEncoding e) noexcept {
    switch (e) {
        case LeafEncoding::BITSET:       return "bitset";
        case LeafEncoding::DELTA_VARINT: return "delta_varint";
        case LeafEncoding::SNIFF:        return "sniff";
    }
    return "?";
}

template <std::size_t N>
void decode_v1_page(const unsigned char* p, std::vector<Record<N>>& out) {
    uint32_t value_count = 0;
    std::memcpy(&value_count, p, sizeof(uint32_t));

    const unsigned char* bitset_bytes = p + 2 * sizeof(uint32_t);

    bool     is_redundant[N * sizeof(uint64_t)] = {};
    uint32_t redundant_count = 0;
    for (std::size_t i = 0; i < N; ++i) {
        for (int bit = 0; bit < 8; ++bit) {
            const std::size_t pos = i * 8 + bit;
            const bool        b   = ((bitset_bytes[i] >> bit) & 1u) != 0;
            is_redundant[pos] = b;
            if (b) ++redundant_count;
        }
    }

    const unsigned char* redundant_bytes = bitset_bytes + N;
    const unsigned char* records         = redundant_bytes + redundant_count;
    const std::size_t    rec_bytes       = N * sizeof(uint64_t) - redundant_count;

    for (uint32_t r = 0; r < value_count; ++r) {
        unsigned char        buf[N * sizeof(uint64_t)];
        const unsigned char* current       = records + r * rec_bytes;
        std::size_t          redundant_pos = 0;
        std::size_t          unique_pos    = 0;
        for (std::size_t i = 0; i < N * sizeof(uint64_t); ++i) {
            buf[i] = is_redundant[i] ? redundant_bytes[redundant_pos++]
                                     : current[unique_pos++];
        }
        Record<N> rec;
        std::memcpy(rec.data(), buf, sizeof(buf));
        out.push_back(rec);
    }
}

template <std::size_t N>
void decode_v2_page(const char* p, std::vector<Record<N>>& out) {
    // The ReadTag constructor validates the 16-byte header and throws on
    // corruption, which the cursor turns into a runtime_error with the page
    // index attached.
    BPTLeafV2<N>   leaf(p, typename BPTLeafV2<N>::ReadTag{});
    const uint32_t vc = leaf.get_value_count();
    for (uint32_t i = 0; i < vc; ++i) {
        out.push_back(leaf.get_record(i));
    }
}

template <std::size_t N>
class LeafRecordCursor {
public:
    LeafRecordCursor(const std::string& path, LeafEncoding encoding)
        : path_(path), encoding_(encoding), in_(path, std::ios::binary), page_(Page::SIZE) {
        if (!in_) {
            throw std::runtime_error("LeafRecordCursor: cannot open " + path);
        }
    }

    // Returns false once every record of every page has been yielded.
    bool next(Record<N>& out) {
        while (pos_ >= decoded_.size()) {
            if (!load_next_page_()) return false;
        }
        out = decoded_[pos_++];
        return true;
    }

    std::size_t pages_read() const noexcept { return page_idx_; }

private:
    bool load_next_page_() {
        decoded_.clear();
        pos_ = 0;
        if (!in_.read(page_.data(), Page::SIZE)) {
            if (in_.gcount() != 0) {
                throw std::runtime_error(
                    "LeafRecordCursor: " + path_ + " has a trailing "
                    + std::to_string(in_.gcount()) + "-byte partial page");
            }
            return false;
        }
        try {
            switch (encoding_) {
                case LeafEncoding::BITSET:
                    decode_v1_page<N>(
                        reinterpret_cast<const unsigned char*>(page_.data()), decoded_);
                    break;
                case LeafEncoding::DELTA_VARINT:
                    decode_v2_page<N>(page_.data(), decoded_);
                    break;
                case LeafEncoding::SNIFF:
                    sniff_and_decode_();
                    break;
            }
        } catch (const std::exception& e) {
            throw std::runtime_error(
                "LeafRecordCursor: decode error on page " + std::to_string(page_idx_)
                + " of " + path_ + " (" + leaf_encoding_name(encoding_) + "): " + e.what());
        }
        ++page_idx_;
        return true;
    }

    // SNIFF only. A v3 CSR_HYBRID page carries format_version=3,
    // record_width=N, flags with bits 2..7 clear and reserved=0 in both the
    // chain-head and the continuation header; it is refused positively
    // because decoding it as v1 would fabricate records. A v1 page whose
    // value_count is 3 has bytes 1..3 equal to 0, so the record_width check
    // keeps this from misfiring on a three-record BITSET leaf. In the explicit
    // modes the caller has already named the format from the catalog and no
    // guess is made.
    void sniff_and_decode_() {
        const unsigned char* b = reinterpret_cast<const unsigned char*>(page_.data());
        if (b[0] == 3 && b[1] == N && (b[2] & 0xFC) == 0 && b[3] == 0) {
            throw std::runtime_error(
                "page looks like a v3 CSR_HYBRID leaf, which is not a record stream;"
                " rebuild the projection with graphStorage: 'BTREE' to read it");
        }
        if (b[0] == 0x02) {
            decode_v2_page<N>(page_.data(), decoded_);
        } else {
            decode_v1_page<N>(b, decoded_);
        }
    }

    std::string            path_;
    LeafEncoding           encoding_;
    std::ifstream          in_;
    std::vector<char>      page_;
    std::vector<Record<N>> decoded_;
    std::size_t            pos_      = 0;
    std::size_t            page_idx_ = 0;
};

}  // namespace BPT
