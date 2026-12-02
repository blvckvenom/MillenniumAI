// Standalone dumper for projection B+Tree .leaf files.
//
// Reads a .leaf file page-by-page through BPT::LeafRecordCursor and prints
// each decoded record to stdout as N space-separated decimal uint64 fields,
// one record per line.
//
// The optional third argument names the page encoding: bitset (v1),
// delta (v2) or sniff. Without it the tool sniffs byte 0 of each page, as it
// always did, so existing callers keep working; that guess is ambiguous for
// v1 files whose pages hold 2, 258, 514, ... records (see the cursor header),
// so callers that know the format should pass it.
//
// The output is deterministic across encodings and record widths, which
// makes it the canonical "record sequence" that
// scripts/test_projection_leaffmt.sh diffs across BITSET vs DELTA_VARINT
// runs of the same projection index.
//
// Usage:  mdb_leaf_dump <path-to-.leaf> <record-width-N> [bitset|delta|sniff]
// Exit:   0 on success, 1 on usage/decode error.

#include <cstdlib>
#include <iostream>
#include <string>

#include "storage/index/bplus_tree/leaf_record_cursor.h"

namespace {

template <std::size_t N>
int dump_file(const std::string& path, BPT::LeafEncoding enc)
{
    try {
        BPT::LeafRecordCursor<N> cursor(path, enc);
        Record<N> r;
        while (cursor.next(r)) {
            for (std::size_t j = 0; j < N; ++j) {
                if (j) std::cout << ' ';
                std::cout << r[j];
            }
            std::cout << '\n';
        }
    } catch (const std::exception& e) {
        std::cerr << "mdb_leaf_dump: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

}  // namespace


int main(int argc, char* argv[])
{
    if (argc != 3 && argc != 4) {
        std::cerr << "Usage: " << argv[0] << " <path-to-.leaf> <record-width-N> [bitset|delta|sniff]\n"
                  << "  record-width-N: 1, 2, or 3\n"
                  << "  encoding: bitset (v1), delta (v2) or sniff (default; guesses from byte 0)\n";
        return 1;
    }
    const std::string path = argv[1];
    const int         n    = std::atoi(argv[2]);
    BPT::LeafEncoding enc  = BPT::LeafEncoding::SNIFF;
    if (argc == 4) {
        const std::string e = argv[3];
        if      (e == "bitset") enc = BPT::LeafEncoding::BITSET;
        else if (e == "delta")  enc = BPT::LeafEncoding::DELTA_VARINT;
        else if (e == "sniff")  enc = BPT::LeafEncoding::SNIFF;
        else {
            std::cerr << "mdb_leaf_dump: unknown encoding '" << e
                      << "' (must be bitset, delta or sniff)\n";
            return 1;
        }
    }

    switch (n) {
        case 1: return dump_file<1>(path, enc);
        case 2: return dump_file<2>(path, enc);
        case 3: return dump_file<3>(path, enc);
        default:
            std::cerr << "mdb_leaf_dump: unsupported record width "
                      << n << " (must be 1, 2, or 3)\n";
            return 1;
    }
}
