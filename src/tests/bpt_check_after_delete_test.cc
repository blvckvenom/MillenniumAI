// Regression gate for BPlusTree<N>::check() on a tree with a leaf that
// delete_record() emptied.
//
// THE DEFECT
//
// delete_record() shifts the records that follow the deleted one inside its
// leaf and never merges or unlinks the leaf, so a leaf whose records are all
// deleted stays in the chain with value_count 0. Every lookup and range scan
// steps over such a leaf (BptIter::next moves to the next leaf when the
// current one has no record left), so the tree keeps answering correctly.
// check(), however, read "the last record" of a left child as
// set_record(value_count - 1, ...): on an empty leaf that position is
// UINT32_MAX, the read lands far outside the page and the process dies with
// SIGSEGV. The leaf's own check() also reported an empty leaf as an error.
//
// It surfaced through the embedding write-back: rewriting a node property
// with new values deletes every old (key, old_value, node) record of
// key_value_node and inserts the new ones at the right end, which empties the
// leaves that held the old values. The second gnn_predict with the same
// writeProperty crashed the server inside the check that licenses
// nodesWritten.
//
// This file builds without ENABLE_GNN, like bpt_dir_split_separator_test, so
// a default build exercises the defect.
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <unistd.h>

#include "query/query_context.h"
#include "storage/index/bplus_tree/bplus_tree.h"
#include "storage/index/record.h"
#include "storage/page/page.h"
#include "system/buffer_manager.h"
#include "system/file_manager.h"
#include "system/system.h"

namespace fs = std::filesystem;

namespace {

int failures = 0;

void check(bool ok, const std::string& what, const std::string& detail = "") {
    std::cout << (ok ? "  ok   " : "  FAIL ") << what << std::endl;
    if (!ok) {
        if (!detail.empty()) std::cout << "         " << detail << std::endl;
        ++failures;
    }
}

// One zeroed page, the state of a brand-new index as
// ProjectionStorage::ensure_node_property_indexes() creates it.
void write_empty_bpt_page(const fs::path& path) {
    std::vector<char> zeroed(Page::SIZE, 0);
    std::ofstream out(path, std::ios::out | std::ios::binary);
    out.write(zeroed.data(), static_cast<std::streamsize>(zeroed.size()));
}

}  // namespace

int main() {
    const fs::path db = fs::temp_directory_path()
                      / ("mdb_bpt_check_delete_" + std::to_string(static_cast<long>(::getpid())));
    fs::remove_all(db);
    fs::create_directories(db);

    const std::string index_name = "key_value_node_regress";

    // Enough records for several leaves and more than one directory page,
    // in the shape of key_value_node: (key_oid, tensor_oid, node_oid), with
    // tensor ids ascending like blob offsets and incompressible so a leaf
    // holds its nominal share.
    constexpr uint64_t NUM_RECORDS = 60000;
    constexpr uint64_t KEY_OID     = 0xF0000000000007D0ull;

    std::vector<Record<3>> records;
    records.reserve(NUM_RECORDS);
    for (uint64_t i = 0; i < NUM_RECORDS; ++i) {
        uint64_t z = (i + 1) * 0x9E3779B97F4A7C15ull;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z =  z ^ (z >> 31);
        Record<3> r;
        r[0] = KEY_OID;
        r[1] = 0xB100000000000000ull | (i * 0x0000000000010001ull);
        r[2] = 0xD400000000000000ull | (z & 0x00FFFFFFFFFFFFFFull);
        records.push_back(r);
    }

    // Delete the first third: every record of the leaves that hold the lowest
    // tensor ids, which is what a property rewrite does to the old values.
    const uint64_t NUM_DELETED = NUM_RECORDS / 3;

    uint64_t refused        = 0;
    uint64_t not_deleted    = 0;
    uint64_t still_found    = 0;   // a deleted record answered a probe
    uint64_t lost           = 0;   // a kept record no probe reaches
    uint64_t scanned        = 0;   // records a full range scan returns
    bool     sane_before    = false;
    bool     sane_after     = false;
    std::string report_after;

    std::cout << "B+Tree check() over a leaf emptied by deletes" << std::endl;

    try {
        {
            System system(db.string(),
                          8ull * 1024 * 1024,
                          8ull * 1024 * 1024,
                          64ull * 1024 * 1024,
                          8ull * 1024 * 1024,
                          8ull * 1024 * 1024,
                          8ull * 1024 * 1024,
                          1);

            write_empty_bpt_page(db / (index_name + ".leaf"));
            write_empty_bpt_page(db / (index_name + ".dir"));

            {
                auto version_scope = buffer_manager.init_version_editable();
                get_query_ctx().prepare(*version_scope, std::chrono::seconds(600));

                BPlusTree<3> tree(index_name);
                for (const auto& r : records) {
                    if (!tree.insert(r)) ++refused;
                }
                {
                    std::ostringstream report;
                    sane_before = tree.check(report);
                }

                for (uint64_t i = 0; i < NUM_DELETED; ++i) {
                    if (!tree.delete_record(records[i])) ++not_deleted;
                }

                // The invariant check must survive the emptied leaves ...
                {
                    std::ostringstream report;
                    sane_after   = tree.check(report);
                    report_after = report.str();
                }

                // ... and the tree must still answer as before for what is
                // left: a point probe per record, and one scan of the key.
                bool interrupted = false;
                for (uint64_t i = 0; i < NUM_RECORDS; ++i) {
                    const Record<3>& r = records[i];
                    const Record<3> lo = { r[0], r[1], 0 };
                    const Record<3> hi = { r[0], r[1], UINT64_MAX };
                    auto iter = tree.get_range(&interrupted, lo, hi);
                    const Record<3>* found = iter.next();
                    if (i < NUM_DELETED) {
                        if (found != nullptr && *found == r) ++still_found;
                    } else {
                        if (found == nullptr || *found != r) ++lost;
                    }
                }
                {
                    const Record<3> lo = { KEY_OID, 0, 0 };
                    const Record<3> hi = { KEY_OID, UINT64_MAX, UINT64_MAX };
                    auto iter = tree.get_range(&interrupted, lo, hi);
                    while (iter.next() != nullptr) ++scanned;
                }

                version_scope->commited = true;
            }
        }
        QueryContext::set_query_ctx(nullptr);

        const uint64_t leaf_pages = fs::file_size(db / (index_name + ".leaf")) / Page::SIZE;
        // Vacuity guard: the deleted third must span whole leaves, or no leaf
        // was emptied and the check below proves nothing.
        check(leaf_pages >= 6,
              "the deleted records spanned several whole leaves",
              "only " + std::to_string(leaf_pages) + " leaf pages -- raise NUM_RECORDS");
        check(refused == 0, "no unique ascending record was refused");
        check(sane_before, "check() passes before the deletes");
        check(not_deleted == 0, "every record asked for was deleted");
        check(sane_after,
              "check() passes with leaves emptied by the deletes",
              report_after);
        check(still_found == 0,
              "no deleted record answers a probe",
              std::to_string(still_found) + " deleted records are still returned");
        check(lost == 0,
              "every kept record is still findable",
              std::to_string(lost) + " kept records are unreachable");
        check(scanned == NUM_RECORDS - NUM_DELETED,
              "a range scan over the key returns exactly the kept records",
              "scan returned " + std::to_string(scanned) + ", expected "
                  + std::to_string(NUM_RECORDS - NUM_DELETED));
    } catch (const std::exception& e) {
        std::cout << "  FAIL uncaught exception: " << e.what() << std::endl;
        ++failures;
    }

    fs::remove_all(db);

    if (failures == 0) {
        std::cout << "PASS: check() accepts leaves emptied by deletes and the tree still "
                     "answers for the kept records" << std::endl;
        return 0;
    }
    std::cout << "FAIL: " << failures << " check(s) failed" << std::endl;
    return 1;
}
