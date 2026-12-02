// A GQL query that writes must run in an editable version scope.
//
// The GQL session chose the scope by looking for "CALL", "call", "PROJECT"
// or "project" in the query text, while the lexer that runs the query
// ignores case: `Call gnn_predict(..., {writeProperty: ...})` ran in a
// read-only scope, without the write mutex, where result_version equals
// start_version and get_page_editable() edits committed frames in place.
// The first tests check the decision on the lexer's tokens; the last ones
// check that the buffer manager refuses, in Debug, a page edit from a
// read-only scope while still allowing writes outside any scope, as when
// System builds the strings hash at startup.

#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <unistd.h>

#include <gtest/gtest.h>

#include "query/parser/gql_query_writes.h"
#include "query/query_context.h"
#include "storage/index/bplus_tree/bplus_tree.h"
#include "storage/index/record.h"
#include "storage/page/page.h"
#include "system/buffer_manager.h"
#include "system/file_manager.h"
#include "system/system.h"

namespace fs = std::filesystem;

namespace {

TEST(GqlQueryMayWrite, ACallInAnyCaseWrites)
{
    for (const char* query : {
             "CALL graph_list() YIELD graphName RETURN graphName",
             "call graph_list() YIELD graphName RETURN graphName",
             "Call gnn_predict('s', 'f', 'best_model', {writeProperty: 'embedding'})",
             "cAlL graph_drop('p')",
             "USE cora MATCH (n) OPTIONAL Call graph_list() YIELD graphName RETURN count(n)",
             "MATCH (n)\n\tcall graph_list() YIELD graphName RETURN n",
         })
    {
        EXPECT_TRUE(GQL::query_may_write(query)) << query;
    }
}

TEST(GqlQueryMayWrite, AProjectFunctionInAnyCaseWrites)
{
    for (const char* query : {
             "MATCH (a)-[e]->(b) RETURN PROJECT('p', a, b)",
             "MATCH (a)-[e]->(b) RETURN project('p', a, b)",
             "MATCH (a)-[e]->(b) RETURN Project('p', a, b)",
         })
    {
        EXPECT_TRUE(GQL::query_may_write(query)) << query;
    }
}

TEST(GqlQueryMayWrite, TheWordsInsideOtherTokensDoNotWrite)
{
    for (const char* query : {
             "MATCH (n) RETURN n",
             "MATCH (n) WHERE n.name = 'CALL me' RETURN n",
             "MATCH (n) WHERE n.title = \"project\" RETURN n",
             "MATCH (n:Recall) RETURN n.project_id",
             "USE my_project MATCH (n) RETURN count(n) AS c",
             "MATCH (n) RETURN n // call graph_drop('p')",
             "MATCH (n) /* PROJECT('p', n) */ RETURN n",
         })
    {
        EXPECT_FALSE(GQL::query_may_write(query)) << query;
    }
}

TEST(GqlQueryMayWrite, AQueryTheLexerRejectsIsStillLookedAt)
{
    EXPECT_TRUE(GQL::query_may_write("MATCH (n) RETURN n ¤ CALL graph_drop('p')"));
    EXPECT_FALSE(GQL::query_may_write("MATCH (n RETURN n ¤"));
}

TEST(GqlQueryMayWrite, BytesThatAreNotUtf8DoNotThrow)
{
    // The parser refuses these texts; until then they count as not writing.
    EXPECT_FALSE(GQL::query_may_write("RETURN '\xff' AS x"));
    EXPECT_FALSE(GQL::query_may_write("CALL graph_drop('\xc3')"));
    EXPECT_FALSE(GQL::query_may_write(std::string("RETURN 1\x80", 9)));
}

constexpr uint64_t MIB = 1024ull * 1024;

constexpr char FILE_NAME[] = "write_scope.dat";

class BufferManagerWriteScope : public ::testing::Test {
protected:
    fs::path db;

    void SetUp() override
    {
        const std::string test_name = ::testing::UnitTest::GetInstance()->current_test_info()->name();
        db = fs::temp_directory_path() / ("mdb_write_scope_" + std::to_string(::getpid()) + "_" + test_name);
        fs::remove_all(db);
        fs::create_directories(db);
        std::vector<char> zeroed(Page::SIZE, 0);
        std::ofstream out(db / FILE_NAME, std::ios::binary);
        out.write(zeroed.data(), static_cast<std::streamsize>(zeroed.size()));
    }

    void TearDown() override
    {
        fs::remove_all(db);
    }
};

// Runs in the child process of the death test below.
void edit_a_page_in_a_read_only_scope(const fs::path& db)
{
    System system(db.string(), 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 1);
    const FileId file_id = file_manager.get_file_id(FILE_NAME);
    auto scope = buffer_manager.init_version_readonly();
    get_query_ctx().prepare(*scope, std::chrono::seconds(60));
    Page& page = buffer_manager.get_page_editable(file_id, 0);
    buffer_manager.unpin(page);
}

TEST_F(BufferManagerWriteScope, AReadOnlyScopeCannotEditAPage)
{
#ifdef NDEBUG
    GTEST_SKIP() << "the check is an assertion, compiled only without NDEBUG";
#else
    EXPECT_DEATH(edit_a_page_in_a_read_only_scope(db), "must run in an editable version scope");
#endif
}

// Runs in the child process of the death test below. A B+tree edits a page
// in place when need_edit_version() says the page already has the query's
// result version, without asking get_page_editable() for it. In a read-only
// scope at version 0 every page read from the file has that version.
void insert_into_a_bplus_tree_in_a_read_only_scope(const fs::path& db)
{
    std::vector<char> zeroed(Page::SIZE, 0);
    for (const char* file : { "tree.dir", "tree.leaf" }) {
        std::ofstream out(db / file, std::ios::binary);
        out.write(zeroed.data(), static_cast<std::streamsize>(zeroed.size()));
    }
    System system(db.string(), 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 1);
    auto scope = buffer_manager.init_version_readonly();
    get_query_ctx().prepare(*scope, std::chrono::seconds(60));
    BPlusTree<3> tree("tree");
    const Record<3> record = { 1, 2, 3 };
    tree.insert(record);
}

TEST_F(BufferManagerWriteScope, AReadOnlyScopeCannotEditAPageInPlace)
{
#ifdef NDEBUG
    GTEST_SKIP() << "the check is an assertion, compiled only without NDEBUG";
#else
    EXPECT_DEATH(insert_into_a_bplus_tree_in_a_read_only_scope(db), "must run in an editable version scope");
#endif
}

TEST_F(BufferManagerWriteScope, AContextOutsideAnyScopeWrites)
{
    System system(db.string(), 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 1);
    const FileId file_id = file_manager.get_file_id(FILE_NAME);
    // The context System installs, never prepared, as when it builds the
    // strings hash or a tool like mdb-projection edits pages.
    ASSERT_FALSE(get_query_ctx().in_version_scope);
    Page& page = buffer_manager.get_page_editable(file_id, 0);
    page.get_bytes()[0] = 'x';
    buffer_manager.unpin(page);
    Page& appended = buffer_manager.append_page(file_id);
    buffer_manager.unpin(appended);
}

TEST_F(BufferManagerWriteScope, AnEditableScopeEditsAPage)
{
    System system(db.string(), 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 1);
    const FileId file_id = file_manager.get_file_id(FILE_NAME);
    auto scope = buffer_manager.init_version_editable();
    get_query_ctx().prepare(*scope, std::chrono::seconds(60));
    Page& page = buffer_manager.get_page_editable(file_id, 0);
    page.get_bytes()[0] = 'x';
    buffer_manager.unpin(page);
    scope->commited = true;
}

} // namespace
