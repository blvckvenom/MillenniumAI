// A committed page queued for write-back can be pinned by a reader, and the
// background flush must write it anyway.
//
// A write query commits by pushing every page it modified onto the buffer
// manager's pending-write queue; the server's main thread drains that queue
// about once a second through BufferManager::try_flush_page(). Any query that
// starts after the commit reads the newest committed version of a page, which
// is exactly the frame sitting in that queue, and a B+tree iterator keeps its
// current leaf pinned until it moves to the next one. A scan that does slow
// work per row (an HNSW build over a property that was just written, or the
// outer side of a nested loop join) therefore holds such a pin across a flush
// pass. try_flush_page() asserted pins == 0 and aborted the server in Debug.
//
// Writing the frame while a reader holds it is safe because a committed
// version is never edited in place: get_page_editable() copies it into a new
// frame for the next writer. The first test pins the committed frame through
// get_page_readonly(), the way an iterator does, flushes, and checks that the
// committed bytes reached the file and that the reader still sees them. The
// second test lets a later writer edit the same page while the reader still
// holds it and checks that the writer got a different frame, so the bytes the
// reader holds, and the bytes the flush wrote, never change under them.

#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#include <gtest/gtest.h>

#include "query/query_context.h"
#include "storage/page/page.h"
#include "system/buffer_manager.h"
#include "system/file_manager.h"
#include "system/system.h"

namespace fs = std::filesystem;

namespace {

constexpr char FILE_NAME[] = "flush_pinned.dat";

constexpr uint64_t MIB = 1024ull * 1024;

std::vector<char> pattern(char seed)
{
    std::vector<char> bytes(Page::SIZE);
    for (size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<char>(seed + static_cast<char>(i % 97));
    }
    return bytes;
}

std::vector<char> read_page_from_disk(const fs::path& path, uint64_t page_number)
{
    std::vector<char> bytes(Page::SIZE, 0);
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd == -1) {
        return {};
    }
    const auto n = ::pread(fd, bytes.data(), Page::SIZE, page_number * Page::SIZE);
    ::close(fd);
    if (n != static_cast<ssize_t>(Page::SIZE)) {
        return {};
    }
    return bytes;
}

std::vector<char> bytes_of(const Page& page)
{
    return std::vector<char>(page.get_bytes(), page.get_bytes() + Page::SIZE);
}

// Opens an editable scope, writes `content` to page 0 and commits, the way a
// write query does. The new version is queued for write-back on return.
void commit_page_zero(FileId file_id, const std::vector<char>& content, Page** written = nullptr)
{
    auto scope = buffer_manager.init_version_editable();
    get_query_ctx().prepare(*scope, std::chrono::seconds(60));
    Page& page = buffer_manager.get_page_editable(file_id, 0);
    std::memcpy(page.get_bytes(), content.data(), Page::SIZE);
    if (written != nullptr) {
        *written = &page;
    }
    buffer_manager.unpin(page);
    scope->commited = true;
}

// Holds a page pinned, the way an index iterator holds its current leaf, and
// unpins it on scope exit. A failed ASSERT returns early; without this the pin
// would outlive the test and ~BufferManager would abort on the queued page.
class PinnedPage {
public:
    explicit PinnedPage(Page& page) :
        page(page)
    { }

    ~PinnedPage()
    {
        buffer_manager.unpin(page);
    }

    PinnedPage(const PinnedPage&) = delete;
    PinnedPage& operator=(const PinnedPage&) = delete;

    Page& page;
};

class BufferManagerFlushPinned : public ::testing::Test {
protected:
    fs::path db;

    void SetUp() override
    {
        db = fs::temp_directory_path() / ("mdb_flush_pinned_" + std::to_string(::getpid()));
        fs::remove_all(db);
        fs::create_directories(db);
        // One zeroed page on disk, so the first write takes the copy-on-write
        // path of get_page_editable() that every real index update takes.
        std::vector<char> zeroed(Page::SIZE, 0);
        std::ofstream out(db / FILE_NAME, std::ios::binary);
        out.write(zeroed.data(), static_cast<std::streamsize>(zeroed.size()));
    }

    void TearDown() override
    {
        QueryContext::set_query_ctx(nullptr);
        fs::remove_all(db);
    }
};

TEST_F(BufferManagerFlushPinned, FlushesACommittedPageThatAReaderHoldsPinned)
{
    const auto committed = pattern('A');
    {
        System system(db.string(), 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 1);

        const FileId file_id = file_manager.get_file_id(FILE_NAME);
        commit_page_zero(file_id, committed);

        // Reader started after the commit: it resolves to the committed
        // frame, the one in the queue, and keeps it pinned.
        auto read_scope = buffer_manager.init_version_readonly();
        get_query_ctx().prepare(*read_scope, std::chrono::seconds(60));
        PinnedPage pin(buffer_manager.get_page_readonly(file_id, 0));
        Page& held = pin.page;
        ASSERT_EQ(committed, bytes_of(held));

        // The flush pass of the server's main thread, while the pin is held.
        EXPECT_TRUE(buffer_manager.try_flush_page());
        EXPECT_FALSE(buffer_manager.try_flush_page()) << "the queue held one page";

        EXPECT_EQ(committed, read_page_from_disk(db / FILE_NAME, 0))
            << "the committed version must reach the file";
        EXPECT_EQ(committed, bytes_of(held)) << "flushing must not change what the reader sees";
    }
    EXPECT_EQ(committed, read_page_from_disk(db / FILE_NAME, 0));
}

TEST_F(BufferManagerFlushPinned, ALaterWriterCopiesThePinnedCommittedFrame)
{
    const auto first = pattern('A');
    const auto second = pattern('K');
    {
        System system(db.string(), 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 1);

        const FileId file_id = file_manager.get_file_id(FILE_NAME);
        commit_page_zero(file_id, first);

        auto read_scope = buffer_manager.init_version_readonly();
        get_query_ctx().prepare(*read_scope, std::chrono::seconds(60));
        PinnedPage pin(buffer_manager.get_page_readonly(file_id, 0));
        Page& held = pin.page;
        ASSERT_EQ(first, bytes_of(held));

        EXPECT_TRUE(buffer_manager.try_flush_page());
        EXPECT_EQ(first, read_page_from_disk(db / FILE_NAME, 0));

        // A second write query edits the same page while the reader holds
        // the frame the flush just wrote. It must get a copy, not that frame.
        // The test has a single query context, so the reader's versions are
        // restored before it reads again.
        const auto reader_start = get_query_ctx().start_version;
        const auto reader_result = get_query_ctx().result_version;
        Page* writer_frame = nullptr;
        commit_page_zero(file_id, second, &writer_frame);
        EXPECT_NE(&held, writer_frame) << "a committed frame must never be handed out for editing";
        get_query_ctx().start_version = reader_start;
        get_query_ctx().result_version = reader_result;

        EXPECT_EQ(first, bytes_of(held)) << "the reader keeps the version it started on";
        EXPECT_EQ(first, read_page_from_disk(db / FILE_NAME, 0))
            << "nothing reaches the file before the next flush pass";

        EXPECT_TRUE(buffer_manager.try_flush_page());
        EXPECT_FALSE(buffer_manager.try_flush_page());
        EXPECT_EQ(second, read_page_from_disk(db / FILE_NAME, 0));
        EXPECT_EQ(first, bytes_of(held));
    }
    EXPECT_EQ(second, read_page_from_disk(db / FILE_NAME, 0));
}

} // namespace
