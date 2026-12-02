// What the clock of the versioned page buffer may take when it needs a frame.
//
// The buffer keeps every version of a page that a running query can still read
// and writes committed versions to disk later, from the queue that the
// server's periodic flush drains. Taking a frame for another page is therefore
// only safe when nobody holds it, its bytes are on disk or are not needed on
// disk, and no running query reads the version it holds. Each test below
// builds one of the states in which taking the frame breaks one of those
// conditions, with a pool of four frames so that a short scan of other pages
// makes the clock go around:
//
//   - a reader holds the frame (an index scan keeps its current leaf pinned);
//   - the frame holds a committed version that is still waiting for the flush;
//   - the frame holds the newest of several committed versions of a page;
//   - the frame holds a change of a write that has not committed yet;
//   - every frame is held, so there is nothing to take at all, and the
//     committed pages that wait for the flush must reach the file first;
//   - a reader that started earlier still needs the version the frame holds;
//   - a reader that started earlier reads a page a later reader loaded, from
//     the file or past its end;
//   - a write that rolled back had appended the page another write appends;
//   - a read-only query holds a page past the end of the file while a write
//     commits or rolls back, lets it go once a write has appended a page
//     with that number, or reads a page that a later write appended;
//   - the file cannot be written, as with a full or failing disk, or a write
//     does not end, as on a disk that stopped answering;
//   - two flushes run at once, with two versions of a page in the queue.

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#ifdef __linux__
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#endif

#include <gtest/gtest.h>

#include "query/query_context.h"
#include "storage/page/page.h"
#include "system/buffer_manager.h"
#include "system/file_manager.h"
#include "system/system.h"

namespace fs = std::filesystem;

namespace {

constexpr char FILE_NAME[] = "eviction.dat";

constexpr uint64_t MIB = 1024ull * 1024;

constexpr uint64_t FRAMES = 4;

constexpr uint64_t PAGES_ON_DISK = 9;

// Bytes of `page_number` as written by the commit that produced `version`
// (version 0 is the file as created). The page number and the version are
// stored in the first 16 bytes, so a mismatch says which page was seen.
std::vector<char> content(uint64_t page_number, uint64_t version)
{
    std::vector<char> bytes(Page::SIZE);
    std::memcpy(bytes.data(), &page_number, sizeof(page_number));
    std::memcpy(bytes.data() + 8, &version, sizeof(version));
    for (size_t i = 16; i < bytes.size(); ++i) {
        bytes[i] = static_cast<char>((page_number * 31 + version * 7 + i) % 251);
    }
    return bytes;
}

std::vector<char> bytes_of(const Page& page)
{
    return std::vector<char>(page.get_bytes(), page.get_bytes() + Page::SIZE);
}

// Names the page and version that `bytes` hold, so that a failure says what
// was seen instead of printing 4096 bytes.
std::string describe(const std::vector<char>& bytes)
{
    if (bytes.size() != Page::SIZE) {
        return "no page";
    }
    uint64_t page_number;
    uint64_t version;
    std::memcpy(&page_number, bytes.data(), sizeof(page_number));
    std::memcpy(&version, bytes.data() + 8, sizeof(version));
    std::string text = "page " + std::to_string(page_number) + " version " + std::to_string(version);
    if (bytes != content(page_number, version)) {
        text += " with other bytes";
    }
    return text;
}

std::string version_of(uint64_t page_number, uint64_t version)
{
    return describe(content(page_number, version));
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

// One query with its own context and version scope, so that a test can keep
// several queries open on one thread and switch between them with enter().
// Queries must end in the reverse order they began.
class Query {
public:
    explicit Query(bool editable) :
        previous(QueryContext::_query_ctx)
    {
        QueryContext::set_query_ctx(&ctx);
        scope = editable ? buffer_manager.init_version_editable() : buffer_manager.init_version_readonly();
        ctx.prepare(*scope, std::chrono::seconds(60));
    }

    ~Query()
    {
        enter();
        scope.reset();
        QueryContext::set_query_ctx(previous);
    }

    void enter()
    {
        QueryContext::set_query_ctx(&ctx);
    }

    void commit()
    {
        scope->commited = true;
    }

    uint64_t result_version() const
    {
        return ctx.result_version;
    }

private:
    QueryContext* previous;
    QueryContext ctx;
    std::unique_ptr<BufferManager::VersionScope> scope;
};

// A write query that rewrites one existing page and commits. Returns the
// version it committed.
uint64_t commit_page(FileId file_id, uint64_t page_number)
{
    Query writer(true);
    const uint64_t version = writer.result_version();
    Page& page = buffer_manager.get_page_editable(file_id, page_number);
    std::memcpy(page.get_bytes(), content(page_number, version).data(), Page::SIZE);
    buffer_manager.unpin(page);
    writer.commit();
    return version;
}

std::vector<char> read_and_release(FileId file_id, uint64_t page_number)
{
    Page& page = buffer_manager.get_page_readonly(file_id, page_number);
    auto bytes = bytes_of(page);
    buffer_manager.unpin(page);
    return bytes;
}

// Reads pages first..last, checking each against version 0. With four frames
// this makes the clock go around the pool more than once.
void scan_unchanged_pages(FileId file_id, uint64_t first, uint64_t last)
{
    for (uint64_t p = first; p <= last; ++p) {
        EXPECT_EQ(version_of(p, 0), describe(read_and_release(file_id, p)));
    }
}

void drain_flush_queue()
{
    while (buffer_manager.try_flush_page()) { }
}

// Makes every write to the file fail while it lives, as a full or failing
// disk would, by putting a read-only descriptor of the same file under the
// descriptor number that is its FileId. Reads keep working.
class FailingWrites {
public:
    FailingWrites(FileId file_id, const fs::path& path) :
        fd(static_cast<int>(file_id.id)),
        saved(::dup(fd))
    {
        const int read_only = ::open(path.c_str(), O_RDONLY);
        EXPECT_NE(-1, read_only);
        EXPECT_EQ(fd, ::dup2(read_only, fd));
        ::close(read_only);
    }

    ~FailingWrites()
    {
        ::dup2(saved, fd);
        ::close(saved);
    }

private:
    const int fd;
    const int saved;
};

#ifdef __linux__
// Runs `work` on a thread whose pwrite system calls wait until the test lets
// each one go on or fails it, so that a test can keep a write of the flush
// unfinished for as long as it needs, as a slow or stuck disk would, or count
// the writes a call tries. A seccomp filter on that thread alone hands each
// pwrite64 to the test, which the kernel allows without privileges. Only
// Linux has such filters, so the tests that use it are left out elsewhere,
// and they skip themselves where supported() is false.
//
// No wait is unbounded: wait_for_write() gives up after WAIT, and whenever a
// wait or an answer fails, and on join(), the object closes its listener,
// which makes the kernel fail the write it holds and every later one. So a
// test that goes wrong ends instead of hanging.
class HeldWriter {
public:
    static constexpr std::chrono::seconds WAIT { 10 };

    explicit HeldWriter(std::function<void()> work)
    {
        std::promise<int> listener_promise;
        auto listener_future = listener_promise.get_future();
        thread = std::thread([this, &listener_promise, work = std::move(work)] {
            const int fd = hold_this_thread();
            listener_promise.set_value(fd);
            if (fd != -1) {
                try {
                    work();
                } catch (const std::exception&) {
                    // A write that failed when the listener closed: the test
                    // has already gone wrong, and an exception here would
                    // abort the program.
                }
            }
            work_ended = true;
        });
        listener = listener_future.get();
    }

    ~HeldWriter()
    {
        join();
    }

    // Whether this kernel can hold a pwrite and then let it go on (Linux 5.5
    // or later can), found once per process with a write of one byte to a
    // scratch file.
    static bool supported()
    {
        static const bool result = [] {
            std::FILE* scratch = std::tmpfile();
            if (scratch == nullptr) {
                return false;
            }
            const int fd = ::fileno(scratch);
            ssize_t written = -1;
            bool round_trip = false;
            {
                HeldWriter writer([fd, &written] { written = ::pwrite(fd, "x", 1, 0); });
                round_trip = writer.wait_for_write() && writer.let_the_write_through();
                writer.join();
            }
            std::fclose(scratch);
            return round_trip && written == 1;
        }();
        return result;
    }

    // Fails any write still held and waits for `work` to end.
    void join()
    {
        close_listener();
        if (thread.joinable()) {
            thread.join();
        }
    }

    // Waits up to WAIT for the thread to enter a pwrite. Returns false if
    // `work` ended first or never ran, or if the wait failed or ran out; in
    // the last two cases the held writes fail from then on.
    bool wait_for_write()
    {
        const auto deadline = std::chrono::steady_clock::now() + WAIT;
        while (listener != -1) {
            struct pollfd ready = { listener, POLLIN, 0 };
            const int events = ::poll(&ready, 1, 10);
            if (events > 0 && (ready.revents & POLLIN)) {
                struct seccomp_notif request;
                std::memset(&request, 0, sizeof(request));
                if (::ioctl(listener, SECCOMP_IOCTL_NOTIF_RECV, &request) == 0) {
                    held_write = request.id;
                    return true;
                }
                if (errno != ENOENT) {
                    // ENOENT: a signal took the thread out of its write,
                    // which starts again with a new request.
                    break;
                }
            } else if (events < 0 && errno != EINTR) {
                break;
            }
            if (work_ended) {
                return false;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                break;
            }
        }
        close_listener();
        return false;
    }

    // Lets the write that wait_for_write() saw go on. Returns false if the
    // kernel refused; the held writes fail from then on.
    bool let_the_write_through()
    {
        return answer(0, SECCOMP_USER_NOTIF_FLAG_CONTINUE);
    }

    // Ends the write that wait_for_write() saw with `error`, as a failing
    // disk would, without writing anything. Returns false as above.
    bool fail_the_write(int error)
    {
        return answer(-error, 0);
    }

private:
    int listener = -1;
    uint64_t held_write = 0;
    std::atomic<bool> work_ended { false };
    std::thread thread;

    bool answer(int32_t error, uint32_t flags)
    {
        struct seccomp_notif_resp response;
        std::memset(&response, 0, sizeof(response));
        response.id = held_write;
        response.error = error;
        response.flags = flags;
        if (listener == -1 || ::ioctl(listener, SECCOMP_IOCTL_NOTIF_SEND, &response) != 0) {
            close_listener();
            return false;
        }
        return true;
    }

    void close_listener()
    {
        if (listener != -1) {
            ::close(listener);
            listener = -1;
        }
    }

    static int hold_this_thread()
    {
        struct sock_filter filter[] = {
            BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr)),
            BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_pwrite64, 0, 1),
            BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_USER_NOTIF),
            BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
        };
        struct sock_fprog program = { static_cast<unsigned short>(sizeof(filter) / sizeof(filter[0])), filter };
        // Required to install a filter without privileges; it only keeps
        // this thread from gaining privileges through execve.
        if (::prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) {
            return -1;
        }
        return static_cast<int>(
            ::syscall(__NR_seccomp, SECCOMP_SET_MODE_FILTER, SECCOMP_FILTER_FLAG_NEW_LISTENER, &program)
        );
    }
};

constexpr char HELD_WRITES_UNSUPPORTED[] = "this kernel cannot hold a write with a seccomp filter and let it go on";
#endif

class BufferManagerEviction : public ::testing::Test {
protected:
    fs::path db;

    void SetUp() override
    {
        const std::string test_name = ::testing::UnitTest::GetInstance()->current_test_info()->name();
        db = fs::temp_directory_path() / ("mdb_eviction_" + std::to_string(::getpid()) + "_" + test_name);
        fs::remove_all(db);
        fs::create_directories(db);
        std::ofstream out(db / FILE_NAME, std::ios::binary);
        for (uint64_t p = 0; p < PAGES_ON_DISK; ++p) {
            const auto bytes = content(p, 0);
            out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        }
    }

    void TearDown() override
    {
        fs::remove_all(db);
    }

    std::unique_ptr<System> start_system() const
    {
        return std::make_unique<System>(
            db.string(),
            8 * MIB,
            8 * MIB,
            FRAMES * Page::SIZE,
            8 * MIB,
            8 * MIB,
            8 * MIB,
            1
        );
    }

    std::vector<char> on_disk(uint64_t page_number) const
    {
        return read_page_from_disk(db / FILE_NAME, page_number);
    }
};

TEST_F(BufferManagerEviction, NeverTakesTheFrameOfAPageAReaderHolds)
{
    auto system = start_system();
    const FileId file_id = file_manager.get_file_id(FILE_NAME);

    Query reader(false);
    // Read from disk, so the frame is clean: only the pin protects it.
    Page& held = buffer_manager.get_page_readonly(file_id, 0);
    ASSERT_EQ(version_of(0, 0), describe(bytes_of(held)));

    scan_unchanged_pages(file_id, 1, PAGES_ON_DISK - 1);

    EXPECT_EQ(0u, held.get_page_number()) << "the held frame was given to another page";
    EXPECT_EQ(version_of(0, 0), describe(bytes_of(held))) << "the bytes changed under the reader";
    buffer_manager.unpin(held);
}

TEST_F(BufferManagerEviction, WritesACommittedPageBeforeReusingItsFrame)
{
    uint64_t version = 0;
    {
        auto system = start_system();
        const FileId file_id = file_manager.get_file_id(FILE_NAME);

        version = commit_page(file_id, 0);
        // No flush pass runs: the committed version is only in the buffer.
        {
            Query reader(false);
            scan_unchanged_pages(file_id, 1, PAGES_ON_DISK - 1);
        }
        EXPECT_EQ(version_of(0, version), describe(on_disk(0)))
            << "the frame of a committed version was reused before the version reached the file";

        {
            Query reader(false);
            EXPECT_EQ(version_of(0, version), describe(read_and_release(file_id, 0)));
        }

        // The queue still names the frame, which now holds another page. The
        // flush must neither write that page nor fail on it.
        drain_flush_queue();
        EXPECT_EQ(version_of(0, version), describe(on_disk(0)));
        for (uint64_t p = 1; p < PAGES_ON_DISK; ++p) {
            EXPECT_EQ(version_of(p, 0), describe(on_disk(p)));
        }
    }
    EXPECT_EQ(version_of(0, version), describe(on_disk(0)));
}

TEST_F(BufferManagerEviction, LeavesTheNewestCommittedVersionOnDisk)
{
    uint64_t newest = 0;
    {
        auto system = start_system();
        const FileId file_id = file_manager.get_file_id(FILE_NAME);

        commit_page(file_id, 0);
        newest = commit_page(file_id, 0);
        // Both versions wait in the queue, the older one first.
        {
            Query reader(false);
            scan_unchanged_pages(file_id, 1, PAGES_ON_DISK - 1);
        }
        drain_flush_queue();
        EXPECT_EQ(version_of(0, newest), describe(on_disk(0))) << "an older version was written over a newer one";

        Query reader(false);
        EXPECT_EQ(version_of(0, newest), describe(read_and_release(file_id, 0)));
    }
    EXPECT_EQ(version_of(0, newest), describe(on_disk(0)));
}

TEST_F(BufferManagerEviction, NeverTakesTheFrameOfAnUncommittedChange)
{
    uint64_t version = 0;
    {
        auto system = start_system();
        const FileId file_id = file_manager.get_file_id(FILE_NAME);
        {
            Query writer(true);
            version = writer.result_version();
            // A page appended by a write that is still running: its only
            // copy is the frame, and the write may still roll back, so it
            // cannot be written to the file yet either.
            Page& appended = buffer_manager.append_page(file_id);
            ASSERT_EQ(PAGES_ON_DISK, appended.get_page_number());
            std::memcpy(appended.get_bytes(), content(PAGES_ON_DISK, version).data(), Page::SIZE);
            buffer_manager.unpin(appended);

            scan_unchanged_pages(file_id, 1, PAGES_ON_DISK - 1);

            EXPECT_EQ(version_of(PAGES_ON_DISK, version), describe(read_and_release(file_id, PAGES_ON_DISK)))
                << "the appended page was lost before its write committed";
            EXPECT_TRUE(on_disk(PAGES_ON_DISK).empty()) << "an uncommitted page reached the file";
            writer.commit();
        }
        drain_flush_queue();
        EXPECT_EQ(version_of(PAGES_ON_DISK, version), describe(on_disk(PAGES_ON_DISK)));
    }
    EXPECT_EQ(version_of(PAGES_ON_DISK, version), describe(on_disk(PAGES_ON_DISK)));
}

// Pins every frame and asks for one more page. Runs in the child process of
// the death test below.
void ask_for_a_page_with_every_frame_pinned(const fs::path& db)
{
    System system(db.string(), 8 * MIB, 8 * MIB, FRAMES * Page::SIZE, 8 * MIB, 8 * MIB, 8 * MIB, 1);
    const FileId file_id = file_manager.get_file_id(FILE_NAME);
    Query reader(false);
    for (uint64_t p = 0; p < FRAMES; ++p) {
        buffer_manager.get_page_readonly(file_id, p);
    }
    buffer_manager.get_page_readonly(file_id, FRAMES);
}

TEST_F(BufferManagerEviction, StopsWithAMessageWhenEveryFrameIsHeld)
{
    // Taking a held frame would hand one reader's page to another; waiting
    // for a pin to drop while holding the buffer's lock would wait for a
    // reader that needs that same lock to move on. The request has to stop.
    EXPECT_EXIT(
        ask_for_a_page_with_every_frame_pinned(db),
        ::testing::ExitedWithCode(EXIT_FAILURE),
        "versioned page buffer"
    );
}

// Commits pages 0 and 1, then starts a write that changes both and keeps
// them pinned, and asks for one more page. The two committed versions are
// still read by the write (they are the versions it started from), so the
// clock can neither write and reuse them nor drop them. Runs in the child
// process of the death test below.
void stop_while_committed_pages_wait_for_the_flush(const fs::path& db)
{
    System system(db.string(), 8 * MIB, 8 * MIB, FRAMES * Page::SIZE, 8 * MIB, 8 * MIB, 8 * MIB, 1);
    const FileId file_id = file_manager.get_file_id(FILE_NAME);
    {
        Query writer(true);
        for (uint64_t p : { 0, 1 }) {
            Page& page = buffer_manager.get_page_editable(file_id, p);
            std::memcpy(page.get_bytes(), content(p, writer.result_version()).data(), Page::SIZE);
            buffer_manager.unpin(page);
        }
        writer.commit();
    }
    Query writer(true);
    for (uint64_t p : { 0, 1 }) {
        Page& page = buffer_manager.get_page_editable(file_id, p);
        std::memcpy(page.get_bytes(), content(p, writer.result_version()).data(), Page::SIZE);
    }
    buffer_manager.get_page_readonly(file_id, 2);
}

TEST_F(BufferManagerEviction, WritesTheCommittedPagesBeforeStopping)
{
    EXPECT_EXIT(
        stop_while_committed_pages_wait_for_the_flush(db),
        ::testing::ExitedWithCode(EXIT_FAILURE),
        "versioned page buffer"
    );
    // Without a log, a commit that is only partly in the files cannot be
    // repaired: the committed pages must be there, and the running write's
    // changes must not.
    EXPECT_EQ(version_of(0, 1), describe(on_disk(0))) << "a committed page was lost when the process stopped";
    EXPECT_EQ(version_of(1, 1), describe(on_disk(1))) << "a committed page was lost when the process stopped";
    for (uint64_t p = 2; p < PAGES_ON_DISK; ++p) {
        EXPECT_EQ(version_of(p, 0), describe(on_disk(p)));
    }
}

#ifdef __linux__
// Commits page 0 and holds the flush's write of it unfinished, as a disk
// that stopped answering would, then pins every other frame and asks for one
// more page. Runs in the child process of the death test below.
void stop_while_the_flush_cannot_finish_a_write(const fs::path& db)
{
    System system(db.string(), 8 * MIB, 8 * MIB, FRAMES * Page::SIZE, 8 * MIB, 8 * MIB, 8 * MIB, 1);
    const FileId file_id = file_manager.get_file_id(FILE_NAME);
    commit_page(file_id, 0);
    HeldWriter flush([] { buffer_manager.try_flush_page(); });
    if (!flush.wait_for_write()) {
        std::cerr << "the flush did not start writing page 0" << std::endl;
        std::_Exit(2);
    }
    // The flush is inside its write of page 0, whose frame it pins.
    Query reader(false);
    for (uint64_t p = 1; p < FRAMES; ++p) {
        buffer_manager.get_page_readonly(file_id, p);
    }
    buffer_manager.get_page_readonly(file_id, FRAMES);
}

TEST_F(BufferManagerEviction, StopsWhenTheFlushCannotFinishAWrite)
{
    if (!HeldWriter::supported()) {
        GTEST_SKIP() << HELD_WRITES_UNSUPPORTED;
    }
    // Waiting for that write for as long as it takes would keep the buffer's
    // lock, and every query waiting for it, until the disk answers.
    EXPECT_EXIT(
        stop_while_the_flush_cannot_finish_a_write(db),
        ::testing::ExitedWithCode(EXIT_FAILURE),
        "the flush did not finish writing page 0 of file"
    );
}
#endif

TEST_F(BufferManagerEviction, KeepsTheVersionAnEarlierReaderStillReads)
{
    auto system = start_system();
    const FileId file_id = file_manager.get_file_id(FILE_NAME);

    const uint64_t first = commit_page(file_id, 0);
    commit_page(file_id, 5);

    // Starts after both commits and before the next one, reading page 0 later.
    Query reader(false);
    commit_page(file_id, 0);
    reader.enter();

    // Everything is on disk, so only the version rule decides what stays.
    drain_flush_queue();
    for (uint64_t p = 1; p < PAGES_ON_DISK; ++p) {
        if (p != 5) {
            EXPECT_EQ(version_of(p, 0), describe(read_and_release(file_id, p)));
        }
    }

    EXPECT_EQ(version_of(0, first), describe(read_and_release(file_id, 0)))
        << "the reader saw a version committed after it started";
}

TEST_F(BufferManagerEviction, AnEarlierReaderReadsAPageALaterReaderLoaded)
{
    auto system = start_system();
    const FileId file_id = file_manager.get_file_id(FILE_NAME);

    commit_page(file_id, 5);
    Query earlier(false);
    commit_page(file_id, 6);
    earlier.enter();
    {
        Query later(false);
        // Page 0 was never written, so the copy on disk is the one both read.
        EXPECT_EQ(version_of(0, 0), describe(read_and_release(file_id, 0)));

        earlier.enter();
        EXPECT_EQ(version_of(0, 0), describe(read_and_release(file_id, 0)));
        later.enter();
    }
}

TEST_F(BufferManagerEviction, AnEarlierReaderReadsAPagePastTheEndALaterReaderLoaded)
{
    auto system = start_system();
    const FileId file_id = file_manager.get_file_id(FILE_NAME);
    const std::vector<char> zeroed(Page::SIZE, 0);

    Query earlier(false);
    commit_page(file_id, 5);
    earlier.enter();
    {
        // A page past the end of the file reads as zeros, at any version.
        Query later(false);
        EXPECT_EQ(zeroed, read_and_release(file_id, PAGES_ON_DISK));

        earlier.enter();
        EXPECT_EQ(zeroed, read_and_release(file_id, PAGES_ON_DISK));
        later.enter();
    }
}

TEST_F(BufferManagerEviction, ForgetsAPageAppendedByAWriteThatRolledBack)
{
    uint64_t version = 0;
    {
        auto system = start_system();
        const FileId file_id = file_manager.get_file_id(FILE_NAME);
        {
            Query writer(true);
            Page& appended = buffer_manager.append_page(file_id);
            ASSERT_EQ(PAGES_ON_DISK, appended.get_page_number());
            std::memcpy(appended.get_bytes(), content(PAGES_ON_DISK, writer.result_version()).data(), Page::SIZE);
            buffer_manager.unpin(appended);
            // Ends without committing: the write rolls back.
        }
        {
            // The rollback gave the page number back, so this write appends
            // a page with the same number.
            Query writer(true);
            version = writer.result_version();
            Page& appended = buffer_manager.append_page(file_id);
            ASSERT_EQ(PAGES_ON_DISK, appended.get_page_number());
            std::memcpy(appended.get_bytes(), content(PAGES_ON_DISK, version).data(), Page::SIZE);
            buffer_manager.unpin(appended);
            writer.commit();
        }
        {
            Query reader(false);
            EXPECT_EQ(version_of(PAGES_ON_DISK, version), describe(read_and_release(file_id, PAGES_ON_DISK)))
                << "a read of the page reached the frame of the rolled back one";
            // The clock goes around and gives the rolled back frame to
            // other pages.
            scan_unchanged_pages(file_id, 0, PAGES_ON_DISK - 1);
            EXPECT_EQ(version_of(PAGES_ON_DISK, version), describe(read_and_release(file_id, PAGES_ON_DISK)));
        }
        drain_flush_queue();
        EXPECT_EQ(version_of(PAGES_ON_DISK, version), describe(on_disk(PAGES_ON_DISK)));
    }
    EXPECT_EQ(version_of(PAGES_ON_DISK, version), describe(on_disk(PAGES_ON_DISK)));
}

TEST_F(BufferManagerEviction, AReadPastTheEndAddsNoPageToTheNextCommit)
{
    uint64_t version = 0;
    {
        auto system = start_system();
        const FileId file_id = file_manager.get_file_id(FILE_NAME);
        const std::vector<char> zeroed(Page::SIZE, 0);

        // A read-only query reads past the end of the file and keeps the
        // page while a write appends a page and commits.
        Query reader(false);
        Page& past_end = buffer_manager.get_page_readonly(file_id, PAGES_ON_DISK);
        ASSERT_EQ(zeroed, bytes_of(past_end));
        {
            Query writer(true);
            version = writer.result_version();
            Page& appended = buffer_manager.append_page(file_id);
            EXPECT_EQ(PAGES_ON_DISK, appended.get_page_number()) << "the read past the end took a page number";
            std::memcpy(appended.get_bytes(), content(appended.get_page_number(), version).data(), Page::SIZE);
            buffer_manager.unpin(appended);
            writer.commit();
        }
        reader.enter();
        EXPECT_EQ(zeroed, bytes_of(past_end)) << "the page changed under the reader";
        buffer_manager.unpin(past_end);

        drain_flush_queue();
        EXPECT_EQ(version_of(PAGES_ON_DISK, version), describe(on_disk(PAGES_ON_DISK)));
        EXPECT_TRUE(on_disk(PAGES_ON_DISK + 1).empty()) << "the commit wrote a page that nobody wrote";
    }
    EXPECT_EQ(version_of(PAGES_ON_DISK, version), describe(on_disk(PAGES_ON_DISK)));
    EXPECT_EQ(PAGES_ON_DISK + 1, fs::file_size(db / FILE_NAME) / Page::SIZE);
}

TEST_F(BufferManagerEviction, ReusingAReadPastTheEndKeepsThePageAWriteAppended)
{
    uint64_t version = 0;
    {
        auto system = start_system();
        const FileId file_id = file_manager.get_file_id(FILE_NAME);

        // A read-only query holds the zeros past the end of the file while a
        // write appends a page with that number and commits. The map leads
        // to the write's page, and nothing leads to the zeros.
        Query reader(false);
        Page& past_end = buffer_manager.get_page_readonly(file_id, PAGES_ON_DISK);
        {
            Query writer(true);
            version = writer.result_version();
            Page& appended = buffer_manager.append_page(file_id);
            EXPECT_EQ(PAGES_ON_DISK, appended.get_page_number()) << "the read past the end took a page number";
            std::memcpy(appended.get_bytes(), content(appended.get_page_number(), version).data(), Page::SIZE);
            buffer_manager.unpin(appended);
            writer.commit();
        }
        reader.enter();
        buffer_manager.unpin(past_end);

        // The clock goes around and takes the frame of the zeros, and the
        // frame of the committed page once it has written it. Taking the
        // zeros must leave alone the map entry that has their page number.
        scan_unchanged_pages(file_id, 0, PAGES_ON_DISK - 1);
        {
            Query later(false);
            EXPECT_EQ(version_of(PAGES_ON_DISK, version), describe(read_and_release(file_id, PAGES_ON_DISK)))
                << "reusing the frame of the zeros lost the page the write appended";
        }
        drain_flush_queue();
        EXPECT_EQ(version_of(PAGES_ON_DISK, version), describe(on_disk(PAGES_ON_DISK)));
    }
    EXPECT_EQ(version_of(PAGES_ON_DISK, version), describe(on_disk(PAGES_ON_DISK)));
}

TEST_F(BufferManagerEviction, AReadPastTheEndOutlivesAWriteThatRollsBack)
{
    uint64_t version = 0;
    {
        auto system = start_system();
        const FileId file_id = file_manager.get_file_id(FILE_NAME);
        const std::vector<char> zeroed(Page::SIZE, 0);

        Query reader(false);
        Page& past_end = buffer_manager.get_page_readonly(file_id, PAGES_ON_DISK);
        {
            Query writer(true);
            Page& page = buffer_manager.get_page_editable(file_id, 0);
            std::memcpy(page.get_bytes(), content(0, writer.result_version()).data(), Page::SIZE);
            buffer_manager.unpin(page);
            // Ends without committing: the write rolls back.
        }
        reader.enter();
        EXPECT_EQ(PAGES_ON_DISK, past_end.get_page_number()) << "the rollback took the page from under the reader";
        EXPECT_EQ(zeroed, bytes_of(past_end)) << "the page changed under the reader";
        buffer_manager.unpin(past_end);

        {
            Query writer(true);
            version = writer.result_version();
            Page& appended = buffer_manager.append_page(file_id);
            EXPECT_EQ(PAGES_ON_DISK, appended.get_page_number()) << "the read past the end took a page number";
            std::memcpy(appended.get_bytes(), content(appended.get_page_number(), version).data(), Page::SIZE);
            buffer_manager.unpin(appended);
            writer.commit();
        }
        drain_flush_queue();
        EXPECT_EQ(version_of(0, 0), describe(on_disk(0))) << "the change of the write that rolled back is on disk";
    }
    EXPECT_EQ(version_of(PAGES_ON_DISK, version), describe(on_disk(PAGES_ON_DISK)));
    EXPECT_EQ(PAGES_ON_DISK + 1, fs::file_size(db / FILE_NAME) / Page::SIZE);
}

TEST_F(BufferManagerEviction, AnEarlierReaderReadsZerosForAPageAppendedLater)
{
    auto system = start_system();
    const FileId file_id = file_manager.get_file_id(FILE_NAME);
    const std::vector<char> zeroed(Page::SIZE, 0);

    Query earlier(false);
    uint64_t version = 0;
    {
        Query writer(true);
        version = writer.result_version();
        Page& appended = buffer_manager.append_page(file_id);
        ASSERT_EQ(PAGES_ON_DISK, appended.get_page_number());
        std::memcpy(appended.get_bytes(), content(PAGES_ON_DISK, version).data(), Page::SIZE);
        buffer_manager.unpin(appended);

        // The page did not exist at the earlier reader's version, and the
        // change has not committed.
        earlier.enter();
        EXPECT_EQ(zeroed, read_and_release(file_id, PAGES_ON_DISK)) << "a reader saw a change that had not committed";
        writer.enter();
        writer.commit();
    }
    earlier.enter();
    EXPECT_EQ(zeroed, read_and_release(file_id, PAGES_ON_DISK)) << "a reader saw a page appended after it began";
    {
        Query later(false);
        EXPECT_EQ(version_of(PAGES_ON_DISK, version), describe(read_and_release(file_id, PAGES_ON_DISK)));
        earlier.enter();
        EXPECT_EQ(zeroed, read_and_release(file_id, PAGES_ON_DISK));
        later.enter();
    }
}

TEST_F(BufferManagerEviction, KeepsACommittedPageItCannotWrite)
{
    uint64_t version = 0;
    {
        auto system = start_system();
        const FileId file_id = file_manager.get_file_id(FILE_NAME);

        version = commit_page(file_id, 0);
        {
            FailingWrites failing(file_id, db / FILE_NAME);
            Query reader(false);
            ::testing::internal::CaptureStderr();
            // The clock meets the committed page as the only version of page
            // 0, cannot write it, and takes other frames.
            scan_unchanged_pages(file_id, 1, PAGES_ON_DISK - 1);
            const std::string warnings = ::testing::internal::GetCapturedStderr();
            EXPECT_NE(std::string::npos, warnings.find("Could not write page 0 of file")) << warnings;
            EXPECT_NE(std::string::npos, warnings.find(FILE_NAME)) << warnings;

            EXPECT_EQ(version_of(0, version), describe(read_and_release(file_id, 0)))
                << "the committed page was dropped when its write failed";
            EXPECT_EQ(version_of(0, 0), describe(on_disk(0)));
        }
        drain_flush_queue();
        EXPECT_EQ(version_of(0, version), describe(on_disk(0)));
    }
    EXPECT_EQ(version_of(0, version), describe(on_disk(0)));
}

TEST_F(BufferManagerEviction, WarnsOnceWhileACommittedPageKeepsFailing)
{
    auto system = start_system();
    const FileId file_id = file_manager.get_file_id(FILE_NAME);

    commit_page(file_id, 0);
    FailingWrites failing(file_id, db / FILE_NAME);
    Query reader(false);
    ::testing::internal::CaptureStderr();
    // Many frame searches meet the committed page and fail to write it.
    for (int round = 0; round < 3; ++round) {
        scan_unchanged_pages(file_id, 1, PAGES_ON_DISK - 1);
    }
    const std::string warnings = ::testing::internal::GetCapturedStderr();
    const std::string failure = "Could not write page 0 of file";
    uint64_t times = 0;
    for (auto pos = warnings.find(failure); pos != std::string::npos; pos = warnings.find(failure, pos + 1)) {
        times++;
    }
    EXPECT_EQ(1u, times) << warnings;
}

#ifdef __linux__
TEST_F(BufferManagerEviction, TriesAFailingPageOncePerFrameSearch)
{
    if (!HeldWriter::supported()) {
        GTEST_SKIP() << HELD_WRITES_UNSUPPORTED;
    }
    auto system = start_system();
    const FileId file_id = file_manager.get_file_id(FILE_NAME);

    commit_page(file_id, 0);
    FailingWrites failing(file_id, db / FILE_NAME);
    Query reader(false);
    ::testing::internal::CaptureStderr();
    // The clock drops the version page 0 had before the commit and keeps the
    // committed one, which it cannot write. Then the reader holds every
    // other frame.
    scan_unchanged_pages(file_id, 1, PAGES_ON_DISK - 1);
    std::vector<Page*> held;
    for (uint64_t p = 1; p < FRAMES; ++p) {
        held.push_back(&buffer_manager.get_page_readonly(file_id, p));
    }

    // One frame search, on a thread whose writes the test fails. The only
    // frame it can try is the committed page's, so its first write is of
    // that page. While that write waits, the reader lets its frames go, and
    // the search goes on past their second chances and meets the committed
    // page again before it takes one of them.
    std::vector<char> bytes;
    HeldWriter search([file_id, &bytes] {
        Query other(false);
        bytes = read_and_release(file_id, FRAMES);
    });
    uint64_t writes = 0;
    while (writes < 3 && search.wait_for_write()) {
        if (writes++ == 0) {
            for (Page* page : held) {
                buffer_manager.unpin(*page);
            }
        }
        if (!search.fail_the_write(EIO)) {
            break;
        }
    }
    if (writes == 0) {
        for (Page* page : held) {
            buffer_manager.unpin(*page);
        }
    }
    search.join();
    ::testing::internal::GetCapturedStderr();

    EXPECT_EQ(1u, writes) << "writes of the committed page in one frame search";
    EXPECT_EQ(version_of(FRAMES, 0), describe(bytes));
}
#endif

#ifdef __linux__
TEST_F(BufferManagerEviction, TwoFlushesWriteTheVersionsOfAPageInOrder)
{
    if (!HeldWriter::supported()) {
        GTEST_SKIP() << HELD_WRITES_UNSUPPORTED;
    }
    uint64_t newest = 0;
    {
        auto system = start_system();
        const FileId file_id = file_manager.get_file_id(FILE_NAME);

        commit_page(file_id, 0);
        // One flush takes that version out of the queue and starts writing
        // it, without the buffer's lock.
        HeldWriter first_flush([] { buffer_manager.try_flush_page(); });
        ASSERT_TRUE(first_flush.wait_for_write()) << "the flush did not start writing page 0";

        // A newer version commits, and a second flush starts while the first
        // write has not ended. If it did not wait for the first flush, it
        // would write the newer version now, and the older one would land
        // over it when the first write ends.
        newest = commit_page(file_id, 0);
        auto second_flush = std::async(std::launch::async, [] { buffer_manager.try_flush_page(); });
        second_flush.wait_for(std::chrono::milliseconds(500));
        EXPECT_TRUE(first_flush.let_the_write_through()) << "the kernel did not let the write go on";
        first_flush.join();
        second_flush.get();

        drain_flush_queue();
        EXPECT_EQ(version_of(0, newest), describe(on_disk(0))) << "an older version was written over a newer one";
    }
    EXPECT_EQ(version_of(0, newest), describe(on_disk(0)));
}
#endif

// Fills the buffer with two committed pages that cannot be written and two
// pinned pages, and asks for one more. Runs in the child process of the death
// test below.
void ask_for_a_page_when_the_committed_ones_cannot_be_written(const fs::path& db)
{
    System system(db.string(), 8 * MIB, 8 * MIB, FRAMES * Page::SIZE, 8 * MIB, 8 * MIB, 8 * MIB, 1);
    const FileId file_id = file_manager.get_file_id(FILE_NAME);
    commit_page(file_id, 0);
    commit_page(file_id, 1);
    FailingWrites failing(file_id, db / FILE_NAME);
    Query reader(false);
    buffer_manager.get_page_readonly(file_id, 2);
    buffer_manager.get_page_readonly(file_id, 3);
    buffer_manager.get_page_readonly(file_id, 4);
}

TEST_F(BufferManagerEviction, StopsNamingTheWriteThatFailed)
{
    EXPECT_EXIT(
        ask_for_a_page_when_the_committed_ones_cannot_be_written(db),
        ::testing::ExitedWithCode(EXIT_FAILURE),
        "to make room: Could not write page"
    );
}

TEST_F(BufferManagerEviction, KeepsACommittedPageQueuedWhenItsWriteFails)
{
    uint64_t version = 0;
    {
        auto system = start_system();
        const FileId file_id = file_manager.get_file_id(FILE_NAME);

        version = commit_page(file_id, 0);
        {
            FailingWrites failing(file_id, db / FILE_NAME);
            try {
                buffer_manager.try_flush_page();
                ADD_FAILURE() << "the write did not fail";
            } catch (const std::runtime_error& e) {
                EXPECT_NE(std::string::npos, std::string(e.what()).find("Could not write page 0 of file")) << e.what();
            }
        }
        // The disk works again: the flush must still have the page.
        drain_flush_queue();
        EXPECT_EQ(version_of(0, version), describe(on_disk(0))) << "the page left the queue when its write failed";
    }
    EXPECT_EQ(version_of(0, version), describe(on_disk(0)));
}

TEST_F(BufferManagerEviction, ClosesWhenTheCommittedPagesCannotBeWritten)
{
    {
        auto system = start_system();
        const FileId file_id = file_manager.get_file_id(FILE_NAME);

        commit_page(file_id, 0);
        commit_page(file_id, 1);
        FailingWrites failing(file_id, db / FILE_NAME);
        ::testing::internal::CaptureStderr();
        // Writes what the flush did not reach, and has to stop trying.
        system.reset();
        const std::string errors = ::testing::internal::GetCapturedStderr();
        EXPECT_NE(std::string::npos, errors.find("2 committed pages")) << errors;
        EXPECT_NE(std::string::npos, errors.find("Could not write page 0 of file")) << errors;
    }
    EXPECT_EQ(version_of(0, 0), describe(on_disk(0)));
    EXPECT_EQ(version_of(1, 0), describe(on_disk(1)));
}

} // namespace
