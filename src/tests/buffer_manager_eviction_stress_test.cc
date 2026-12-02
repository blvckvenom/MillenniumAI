// Readers, a writer and the periodic flush on a versioned page buffer much
// smaller than the file, so that every page request makes the clock take a
// frame from some other page.
//
// Each reader query holds one page pinned while it reads others, the way an
// index scan holds its current leaf. Every page it sees must be the version
// that was committed last before the query began, and the page it holds must
// keep its bytes until it unpins it. The writer commits a few pages at a time
// and rolls back now and then; a rolled back version must never be seen. When
// the buffer is destroyed, the file must hold the last committed version of
// every page. The test runs with a thread that drains the write queue, as the
// server's main thread does; with two; and without one, where every committed
// page reaches the file through the clock or the destructor.
//
// The run with two threads does not check that they take turns, as they must
// so that two versions of a page never reach the file out of order: with the
// flush's mutex removed it passed every run. The window is one pwrite, and
// missing turns are no data race that ThreadSanitizer reports. That order is
// checked by BufferManagerEviction.TwoFlushesWriteTheVersionsOfAPageInOrder,
// which holds one write unfinished while the other flush runs.
//
// The buffer must not run out of frames, or it stops the process: the writer
// waits whenever a running reader query is too many versions behind it, which
// bounds the old versions that queries still read (see MAX_VERSIONS_BEHIND).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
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

constexpr char FILE_NAME[] = "eviction_stress.dat";

constexpr uint64_t MIB = 1024ull * 1024;

constexpr uint64_t PAGES = 384;

// Pages that the writer and the readers pick half of the time, so that
// readers often meet pages with several versions in the buffer.
constexpr uint64_t HOT_PAGES = 8;

constexpr uint64_t FRAMES = 96;

constexpr int READERS = 4;

constexpr int COMMITS = 4000;

constexpr int PAGES_PER_WRITE = 3;

constexpr int READS_PER_QUERY = 12;

// Every this many writes, the writer rolls back instead of committing.
constexpr int ROLLBACK_EVERY = 7;

// A write starts only if no running reader query is more than this many
// versions older than the write. A query keeps, for each page written after it
// began, the version it reads and the versions that follow it in the buffer;
// so with this bound at most 2 * PAGES_PER_WRITE frames per write it predates
// are held, plus the two pages each reader pins and the head and tail of the
// chain that the writer pins while it asks for a frame. Bounding instead by
// the queries a reader has finished let a reader that stalls inside a query
// fall any number of versions behind (on one or two CPUs, often enough to
// exhaust the buffer).
constexpr uint64_t MAX_VERSIONS_BEHIND = 12;

static_assert(
    2 * PAGES_PER_WRITE * MAX_VERSIONS_BEHIND + 2 * READERS + 2 < FRAMES,
    "the frames that running queries can hold must fit in the buffer"
);

// Published by a reader that is not inside a query.
constexpr uint64_t NOT_IN_A_QUERY = UINT64_MAX;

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

std::string describe(const char* bytes)
{
    uint64_t page_number;
    uint64_t version;
    std::memcpy(&page_number, bytes, sizeof(page_number));
    std::memcpy(&version, bytes + 8, sizeof(version));
    std::string text = "page " + std::to_string(page_number) + " version " + std::to_string(version);
    if (std::memcmp(bytes, content(page_number, version).data(), Page::SIZE) != 0) {
        text += " with other bytes";
    }
    return text;
}

std::string version_of(uint64_t page_number, uint64_t version)
{
    return describe(content(page_number, version).data());
}

// Committed versions of every page, recorded by the writer before it commits.
// A version only counts for queries that begin after its commit, so a query
// that began earlier ignores the versions above its own.
class History {
public:
    History() :
        versions(PAGES)
    { }

    void record(uint64_t page_number, uint64_t version)
    {
        std::lock_guard<std::mutex> lck(mutex);
        versions[page_number].push_back(version);
    }

    // version of the page that a query at `query_version` must see
    uint64_t visible(uint64_t page_number, uint64_t query_version)
    {
        std::lock_guard<std::mutex> lck(mutex);
        uint64_t result = 0;
        for (auto v : versions[page_number]) {
            if (v <= query_version) {
                result = std::max(result, v);
            }
        }
        return result;
    }

private:
    std::mutex mutex;
    std::vector<std::vector<uint64_t>> versions;
};

// Collects failures from every thread; the first few are kept with details.
class Failures {
public:
    void add(const std::string& message)
    {
        count++;
        std::lock_guard<std::mutex> lck(mutex);
        if (first.size() < 10) {
            first.push_back(message);
        }
    }

    std::string report()
    {
        std::lock_guard<std::mutex> lck(mutex);
        std::string text;
        for (auto& message : first) {
            text += message + "\n";
        }
        return text;
    }

    std::atomic<uint64_t> count { 0 };

private:
    std::mutex mutex;
    std::vector<std::string> first;
};

uint64_t pick_page(std::mt19937_64& rng)
{
    if (rng() % 2 == 0) {
        return rng() % HOT_PAGES;
    }
    return rng() % PAGES;
}

class BufferManagerEvictionStress : public ::testing::Test {
protected:
    fs::path db;
    History history;
    Failures failures;
    std::atomic<bool> writer_done { false };
    // The server prepares query contexts under one mutex too: prepare()
    // draws from a generator shared by every context.
    std::mutex prepare_mutex;
    std::atomic<bool> stop_flush { false };
    std::vector<std::atomic<uint64_t>> queries_done = std::vector<std::atomic<uint64_t>>(READERS);
    // Version of the running query of each reader, or a lower bound of it.
    std::vector<std::atomic<uint64_t>> open_version = std::vector<std::atomic<uint64_t>>(READERS);
    // Version of the writer's last finished write, committed or rolled back:
    // every write moves the stable version up by one.
    std::atomic<uint64_t> last_write_version { 0 };

    void SetUp() override
    {
        const std::string test_name = ::testing::UnitTest::GetInstance()->current_test_info()->name();
        db = fs::temp_directory_path() / ("mdb_eviction_stress_" + std::to_string(::getpid()) + "_" + test_name);
        fs::remove_all(db);
        fs::create_directories(db);
        for (auto& version : open_version) {
            version = NOT_IN_A_QUERY;
        }
        std::ofstream out(db / FILE_NAME, std::ios::binary);
        for (uint64_t p = 0; p < PAGES; ++p) {
            const auto bytes = content(p, 0);
            out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        }
    }

    void TearDown() override
    {
        fs::remove_all(db);
    }

    void prepare(QueryContext& ctx, BufferManager::VersionScope& scope)
    {
        std::lock_guard<std::mutex> lck(prepare_mutex);
        ctx.prepare(scope, std::chrono::seconds(600));
    }

    // Checks a page a query at `query_version` got from the buffer.
    void check_seen(const Page& page, uint64_t page_number, uint64_t query_version, const char* what)
    {
        const auto expected = version_of(page_number, history.visible(page_number, query_version));
        const auto seen = describe(page.get_bytes());
        if (seen != expected) {
            failures.add(
                std::string(what) + ": a query at version " + std::to_string(query_version) + " saw " + seen
                + ", expected " + expected
            );
        }
    }

    void reader(int index, FileId file_id)
    {
        QueryContext ctx;
        ctx.thread_info.worker_index = index;
        QueryContext::set_query_ctx(&ctx);
        std::mt19937_64 rng(1000 + index);

        while (!writer_done || queries_done[index] < 20) {
            // Published before the scope opens: the scope opens at the stable
            // version, which is never below the writer's last finished write.
            open_version[index] = last_write_version.load();
            auto scope = buffer_manager.init_version_readonly();
            prepare(ctx, *scope);
            const uint64_t version = ctx.result_version;
            open_version[index] = version;

            const uint64_t held_number = pick_page(rng);
            Page& held = buffer_manager.get_page_readonly(file_id, held_number);
            check_seen(held, held_number, version, "held page");
            const std::vector<char> held_bytes(held.get_bytes(), held.get_bytes() + Page::SIZE);

            for (int i = 0; i < READS_PER_QUERY; i++) {
                const uint64_t p = pick_page(rng);
                Page& page = buffer_manager.get_page_readonly(file_id, p);
                check_seen(page, p, version, "page read");
                buffer_manager.unpin(page);

                if (std::memcmp(held.get_bytes(), held_bytes.data(), Page::SIZE) != 0
                    || held.get_page_number() != held_number)
                {
                    failures.add(
                        "held page " + std::to_string(held_number) + " changed under its pin into "
                        + describe(held.get_bytes())
                    );
                }
            }
            buffer_manager.unpin(held);
            scope.reset();
            open_version[index] = NOT_IN_A_QUERY;
            queries_done[index]++;
        }
        QueryContext::set_query_ctx(nullptr);
    }

    // Waits until no running reader query is more than MAX_VERSIONS_BEHIND
    // versions older than the write about to start, and until the slowest
    // reader has finished a query for every two writes, so that readers and
    // the writer keep interleaving.
    void wait_for_readers(int writes)
    {
        const uint64_t write_version = last_write_version + 1;
        while (true) {
            uint64_t slowest = UINT64_MAX;
            for (auto& done : queries_done) {
                slowest = std::min<uint64_t>(slowest, done);
            }
            uint64_t oldest = NOT_IN_A_QUERY;
            for (auto& version : open_version) {
                oldest = std::min<uint64_t>(oldest, version);
            }
            const bool within_buffer = oldest == NOT_IN_A_QUERY || write_version <= oldest + MAX_VERSIONS_BEHIND;
            if (within_buffer && slowest * 2 >= static_cast<uint64_t>(writes)) {
                return;
            }
            std::this_thread::yield();
        }
    }

    void writer(FileId file_id)
    {
        QueryContext ctx;
        ctx.thread_info.worker_index = READERS;
        QueryContext::set_query_ctx(&ctx);
        std::mt19937_64 rng(7);

        for (int w = 1; w <= COMMITS; w++) {
            wait_for_readers(w);

            auto scope = buffer_manager.init_version_editable();
            prepare(ctx, *scope);
            const uint64_t version = ctx.result_version;
            EXPECT_EQ(last_write_version + 1, version);
            const bool commit = w % ROLLBACK_EVERY != 0;

            std::vector<uint64_t> pages;
            while (pages.size() < PAGES_PER_WRITE) {
                const uint64_t p = pick_page(rng);
                if (std::find(pages.begin(), pages.end(), p) == pages.end()) {
                    pages.push_back(p);
                }
            }
            for (auto p : pages) {
                Page& page = buffer_manager.get_page_editable(file_id, p);
                std::memcpy(page.get_bytes(), content(p, version).data(), Page::SIZE);
                buffer_manager.unpin(page);
                if (commit) {
                    history.record(p, version);
                }
            }
            scope->commited = commit;
            scope.reset();
            last_write_version = version;
        }
        writer_done = true;
        QueryContext::set_query_ctx(nullptr);
    }

    void flusher()
    {
        while (!stop_flush) {
            while (buffer_manager.try_flush_page()) { }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    }

    void run(int flush_threads)
    {
        {
            System system(db.string(), 8 * MIB, 8 * MIB, FRAMES * Page::SIZE, 8 * MIB, 8 * MIB, 8 * MIB, READERS + 1);
            const FileId file_id = file_manager.get_file_id(FILE_NAME);

            std::vector<std::thread> threads;
            for (int i = 0; i < READERS; i++) {
                threads.emplace_back([this, i, file_id] { reader(i, file_id); });
            }
            threads.emplace_back([this, file_id] { writer(file_id); });
            std::vector<std::thread> flushers;
            for (int i = 0; i < flush_threads; i++) {
                flushers.emplace_back([this] { flusher(); });
            }
            for (auto& t : threads) {
                t.join();
            }
            stop_flush = true;
            for (auto& t : flushers) {
                t.join();
            }
        }

        EXPECT_EQ(0u, failures.count.load()) << failures.report();

        const int fd = ::open((db / FILE_NAME).c_str(), O_RDONLY);
        ASSERT_NE(-1, fd);
        std::vector<char> bytes(Page::SIZE);
        uint64_t wrong = 0;
        for (uint64_t p = 0; p < PAGES; ++p) {
            const auto n = ::pread(fd, bytes.data(), Page::SIZE, p * Page::SIZE);
            const auto expected = version_of(p, history.visible(p, UINT64_MAX));
            const auto on_disk = n == static_cast<ssize_t>(Page::SIZE) ? describe(bytes.data()) : "no page";
            if (on_disk != expected && wrong++ < 10) {
                ADD_FAILURE() << "on disk " << on_disk << ", last committed " << expected;
            }
        }
        ::close(fd);
        EXPECT_EQ(0u, wrong) << "pages whose last committed version is not in the file";
    }
};

TEST_F(BufferManagerEvictionStress, ReadersWriterAndPeriodicFlush)
{
    run(1);
}

// Only checks that two threads draining the queue break nothing else (see the
// comment at the top).
TEST_F(BufferManagerEvictionStress, ReadersWriterAndTwoFlushThreads)
{
    run(2);
}

TEST_F(BufferManagerEvictionStress, ReadersAndWriterWithoutAFlushThread)
{
    run(0);
}

} // namespace
