#include <gtest/gtest.h>

#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <string>
#include <thread>

#include "query/interruption_flag.h"
#include "query/query_context.h"
#include "system/buffer_manager.h"
#include "system/system.h"

TEST(InterruptionFlag, ReadsTheAtomicFlagOfTheWorker)
{
    std::atomic<bool> shared { false };
    InterruptionFlag flag(&shared);
    EXPECT_FALSE(*flag);
    std::thread writer([&shared] { shared = true; });
    writer.join();
    EXPECT_TRUE(*flag);
}

TEST(InterruptionFlag, ReadsALocalFlag)
{
    bool local = false;
    InterruptionFlag flag(&local);
    EXPECT_FALSE(*flag);
    local = true;
    EXPECT_TRUE(*flag);
}

TEST(InterruptionFlag, EmptyComparesEqualToNullptr)
{
    InterruptionFlag empty;
    InterruptionFlag none(nullptr);
    bool local = false;
    EXPECT_TRUE(empty == nullptr);
    EXPECT_TRUE(none == nullptr);
    EXPECT_TRUE(InterruptionFlag(&local) != nullptr);
}

TEST(QueryContextPrepare, InterruptsAQueryStartedAfterTheShutdownBegan)
{
    namespace fs = std::filesystem;
    constexpr uint64_t MIB = 1024ull * 1024;
    const fs::path db = fs::temp_directory_path() / ("mdb_prepare_shutdown_" + std::to_string(::getpid()));
    fs::remove_all(db);
    fs::create_directories(db);
    {
        System system(db.string(), 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 1);
        QueryContext& ctx = get_query_ctx();
        {
            auto scope = buffer_manager.init_version_readonly();
            ctx.thread_info.interruption_requested = true;
            ctx.prepare(*scope, std::chrono::seconds(60));
            EXPECT_FALSE(ctx.thread_info.interruption_requested) << "a query starts uninterrupted";
        }
        // What the server's shutdown sets for every worker.
        ctx.thread_info.shutting_down = true;
        {
            auto scope = buffer_manager.init_version_readonly();
            ctx.prepare(*scope, std::chrono::seconds(60));
            EXPECT_TRUE(ctx.thread_info.interruption_requested)
                << "a query started after the shutdown began must stop at once";
        }
    }
    QueryContext::set_query_ctx(nullptr);
    fs::remove_all(db);
}
