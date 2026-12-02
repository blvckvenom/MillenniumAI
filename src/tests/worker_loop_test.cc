#include <stdexcept>

#include <gtest/gtest.h>

#include <boost/asio/executor_work_guard.hpp>
#include <boost/asio/io_context.hpp>
#include <boost/asio/post.hpp>

#include "network/server/worker_loop.h"

using boost::asio::io_context;
using boost::asio::post;
using MDBServer::run_worker;

namespace {

// A handler that throws is one request gone wrong: the worker logs it and
// runs the next handler instead of ending the process.
TEST(WorkerLoopTest, AnExceptionFromAHandlerLeavesTheWorkerRunning)
{
    io_context io;
    bool next_ran = false;
    post(io, [] { throw std::runtime_error("End of file"); });
    post(io, [&] { next_ran = true; });
    EXPECT_NO_THROW(run_worker(io, 0, 3));
    EXPECT_TRUE(next_ran);
}

TEST(WorkerLoopTest, AnExceptionOfAnyTypeLeavesTheWorkerRunning)
{
    io_context io;
    bool next_ran = false;
    post(io, [] { throw 42; });
    post(io, [&] { next_ran = true; });
    EXPECT_NO_THROW(run_worker(io, 0, 3));
    EXPECT_TRUE(next_ran);
}

// Failures with a completed handler between them never add up to the bound.
TEST(WorkerLoopTest, FailuresBetweenCompletedHandlersDoNotAddUp)
{
    io_context io;
    int completed = 0;
    for (int i = 0; i < 5; i++) {
        post(io, [] { throw std::runtime_error("one bad request"); });
        post(io, [&] { completed++; });
    }
    EXPECT_NO_THROW(run_worker(io, 0, 2));
    EXPECT_EQ(completed, 5);
}

// A worker whose every handler fails cannot serve: at the bound the exception
// goes through, to end the process as it did before the loop existed.
TEST(WorkerLoopTest, FailuresInARowEndTheWorkerAtTheBound)
{
    io_context io;
    bool after_ran = false;
    for (int i = 0; i < 3; i++) {
        post(io, [] { throw std::runtime_error("always"); });
    }
    post(io, [&] { after_ran = true; });
    EXPECT_THROW(run_worker(io, 0, 3), std::runtime_error);
    EXPECT_FALSE(after_ran);
}

// Like run(), the loop returns once the io_context is stopped, even with work left.
TEST(WorkerLoopTest, ReturnsWhenTheIoContextStops)
{
    io_context io;
    auto work = boost::asio::make_work_guard(io);
    post(io, [&] { io.stop(); });
    EXPECT_NO_THROW(run_worker(io, 0, 3));
    EXPECT_TRUE(io.stopped());
}

} // namespace
