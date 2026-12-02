#include <gtest/gtest.h>

#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <thread>

#include "misc/fatal_signal_log.h"

namespace {

// Fills the pipe stderr points at with 'f', so the next write blocks until
// the pipe is read.
void fill_stderr()
{
    const int flags = ::fcntl(STDERR_FILENO, F_GETFL);
    ::fcntl(STDERR_FILENO, F_SETFL, flags | O_NONBLOCK);
    char block[4096];
    std::memset(block, 'f', sizeof block);
    for (size_t chunk : { sizeof block, size_t { 1 } }) {
        while (::write(STDERR_FILENO, block, chunk) > 0) { }
        if (errno != EAGAIN) {
            std::_Exit(98);
        }
    }
    ::fcntl(STDERR_FILENO, F_SETFL, flags);
}

// Points stderr at a pipe and fills it. Returns the read end, which nothing
// reads unless the caller does.
int stderr_into_a_full_pipe()
{
    int ends[2];
    if (::pipe(ends) != 0 || ::dup2(ends[1], STDERR_FILENO) < 0) {
        std::_Exit(98);
    }
    fill_stderr();
    return ends[0];
}

// Runs body in a child whose stderr is a full pipe. After the delay the pipe
// is copied to this process's stderr, without the filler, until the child
// ends; reading it from here keeps whatever the child wrote last. Returns the
// child's wait status.
template <typename Body>
int run_with_stderr_stalled(Body body, std::chrono::milliseconds delay)
{
    int ends[2];
    if (::pipe(ends) != 0) {
        std::_Exit(98);
    }
    const pid_t child = ::fork();
    if (child == 0) {
        ::close(ends[0]);
        ::dup2(ends[1], STDERR_FILENO);
        ::close(ends[1]);
        fill_stderr();
        body();
        std::_Exit(97);
    }
    ::close(ends[1]);
    std::this_thread::sleep_for(delay);
    char buffer[4096];
    bool in_filler = true;
    for (;;) {
        const ssize_t n = ::read(ends[0], buffer, sizeof buffer);
        if (n <= 0) {
            break;
        }
        ssize_t start = 0;
        while (in_filler && start < n && buffer[start] == 'f') {
            ++start;
        }
        in_filler = in_filler && start == n;
        if (::write(STDERR_FILENO, buffer + start, static_cast<size_t>(n - start)) < 0) {
            break;
        }
    }
    int status = 0;
    ::waitpid(child, &status, 0);
    return status;
}

} // namespace

TEST(FatalSignalLogDeathTest, ReportsTheLastQueryAndDiesByTheSignal)
{
    EXPECT_EXIT(
        {
            FatalSignalLog::install();
            const char query[] = "MATCH (n) RETURN n.k";
            FatalSignalLog::set_current_query(3, query, sizeof query - 1);
            std::raise(SIGSEGV);
        },
        ::testing::KilledBySignal(SIGSEGV),
        "FATAL SIGNAL 11 in worker 3.*MATCH \\(n\\) RETURN n\\.k"
    );
}

TEST(FatalSignalLogDeathTest, TruncatesALongQuery)
{
    // Exactly 4096 q between two newlines: one more q, or a query cut shorter,
    // does not match.
    const std::string expected = "FATAL SIGNAL 6 in worker 0\nlast query started on this thread:\n"
                               + std::string(4096, 'q') + "\n";
    EXPECT_EXIT(
        {
            FatalSignalLog::install();
            std::string query(100000, 'q');
            FatalSignalLog::set_current_query(0, query.data(), query.size());
            std::raise(SIGABRT);
        },
        ::testing::KilledBySignal(SIGABRT),
        expected
    );
}

TEST(FatalSignalLogDeathTest, NamesTheWorkerBeforeItsFirstQuery)
{
    EXPECT_EXIT(
        {
            FatalSignalLog::install();
            FatalSignalLog::set_current_worker(5);
            std::raise(SIGSEGV);
        },
        ::testing::KilledBySignal(SIGSEGV),
        "FATAL SIGNAL 11 in worker 5\n"
    );
}

TEST(FatalSignalLogDeathTest, AStalledReportStillEndsByItsSignal)
{
    // The report blocks on its first write, and nothing ever reads stderr. A
    // second thread faults with another signal meanwhile. The process must
    // end, and by the first signal: the alarm fires before the second thread
    // stops waiting.
    EXPECT_EXIT(
        {
            stderr_into_a_full_pipe();
            FatalSignalLog::install();
            std::thread second([] {
                std::this_thread::sleep_for(std::chrono::milliseconds(300));
                std::raise(SIGFPE);
            });
            FatalSignalLog::set_current_worker(1);
            std::raise(SIGSEGV);
        },
        ::testing::KilledBySignal(SIGSEGV),
        ""
    );
}

TEST(FatalSignalLogDeathTest, KeepsTheDefaultTerminateMessage)
{
    EXPECT_EXIT(
        {
            FatalSignalLog::install();
            FatalSignalLog::set_current_worker(2);
            try {
                throw std::runtime_error("escaped");
            } catch (...) {
                std::terminate();
            }
        },
        ::testing::KilledBySignal(SIGABRT),
        "terminate called after throwing an instance of 'std::runtime_error'\n"
        "  what\\(\\):  escaped\n\nFATAL SIGNAL 6 in worker 2\n"
    );
}

TEST(FatalSignalLogDeathTest, KeepsTheTerminateMessageOutOfAReport)
{
    // The report stalls on a full stderr, and meanwhile a second thread lets
    // an exception escape. Once stderr drains, only the report may reach it,
    // whole: its header, its query and nothing but frame lines after them.
    EXPECT_EXIT(
        {
            const int status = run_with_stderr_stalled(
                [] {
                    FatalSignalLog::install();
                    std::thread terminating([] {
                        std::this_thread::sleep_for(std::chrono::milliseconds(300));
                        try {
                            throw std::runtime_error("escaped");
                        } catch (...) {
                            std::terminate();
                        }
                    });
                    const char query[] = "QUERY-1";
                    FatalSignalLog::set_current_query(1, query, sizeof query - 1);
                    std::raise(SIGSEGV);
                },
                std::chrono::milliseconds(1000)
            );
            std::_Exit(WIFSIGNALED(status) && WTERMSIG(status) == SIGSEGV ? 0 : 1);
        },
        ::testing::ExitedWithCode(0),
        "^\nFATAL SIGNAL 11 in worker 1\nlast query started on this thread:\nQUERY-1\n"
        "([^\n]*\\[0x[0-9a-f]+\\]\n)+$"
    );
}
