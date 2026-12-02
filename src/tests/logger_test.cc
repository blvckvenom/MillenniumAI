#include <gtest/gtest.h>

#include <cstdlib>
#include <iostream>
#include <ostream>
#include <streambuf>
#include <string>
#include <thread>

#include "misc/ablation_registry.h"
#include "misc/logger.h"

namespace {

// Keeps what is written to it and, at every write, whether another thread
// could take the logger's lock at that moment. A thread may not try_lock a
// mutex it already owns, so the probe asks from a thread of its own.
class LockProbe : public std::streambuf {
public:
    std::string text;
    bool written_without_lock = false;

protected:
    std::streamsize xsputn(const char* s, std::streamsize n) override
    {
        probe();
        text.append(s, static_cast<size_t>(n));
        return n;
    }

    int_type overflow(int_type c) override
    {
        if (!traits_type::eq_int_type(c, traits_type::eof())) {
            probe();
            text.push_back(traits_type::to_char_type(c));
        }
        return traits_type::not_eof(c);
    }

private:
    void probe()
    {
        std::thread([this] {
            if (Logger::mutex.try_lock()) {
                written_without_lock = true;
                Logger::mutex.unlock();
            }
        }).join();
    }
};

} // namespace

// The server prints its banners and its shutdown line with this while the
// workers log to the same stream, so the text has to go out as given and
// under the lock the log lines take.
TEST(Logger, WritesUnformattedTextUnderTheLoggerLock)
{
    const bool print_category = Logger::print_category;
    const bool print_time = Logger::print_time;
    Logger::print_category = true;
    Logger::print_time = true;

    LockProbe probe;
    std::ostream os(&probe);
    Logger::write_unformatted(os, "\nTo terminate the server, press Ctrl+C\n");

    Logger::print_category = print_category;
    Logger::print_time = print_time;

    EXPECT_EQ(probe.text, "\nTo terminate the server, press Ctrl+C\n");
    EXPECT_FALSE(probe.written_without_lock);
}

// A worker that reads a switch for the first time prints its [ABLATION] line
// to the standard error while other workers write their error lines there, so
// the line takes the lock they take. Its text is what run logs are matched
// against, so it must come out exactly as before. The value changes on every
// run of the test because the registry declares a value only once.
TEST(Logger, WritesAblationLinesUnderTheLoggerLock)
{
    static int run = 0;
    const char* name = "MDB_TEST_ABLATION_UNDER_LOGGER_LOCK";
    const std::string value = "v" + std::to_string(++run);
    ::setenv(name, value.c_str(), 1);

    LockProbe probe;
    std::streambuf* previous = std::cerr.rdbuf(&probe);
    const std::string resolved = Ablation::watch(name, "");
    std::cerr.rdbuf(previous);
    ::unsetenv(name);

    EXPECT_EQ(resolved, value);
    EXPECT_EQ(probe.text, "[ABLATION] " + std::string(name) + "=" + value + " source=env volatile=yes\n");
    EXPECT_FALSE(probe.written_without_lock);
}
