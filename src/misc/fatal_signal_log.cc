#include "misc/fatal_signal_log.h"

#include <execinfo.h>
#include <pthread.h>
#include <signal.h>
#include <unistd.h>

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <exception>

namespace {

constexpr size_t QUERY_CAPACITY = 4096;
constexpr size_t ALT_STACK_SIZE = 64 * 1024;
constexpr int MAX_FRAMES = 64;
constexpr uint32_t NO_WORKER = UINT32_MAX;
constexpr int FATAL_SIGNALS[] = { SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGABRT };
// A report takes milliseconds. A reporting thread still writing after this
// long is stuck, in a write to a stderr nobody reads or in a lock the
// backtrace needs that a parked thread holds, and an alarm ends the process.
constexpr unsigned REPORT_SECONDS = 10;
// Longer than the alarm, so a stuck report still ends the process by the
// signal it names; it decides only if the alarm cannot be delivered.
constexpr unsigned WAIT_SECONDS = REPORT_SECONDS + 2;

thread_local char current_query[QUERY_CAPACITY];
thread_local size_t current_query_length = 0;
thread_local uint32_t current_worker = NO_WORKER;
thread_local bool thread_prepared = false;
thread_local bool thread_reporting = false;

// Set by the first thread that enters the handler; only that thread writes a
// report. The handler reads and writes it, so it must not take a lock.
std::atomic<bool> report_started { false };
static_assert(std::atomic<bool>::is_always_lock_free, "the signal handler needs a lock-free flag");

// The signal of the report being written, which the alarm ends the process by.
std::atomic<int> reported_signal { 0 };
static_assert(std::atomic<int>::is_always_lock_free, "the alarm handler needs a lock-free signal");

// The terminate handler install() replaced: libstdc++'s default, which prints
// the exception that escaped and aborts.
std::terminate_handler previous_terminate = nullptr;

void write_all(const char* data, size_t length) noexcept
{
    while (length > 0) {
        ssize_t written = ::write(STDERR_FILENO, data, length);
        if (written <= 0) {
            return;
        }
        data += written;
        length -= static_cast<size_t>(written);
    }
}

void write_text(const char* text) noexcept
{
    write_all(text, std::strlen(text));
}

void write_number(uint64_t value) noexcept
{
    char digits[24];
    size_t start = sizeof digits;
    do {
        digits[--start] = static_cast<char>('0' + value % 10);
        value /= 10;
    } while (value > 0 && start > 0);
    write_all(digits + start, sizeof digits - start);
}

// Ends the process by the default action of the signal, so the exit status
// and the core dump are the signal's. The handler runs with the signal
// blocked, so it is unblocked to be delivered here and not on return.
void end_by(int signal_number) noexcept
{
    ::signal(signal_number, SIG_DFL);
    sigset_t only_this;
    sigemptyset(&only_this);
    sigaddset(&only_this, signal_number);
    ::pthread_sigmask(SIG_UNBLOCK, &only_this, nullptr);
    ::raise(signal_number);
}

// The report did not finish in REPORT_SECONDS. Runs on whichever thread the
// alarm reaches, and ends the process as the finished report would have.
void on_report_alarm(int)
{
    end_by(reported_signal.load());
}

// Called by the reporting thread before its first write. The disposition is
// set only now, so the server's own SIGALRM keeps its default until a fault.
void arm_report_alarm(int signal_number) noexcept
{
    reported_signal.store(signal_number);
    struct sigaction action;
    std::memset(&action, 0, sizeof action);
    action.sa_handler = &on_report_alarm;
    sigfillset(&action.sa_mask);
    action.sa_flags = SA_ONSTACK;
    ::sigaction(SIGALRM, &action, nullptr);
    ::alarm(REPORT_SECONDS);
}

// Parks a thread that faulted while another thread writes its report.
// Returning at once would run the faulting instruction again, or let abort()
// raise SIGABRT with the default action, and either would end the process
// before that report is complete. The wait is bounded: if the reporting
// thread never finishes and the alarm does not end the process either, this
// thread ends it by its own signal.
void wait_for_the_reporting_thread(int signal_number) noexcept
{
    // Every signal but the alarm is blocked, so nothing else runs on this
    // thread or cuts the wait short, and the alarm may still land here.
    sigset_t all_but_alarm;
    sigfillset(&all_but_alarm);
    sigdelset(&all_but_alarm, SIGALRM);
    ::pthread_sigmask(SIG_SETMASK, &all_but_alarm, nullptr);
    for (unsigned second = 0; second < WAIT_SECONDS; ++second) {
        ::sleep(1);
    }
    end_by(signal_number);
}

void on_fatal_signal(int signal_number)
{
    if (thread_reporting) {
        // This thread aborted while writing its report (abort() unblocks
        // SIGABRT before raising it): waiting would wait for itself forever.
        end_by(signal_number);
        return;
    }
    if (report_started.exchange(true)) {
        wait_for_the_reporting_thread(signal_number);
        return;
    }
    thread_reporting = true;
    arm_report_alarm(signal_number);
    write_text("\nFATAL SIGNAL ");
    write_number(static_cast<uint64_t>(signal_number));
    if (current_worker != NO_WORKER) {
        write_text(" in worker ");
        write_number(current_worker);
    }
    write_text("\n");
    if (current_query_length > 0) {
        write_text("last query started on this thread:\n");
        write_all(current_query, current_query_length);
        write_text("\n");
    }
    void* frames[MAX_FRAMES];
    int count = ::backtrace(frames, MAX_FRAMES);
    ::backtrace_symbols_fd(frames, count, STDERR_FILENO);
    end_by(signal_number);
}

// std::terminate prints its message before abort() reaches the signal
// handler, so a terminate during another thread's report would write that
// message into the report. Once a report has started the message is skipped
// and this thread aborts at once, to wait in the handler like any other.
[[noreturn]] void on_terminate()
{
    if (!report_started.load() && previous_terminate != nullptr) {
        previous_terminate();
    }
    std::abort();
}

} // namespace

namespace FatalSignalLog {

void install()
{
    // backtrace() loads its unwinder on the first call, which allocates; that
    // must happen here and not inside the handler.
    void* warm_up[1];
    ::backtrace(warm_up, 1);

    struct sigaction action;
    std::memset(&action, 0, sizeof action);
    action.sa_handler = &on_fatal_signal;
    // Blocked while the report is written. SIGPIPE: writing to a stderr pipe
    // whose reader is gone would otherwise end the process by SIGPIPE, which
    // leaves no core and hides the fault. The fatal signals: a fault inside
    // the handler is then delivered with the default action, instead of
    // entering the handler again to wait for a report this thread would never
    // finish.
    sigemptyset(&action.sa_mask);
    sigaddset(&action.sa_mask, SIGPIPE);
    for (int signal_number : FATAL_SIGNALS) {
        sigaddset(&action.sa_mask, signal_number);
    }
    // No SA_RESETHAND: it resets the action for the whole process, so a second
    // thread faulting during the first report would end the process at once.
    action.sa_flags = SA_ONSTACK;
    for (int signal_number : FATAL_SIGNALS) {
        ::sigaction(signal_number, &action, nullptr);
    }
    const std::terminate_handler previous = std::set_terminate(&on_terminate);
    if (previous != &on_terminate) {
        previous_terminate = previous;
    }
    prepare_thread();
}

void prepare_thread()
{
    if (!installed_in_this_build || thread_prepared) {
        return;
    }
    stack_t stack;
    // Kept for the life of the thread, which is the life of the server.
    stack.ss_sp = std::malloc(ALT_STACK_SIZE);
    if (stack.ss_sp == nullptr) {
        return;
    }
    stack.ss_size = ALT_STACK_SIZE;
    stack.ss_flags = 0;
    if (::sigaltstack(&stack, nullptr) == 0) {
        thread_prepared = true;
    } else {
        std::free(stack.ss_sp);
    }
}

void set_current_worker(uint32_t worker)
{
    current_worker = worker;
}

void set_current_query(uint32_t worker, const char* text, size_t length)
{
    current_worker = worker;
    const size_t copied = length < QUERY_CAPACITY ? length : QUERY_CAPACITY;
    std::memcpy(current_query, text, copied);
    current_query_length = copied;
}

} // namespace FatalSignalLog
