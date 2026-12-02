#pragma once

#include <cstddef>
#include <cstdint>

// Leaves a record when a synchronous signal or an abort ends the server: the
// signal, the worker, the last query that worker started and a backtrace,
// written to stderr from fixed buffers. It does not keep the process alive:
// the handler restores the default action and raises the signal again, so the
// exit status and any core dump are the signal's. When several threads fault
// together, the first one writes the only report and the others wait for it
// to end the process. The report and the wait are both bounded: a report that
// cannot finish, because stderr is never read or a lock the backtrace needs is
// held, still ends the process by its signal within seconds.
namespace FatalSignalLog {

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
// Under AddressSanitizer or ThreadSanitizer their handlers report the crash
// and this one would replace them.
constexpr bool installed_in_this_build = false;
#else
constexpr bool installed_in_this_build = true;
#endif

// Installs the handler for SIGSEGV, SIGBUS, SIGFPE, SIGILL and SIGABRT and
// prepares the calling thread. Call once, before the worker threads start.
// Also installs a terminate handler that keeps the default one's message,
// except during a report, where that message would split its lines.
void install();

// Gives the calling thread its own signal stack, so the handler can still run
// after that thread exhausted its stack. Call first in every worker thread.
// Does nothing when installed_in_this_build is false: the sanitizer owns each
// thread's alternate stack and unmaps it when the thread exits, which fails on
// a replaced one.
void prepare_thread();

// Records the worker the calling thread serves, so a fault before its first
// query, or on a server that records no queries, still names the worker.
void set_current_worker(uint32_t worker);

// Records the query the calling thread starts. The text is copied, truncated,
// into a fixed buffer of the thread, which is all the handler reads.
void set_current_query(uint32_t worker, const char* text, size_t length);

} // namespace FatalSignalLog
