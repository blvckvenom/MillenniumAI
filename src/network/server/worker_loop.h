#pragma once

#include <cstdint>
#include <exception>
#include <string>

#include <boost/asio/io_context.hpp>

#include "misc/logger.h"

namespace MDBServer {

// How many exceptions in a row may leave the handlers of one worker before
// the worker gives up. One escaped exception is one request answered badly
// at worst; a run of them with no handler completing in between means the
// worker itself cannot serve.
constexpr uint32_t MAX_CONSECUTIVE_HANDLER_FAILURES = 100;

// Runs the handlers of `io_context` on the calling thread until it is
// stopped or runs out of work, as io_context::run() does. An exception that
// a handler lets escape leaves run_one(), and leaving the thread function of
// a worker it would end the process for the sake of one request. It is
// logged instead, and the thread goes back to the io_context, which takes
// it back without a restart(). The handlers are run one at a time so that
// each one that completes resets the count of failures: only
// `max_consecutive_failures` failures in a row let the exception through,
// and then it ends the process as before, through std::terminate and the
// fatal signal log. Signals such as SIGSEGV never reach this loop.
inline void run_worker(boost::asio::io_context& io_context, uint32_t worker, uint32_t max_consecutive_failures)
{
    uint32_t consecutive_failures = 0;

    // Logs one failure and tells whether it is the last one allowed.
    const auto give_up_after = [&](const std::string& what) {
        ++consecutive_failures;
        logger.error() << "Worker " << worker << ": a handler let an exception escape (" << consecutive_failures
                       << " in a row): " << what;
        if (consecutive_failures < max_consecutive_failures) {
            return false;
        }
        logger.error() << "Worker " << worker << " stops after " << consecutive_failures
                       << " failures in a row with no handler completing";
        return true;
    };

    while (true) {
        try {
            if (io_context.run_one() == 0) {
                return;
            }
            consecutive_failures = 0;
        } catch (const std::exception& e) {
            if (give_up_after(e.what())) {
                throw;
            }
        } catch (...) {
            if (give_up_after("unknown exception")) {
                throw;
            }
        }
    }
}

} // namespace MDBServer
