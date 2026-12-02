#pragma once

#include <atomic>

#include "query/exceptions.h"
#include "query/query_context.h"

// Building the plan of a query can cost far more than reading its text:
// rewriting a filter into a conjunction of disjunctions doubles it for every
// OR of ANDs, the automaton of a path can grow exponentially with the path,
// and the join optimizer copies the plan built so far for every candidate of
// every step. Execution stops when the query's interruption flag is raised,
// by its timeout, a cancel request or the shutdown. The loops that build the
// plan check the same flag, at intervals of bounded work, so the timeout
// bounds them too and the session answers 408 as for an interrupted
// execution.
//
// Every session builds the plan after prepare() gave the query its flag.
// Before that the flag is still the worker's previous query's, which the
// timeout thread raises once that query's timeout has passed.
namespace PlanInterruption {

// Throws InterruptedException when the query being planned was interrupted.
// A thread without a query context, as in the unit tests and the tools, is
// never interrupted.
inline void check()
{
    const QueryContext* query_ctx = QueryContext::_query_ctx;
    if (query_ctx != nullptr && query_ctx->thread_info.interruption_requested.load(std::memory_order_relaxed)) {
        throw InterruptedException();
    }
}

} // namespace PlanInterruption
