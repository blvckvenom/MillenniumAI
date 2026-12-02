#pragma once

#include <cstdint>
#include <exception>
#include <ostream>
#include <string>

#include "misc/logger.h"
#include "network/server/session/http/response/return_codes_helper.h"
#include "query/exceptions.h"

namespace MDBServer {

// How building the plan of one query failed. A session builds the plan in a
// handler of an asio worker, and an exception that leaves that handler only
// reaches the worker's loop, which logs it and leaves the client without an
// answer. So every session catches whatever building the plan throws, with
// catch (...), and answers it with these two functions instead of naming the
// exceptions it expects.
struct PlanError {
    enum class Kind {
        parse_error, // the text does not parse: 400
        query_error, // the query is not one the server can run: 400
        interrupted, // cancelled, timed out or stopped by the shutdown before it ran: 408
        error,       // anything else is a fault of the server: 500
    };

    Kind kind;
    std::string message;
};

// Describes the exception being handled. It rethrows that exception to tell
// its type, so it must be called from inside a catch block.
inline PlanError current_plan_error()
{
    try {
        throw;
    } catch (const QueryParsingException& e) {
        return { PlanError::Kind::parse_error,
                 "Parsing Exception. Line " + std::to_string(e.line) + ", col: " + std::to_string(e.column)
                     + ": " + e.what() };
    } catch (const QueryException& e) {
        return { PlanError::Kind::query_error, e.what() };
    } catch (const InterruptedException& e) {
        return { PlanError::Kind::interrupted, e.what() };
    } catch (const std::exception& e) {
        // LogicException, QueryExecutionException and what the standard
        // library or a dependency throws.
        return { PlanError::Kind::error, e.what() };
    } catch (...) {
        return { PlanError::Kind::error, "Unknown server error during plan construction" };
    }
}

// Logs the error and answers the client with the status of its kind.
inline void send_plan_error(std::ostream& os, const PlanError& error, uint64_t worker, const std::string& query)
{
    switch (error.kind) {
    case PlanError::Kind::parse_error:
        logger.error() << error.message << "\nQuery:\n" << query;
        return send_bad_request(os, error.message);
    case PlanError::Kind::query_error:
        logger.error() << "Worker " << worker << ": " << error.message;
        return send_bad_request(os, error.message);
    case PlanError::Kind::interrupted:
        logger.error() << "Worker " << worker << " interrupted while building the plan: " << error.message;
        return send_timeout(os);
    case PlanError::Kind::error:
        logger.error() << "Worker " << worker << " plan-time error: " << error.message;
        return send_internal_error(os, error.message);
    }
}

} // namespace MDBServer
