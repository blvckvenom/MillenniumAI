#include <sstream>
#include <stdexcept>
#include <string>

#include <gtest/gtest.h>

#include "network/server/session/http/response/plan_error.h"
#include "query/exceptions.h"

using namespace MDBServer;

namespace {

// Builds a plan the way the HTTP sessions do: whatever the build throws is
// caught with catch (...) and becomes the answer.
template<typename Build>
std::string answer_of(Build&& build)
{
    std::ostringstream os;
    try {
        build();
        send_ok(os);
    } catch (...) {
        send_plan_error(os, current_plan_error(), 0, "the query");
    }
    return os.str();
}

std::string status_line(const std::string& answer)
{
    return answer.substr(0, answer.find("\r\n"));
}

std::string body(const std::string& answer)
{
    const auto end_of_header = answer.find("\r\n\r\n");
    return end_of_header == std::string::npos ? "" : answer.substr(end_of_header + 4);
}

} // namespace

// What std::stoull threw for a SPARQL LIMIT wider than 64 bits. The session
// caught only the query exceptions while building the plan, so this one left
// the asio worker and the process aborted.
TEST(PlanErrorTest, StandardExceptionIsAServerError)
{
    const auto answer = answer_of([] { throw std::out_of_range("stoull"); });
    EXPECT_EQ(status_line(answer), "HTTP/1.1 500 Internal Server Error");
    EXPECT_EQ(body(answer), "stoull");
}

TEST(PlanErrorTest, QueryErrorsAreTheClientsError)
{
    const auto parse = answer_of([] { throw QueryParsingException("unexpected token", 3, 7); });
    EXPECT_EQ(status_line(parse), "HTTP/1.1 400 Bad Request");
    EXPECT_EQ(body(parse), "Parsing Exception. Line 3, col: 7: unexpected token");

    const auto query = answer_of([] { throw QueryException("LIMIT 1 is out of range"); });
    EXPECT_EQ(status_line(query), "HTTP/1.1 400 Bad Request");
    EXPECT_EQ(body(query), "LIMIT 1 is out of range");

    const auto semantic = answer_of([] { throw QuerySemanticException("x"); });
    EXPECT_EQ(status_line(semantic), "HTTP/1.1 400 Bad Request");

    const auto not_supported = answer_of([] { throw NotSupportedException("PathNegatedSet"); });
    EXPECT_EQ(status_line(not_supported), "HTTP/1.1 400 Bad Request");
}

// The build can be interrupted (cancelled, timed out, or stopped by the
// shutdown), and can meet an expected border case of the execution.
TEST(PlanErrorTest, InterruptionAndExecutionErrors)
{
    const auto interrupted = answer_of([] { throw InterruptedException(); });
    EXPECT_EQ(status_line(interrupted), "HTTP/1.1 408 Request Timeout");

    const auto execution = answer_of([] { throw QueryExecutionException("out of buffers"); });
    EXPECT_EQ(status_line(execution), "HTTP/1.1 500 Internal Server Error");
    EXPECT_EQ(body(execution), "Error in query execution: `out of buffers`.");

    const auto logic = answer_of([] { throw LogicException("broken invariant"); });
    EXPECT_EQ(status_line(logic), "HTTP/1.1 500 Internal Server Error");
    EXPECT_EQ(body(logic), "Logic Error: `broken invariant`.");
}

TEST(PlanErrorTest, AnythingThrownIsAnswered)
{
    const auto answer = answer_of([] { throw 42; });
    EXPECT_EQ(status_line(answer), "HTTP/1.1 500 Internal Server Error");
    EXPECT_EQ(body(answer), "Unknown server error during plan construction");
}

// The barrier returns, so the worker goes on to the next query.
TEST(PlanErrorTest, TheNextQueryIsAnswered)
{
    const auto failed = answer_of([] { throw std::runtime_error("boom"); });
    EXPECT_EQ(status_line(failed), "HTTP/1.1 500 Internal Server Error");

    const auto next = answer_of([] { });
    EXPECT_EQ(status_line(next), "HTTP/1.1 200 OK");
}
