#pragma once

#include <boost/asio.hpp>
#include <boost/beast.hpp>

#include <optional>

#include "misc/query_log.h"
#include "network/server/session/http/response/plan_error.h"
#include "query/executor/query_executor/gql/return_executor.h"
#include "query/executor/query_executor/query_executor.h"
#include "query/parser/op/gql/op.h"

namespace MDBServer {

class Server;

template<typename stream_t>
class HttpGQLSession {
public:
    using DurationMS = std::chrono::duration<float, std::milli>;

    DurationMS parser_duration;
    DurationMS optimizer_duration;
    DurationMS execution_duration;

    explicit HttpGQLSession(
        Server& server,
        stream_t&& stream,
        boost::beast::http::request<boost::beast::http::string_body>&& request,
        std::chrono::seconds query_timeout
    );

    virtual ~HttpGQLSession();

    static void run(std::unique_ptr<HttpGQLSession>);

private:
    boost::beast::error_code ec;

    Server& server;

    uint_fast32_t worker;

    stream_t stream;

    boost::beast::http::request<boost::beast::http::string_body> request;

    std::chrono::seconds query_timeout;

    QueryLog::Entry qlog;

    void execute_readonly_query(const std::string& query, std::ostream& os, GQL::ReturnType response_type);

    std::unique_ptr<GQL::Op> create_readonly_logical_plan(const std::string& query);

    std::unique_ptr<QueryExecutor>
        create_readonly_physical_plan(GQL::Op& logical_plan, GQL::ReturnType response_type);

    // Runs the plan, writing its answer to os. An error that ends the run
    // after the answer began is logged and recorded in the query log, and
    // returned so a caller that buffered the answer can send the error
    // instead; nothing is returned when the plan ran to the end.
    std::optional<PlanError> execute_readonly_query_plan(
        QueryExecutor& physical_plan,
        std::ostream& os,
        GQL::ReturnType response_type
    );

    void execute_update_query(const std::string& query, std::ostream& os);
};
} // namespace MDBServer
