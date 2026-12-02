#pragma once

#include "misc/fatal_signal_log.h"
#include "network/server/session/streaming/request/streaming_gql_request_reader.h"
#include "network/server/session/streaming/response/streaming_gql_response_writer.h"
#include "query/optimizer/property_graph_model/streaming_executor_constructor.h"
#include "query/optimizer/rdf_model/streaming_executor_constructor.h"
#include "query/parser/gql_query_parser.h"
#include "query/parser/gql_query_writes.h"
#include "streaming_request_handler.h"

namespace MDBServer {

class StreamingGQLRequestHandler : public StreamingRequestHandler {
public:
    StreamingGQLRequestHandler(StreamingSession& session) :
        StreamingRequestHandler(
            session,
            std::make_unique<StreamingGQLRequestReader>(),
            std::make_unique<StreamingGQLResponseWriter>(session)
        )
    { }

    ~StreamingGQLRequestHandler() = default;

    // Only reads the tokens: the plan is built in create_logical_plan(),
    // after prepare(). Building it records the query's variable names, its
    // temporary values and the projection of USE in the worker's context,
    // and prepare() starts every query by clearing that context.
    void initial_parse(const std::string& query) override
    {
        FatalSignalLog::set_current_query(
            static_cast<uint32_t>(get_query_ctx().thread_info.worker_index), query.data(), query.size()
        );
        query_text = query;
        may_write = GQL::query_may_write(query);
    }

    // A query with CALL or PROJECT writes, so it runs as an update: in an
    // editable scope, under the server's write mutex, committing at the end.
    // As an update it needs a session allowed to write (on a server with an
    // admin user, one that gave the admin's credentials), whichever
    // procedure it calls.
    bool is_update() override
    {
        return may_write;
    }

    // TODO: the parameters of the request are not used yet.
    void create_logical_plan(const std::map<std::string, ObjectId>&) override
    {
        logical_plan = GQL::QueryParser::get_query_plan(query_text);
    }

    std::unique_ptr<StreamingQueryExecutor> create_streaming_executor() override
    {
        GQL::StreamingExecutorConstructor query_optimizer;
        logical_plan->accept_visitor(query_optimizer);
        return std::move(query_optimizer.executor);
    }

    std::string query_text;

    std::unique_ptr<GQL::Op> logical_plan;

    bool may_write = false;
};
} // namespace MDBServer
