#include "http_gql_session.h"

#include <boost/beast/ssl.hpp>
#include <sstream>

#include "misc/fatal_signal_log.h"
#include "misc/logger.h"
#include "misc/trim.h"
#include "network/server/server.h"
#include "network/server/session/http/gql_request_parser.h"
#include "network/server/session/http/request_parser.h"
#include "network/server/session/http/response/http_response_buffer.h"
#include "network/server/session/http/response/plan_error.h"
#include "network/server/session/http/response/return_codes_helper.h"
#include "query/optimizer/property_graph_model/executor_constructor.cc"
#include "query/parser/gql_query_parser.h"
#include "query/parser/gql_query_writes.h"

using namespace boost;
using namespace MDBServer;
namespace http = beast::http;
namespace chrono = std::chrono;

template<typename stream_t>
HttpGQLSession<stream_t>::HttpGQLSession(
    Server& server,
    stream_t&& stream,
    http::request<http::string_body>&& request,
    chrono::seconds query_timeout
) :
    server(server),
    stream(std::move(stream)),
    request(std::move(request)),
    query_timeout(query_timeout)
{
    worker = get_query_ctx().thread_info.worker_index;
}

template<typename stream_t>
HttpGQLSession<stream_t>::~HttpGQLSession()
{
    // A destructor must not throw: a failed close is reported in ec and
    // ignored, as nothing more can be done with the connection.
    boost::system::error_code ec;
    if constexpr (std::is_same_v<stream_t, asio::ip::tcp::socket>) {
        if (stream.is_open()) {
            stream.close(ec);
        }
    } else if constexpr (std::is_same_v<stream_t, beast::ssl_stream<asio::ip::tcp::socket>>) {
        if (stream.next_layer().is_open()) {
            stream.next_layer().close(ec);
        }
    }
}

template<typename stream_t>
void HttpGQLSession<stream_t>::run(std::unique_ptr<HttpGQLSession> obj)
{
    HttpResponseBuffer response_buffer(obj->stream);

    std::ostream response_ostream(&response_buffer);

    // Without this line ConnectionException won't be caught properly
    response_ostream.exceptions(std::ifstream::failbit | std::ifstream::badbit);

    // Top-level guard: boost::asio worker threads terminate the process if any
    // exception escapes a handler. Any uncaught exception from the query pipeline
    // below is converted into an HTTP 500 so the worker survives.
    try {
        auto request_type = GQL::RequestParser::get_request_type(obj->request.target());

        if (request_type == Protocol::RequestType::HEALTH_CHECK) {
            return send_ok(response_ostream);
        }

        if (request_type == Protocol::RequestType::AUTH) {
            auto&& [user, pass] = Common::RequestParser::parse_auth(obj->request);
            auto&& [auth_token, valid_until] = obj->server.create_auth_token(user, pass);
            if (auth_token.empty()) {
                return send_unauthorized(response_ostream);
            } else {
                return send_token_authorized(response_ostream, auth_token, valid_until);
            }
        }

        auto auth_token = Common::RequestParser::get_auth(obj->request);

        if (request_type == Protocol::RequestType::CANCEL) {
            auto&& [worker_id, cancel_token] = Common::RequestParser::parse_cancel(obj->request);
            auto cancel_res = obj->server.try_cancel(worker_id, cancel_token);
            if (cancel_res) {
                return send_ok(response_ostream);
            } else {
                return send_bad_request(response_ostream, "Not Canceled");
            }
        }

        auto&& [query, response_type] = GQL::RequestParser::parse_query(obj->request);

        if (!obj->server.authorize(request_type, auth_token)) {
            return send_unauthorized(response_ostream);
        }

        if (request_type == Protocol::RequestType::UPDATE) {
            obj->execute_update_query(query, response_ostream);
        } else /* (request_type == Protocol::RequestType::QUERY) */ {
            obj->execute_readonly_query(query, response_ostream, response_type);
        }
    } catch (const std::exception& e) {
        // Last-resort barrier. Any well-behaved query path handles its own errors,
        // but we never let a raw exception reach the asio worker.
        logger.error() << "Worker " << obj->worker << " uncaught exception in run(): " << e.what();
        try {
            send_internal_error(response_ostream, e.what());
        } catch (...) {
            // Response may already be partially sent; swallow to keep the worker alive.
        }
    } catch (...) {
        logger.error() << "Worker " << obj->worker << " uncaught unknown exception in run()";
        try {
            send_internal_error(response_ostream, "Unknown server error");
        } catch (...) { }
    }
}

template<typename stream_t>
void HttpGQLSession<stream_t>::execute_readonly_query(
    const std::string& query,
    std::ostream& os,
    GQL::ReturnType response_type
)
{
    // First local, so q_end is written after the update lock is released and the version scope
    // closed: neither is held while the query log does its I/O.
    QueryLog::Finish qlog_finish { qlog };

    // A query with CALL or PROJECT, in any case, writes and needs an editable scope.
    const bool needs_editable = GQL::query_may_write(query);

    qlog.begin(query, static_cast<uint32_t>(worker), needs_editable);
    FatalSignalLog::set_current_query(static_cast<uint32_t>(worker), query.data(), query.size());

    // Hold update_execution_mutex for the entire execution when needs_editable is true.
    // This serializes CALL/PROJECT mutations so they don't run concurrently.
    // Non-editable (read-only) queries are NOT affected and still run concurrently.
    // Declared before version_scope so it is released after the scope ends: the scope's
    // destructor advances the stable version and commits or rolls back the write, and a
    // write let in before that would open its scope on the same version.
    std::unique_lock<std::mutex> update_lock(server.update_execution_mutex, std::defer_lock);

    // Declared here because the destruction need to be after calling execute_query_plan
    std::unique_ptr<BufferManager::VersionScope> version_scope;

    if (needs_editable) {
        // Use editable scope for queries that modify data (e.g., PROJECT)
        update_lock.lock();
        qlog.locked();
        version_scope = buffer_manager.init_version_editable();
    } else {
        // Use readonly scope for pure read queries
        version_scope = buffer_manager.init_version_readonly();
    }

    {
        std::lock_guard<std::mutex> lock(server.thread_info_vec_mutex);
        get_query_ctx().prepare(*version_scope, query_timeout);
    }

    std::unique_ptr<QueryExecutor> physical_plan;
    try {
        auto logical_plan = create_readonly_logical_plan(query);
        qlog.parsed(parser_duration);

        // Load projection context if USE GRAPH was specified
        auto& ctx = get_query_ctx();
        if (ctx.is_using_projection()) {
            ctx.load_projection(ctx.active_projection);
        }

        physical_plan = create_readonly_physical_plan(*logical_plan, response_type);
        qlog.planned(optimizer_duration);
    } catch (...) {
        // Whatever building the plan throws, a raw std::runtime_error from a
        // projection accessor or a procedure's setup included, is answered
        // here: escaping to the asio worker would leave the client without
        // an answer.
        const auto error = current_plan_error();
        switch (error.kind) {
        case PlanError::Kind::parse_error:
            qlog.status(QueryLog::Status::parse_error, error.message);
            break;
        case PlanError::Kind::query_error:
            qlog.status(QueryLog::Status::query_error, error.message);
            break;
        case PlanError::Kind::interrupted:
            qlog.interrupted(get_query_ctx().thread_info.timeout);
            break;
        case PlanError::Kind::error:
            qlog.status(QueryLog::Status::error, error.message);
            break;
        }
        return send_plan_error(os, error, worker, query);
    }

    if (physical_plan == nullptr) {
        return;
    }

    try {
        if (needs_editable) {
            // Buffer output for CALL/procedure queries so that if the
            // procedure throws, we can return HTTP 500 instead of a
            // truncated 200 response (the header hasn't been flushed
            // to the client yet — it sits in the buffer).
            std::ostringstream buffer;
            const auto failure = execute_readonly_query_plan(*physical_plan, buffer, response_type);
            // Committed even when the execution failed after it began. A
            // rollback undoes only the versioned pages, not the state a
            // procedure keeps apart from them: a projection would stay
            // registered over pages that later writes reuse.
            version_scope->commited = true;
            if (failure) {
                // The client gets the error instead of the rows that were
                // ready.
                logger.error() << "Worker " << worker
                               << ": the write failed after it began, and what it changed is kept: "
                               << failure->message;
                if (failure->kind == PlanError::Kind::interrupted) {
                    send_timeout(os);
                } else {
                    send_internal_error(os, failure->message);
                }
                return;
            }
            os << buffer.str();
        } else {
            execute_readonly_query_plan(*physical_plan, os, response_type);
        }
    } catch (const ConnectionException& e) {
        qlog.status(QueryLog::Status::disconnected, e.what());
        logger.error() << "Connection(" << worker << ") exception: " << e.what();
    } catch (const InterruptedException& e) {
        // Handled in execute_readonly_query_plan
        qlog.interrupted(get_query_ctx().thread_info.timeout);
    } catch (const QueryExecutionException& e) {
        // Handled in execute_readonly_query_plan
        qlog.status(QueryLog::Status::query_error, e.what());
    } catch (const QueryException& e) {
        // User-facing error raised during execution (e.g. procedure validated
        // that a label doesn't exist). Mirror the plan-time behaviour: return
        // HTTP 400 with the message. Only possible in the editable path —
        // for non-editable we already streamed HTTP 200, so we just log.
        std::string msg = e.what();
        qlog.status(QueryLog::Status::query_error, msg);
        logger.error() << "Worker " << worker << " query error: " << msg;
        if (needs_editable) {
            send_bad_request(os, msg);
        }
    } catch (const std::exception& e) {
        qlog.status(QueryLog::Status::error, e.what());
        if (needs_editable) {
            // Procedure failed — the buffered stream absorbed the 200
            // header, so the real client socket is still clean and we
            // can send a proper error response.
            logger.error() << "Worker " << worker << " Procedure error: " << e.what();
            send_internal_error(os, e.what());
        }
    }
}

template<typename stream_t>
std::unique_ptr<Op> HttpGQLSession<stream_t>::create_readonly_logical_plan(const std::string& query)
{
    const auto start_parser = chrono::system_clock::now();

    auto logical_plan = GQL::QueryParser::get_query_plan(query);
    parser_duration = chrono::system_clock::now() - start_parser;
    return logical_plan;
}

template<typename stream_t>
std::unique_ptr<QueryExecutor>
    HttpGQLSession<stream_t>::create_readonly_physical_plan(Op& logical_plan, GQL::ReturnType response_type)
{
    const auto start_optimizer = chrono::system_clock::now();

    GQL::ExecutorConstructor executor_constructor(response_type);
    logical_plan.accept_visitor(executor_constructor);

    optimizer_duration = chrono::system_clock::now() - start_optimizer;
    return std::move(executor_constructor.executor);
}

template<typename stream_t>
std::optional<PlanError> HttpGQLSession<stream_t>::execute_readonly_query_plan(
    QueryExecutor& physical_plan,
    std::ostream& os,
    GQL::ReturnType return_type
)
{
    const auto execution_start = chrono::system_clock::now();

    try {
        send_query_header(os, get_content_type(return_type));

        logger.debug([&physical_plan](std::ostream& os) {
            physical_plan.analyze(os, false);
        });

        const auto result_count = physical_plan.execute(os);
        execution_duration = chrono::system_clock::now() - execution_start;
        qlog.rows(result_count);
        qlog.executed(execution_duration);
        qlog.status(QueryLog::Status::ok);

        logger.debug([&physical_plan](std::ostream& os) {
            physical_plan.analyze(os, true);
        });

        logger.info() << "Worker " << worker << " results: " << result_count << "\n"
                      << "Parser    : " << parser_duration.count() << " ms\n"
                      << "Optimizer : " << optimizer_duration.count() << " ms\n"
                      << "Execution : " << execution_duration.count() << " ms";
    } catch (const InterruptedException& e) {
        execution_duration = chrono::system_clock::now() - execution_start;
        qlog.executed(execution_duration);
        qlog.interrupted(get_query_ctx().thread_info.timeout);
        logger.error() << "Worker " << worker << " timed out after " << execution_duration.count() << " ms";
        return PlanError { PlanError::Kind::interrupted, e.what() };
    } catch (const QueryExecutionException& e) {
        execution_duration = chrono::system_clock::now() - execution_start;
        qlog.executed(execution_duration);
        qlog.status(QueryLog::Status::query_error, e.what());
        logger.error() << "Worker " << worker << ": " << e.what();
        return PlanError { PlanError::Kind::error, e.what() };
    } catch (const std::exception& e) {
        qlog.status(QueryLog::Status::error, e.what());
        logger.error() << "Worker " << worker << " Unexpected Exception: " << e.what();
        throw;
    } catch (...) {
        qlog.status(QueryLog::Status::error, "Unknown exception");
        logger.error() << "Worker " << worker << " Unknown exception";
        return PlanError { PlanError::Kind::error, "Unknown exception" };
    }
    return std::nullopt;
}

template<typename stream_t>
void HttpGQLSession<stream_t>::execute_update_query(const std::string& /* query */, std::ostream& /* os */)
{ }

template class MDBServer::HttpGQLSession<asio::ip::tcp::socket>;
template class MDBServer::HttpGQLSession<boost::beast::ssl_stream<asio::ip::tcp::socket>>;
