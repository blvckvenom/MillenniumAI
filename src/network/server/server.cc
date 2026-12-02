#include "server.h"

#include <chrono>
#include <csignal>
#include <string>
#include <thread>
#include <vector>

#include <boost/beast.hpp>

#include "misc/ablation_registry.h"
#include "misc/fatal_error.h"
#include "misc/fatal_signal_log.h"
#include "misc/logger.h"
#include "network/server/listener.h"
#include "network/server/protocol.h"
#include "network/server/worker_loop.h"
#include "query/query_context.h"

using namespace MDBServer;
using namespace boost;
using tcp = asio::ip::tcp;
namespace http = boost::beast::http;

namespace {
// Written from the SIGTERM/SIGINT handler and polled by execute_timeouts().
// Mutating a plain bool from a signal handler is undefined behavior;
// volatile std::sig_atomic_t is the only integer type std::signal
// guarantees safe to write from a handler.
volatile std::sig_atomic_t shutdown_signal_received = 0;
} // namespace

// Append an HTTP rel-path to a local filesystem path.
// The returned path is normalized for the platform.
inline std::string path_cat(std::string_view base, std::string_view path)
{
    if (base.empty())
        return std::string(path);
    std::string result(base);
#ifdef BOOST_MSVC
    char constexpr path_separator = '\\';
    if (result.back() == path_separator)
        result.resize(result.size() - 1);
    result.append(path.data(), path.size());
    for (auto& c : result)
        if (c == '/')
            c = path_separator;
#else
    char constexpr path_separator = '/';
    if (result.back() == path_separator)
        result.resize(result.size() - 1);
    result.append(path.data(), path.size());
#endif
    return result;
}

std::string get_mime_type(const std::string& path)
{
    using boost::beast::iequals;

    const auto last_dot_pos = path.rfind('.');
    std::string extension = "";
    if (last_dot_pos != std::string::npos) {
        extension = path.substr(last_dot_pos + 1);
    }

    if (iequals(extension, "htm"))
        return "text/html";
    if (iequals(extension, "html"))
        return "text/html";
    if (iequals(extension, "php"))
        return "text/html";
    if (iequals(extension, "css"))
        return "text/css";
    if (iequals(extension, "txt"))
        return "text/plain";
    if (iequals(extension, "js"))
        return "application/javascript";
    if (iequals(extension, "json"))
        return "application/json";
    if (iequals(extension, "xml"))
        return "application/xml";
    if (iequals(extension, "swf"))
        return "application/x-shockwave-flash";
    if (iequals(extension, "flv"))
        return "video/x-flv";
    if (iequals(extension, "png"))
        return "image/png";
    if (iequals(extension, "jpe"))
        return "image/jpeg";
    if (iequals(extension, "jpeg"))
        return "image/jpeg";
    if (iequals(extension, "jpg"))
        return "image/jpeg";
    if (iequals(extension, "gif"))
        return "image/gif";
    if (iequals(extension, "bmp"))
        return "image/bmp";
    if (iequals(extension, "ico"))
        return "image/vnd.microsoft.icon";
    if (iequals(extension, "tiff"))
        return "image/tiff";
    if (iequals(extension, "tif"))
        return "image/tiff";
    if (iequals(extension, "svg"))
        return "image/svg+xml";
    if (iequals(extension, "svgz"))
        return "image/svg+xml";
    return "application/text";
}

template<bool isRequest, class Body, class Fields>
void write(beast::tcp_stream& stream, http::message<isRequest, Body, Fields>&& msg, beast::error_code& ec)
{
    (void) beast::http::write(stream, msg, ec);
    if (ec) {
        logger.error() << "Browser write error: " << ec.message();
    }
}

void MDBServer::Server::browser_session(tcp::socket&& socket)
{
    http::request<http::string_body> req = {};

    beast::tcp_stream stream { std::move(socket) };

    beast::flat_buffer buffer;

    boost::beast::error_code ec;

    while (true) {
        (void) beast::http::read(stream, buffer, req, ec);
        if (ec) {
            if (ec == boost::beast::http::error::end_of_stream) {
                boost::beast::error_code ec;
                (void) stream.socket().shutdown(boost::asio::ip::tcp::socket::shutdown_send, ec);
            }
            return;
        }

        // Returns a bad request response
        auto const bad_request = [&req](std::string_view why) {
            boost::beast::http::response<boost::beast::http::string_body> res {
                boost::beast::http::status::bad_request,
                req.version()
            };
            res.set(boost::beast::http::field::server, BOOST_BEAST_VERSION_STRING);
            res.set(boost::beast::http::field::content_type, "text/html");
            res.keep_alive(req.keep_alive());
            res.body() = std::string(why);
            res.prepare_payload();
            return res;
        };

        // Returns a not found response
        auto const not_found = [&req](std::string_view target) {
            boost::beast::http::response<boost::beast::http::string_body> res {
                boost::beast::http::status::not_found,
                req.version()
            };
            res.set(boost::beast::http::field::server, BOOST_BEAST_VERSION_STRING);
            res.set(boost::beast::http::field::content_type, "text/html");
            res.keep_alive(req.keep_alive());
            res.body() = "The resource '" + std::string(target) + "' was not found.";
            res.prepare_payload();
            return res;
        };

        // Returns a server error response
        auto const server_error = [&req](std::string_view what) {
            boost::beast::http::response<boost::beast::http::string_body> res {
                boost::beast::http::status::internal_server_error,
                req.version()
            };
            res.set(boost::beast::http::field::server, BOOST_BEAST_VERSION_STRING);
            res.set(boost::beast::http::field::content_type, "text/html");
            res.keep_alive(req.keep_alive());
            res.body() = "An error occurred: '" + std::string(what) + "'";
            res.prepare_payload();
            return res;
        };

        // Make sure we can handle the method
        if (req.method() != boost::beast::http::verb::get && req.method() != boost::beast::http::verb::head) {
            write(stream, bad_request("Unknown HTTP-method"), ec);
            return;
        }

        // Request path must be absolute and not contain "..".
        if (req.target().empty() || req.target()[0] != '/'
            || req.target().find("..") != std::string_view::npos)
        {
            write(stream, bad_request("Illegal request-target"), ec);
            return;
        }

        // Resolved once instead of per request: the document root cannot change
        // under a running server, and going through the registry puts the root the
        // process actually served from into the same log as every other switch.
        // Unlike its neighbours there, this one selects an interface and not a
        // code path under measurement.
        static const std::string browser_root
            = Ablation::text("MDB_BROWSER", MDBServer::Protocol::DEFAULT_BROWSER_PATH);

        std::string path = path_cat(browser_root, req.target());
        if (req.target().back() == '/')
            path.append("index.html");

        // Attempt to open the file
        boost::beast::error_code ec;
        boost::beast::http::file_body::value_type body;
        body.open(path.c_str(), boost::beast::file_mode::scan, ec);

        // Handle the case where the file doesn't exist
        if (ec == boost::beast::errc::no_such_file_or_directory) {
            write(stream, not_found(req.target()), ec);
            return;
        }

        // Handle an unknown error
        if (ec) {
            write(stream, server_error(ec.message()), ec);
            return;
        }

        // Cache the size since we need it after the move
        const auto size = body.size();

        // Respond to HEAD request
        if (req.method() == boost::beast::http::verb::head) {
            boost::beast::http::response<boost::beast::http::empty_body> res { boost::beast::http::status::ok,
                                                                               req.version() };
            res.set(boost::beast::http::field::server, BOOST_BEAST_VERSION_STRING);
            res.set(boost::beast::http::field::content_type, get_mime_type(path));
            res.content_length(size);
            res.keep_alive(req.keep_alive());
            write(stream, std::move(res), ec);
            return;
        }

        // Respond to GET request
        boost::beast::http::response<boost::beast::http::file_body> res {
            std::piecewise_construct,
            std::make_tuple(std::move(body)),
            std::make_tuple(boost::beast::http::status::ok, req.version())
        };
        res.set(boost::beast::http::field::server, BOOST_BEAST_VERSION_STRING);
        res.set(boost::beast::http::field::content_type, get_mime_type(path));
        res.content_length(size);
        res.keep_alive(req.keep_alive());
        write(stream, std::move(res), ec);
        return;
    }
}

void Server::browser_listener(asio::io_context* browser_io_context, int port)
{
    // This runs in a detached thread. Never call FATAL_ERROR / std::exit() here —
    // that would tear down static objects while worker threads are still running,
    // causing "pure virtual method called" crashes. Log and return instead; the
    // query server keeps running without the browser UI.

    asio::ip::tcp::acceptor acceptor(*browser_io_context);
    asio::ip::tcp::endpoint endpoint(asio::ip::tcp::v4(), port);

    boost::system::error_code ec;

    acceptor.open(endpoint.protocol(), ec);
    if (ec) {
        logger.error() << "Browser listener failed to open socket: " << ec.message();
        return;
    }

    acceptor.set_option(asio::socket_base::reuse_address(true), ec);
    if (ec) {
        logger.error() << "Browser listener failed to set socket options: " << ec.message();
        return;
    }

    acceptor.bind(endpoint, ec);
    if (ec) {
        if (ec == boost::asio::error::address_in_use) {
            logger.error() << "Browser port " << endpoint.port()
                           << " already in use, browser interface disabled";
        } else {
            logger.error() << "Browser listener failed to bind: " << ec.message();
        }
        return;
    }
    acceptor.listen(asio::socket_base::max_listen_connections, ec);
    if (ec) {
        logger.error() << "Browser listener failed to listen: " << ec.message();
        return;
    }

    while (true) {
        asio::ip::tcp::socket socket(*browser_io_context);
        acceptor.accept(socket);

        std::thread(browser_session, std::move(socket)).detach();
    }
}

void Server::run(
    unsigned short port,
    unsigned short browser_port,
    bool launch_browser,
    int num_workers,
    std::chrono::seconds query_timeout
)
{
    asio::io_context io_context(num_workers);

    Listener listener(*this, io_context, ssl_ctx, tcp::endpoint(tcp::v4(), port), query_timeout);

    std::signal(SIGTERM, &signal_shutdown_server);
    std::signal(SIGINT, &signal_shutdown_server);

    // Prevent io_context from finishing immediately while creating threads
    auto work_guard = asio::make_work_guard(io_context);

    // Run the I/O service on the requested number of threads
    std::vector<std::thread> threads;
    threads.reserve(num_workers);
    query_contexts.resize(num_workers);
    for (auto i = 0; i < num_workers; ++i) {
        threads.emplace_back([&, i] {
            FatalSignalLog::prepare_thread();
            FatalSignalLog::set_current_worker(static_cast<uint32_t>(i));
            auto& qc = query_contexts[i];
            QueryContext::set_query_ctx(&qc);
            get_query_ctx().thread_info.worker_index = i;
            run_worker(io_context, static_cast<uint32_t>(i), MAX_CONSECUTIVE_HANDLER_FAILURES);
        });
    }

    listener.run();
    work_guard.reset();

    logger.info() << "Server started";
    // The workers already run and write their log lines to the standard
    // output under the logger's lock. A direct write to std::cout from here
    // on would race with them on the stream's buffer and could split one of
    // their lines, so everything this thread prints takes that lock too.
    std::string listening = "\nMillenniumDB HTTP/WebSocket server listening on http://localhost:"
                          + std::to_string(port) + "\n";
    if (ssl_ctx.has_value()) {
        listening += "MillenniumDB HTTPS/WSS server listening on https://localhost:" + std::to_string(port)
                   + "\n";
    }
    Logger::write_unformatted(std::cout, listening);

    std::unique_ptr<asio::io_context> browser_io_context;
    if (launch_browser) {
        browser_io_context = std::make_unique<asio::io_context>(1);
        std::thread browser_listener_thread(browser_listener, browser_io_context.get(), browser_port);
        browser_listener_thread.detach();
        Logger::write_unformatted(
            std::cout,
            "MillenniumDB browser interface available at http://localhost:" + std::to_string(browser_port)
                + "\n"
        );
    }

    Logger::write_unformatted(std::cout, "\nTo terminate the server, press Ctrl+C\n");

    execute_timeouts();

    Logger::write_unformatted(std::cout, "Shutting down server...\n");
    for (auto& query_ctx : query_contexts) {
        // Under the lock, as every other writer of the flag. prepare() reads
        // shutting_down under it when a worker starts its next query, and
        // interrupts that query at once: execute_timeouts() has returned, so
        // nothing would time it out. Nothing else is taken while it is held.
        const std::lock_guard<std::mutex> lock(thread_info_vec_mutex);
        query_ctx.thread_info.shutting_down = true;
        query_ctx.thread_info.interruption_requested = true;
    }

    io_context.stop();
    if (browser_io_context != nullptr) {
        browser_io_context->stop();
    }

    // Wait for all threads in the thread pool to exit
    for (auto& thread : threads)
        thread.join();

    logger.info() << "Server shutdown";
}

void Server::signal_shutdown_server(int)
{
    shutdown_signal_received = 1;
}

void Server::execute_timeouts()
{
    while (!shutdown_signal_received) {
        auto start = std::chrono::system_clock::now();

        while (std::chrono::system_clock::now() - start < std::chrono::milliseconds(1'000)) {
            try {
                if (!buffer_manager.try_flush_page()) {
                    break;
                }
            } catch (const std::exception& e) {
                // The page stays queued and the next pass tries it again.
                logger.error() << e.what();
                break;
            }
        }

        {
            auto now = std::chrono::system_clock::now();
            const std::lock_guard<std::mutex> lock(thread_info_vec_mutex);
            for (auto& query_ctx : query_contexts) {
                // Only execute timeout for read-only queries
                if (query_ctx.result_version == query_ctx.start_version
                    && query_ctx.thread_info.timeout <= now)
                {
                    query_ctx.thread_info.interruption_requested = true;
                }
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1'000));
    }
}

bool Server::try_cancel(uint_fast32_t worker_idx, const std::string& cancel_token)
{
    if (worker_idx >= query_contexts.size())
        return false;

    // prepare() rewrites a worker's token under this lock when its next query starts.
    const std::lock_guard<std::mutex> lock(thread_info_vec_mutex);
    if (query_contexts[worker_idx].cancellation_token != cancel_token)
        return false;

    query_contexts[worker_idx].thread_info.interruption_requested = true;
    return true;
}

// For now we only have an optional superuser
bool Server::authorize(Protocol::RequestType request_type, const std::string& auth_token)
{
    if (users.empty() || request_type != Protocol::RequestType::UPDATE) {
        return true;
    }
    auto now = std::chrono::system_clock::now();
    for (auto& user : users) {
        if (user.token == auth_token && user.valid_until > now) {
            return true;
        }
    }
    return false;
}

std::pair<std::string, std::chrono::system_clock::time_point>
    Server::create_auth_token(const std::string& user, const std::string& pass)
{
    for (auto& u : users) {
        if (u.user == user && u.password == pass) {
            auto new_token = get_query_ctx().get_rand();
            u.token = new_token;
            u.valid_until = std::chrono::system_clock::now() + std::chrono::hours(1);
            return make_pair(u.token, u.valid_until);
        }
    }
    return make_pair("", std::chrono::system_clock::now());
}

void Server::set_admin_user(const std::string& user, const std::string& password)
{
    users.emplace_back(user, password);
}

void Server::enable_ssl(const std::string& cert_file, const std::string& key_file)
{
    ssl_ctx.emplace(asio::ssl::context(asio::ssl::context::tls_server));
    ssl_ctx->use_certificate_chain_file(cert_file);
    ssl_ctx->use_private_key_file(key_file, boost::asio::ssl::context::pem);
}
