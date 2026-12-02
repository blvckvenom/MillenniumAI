#pragma once

// Query log of the server (`mdb server --query-log <dir>`).
//
// Writes one compact JSON object per line (JSONL, schema version 1) into size-capped segments
// `<dir>/<srv>.NNNN.jsonl`, where `<srv>` is `mdb-<UTC start time>-<pid>`. Events: srv_start,
// srv_ready, q_start, q_proc, q_end and srv_stop. Every segment can be read on its own: it starts
// with a copy of srv_start, of srv_ready once written, and of the q_start and q_proc lines of every
// query still running, all of them marked `"carry":true`. With per-query files enabled, each
// finished query also gets `<dir>/<srv>/q<id>.log`: its full text and the bytes the server wrote to
// its standard output while the query ran.
//
// Off by default. When the log is off, every call returns on its first line: no system call, no
// allocation and no lock. When it is on, nothing in here throws: a failed write, or an exception
// while a line is prepared or written, disables the log for the rest of the process, and the query
// itself is never affected.
//
// The module depends only on the standard library and POSIX, so its unit test links without the
// rest of the database.

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <sys/types.h>

namespace QueryLog {

struct ServerInfo {
    std::string model;    // "gql", "quad" or "rdf"
    std::string db;       // absolute path of the database, symbolic links not resolved
    uint32_t port = 0;
    uint32_t workers = 0;
    uint64_t timeout_s = 0;
    std::string log_path; // value of --log-path, or empty
};

// Only tests fill these; left empty, the module uses the real process.
struct Hooks {
    std::function<int64_t()> now_ms;  // wall clock, milliseconds since the epoch
    std::function<double()> mono_ms;  // monotonic clock in milliseconds, used for wait_ms
    // 0 means the real process. Any other value also makes `pst`, `out_path` and `err_path` be
    // taken as given, where an empty path means "not a regular file".
    int pid = 0;
    uint64_t pst = 0;
    std::function<std::optional<int64_t>(int)> size_of;          // size of the file behind fd 1 or 2
    std::function<ssize_t(int, const void*, size_t)> write_fn;   // write(2)
    std::string out_path, err_path;
    std::function<void()> before_file_open; // runs right before a per-query file is created
    size_t segment_bytes = 256 * 1024;
    size_t keep_segments = 32;
    size_t file_bytes = 1 << 20;
    size_t keep_files = 256;
};

namespace detail {
// Written by open() and close() only, before the worker threads exist and after they are joined;
// thread creation and join order these writes with every read.
inline bool enabled_flag = false;
} // namespace detail

// Returns "" on success or the reason the log cannot be opened, without writing anything.
std::string open(const std::string& dir, bool per_query_files, const ServerInfo&, Hooks = {}) noexcept;

// srv_ready: the database is loaded and the server is about to listen.
void ready() noexcept;

// srv_stop, then closes the descriptors. The module state itself is never freed, so a thread that
// still writes while std::exit runs static destructors never meets a destroyed mutex.
void close() noexcept;

inline bool enabled() noexcept
{
    return detail::enabled_flag;
}

// Called by a procedure call in the thread of the running query. The first call of each name in a
// query writes q_proc; later calls of the same name are only counted.
void note_procedure(const std::string& qualified_name) noexcept;

enum class Status { ok, parse_error, query_error, timeout, cancelled, disconnected, error };

// One per HTTP request. Inactive (and free of side effects) while the log is off.
class Entry {
public:
    Entry() noexcept = default;
    Entry(const Entry&) = delete;
    Entry& operator=(const Entry&) = delete;
    ~Entry();

    void begin(const std::string& text, uint32_t worker, bool edit) noexcept;
    void locked() noexcept;
    void status(Status, std::string_view error = {}) noexcept; // the last call wins
    void interrupted(std::chrono::system_clock::time_point limit) noexcept; // timeout or cancelled
    void rows(uint64_t) noexcept;
    void parsed(std::chrono::duration<float, std::milli>) noexcept;
    void planned(std::chrono::duration<float, std::milli>) noexcept;
    void executed(std::chrono::duration<float, std::milli>) noexcept;
    void finish() noexcept; // writes q_end once

private:
    friend void note_procedure(const std::string&) noexcept;

    bool active_ = false;
    bool edit_ = false;
    bool status_set_ = false;
    bool has_wait_ = false;
    bool has_parse_ = false;
    bool has_opt_ = false;
    bool has_exec_ = false;
    bool has_rows_ = false;
    bool text_cut_ = false;
    bool has_out0_ = false;
    bool has_err0_ = false;
    Status status_ = Status::error;
    uint32_t worker_ = 0;
    uint64_t id_ = 0;
    uint64_t rows_ = 0;
    uint64_t calls_ = 0;
    uint64_t text_len_ = 0;
    int64_t t0_ = 0;
    int64_t out0_ = 0;
    int64_t err0_ = 0;
    double mono0_ = 0;
    double wait_ms_ = 0;
    double parse_ms_ = 0;
    double opt_ms_ = 0;
    double exec_ms_ = 0;
    std::string text_json_; // escaped and cut to the line limit
    std::string text_full_; // kept only with per-query files
    std::string error_;     // raw, cut to the line limit
    std::vector<std::string> procs_;   // distinct names, in order of first call
    std::vector<int64_t> proc_ts_;     // time of each first call
};

struct Finish {
    Entry& e;
    ~Finish()
    {
        e.finish();
    }
};

} // namespace QueryLog
