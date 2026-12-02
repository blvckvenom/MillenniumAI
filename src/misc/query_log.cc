#include "misc/query_log.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <map>
#include <mutex>
#include <new>
#include <set>
#include <sstream>
#include <system_error>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace QueryLog {

namespace {

constexpr size_t TEXT_LIMIT = 4096;  // bytes of query text in a JSONL line
constexpr size_t ERROR_LIMIT = 1024; // bytes of error message in a JSONL line
constexpr size_t PROC_LIMIT = 16;    // procedure names listed in q_end
constexpr size_t CARRY_TEXT_LIMIT = 256; // bytes of query text in a shortened carried q_start

struct OpenQuery {
    std::string start_body; // q_start without its closing brace
    std::string start_short; // the same with the text cut to CARRY_TEXT_LIMIT; empty if no shorter
    std::vector<std::string> proc_bodies;
};

// Allocated by open() and never freed: close() only writes srv_stop and closes descriptors.
struct State {
    State* prev = nullptr; // earlier states stay reachable (tests open several times)

    Hooks hooks;
    std::string dir;
    std::string srv;
    bool files = false;
    ServerInfo info;
    int pid = 0;
    uint64_t pst = 0;
    std::string out_path;
    std::string err_path;
    int64_t start_ts = 0;

    // Used only while holding `mu`.
    int dir_fd = -1;
    int seg_fd = -1;
    uint64_t seg_no = 0;
    size_t seg_size = 0;
    size_t seg_head = 0; // bytes of the lines copied at the start of the segment
    bool seg_has_own_line = false;
    std::vector<uint64_t> segments;
    bool ready_written = false;
    std::string ready_body;
    std::map<uint64_t, OpenQuery> open_queries;
    uint64_t queries = 0;
    bool closed = false;
    std::mutex mu;

    // Used outside `mu`; closed only by close(), when no query is running.
    int files_dir_fd = -1;
    int out_read_fd = -1;
    std::mutex files_mu;
    std::set<uint64_t> file_ids;

    std::atomic<uint64_t> next_id { 1 };
    std::atomic<bool> failed { false };
};

std::atomic<State*> g_state { nullptr };

thread_local Entry* tl_current = nullptr;

// ---------------------------------------------------------------------------------------------
// Text helpers

// Length of the longest prefix of `s` that is at most `limit` bytes and ends on a character
// boundary. Invalid bytes count as one-byte characters (they are replaced by U+FFFD later).
size_t utf8_seq_len(const unsigned char* p, size_t avail)
{
    unsigned char c = p[0];
    if (c < 0x80) {
        return 1;
    }
    size_t need;
    unsigned char lo = 0x80, hi = 0xBF;
    if (c >= 0xC2 && c <= 0xDF) {
        need = 2;
    } else if (c == 0xE0) {
        need = 3;
        lo = 0xA0;
    } else if ((c >= 0xE1 && c <= 0xEC) || c == 0xEE || c == 0xEF) {
        need = 3;
    } else if (c == 0xED) {
        need = 3;
        hi = 0x9F;
    } else if (c == 0xF0) {
        need = 4;
        lo = 0x90;
    } else if (c >= 0xF1 && c <= 0xF3) {
        need = 4;
    } else if (c == 0xF4) {
        need = 4;
        hi = 0x8F;
    } else {
        return 0; // invalid lead byte
    }
    if (avail < need) {
        return 0;
    }
    if (p[1] < lo || p[1] > hi) {
        return 0;
    }
    for (size_t i = 2; i < need; i++) {
        if (p[i] < 0x80 || p[i] > 0xBF) {
            return 0;
        }
    }
    return need;
}

size_t cut_at_char(std::string_view s, size_t limit)
{
    if (s.size() <= limit) {
        return s.size();
    }
    const auto* p = reinterpret_cast<const unsigned char*>(s.data());
    size_t i = 0;
    while (i < s.size()) {
        size_t n = utf8_seq_len(p + i, s.size() - i);
        if (n == 0) {
            n = 1;
        }
        if (i + n > limit) {
            break;
        }
        i += n;
    }
    return i;
}

// Appends `s` as the contents of a JSON string (without the quotes).
void append_escaped(std::string& out, std::string_view s)
{
    const auto* p = reinterpret_cast<const unsigned char*>(s.data());
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = p[i];
        if (c >= 0x80) {
            size_t n = utf8_seq_len(p + i, s.size() - i);
            if (n == 0) {
                out += "\xEF\xBF\xBD";
                i++;
            } else {
                out.append(s.data() + i, n);
                i += n;
            }
            continue;
        }
        switch (c) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (c < 0x20 || c == 0x7F) {
                char buf[8];
                std::snprintf(buf, sizeof buf, "\\u%04x", c);
                out += buf;
            } else {
                out += static_cast<char>(c);
            }
        }
        i++;
    }
}

void append_string(std::string& out, std::string_view s)
{
    out += '"';
    append_escaped(out, s);
    out += '"';
}

void append_ms(std::string& out, double ms)
{
    char buf[48];
    std::snprintf(buf, sizeof buf, "%.3f", ms);
    out += buf;
}

std::string utc(int64_t ms, const char* fmt)
{
    std::time_t secs = static_cast<std::time_t>(ms / 1000);
    std::tm tm {};
    ::gmtime_r(&secs, &tm);
    char buf[64];
    std::strftime(buf, sizeof buf, fmt, &tm);
    return buf;
}

std::string iso_ms(int64_t ms)
{
    char frac[8];
    std::snprintf(frac, sizeof frac, ".%03dZ", static_cast<int>(ms % 1000));
    return utc(ms, "%Y-%m-%dT%H:%M:%S") + frac;
}

std::string format_ms(double ms)
{
    std::string s;
    append_ms(s, ms);
    return s;
}

const char* status_name(Status s)
{
    switch (s) {
    case Status::ok:
        return "ok";
    case Status::parse_error:
        return "parse_error";
    case Status::query_error:
        return "query_error";
    case Status::timeout:
        return "timeout";
    case Status::cancelled:
        return "cancelled";
    case Status::disconnected:
        return "disconnected";
    case Status::error:
        return "error";
    }
    return "error";
}

// ---------------------------------------------------------------------------------------------
// Process helpers

int64_t now_ms(const State& s)
{
    if (s.hooks.now_ms) {
        return s.hooks.now_ms();
    }
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch()
    )
        .count();
}

double mono_ms(const State& s)
{
    if (s.hooks.mono_ms) {
        return s.hooks.mono_ms();
    }
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Size of the file behind fd 1 or 2, by fstat and not lseek: with `>>` the offset of this
// descriptor does not count what other processes appended to the same file, and the size does.
std::optional<int64_t> size_of(const State& s, int fd)
{
    if (s.hooks.size_of) {
        return s.hooks.size_of(fd);
    }
    struct stat st;
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        return std::nullopt;
    }
    return static_cast<int64_t>(st.st_size);
}

ssize_t do_write(const State& s, int fd, const void* buf, size_t n)
{
    if (s.hooks.write_fn) {
        return s.hooks.write_fn(fd, buf, n);
    }
    return ::write(fd, buf, n);
}

// Writes all of `data`, retrying on EINTR and on short writes. Returns 0 or the errno.
int write_all(const State& s, int fd, const std::string& data)
{
    size_t done = 0;
    while (done < data.size()) {
        ssize_t r = do_write(s, fd, data.data() + done, data.size() - done);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            return errno != 0 ? errno : EIO;
        }
        if (r == 0) {
            return EIO;
        }
        done += static_cast<size_t>(r);
    }
    return 0;
}

uint64_t read_pst()
{
    std::ifstream in("/proc/self/stat");
    std::string line;
    std::getline(in, line);
    // the command name (field 2) may contain spaces and parentheses: fields resume after the last ')'
    size_t p = line.rfind(')');
    if (p == std::string::npos) {
        return 0;
    }
    std::istringstream rest(line.substr(p + 1));
    std::string tok;
    // fields 3 to 22: the start time is the 20th token after the command name
    for (int field = 3; field <= 22; field++) {
        if (!(rest >> tok)) {
            return 0;
        }
    }
    try {
        return std::stoull(tok);
    } catch (...) {
        return 0;
    }
}

std::string fd_path(int fd)
{
    char link[64];
    std::snprintf(link, sizeof link, "/proc/self/fd/%d", fd);
    char buf[4096];
    ssize_t n = ::readlink(link, buf, sizeof buf - 1);
    if (n <= 0) {
        return "";
    }
    return std::string(buf, static_cast<size_t>(n));
}

// ---------------------------------------------------------------------------------------------
// Lines

void append_common(std::string& b, const State& s, const char* ev, int64_t ts)
{
    b += "{\"v\":1,\"ev\":\"";
    b += ev;
    b += "\",\"srv\":";
    append_string(b, s.srv);
    b += ",\"ts\":";
    b += std::to_string(ts);
}

std::string srv_start_body(const State& s, uint64_t seg)
{
    std::string b;
    append_common(b, s, "srv_start", s.start_ts);
    b += ",\"pid\":" + std::to_string(s.pid);
    b += ",\"pst\":" + std::to_string(s.pst);
    b += ",\"model\":";
    append_string(b, s.info.model);
    b += ",\"db\":";
    append_string(b, s.info.db);
    b += ",\"port\":" + std::to_string(s.info.port);
    b += ",\"workers\":" + std::to_string(s.info.workers);
    b += ",\"timeout_s\":" + std::to_string(s.info.timeout_s);
    b += s.files ? ",\"files\":true" : ",\"files\":false";
    b += ",\"out\":";
    if (s.out_path.empty())
        b += "null";
    else
        append_string(b, s.out_path);
    b += ",\"err\":";
    if (s.err_path.empty())
        b += "null";
    else
        append_string(b, s.err_path);
    b += ",\"log\":";
    if (s.info.log_path.empty())
        b += "null";
    else
        append_string(b, s.info.log_path);
    b += ",\"seg\":" + std::to_string(seg);
    return b;
}

std::string line_of(const std::string& body)
{
    return body + "}\n";
}

std::string carry_of(const std::string& body)
{
    return body + ",\"carry\":true}\n";
}

std::string segment_name(const State& s, uint64_t n)
{
    char buf[32];
    std::snprintf(buf, sizeof buf, ".%04llu.jsonl", static_cast<unsigned long long>(n));
    return s.srv + buf;
}

// Turns the log off for the rest of the process. Called with `mu` held.
void disable_locked(State& s, int err)
{
    if (s.failed.exchange(true)) {
        return;
    }
    if (s.seg_fd >= 0) {
        ::close(s.seg_fd);
        s.seg_fd = -1;
    }
    if (s.dir_fd >= 0) {
        ::close(s.dir_fd);
        s.dir_fd = -1;
    }
    // Written straight to fd 2 and never through the logger, which may itself be the failing file.
    std::string msg = "query log disabled: " + s.dir + ": " + std::strerror(err) + "\n";
    size_t done = 0;
    while (done < msg.size()) {
        ssize_t r = do_write(s, 2, msg.data() + done, msg.size() - done);
        if (r < 0 && errno == EINTR) {
            continue;
        }
        if (r <= 0) {
            break;
        }
        done += static_cast<size_t>(r);
    }
}

// The errno that stands for the exception being handled. Called only from a catch block.
int errno_of_exception() noexcept
{
    try {
        throw;
    } catch (const std::bad_alloc&) {
        return ENOMEM;
    } catch (const std::system_error& e) {
        const auto& cat = e.code().category();
        if (e.code().value() > 0 && (cat == std::generic_category() || cat == std::system_category())) {
            return e.code().value();
        }
        return EIO;
    } catch (...) {
        return EIO;
    }
}

// An exception thrown while a line is being prepared or written is handled as a failed write: the
// line may be missing, and a log that silently lost a q_start or a q_end would misreport which
// queries are running. Called only from a catch block, without `mu` held.
void disable_after_exception(State* s) noexcept
{
    if (s == nullptr) {
        return;
    }
    int err = errno_of_exception();
    try {
        std::lock_guard<std::mutex> lock(s->mu);
        disable_locked(*s, err);
    } catch (...) {
        s->failed = true;
    }
}

int open_segment_locked(State& s, uint64_t n)
{
    std::string name = segment_name(s, n);
    int fd = ::openat(s.dir_fd, name.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_APPEND | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) {
        return -1;
    }
    return fd;
}

// Opens the next segment and copies into it what a reader needs to know about this server without
// the earlier segments: srv_start, srv_ready and the lines of every query still running.
bool roll_locked(State& s)
{
    uint64_t n = s.seg_no + 1;
    int fd = open_segment_locked(s, n);
    if (fd < 0) {
        disable_locked(s, errno);
        return false;
    }
    ::close(s.seg_fd);
    s.seg_fd = fd;
    s.seg_no = n;
    s.seg_size = 0;
    s.seg_has_own_line = false;

    auto build_head = [&](bool shortened) {
        std::string head = carry_of(srv_start_body(s, n));
        if (s.ready_written) {
            head += carry_of(s.ready_body);
        }
        for (auto& [id, q] : s.open_queries) {
            head += carry_of(shortened && !q.start_short.empty() ? q.start_short : q.start_body);
            for (auto& p : q.proc_bodies) {
                head += carry_of(p);
            }
        }
        return head;
    };
    // Many open queries with long texts can make the copied lines larger than the segment itself.
    // Past half the cap the copies keep only the start of each text, which is enough to tell the
    // queries apart; the full text stays in the original q_start and in the q_end.
    std::string head = build_head(false);
    if (head.size() > s.hooks.segment_bytes / 2) {
        head = build_head(true);
    }
    int err = write_all(s, s.seg_fd, head);
    if (err != 0) {
        disable_locked(s, err);
        return false;
    }
    s.seg_size = head.size();
    s.seg_head = head.size();

    s.segments.push_back(n);
    while (s.segments.size() > s.hooks.keep_segments && s.segments.size() > 1) {
        // a failed unlink only lets the directory grow past its cap
        ::unlinkat(s.dir_fd, segment_name(s, s.segments.front()).c_str(), 0);
        s.segments.erase(s.segments.begin());
    }
    return true;
}

// Writes one line, opening the next segment first if the line would pass the cap.
bool write_line_locked(State& s, const std::string& line)
{
    if (s.failed.load() || s.seg_fd < 0) {
        return false;
    }
    // A segment whose copied lines alone pass half the cap still takes half a cap of its own lines
    // before the next roll, so a large header is written once per segment and not once per line.
    const size_t limit = std::max(s.hooks.segment_bytes, s.seg_head + s.hooks.segment_bytes / 2);
    if (s.seg_has_own_line && s.seg_size + line.size() > limit) {
        if (!roll_locked(s)) {
            return false;
        }
    }
    int err = write_all(s, s.seg_fd, line);
    if (err != 0) {
        disable_locked(s, err);
        return false;
    }
    s.seg_size += line.size();
    s.seg_has_own_line = true;
    return true;
}

State* active_state()
{
    State* s = g_state.load(std::memory_order_acquire);
    if (s == nullptr || s->failed.load(std::memory_order_relaxed)) {
        return nullptr;
    }
    return s;
}

// ---------------------------------------------------------------------------------------------
// Directory checks

std::string strip_trailing_slashes(std::string p)
{
    while (p.size() > 1 && p.back() == '/') {
        p.pop_back();
    }
    return p;
}

// Creates the missing directories of `path` with mode 0700. Returns 0 or the errno.
int make_dirs(const std::string& path)
{
    for (size_t i = 1; i <= path.size(); i++) {
        if (i == path.size() || path[i] == '/') {
            std::string prefix = path.substr(0, i);
            if (::mkdir(prefix.c_str(), 0700) != 0 && errno != EEXIST) {
                return errno;
            }
        }
    }
    return 0;
}

std::string check_dir_stat(const struct stat& st)
{
    if (S_ISLNK(st.st_mode)) {
        return "is a symbolic link";
    }
    if (!S_ISDIR(st.st_mode)) {
        return "is not a directory";
    }
    if (st.st_uid != ::geteuid()) {
        return "is owned by another user";
    }
    if ((st.st_mode & 022) != 0) {
        return "is writable by its group or by others";
    }
    return "";
}

} // namespace

// ---------------------------------------------------------------------------------------------
std::string open(const std::string& dir_arg, bool per_query_files, const ServerInfo& info, Hooks hooks) noexcept
{
    try {
        State* prev = g_state.load(std::memory_order_acquire);
        if (prev != nullptr && !prev->closed) {
            return "the query log is already open";
        }
        if (dir_arg.empty()) {
            return "the query log needs a directory";
        }
        const std::string dir = strip_trailing_slashes(dir_arg);
        auto reason = [&](const std::string& why) { return "query log directory " + dir + ": " + why; };

        struct stat st;
        if (::lstat(dir.c_str(), &st) != 0) {
            if (errno != ENOENT) {
                return reason(std::strerror(errno));
            }
            int err = make_dirs(dir);
            if (err != 0) {
                return reason(std::strerror(err));
            }
            if (::lstat(dir.c_str(), &st) != 0) {
                return reason(std::strerror(errno));
            }
        }
        if (auto why = check_dir_stat(st); !why.empty()) {
            return reason(why);
        }
        int dir_fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        if (dir_fd < 0) {
            return reason(std::strerror(errno));
        }
        // the descriptor must be the directory just checked, not something swapped in since
        struct stat fst;
        if (::fstat(dir_fd, &fst) != 0 || fst.st_dev != st.st_dev || fst.st_ino != st.st_ino
            || !check_dir_stat(fst).empty())
        {
            ::close(dir_fd);
            return reason("changed while it was being checked");
        }

        auto* s = new State();
        s->prev = prev;
        s->hooks = std::move(hooks);
        s->dir = dir;
        s->files = per_query_files;
        s->info = info;
        s->dir_fd = dir_fd;

        auto give_up = [&](const std::string& why) {
            if (s->files_dir_fd >= 0)
                ::close(s->files_dir_fd);
            if (s->out_read_fd >= 0)
                ::close(s->out_read_fd);
            ::close(dir_fd);
            s->closed = true;
            s->failed = true;
            // keep the abandoned state reachable instead of freeing it
            g_state.store(s, std::memory_order_release);
            return reason(why);
        };

        if (s->hooks.pid != 0) {
            s->pid = s->hooks.pid;
            s->pst = s->hooks.pst;
            s->out_path = s->hooks.out_path;
            s->err_path = s->hooks.err_path;
        } else {
            s->pid = static_cast<int>(::getpid());
            s->pst = read_pst();
            struct stat o, e;
            bool out_reg = ::fstat(1, &o) == 0 && S_ISREG(o.st_mode);
            bool err_reg = ::fstat(2, &e) == 0 && S_ISREG(e.st_mode);
            if (out_reg) {
                s->out_path = fd_path(1);
            }
            if (err_reg && !(out_reg && o.st_dev == e.st_dev && o.st_ino == e.st_ino)) {
                s->err_path = fd_path(2);
            }
        }

        s->start_ts = now_ms(*s);
        s->srv = "mdb-" + utc(s->start_ts, "%Y%m%dT%H%M%SZ") + "-" + std::to_string(s->pid);

        if (per_query_files) {
            if (::mkdirat(dir_fd, s->srv.c_str(), 0700) != 0) {
                return give_up(s->srv + ": " + std::strerror(errno));
            }
            s->files_dir_fd = ::openat(dir_fd, s->srv.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
            if (s->files_dir_fd < 0) {
                return give_up(s->srv + ": " + std::strerror(errno));
            }
            // the server's own output, read back to copy what each query printed
            if (s->hooks.pid != 0) {
                if (!s->out_path.empty()) {
                    s->out_read_fd = ::open(s->out_path.c_str(), O_RDONLY | O_CLOEXEC);
                }
            } else if (!s->out_path.empty()) {
                s->out_read_fd = ::open("/proc/self/fd/1", O_RDONLY | O_CLOEXEC);
            }
        }

        s->seg_fd = open_segment_locked(*s, 1);
        if (s->seg_fd < 0) {
            return give_up(segment_name(*s, 1) + ": " + std::strerror(errno));
        }
        s->seg_no = 1;
        s->segments.push_back(1);
        std::string first = line_of(srv_start_body(*s, 1));
        if (int err = write_all(*s, s->seg_fd, first); err != 0) {
            ::close(s->seg_fd);
            s->seg_fd = -1;
            return give_up(segment_name(*s, 1) + ": " + std::strerror(err));
        }
        s->seg_size = first.size();
        s->seg_head = first.size();

        g_state.store(s, std::memory_order_release);
        detail::enabled_flag = true;
        return "";
    } catch (const std::exception& e) {
        return std::string("the query log could not be opened: ") + e.what();
    } catch (...) {
        return "the query log could not be opened";
    }
}

void ready() noexcept
{
    if (!enabled()) {
        return;
    }
    State* s = nullptr;
    try {
        s = active_state();
        if (s == nullptr) {
            return;
        }
        std::string body;
        append_common(body, *s, "srv_ready", now_ms(*s));
        std::lock_guard<std::mutex> lock(s->mu);
        if (write_line_locked(*s, line_of(body))) {
            s->ready_written = true;
            s->ready_body = std::move(body);
        }
    } catch (...) {
        disable_after_exception(s);
    }
}

void close() noexcept
{
    if (!enabled()) {
        return;
    }
    State* s = g_state.load(std::memory_order_acquire);
    if (s != nullptr) {
        try {
            std::lock_guard<std::mutex> lock(s->mu);
            try {
                if (!s->failed.load()) {
                    std::string body;
                    append_common(body, *s, "srv_stop", now_ms(*s));
                    body += ",\"reason\":\"signal\",\"queries\":" + std::to_string(s->queries);
                    write_line_locked(*s, line_of(body));
                }
            } catch (...) { }
            for (int* fd : { &s->seg_fd, &s->dir_fd, &s->files_dir_fd, &s->out_read_fd }) {
                if (*fd >= 0) {
                    ::close(*fd);
                    *fd = -1;
                }
            }
        } catch (...) { }
        s->closed = true;
        s->failed = true;
    }
    detail::enabled_flag = false;
}

void note_procedure(const std::string& qualified_name) noexcept
{
    if (!enabled()) {
        return;
    }
    Entry* e = tl_current;
    if (e == nullptr || !e->active_) {
        return;
    }
    State* s = nullptr;
    try {
        e->calls_++;
        if (std::find(e->procs_.begin(), e->procs_.end(), qualified_name) != e->procs_.end()) {
            return;
        }
        s = active_state();
        if (s == nullptr) {
            return;
        }
        int64_t ts = now_ms(*s);
        e->procs_.push_back(qualified_name);
        e->proc_ts_.push_back(ts);
        std::string body;
        append_common(body, *s, "q_proc", ts);
        body += ",\"id\":" + std::to_string(e->id_);
        body += ",\"proc\":";
        append_string(body, qualified_name);
        std::lock_guard<std::mutex> lock(s->mu);
        if (write_line_locked(*s, line_of(body))) {
            auto it = s->open_queries.find(e->id_);
            if (it != s->open_queries.end()) {
                it->second.proc_bodies.push_back(std::move(body));
            }
        }
    } catch (...) {
        disable_after_exception(s);
    }
}

// ---------------------------------------------------------------------------------------------
Entry::~Entry()
{
    finish();
}

void Entry::begin(const std::string& text, uint32_t worker, bool edit) noexcept
{
    if (!enabled()) {
        return;
    }
    State* s = nullptr;
    try {
        s = active_state();
        if (s == nullptr) {
            return;
        }
        if (active_) {
            finish();
        }
        edit_ = status_set_ = has_wait_ = has_parse_ = has_opt_ = has_exec_ = has_rows_ = false;
        text_cut_ = has_out0_ = has_err0_ = false;
        status_ = Status::error;
        rows_ = calls_ = 0;
        out0_ = err0_ = 0;
        wait_ms_ = parse_ms_ = opt_ms_ = exec_ms_ = 0;
        text_json_.clear();
        text_full_.clear();
        error_.clear();
        procs_.clear();
        proc_ts_.clear();
        id_ = s->next_id.fetch_add(1);
        worker_ = worker;
        edit_ = edit;
        text_len_ = text.size();
        size_t keep = cut_at_char(text, TEXT_LIMIT);
        text_cut_ = keep < text.size();
        append_string(text_json_, std::string_view(text).substr(0, keep));
        if (s->files) {
            text_full_ = text;
        }
        t0_ = now_ms(*s);
        if (!s->out_path.empty()) {
            if (auto v = size_of(*s, 1)) {
                out0_ = *v;
                has_out0_ = true;
            }
        }
        if (!s->err_path.empty()) {
            if (auto v = size_of(*s, 2)) {
                err0_ = *v;
                has_err0_ = true;
            }
        }

        auto start_body = [&](const std::string& text_json, bool cut) {
            std::string body;
            append_common(body, *s, "q_start", t0_);
            body += ",\"id\":" + std::to_string(id_);
            body += ",\"worker\":" + std::to_string(worker_);
            body += edit_ ? ",\"edit\":true" : ",\"edit\":false";
            body += ",\"text\":" + text_json;
            body += ",\"text_len\":" + std::to_string(text_len_);
            if (cut) {
                body += ",\"text_cut\":true";
            }
            if (has_out0_) {
                body += ",\"out0\":" + std::to_string(out0_);
            }
            if (has_err0_) {
                body += ",\"err0\":" + std::to_string(err0_);
            }
            return body;
        };
        std::string body = start_body(text_json_, text_cut_);
        std::string short_body;
        if (size_t carry_keep = cut_at_char(text, CARRY_TEXT_LIMIT); carry_keep < keep) {
            std::string short_json;
            append_string(short_json, std::string_view(text).substr(0, carry_keep));
            short_body = start_body(short_json, true);
        }

        active_ = true;
        tl_current = this;
        {
            // the line and the registration as an open query are decided together
            std::lock_guard<std::mutex> lock(s->mu);
            if (write_line_locked(*s, line_of(body))) {
                s->queries++;
                s->open_queries[id_] = OpenQuery { std::move(body), std::move(short_body), {} };
            }
        }
        mono0_ = mono_ms(*s);
    } catch (...) {
        disable_after_exception(s);
    }
}

void Entry::locked() noexcept
{
    if (!active_) {
        return;
    }
    try {
        State* s = g_state.load(std::memory_order_acquire);
        if (s == nullptr) {
            return;
        }
        wait_ms_ = mono_ms(*s) - mono0_;
        has_wait_ = true;
    } catch (...) { }
}

void Entry::status(Status st, std::string_view error) noexcept
{
    if (!active_) {
        return;
    }
    try {
        status_ = st;
        status_set_ = true;
        error_.assign(error.data(), cut_at_char(error, ERROR_LIMIT));
    } catch (...) { }
}

void Entry::interrupted(std::chrono::system_clock::time_point limit) noexcept
{
    if (!active_) {
        return;
    }
    // The timeout thread never interrupts a query that can edit, so only a read-only query past
    // its limit timed out; any other interruption is a cancellation or the server shutting down.
    bool timed_out = !edit_ && std::chrono::system_clock::now() >= limit;
    status(timed_out ? Status::timeout : Status::cancelled);
}

void Entry::rows(uint64_t n) noexcept
{
    if (!active_) {
        return;
    }
    rows_ = n;
    has_rows_ = true;
}

void Entry::parsed(std::chrono::duration<float, std::milli> d) noexcept
{
    if (!active_) {
        return;
    }
    parse_ms_ = d.count();
    has_parse_ = true;
}

void Entry::planned(std::chrono::duration<float, std::milli> d) noexcept
{
    if (!active_) {
        return;
    }
    opt_ms_ = d.count();
    has_opt_ = true;
}

void Entry::executed(std::chrono::duration<float, std::milli> d) noexcept
{
    if (!active_) {
        return;
    }
    exec_ms_ = d.count();
    has_exec_ = true;
}

namespace {

// <dir>/<srv>/q<id>.log: the full text, the procedures, the outcome and the bytes the server wrote
// to its standard output while the query ran. If those bytes do not fit, the first eighth and the
// last three quarters of the file budget are kept: the end of a training run (result, best
// validation) is what is read most.
void write_query_file(State& s, uint64_t id, const std::string& head, int64_t out0, int64_t out1, bool has_range)
{
    const size_t cap = s.hooks.file_bytes;
    std::string content = head;
    if (content.size() > cap) {
        content.resize(cut_at_char(content, cap));
    }

    if (has_range && s.out_read_fd >= 0 && out1 > out0) {
        std::string section = "# server output \xc2\xb7 bytes " + std::to_string(out0) + "-" + std::to_string(out1)
                            + " of " + s.out_path + "\n";
        const size_t len = static_cast<size_t>(out1 - out0);
        if (content.size() + section.size() < cap) {
            size_t budget = cap - content.size() - section.size();
            auto read_at = [&](int64_t off, size_t n, std::string& into) {
                size_t start = into.size();
                into.resize(start + n);
                size_t got = 0;
                while (got < n) {
                    ssize_t r = ::pread(s.out_read_fd, &into[start + got], n - got, off + static_cast<int64_t>(got));
                    if (r < 0 && errno == EINTR) {
                        continue;
                    }
                    if (r <= 0) {
                        break;
                    }
                    got += static_cast<size_t>(r);
                }
                into.resize(start + got);
                return got == n;
            };
            std::string body;
            bool ok;
            if (len <= budget) {
                ok = read_at(out0, len, body);
            } else {
                size_t head_bytes = cap / 8;
                size_t tail_bytes = cap * 3 / 4;
                const size_t omitted_line = 64;
                if (head_bytes + tail_bytes + omitted_line > budget) {
                    head_bytes = budget / 8;
                    tail_bytes = budget * 3 / 4;
                }
                std::string omitted;
                ok = read_at(out0, head_bytes, body);
                if (ok) {
                    if (!body.empty() && body.back() != '\n') {
                        body += '\n';
                    }
                    omitted = "# omitidos " + std::to_string(len - head_bytes - tail_bytes) + " bytes\n";
                    body += omitted;
                    ok = read_at(out1 - static_cast<int64_t>(tail_bytes), tail_bytes, body);
                }
                if (body.size() > budget) {
                    body.resize(budget);
                }
            }
            if (ok || !body.empty()) {
                content += section;
                content += body;
            }
        }
    }

    std::string name = "q" + std::to_string(id) + ".log";
    if (s.hooks.before_file_open) {
        s.hooks.before_file_open();
    }
    // Another worker may have turned the log off since this query wrote its q_end; from then on no
    // file is created.
    if (s.failed.load()) {
        return;
    }
    int fd = ::openat(s.files_dir_fd, name.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_APPEND | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) {
        return; // a failed per-query file is skipped and the JSONL goes on
    }
    int err = write_all(s, fd, content);
    ::close(fd);
    if (err != 0) {
        // a partial file would read as a complete one: it is removed and the query has no file
        ::unlinkat(s.files_dir_fd, name.c_str(), 0);
        return;
    }

    std::lock_guard<std::mutex> lock(s.files_mu);
    s.file_ids.insert(id);
    while (s.file_ids.size() > s.hooks.keep_files) {
        uint64_t oldest = *s.file_ids.begin();
        std::string old = "q" + std::to_string(oldest) + ".log";
        ::unlinkat(s.files_dir_fd, old.c_str(), 0);
        s.file_ids.erase(s.file_ids.begin());
    }
}

} // namespace

void Entry::finish() noexcept
{
    if (!active_) {
        return;
    }
    active_ = false;
    if (tl_current == this) {
        tl_current = nullptr;
    }
    State* s = nullptr;
    bool end_done = false;
    try {
        s = active_state();
        if (s == nullptr) {
            return;
        }
        int64_t ts = now_ms(*s);
        bool has_out1 = false, has_err1 = false;
        int64_t out1 = 0, err1 = 0;
        if (!s->out_path.empty()) {
            if (auto v = size_of(*s, 1)) {
                out1 = *v;
                has_out1 = true;
            }
        }
        if (!s->err_path.empty()) {
            if (auto v = size_of(*s, 2)) {
                err1 = *v;
                has_err1 = true;
            }
        }
        Status st = status_set_ ? status_ : Status::error;
        std::string err_text = status_set_ ? error_ : std::string("end not recorded");

        std::string b;
        append_common(b, *s, "q_end", ts);
        b += ",\"id\":" + std::to_string(id_);
        b += ",\"t0\":" + std::to_string(t0_);
        b += ",\"worker\":" + std::to_string(worker_);
        b += edit_ ? ",\"edit\":true" : ",\"edit\":false";
        b += ",\"proc\":[";
        for (size_t i = 0; i < procs_.size() && i < PROC_LIMIT; i++) {
            if (i > 0)
                b += ',';
            append_string(b, procs_[i]);
        }
        b += ']';
        size_t listed = std::min(procs_.size(), PROC_LIMIT);
        if (procs_.size() > PROC_LIMIT) {
            b += ",\"proc_more\":" + std::to_string(procs_.size() - PROC_LIMIT);
        }
        if (calls_ != listed) {
            b += ",\"proc_calls\":" + std::to_string(calls_);
        }
        b += ",\"status\":\"";
        b += status_name(st);
        b += "\",\"rows\":";
        b += has_rows_ ? std::to_string(rows_) : "null";
        auto ms_field = [&b](const char* key, bool has, double v) {
            b += ",\"";
            b += key;
            b += "\":";
            if (has)
                append_ms(b, v);
            else
                b += "null";
        };
        ms_field("wait_ms", has_wait_, wait_ms_);
        ms_field("parse_ms", has_parse_, parse_ms_);
        ms_field("opt_ms", has_opt_, opt_ms_);
        ms_field("exec_ms", has_exec_, exec_ms_);
        b += ",\"error\":";
        if (err_text.empty())
            b += "null";
        else
            append_string(b, err_text);
        b += ",\"text\":" + text_json_;
        b += ",\"text_len\":" + std::to_string(text_len_);
        if (text_cut_) {
            b += ",\"text_cut\":true";
        }
        if (has_out0_)
            b += ",\"out0\":" + std::to_string(out0_);
        if (has_out1)
            b += ",\"out1\":" + std::to_string(out1);
        if (has_err0_)
            b += ",\"err0\":" + std::to_string(err0_);
        if (has_err1)
            b += ",\"err1\":" + std::to_string(err1);

        bool written;
        {
            // the line and the removal from the open queries are decided together
            std::lock_guard<std::mutex> lock(s->mu);
            written = write_line_locked(*s, line_of(b));
            s->open_queries.erase(id_);
        }
        end_done = true;

        if (written && s->files && s->files_dir_fd >= 0) {
            const std::string dot = " \xc2\xb7 ";
            std::string head = "# mdb query log v1" + dot + s->srv + dot + "q " + std::to_string(id_) + dot + "worker "
                             + std::to_string(worker_) + "\n";
            head += "# start " + iso_ms(t0_) + "\n";
            head += text_full_;
            if (text_full_.empty() || text_full_.back() != '\n') {
                head += "\n";
            }
            for (size_t i = 0; i < procs_.size(); i++) {
                head += "# proc " + procs_[i] + " " + iso_ms(proc_ts_[i]) + "\n";
            }
            head += "# end " + std::string(status_name(st)) + " " + iso_ms(ts);
            if (has_rows_)
                head += dot + "rows " + std::to_string(rows_);
            if (has_wait_)
                head += dot + "wait " + format_ms(wait_ms_) + " ms";
            if (has_parse_)
                head += dot + "parse " + format_ms(parse_ms_) + " ms";
            if (has_opt_)
                head += dot + "opt " + format_ms(opt_ms_) + " ms";
            if (has_exec_)
                head += dot + "exec " + format_ms(exec_ms_) + " ms";
            head += "\n";
            if (!err_text.empty()) {
                head += "# error " + err_text + "\n";
            }
            write_query_file(*s, id_, head, out0_, out1, has_out0_ && has_out1);
        }
    } catch (...) {
        // past q_end only the per-query file is at stake, and a failed file is skipped
        if (!end_done) {
            disable_after_exception(s);
        }
        if (s != nullptr) {
            try {
                std::lock_guard<std::mutex> lock(s->mu);
                s->open_queries.erase(id_);
            } catch (...) { }
        }
    }
}

} // namespace QueryLog
