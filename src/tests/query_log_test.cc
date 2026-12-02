#include "misc/query_log.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <gtest/gtest.h>

namespace {

// The five reference lines of the query log format, schema version 1: one contiguous run of the
// module (open, ready, begin, note_procedure, finish) with an injected clock, pid and stdout
// positions. 1272 bytes with the final newline; the test checks their SHA-256 so that a change to
// this copy is caught as well.
const char* const FIVE_LINES = R"REF({"v":1,"ev":"srv_start","srv":"mdb-20261012T203501Z-412233","ts":1791837301123,"pid":412233,"pst":399145745,"model":"gql","db":"/tmp/cora_fastloop.Ab12Cd","port":7878,"workers":20,"timeout_s":600,"files":true,"out":"/tmp/cora_fastloop.Ab12Cd/server.log","err":null,"log":null,"seg":1}
{"v":1,"ev":"srv_ready","srv":"mdb-20261012T203501Z-412233","ts":1791837301871}
{"v":1,"ev":"q_start","srv":"mdb-20261012T203501Z-412233","ts":1791837307402,"id":1,"worker":3,"edit":true,"text":"CALL gnn_train('s','node_features',{epochs:5,randomSeed:42,patience:999,saveOnBestVal:false,saveFinal:false})\nYIELD testAccuracy, bestValAccuracy, ranEpochs, trainSeconds RETURN *","text_len":179,"out0":1043}
{"v":1,"ev":"q_proc","srv":"mdb-20261012T203501Z-412233","ts":1791837307431,"id":1,"proc":"gnn_train"}
{"v":1,"ev":"q_end","srv":"mdb-20261012T203501Z-412233","ts":1791837309118,"id":1,"t0":1791837307402,"worker":3,"edit":true,"proc":["gnn_train"],"status":"ok","rows":1,"wait_ms":13.004,"parse_ms":4.941,"opt_ms":0.006,"exec_ms":1683.208,"error":null,"text":"CALL gnn_train('s','node_features',{epochs:5,randomSeed:42,patience:999,saveOnBestVal:false,saveFinal:false})\nYIELD testAccuracy, bestValAccuracy, ranEpochs, trainSeconds RETURN *","text_len":179,"out0":1043,"out1":6215}
)REF";

const char* const FIVE_LINES_SHA256 = "8cd0a60e026807b9ee5e971d2cdd9995d2f49fae072d3909c4615291cfd6c8a9";

const char* const SRV = "mdb-20261012T203501Z-412233";
const char* const TRAIN_TEXT = "CALL gnn_train('s','node_features',{epochs:5,randomSeed:42,patience:999,"
                               "saveOnBestVal:false,saveFinal:false})\n"
                               "YIELD testAccuracy, bestValAccuracy, ranEpochs, trainSeconds RETURN *";

// ---------------------------------------------------------------------------------------------
// SHA-256 (FIPS 180-4), enough to fingerprint the reference lines.
std::string sha256_hex(const std::string& data)
{
    static const uint32_t k[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    };
    uint32_t h[8] = { 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                      0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19 };
    auto rotr = [](uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };

    std::string m = data;
    uint64_t bit_len = static_cast<uint64_t>(data.size()) * 8;
    m.push_back(static_cast<char>(0x80));
    while (m.size() % 64 != 56)
        m.push_back('\0');
    for (int i = 7; i >= 0; i--)
        m.push_back(static_cast<char>((bit_len >> (i * 8)) & 0xff));

    for (size_t off = 0; off < m.size(); off += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; i++) {
            w[i] = (uint32_t(uint8_t(m[off + 4 * i])) << 24) | (uint32_t(uint8_t(m[off + 4 * i + 1])) << 16)
                 | (uint32_t(uint8_t(m[off + 4 * i + 2])) << 8) | uint32_t(uint8_t(m[off + 4 * i + 3]));
        }
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; i++) {
            uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ (~e & g);
            uint32_t t1 = hh + s1 + ch + k[i] + w[i];
            uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = s0 + maj;
            hh = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        h[0] += a;
        h[1] += b;
        h[2] += c;
        h[3] += d;
        h[4] += e;
        h[5] += f;
        h[6] += g;
        h[7] += hh;
    }
    char out[65];
    for (int i = 0; i < 8; i++)
        std::snprintf(out + 8 * i, 9, "%08x", h[i]);
    return std::string(out, 64);
}

// ---------------------------------------------------------------------------------------------
std::string make_temp_dir()
{
    char tmpl[] = "/tmp/query_log_test.XXXXXX";
    char* d = ::mkdtemp(tmpl);
    if (d == nullptr) {
        std::abort();
    }
    return d;
}

void remove_tree(const std::string& path)
{
    std::string cmd = "chmod -R u+rwx '" + path + "' 2>/dev/null; rm -rf '" + path + "'";
    if (std::system(cmd.c_str()) != 0) { }
}

std::string read_file(const std::string& path)
{
    std::ifstream in(path, std::ios::binary);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

bool exists(const std::string& path)
{
    struct stat st;
    return ::lstat(path.c_str(), &st) == 0;
}

std::vector<std::string> list_dir(const std::string& path)
{
    std::vector<std::string> res;
    DIR* d = ::opendir(path.c_str());
    if (d == nullptr) {
        return res;
    }
    while (auto* e = ::readdir(d)) {
        std::string n = e->d_name;
        if (n != "." && n != "..") {
            res.push_back(n);
        }
    }
    ::closedir(d);
    std::sort(res.begin(), res.end());
    return res;
}

std::vector<std::string> split_lines(const std::string& s)
{
    std::vector<std::string> res;
    size_t start = 0;
    while (start < s.size()) {
        size_t nl = s.find('\n', start);
        if (nl == std::string::npos) {
            res.push_back(s.substr(start));
            break;
        }
        res.push_back(s.substr(start, nl - start));
        start = nl + 1;
    }
    return res;
}

// Value of a scalar field in one of the module's lines ("" if absent).
std::string field(const std::string& line, const std::string& key)
{
    std::string pat = "\"" + key + "\":";
    size_t p = line.find(pat);
    if (p == std::string::npos) {
        return "";
    }
    p += pat.size();
    if (line[p] == '"') {
        size_t q = line.find('"', p + 1);
        return line.substr(p + 1, q - p - 1);
    }
    size_t q = line.find_first_of(",}", p);
    return line.substr(p, q - p);
}

// A clock that returns the given values in order and then repeats the last one.
struct Sequence {
    std::vector<int64_t> values;
    size_t next = 0;
    int64_t operator()()
    {
        int64_t v = values[std::min(next, values.size() - 1)];
        next++;
        return v;
    }
};

QueryLog::ServerInfo cora_info()
{
    QueryLog::ServerInfo info;
    info.model = "gql";
    info.db = "/tmp/cora_fastloop.Ab12Cd";
    info.port = 7878;
    info.workers = 20;
    info.timeout_s = 600;
    return info;
}

// Hooks of the reference run: fixed clock, pid and stdout positions.
QueryLog::Hooks reference_hooks()
{
    QueryLog::Hooks h;
    auto wall = std::make_shared<Sequence>();
    wall->values = { 1791837301123, 1791837301871, 1791837307402, 1791837307431, 1791837309118 };
    h.now_ms = [wall] { return (*wall)(); };
    auto mono = std::make_shared<std::vector<double>>(std::vector<double> { 1000.0, 1013.004 });
    auto mono_next = std::make_shared<size_t>(0);
    h.mono_ms = [mono, mono_next] {
        double v = (*mono)[std::min(*mono_next, mono->size() - 1)];
        (*mono_next)++;
        return v;
    };
    h.pid = 412233;
    h.pst = 399145745;
    h.out_path = "/tmp/cora_fastloop.Ab12Cd/server.log";
    auto out_sizes = std::make_shared<Sequence>();
    out_sizes->values = { 1043, 6215 };
    h.size_of = [out_sizes](int fd) -> std::optional<int64_t> {
        if (fd == 1) {
            return (*out_sizes)();
        }
        return std::nullopt;
    };
    return h;
}

using ms_f = std::chrono::duration<float, std::milli>;

class QueryLogTest : public ::testing::Test {
protected:
    std::string dir;

    void SetUp() override
    {
        dir = make_temp_dir() + "/log";
    }

    void TearDown() override
    {
        QueryLog::close();
        remove_tree(dir.substr(0, dir.rfind('/')));
    }

    std::string segment(const std::string& srv, int n)
    {
        char buf[32];
        std::snprintf(buf, sizeof buf, ".%04d.jsonl", n);
        return dir + "/" + srv + buf;
    }
};

} // namespace

// ---------------------------------------------------------------------------------------------
TEST_F(QueryLogTest, FiveExampleLines)
{
    ASSERT_EQ(std::strlen(FIVE_LINES), 1272u);
    ASSERT_EQ(sha256_hex(FIVE_LINES), FIVE_LINES_SHA256);

    ASSERT_EQ(QueryLog::open(dir, true, cora_info(), reference_hooks()), "");
    QueryLog::ready();
    {
        QueryLog::Entry e;
        e.begin(TRAIN_TEXT, 3, true);
        e.locked();
        e.parsed(ms_f(4.941f));
        e.planned(ms_f(0.006f));
        QueryLog::note_procedure("gnn_train");
        e.rows(1);
        e.executed(ms_f(1683.208f));
        e.status(QueryLog::Status::ok);
        e.finish();
    }
    EXPECT_EQ(read_file(segment(SRV, 1)), FIVE_LINES);
}

// ---------------------------------------------------------------------------------------------
namespace {

// Segments of the only server in `dir`, in numeric order: (number, content).
std::vector<std::pair<int, std::string>> read_segments(const std::string& dir)
{
    std::vector<std::pair<int, std::string>> res;
    for (auto& name : list_dir(dir)) {
        const std::string suffix = ".jsonl";
        if (name.size() < suffix.size() + 5 || name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0) {
            continue;
        }
        int n = std::atoi(name.substr(name.size() - suffix.size() - 4, 4).c_str());
        res.push_back({ n, read_file(dir + "/" + name) });
    }
    std::sort(res.begin(), res.end());
    return res;
}

std::vector<std::string> all_lines(const std::string& dir)
{
    std::vector<std::string> res;
    for (auto& [n, content] : read_segments(dir)) {
        for (auto& l : split_lines(content)) {
            res.push_back(l);
        }
    }
    return res;
}

std::vector<std::string> lines_with(const std::vector<std::string>& lines, const std::string& ev)
{
    std::vector<std::string> res;
    for (auto& l : lines) {
        if (field(l, "ev") == ev && l.find("\"carry\":true") == std::string::npos) {
            res.push_back(l);
        }
    }
    return res;
}

mode_t mode_of(const std::string& path)
{
    struct stat st;
    if (::lstat(path.c_str(), &st) != 0) {
        return 0;
    }
    return st.st_mode & 07777;
}

// Hooks with a fixed pid (412233) and stdout path, a wall clock and stdout sizes taken in order.
QueryLog::Hooks fixed_hooks(std::vector<int64_t> wall_values, std::vector<int64_t> out_values)
{
    QueryLog::Hooks h;
    auto wall = std::make_shared<Sequence>();
    wall->values = std::move(wall_values);
    h.now_ms = [wall] { return (*wall)(); };
    h.mono_ms = [] { return 0.0; };
    h.pid = 412233;
    h.pst = 399145745;
    h.out_path = "/tmp/cora_fastloop.Ab12Cd/server.log";
    auto out_sizes = std::make_shared<Sequence>();
    out_sizes->values = std::move(out_values);
    h.size_of = [out_sizes](int fd) -> std::optional<int64_t> {
        if (fd == 1) {
            return (*out_sizes)();
        }
        return std::nullopt;
    };
    return h;
}

void run_reference_query()
{
    QueryLog::Entry e;
    e.begin(TRAIN_TEXT, 3, true);
    e.locked();
    e.parsed(ms_f(4.941f));
    e.planned(ms_f(0.006f));
    QueryLog::note_procedure("gnn_train");
    e.rows(1);
    e.executed(ms_f(1683.208f));
    e.status(QueryLog::Status::ok);
    e.finish();
}

void simple_query(const std::string& text, uint32_t worker, bool edit)
{
    QueryLog::Entry e;
    e.begin(text, worker, edit);
    e.status(QueryLog::Status::ok);
    e.finish();
}

} // namespace

TEST_F(QueryLogTest, PerQueryFile)
{
    std::string out_path = dir.substr(0, dir.rfind('/')) + "/server.log";
    std::string out;
    while (out.size() < 1043)
        out += "before the query\n";
    out.resize(1043);
    std::string middle;
    while (middle.size() < 6215 - 1043)
        middle += "[TrainingLoop] epoch=  1/5 \xe2\x98\x85 val=0.71\n";
    middle.resize(6215 - 1043);
    out += middle + "after the query\n";
    {
        std::ofstream f(out_path, std::ios::binary);
        f << out;
    }

    auto hooks = reference_hooks();
    hooks.out_path = out_path;
    ASSERT_EQ(QueryLog::open(dir, true, cora_info(), hooks), "");
    QueryLog::ready();
    run_reference_query();

    std::string expected = std::string("# mdb query log v1 \xc2\xb7 ") + SRV + " \xc2\xb7 q 1 \xc2\xb7 worker 3\n"
                         + "# start 2026-10-12T20:35:07.402Z\n" + TRAIN_TEXT + "\n"
                         + "# proc gnn_train 2026-10-12T20:35:07.431Z\n"
                         + "# end ok 2026-10-12T20:35:09.118Z \xc2\xb7 rows 1 \xc2\xb7 wait 13.004 ms \xc2\xb7 "
                           "parse 4.941 ms \xc2\xb7 opt 0.006 ms \xc2\xb7 exec 1683.208 ms\n"
                         + "# server output \xc2\xb7 bytes 1043-6215 of " + out_path + "\n" + middle;
    std::string qfile = dir + "/" + SRV + "/q1.log";
    EXPECT_EQ(read_file(qfile), expected);
    EXPECT_EQ(mode_of(qfile), 0600u);
    EXPECT_EQ(mode_of(dir + "/" + SRV), 0700u);
    EXPECT_EQ(mode_of(dir), 0700u);
    EXPECT_EQ(mode_of(segment(SRV, 1)), 0600u);
}

TEST_F(QueryLogTest, PerQueryFileKeepsHeadAndTail)
{
    std::string out_path = dir.substr(0, dir.rfind('/')) + "/server.log";
    std::string out;
    int i = 0;
    while (out.size() < 20000) {
        char buf[80];
        std::snprintf(buf, sizeof buf, "line %05d %s\n", i++, std::string(52, 'x').c_str());
        out += buf;
    }
    out.resize(20000);
    {
        std::ofstream f(out_path, std::ios::binary);
        f << out;
    }
    auto hooks = fixed_hooks({ 1791837301123, 1791837307402, 1791837309118 }, { 0, 20000 });
    hooks.out_path = out_path;
    hooks.file_bytes = 8192;
    ASSERT_EQ(QueryLog::open(dir, true, cora_info(), hooks), "");
    simple_query("RETURN 1", 0, false);

    std::string text = read_file(dir + "/" + SRV + "/q1.log");
    std::string section = "# server output \xc2\xb7 bytes 0-20000 of " + out_path + "\n";
    size_t p = text.find(section);
    ASSERT_NE(p, std::string::npos);
    std::string expected_output = out.substr(0, 1024) + "# omitidos 12832 bytes\n" + out.substr(20000 - 6144);
    EXPECT_EQ(text.substr(p + section.size()), expected_output);
    EXPECT_LE(text.size(), 8192u);
}

TEST_F(QueryLogTest, Disabled_DoesNothing)
{
    EXPECT_FALSE(QueryLog::enabled());
    {
        QueryLog::Entry e;
        e.begin("RETURN 1", 0, false);
        e.locked();
        QueryLog::note_procedure("gnn_train");
        e.status(QueryLog::Status::ok);
        e.rows(1);
        e.finish();
    }
    QueryLog::ready();
    EXPECT_FALSE(exists(dir));
    EXPECT_FALSE(QueryLog::enabled());
}

TEST_F(QueryLogTest, StatusPaths)
{
    ASSERT_EQ(QueryLog::open(dir, false, cora_info()), "");
    const std::vector<std::pair<QueryLog::Status, std::string>> cases = {
        { QueryLog::Status::ok, "ok" },
        { QueryLog::Status::parse_error, "parse_error" },
        { QueryLog::Status::query_error, "query_error" },
        { QueryLog::Status::timeout, "timeout" },
        { QueryLog::Status::cancelled, "cancelled" },
        { QueryLog::Status::disconnected, "disconnected" },
        { QueryLog::Status::error, "error" },
    };
    for (auto& [st, name] : cases) {
        QueryLog::Entry e;
        e.begin("RETURN 1", 0, false);
        e.status(QueryLog::Status::error, "first");
        e.status(st);
        e.finish();
    }
    {
        QueryLog::Entry e;
        e.begin("RETURN 2", 0, false);
    }
    auto ends = lines_with(all_lines(dir), "q_end");
    ASSERT_EQ(ends.size(), cases.size() + 1);
    for (size_t i = 0; i < cases.size(); i++) {
        EXPECT_EQ(field(ends[i], "status"), cases[i].second);
        EXPECT_EQ(field(ends[i], "error"), "null") << ends[i];
    }
    EXPECT_EQ(field(ends.back(), "status"), "error");
    EXPECT_EQ(field(ends.back(), "error"), "end not recorded");
}

TEST_F(QueryLogTest, ServerStop)
{
    ASSERT_EQ(QueryLog::open(dir, false, cora_info(), fixed_hooks({ 1791837301123, 1, 2, 3, 4, 5 }, { 0 })), "");
    QueryLog::ready();
    simple_query("RETURN 1", 0, false);
    simple_query("RETURN 2", 0, false);
    QueryLog::close();
    EXPECT_FALSE(QueryLog::enabled());
    auto lines = all_lines(dir);
    ASSERT_FALSE(lines.empty());
    EXPECT_EQ(lines.back(), std::string("{\"v\":1,\"ev\":\"srv_stop\",\"srv\":\"") + SRV
                                + "\",\"ts\":5,\"reason\":\"signal\",\"queries\":2}");
}

TEST_F(QueryLogTest, ParseErrorWithoutStart)
{
    ASSERT_EQ(QueryLog::open(dir, false, cora_info(), fixed_hooks({ 1791837301123, 1791837310000, 1791837310007 }, { 6215, 6390 })), "");
    {
        QueryLog::Entry e;
        e.begin("MATCH (n RETURN n", 0, false);
        e.status(QueryLog::Status::parse_error, "Parsing Exception. Line 1, col: 9: mismatched input 'RETURN'");
        e.finish();
    }
    auto ends = lines_with(all_lines(dir), "q_end");
    ASSERT_EQ(ends.size(), 1u);
    EXPECT_EQ(ends[0],
              std::string("{\"v\":1,\"ev\":\"q_end\",\"srv\":\"") + SRV
                  + "\",\"ts\":1791837310007,\"id\":1,\"t0\":1791837310000,\"worker\":0,\"edit\":false,\"proc\":[],"
                    "\"status\":\"parse_error\",\"rows\":null,\"wait_ms\":null,\"parse_ms\":null,\"opt_ms\":null,"
                    "\"exec_ms\":null,\"error\":\"Parsing Exception. Line 1, col: 9: mismatched input 'RETURN'\","
                    "\"text\":\"MATCH (n RETURN n\",\"text_len\":17,\"out0\":6215,\"out1\":6390}");
}

TEST_F(QueryLogTest, Escaping)
{
    ASSERT_EQ(QueryLog::open(dir, false, cora_info()), "");
    const std::string text = "a\"b\\c\td\x01" "e\x7f" "f\n\r\b\x1f \xc3\xb1 \xf0\x9f\x98\x80 \xc3\x28!";
    simple_query(text, 0, false);
    auto starts = lines_with(all_lines(dir), "q_start");
    ASSERT_EQ(starts.size(), 1u);
    const std::string expected = "\"text\":\"a\\\"b\\\\c\\td\\u0001e\\u007ff\\n\\r\\u0008\\u001f \xc3\xb1 \xf0\x9f\x98\x80 "
                                 "\xef\xbf\xbd(!\",\"text_len\":"
                               + std::to_string(text.size());
    EXPECT_NE(starts[0].find(expected), std::string::npos) << starts[0];
}

TEST_F(QueryLogTest, TruncationAtCharBoundary)
{
    ASSERT_EQ(QueryLog::open(dir, false, cora_info()), "");
    std::string text(4095, 'a');
    text += "\xc3\xa9";
    text += std::string(5000 - text.size(), 'b');
    ASSERT_EQ(text.size(), 5000u);
    std::string error(1023, 'e');
    error += "\xc3\xa9";
    error += std::string(100, 'f');
    {
        QueryLog::Entry e;
        e.begin(text, 0, false);
        e.status(QueryLog::Status::query_error, error);
        e.finish();
    }
    auto lines = all_lines(dir);
    auto starts = lines_with(lines, "q_start");
    auto ends = lines_with(lines, "q_end");
    ASSERT_EQ(starts.size(), 1u);
    ASSERT_EQ(ends.size(), 1u);
    for (auto& l : { starts[0], ends[0] }) {
        EXPECT_EQ(field(l, "text"), std::string(4095, 'a'));
        EXPECT_EQ(field(l, "text_len"), "5000");
        EXPECT_EQ(field(l, "text_cut"), "true");
    }
    EXPECT_EQ(field(ends[0], "error"), std::string(1023, 'e'));
}

TEST_F(QueryLogTest, SegmentRollCarriesOpenQueries)
{
    QueryLog::Hooks h;
    h.segment_bytes = 1024;
    ASSERT_EQ(QueryLog::open(dir, false, cora_info(), h), "");
    QueryLog::ready();
    QueryLog::Entry open_query;
    open_query.begin("CALL gnn_train('s','node_features') YIELD testAccuracy RETURN *", 5, true);
    QueryLog::note_procedure("gnn_train");
    for (int i = 0; i < 20 && read_segments(dir).size() < 2; i++) {
        simple_query("RETURN " + std::to_string(i), 1, false);
    }
    auto segs = read_segments(dir);
    ASSERT_GE(segs.size(), 2u);
    ASSERT_EQ(segs[1].first, 2);
    auto l = split_lines(segs[1].second);
    ASSERT_GE(l.size(), 4u);
    EXPECT_EQ(field(l[0], "ev"), "srv_start");
    EXPECT_EQ(field(l[0], "seg"), "2");
    EXPECT_EQ(field(l[1], "ev"), "srv_ready");
    EXPECT_EQ(field(l[2], "ev"), "q_start");
    EXPECT_EQ(field(l[2], "id"), "1");
    EXPECT_EQ(field(l[3], "ev"), "q_proc");
    EXPECT_EQ(field(l[3], "id"), "1");
    for (int i = 0; i < 4; i++) {
        EXPECT_EQ(field(l[i], "carry"), "true") << l[i];
    }
    // the copies keep the original timestamps
    auto first = split_lines(segs[0].second);
    EXPECT_EQ(field(first[0], "ts"), field(l[0], "ts"));
    EXPECT_EQ(field(first[2], "ts"), field(l[2], "ts"));
    open_query.finish();
}

TEST_F(QueryLogTest, KeepLimits)
{
    ASSERT_EQ(::mkdir(dir.c_str(), 0700), 0);
    const std::string foreign = "mdb-20000101T000000Z-1";
    {
        std::ofstream f(dir + "/" + foreign + ".0001.jsonl");
        f << "{}\n";
    }
    ASSERT_EQ(::mkdir((dir + "/" + foreign).c_str(), 0700), 0);
    {
        std::ofstream f(dir + "/" + foreign + "/q1.log");
        f << "x\n";
    }
    QueryLog::Hooks h = fixed_hooks({ 1791837301123 }, { 0 });
    h.segment_bytes = 1024;
    h.keep_segments = 2;
    h.keep_files = 2;
    ASSERT_EQ(QueryLog::open(dir, true, cora_info(), h), "");
    for (int i = 0; i < 50; i++) {
        simple_query("RETURN " + std::to_string(i), 0, false);
    }
    std::vector<std::string> ours;
    for (auto& n : list_dir(dir)) {
        if (n.rfind(SRV, 0) == 0 && n.size() > std::strlen(SRV) && n[std::strlen(SRV)] == '.') {
            ours.push_back(n);
        }
    }
    ASSERT_EQ(ours.size(), 2u);
    int a = std::atoi(ours[0].substr(std::strlen(SRV) + 1, 4).c_str());
    int b = std::atoi(ours[1].substr(std::strlen(SRV) + 1, 4).c_str());
    EXPECT_GT(a, 1);
    EXPECT_EQ(b, a + 1);
    EXPECT_FALSE(exists(segment(SRV, b + 1)));
    EXPECT_TRUE(exists(dir + "/" + foreign + ".0001.jsonl"));
    EXPECT_EQ(list_dir(dir + "/" + SRV), (std::vector<std::string> { "q49.log", "q50.log" }));
    EXPECT_TRUE(exists(dir + "/" + foreign + "/q1.log"));
}

TEST_F(QueryLogTest, RefusesUnsafeDirectory)
{
    std::string base = dir.substr(0, dir.rfind('/'));

    // group-writable directory
    std::string g = base + "/group";
    ASSERT_EQ(::mkdir(g.c_str(), 0700), 0);
    ASSERT_EQ(::chmod(g.c_str(), 0770), 0);
    EXPECT_NE(QueryLog::open(g, false, cora_info()), "");
    EXPECT_FALSE(QueryLog::enabled());
    EXPECT_TRUE(list_dir(g).empty());

    // symbolic link to a good directory
    std::string real = base + "/real";
    std::string link = base + "/link";
    ASSERT_EQ(::mkdir(real.c_str(), 0700), 0);
    ASSERT_EQ(::symlink(real.c_str(), link.c_str()), 0);
    EXPECT_NE(QueryLog::open(link, false, cora_info()), "");
    EXPECT_NE(QueryLog::open(link + "/", false, cora_info()), "");
    EXPECT_FALSE(QueryLog::enabled());
    EXPECT_TRUE(list_dir(real).empty());

    // a regular file where the directory should be
    std::string file = base + "/file";
    {
        std::ofstream f(file);
        f << "x";
    }
    EXPECT_NE(QueryLog::open(file, false, cora_info()), "");
    EXPECT_EQ(read_file(file), "x");

    // a previous file with the name of the first segment
    std::string pre = base + "/pre";
    ASSERT_EQ(::mkdir(pre.c_str(), 0700), 0);
    {
        std::ofstream f(pre + "/" + SRV + ".0001.jsonl");
        f << "previous\n";
    }
    EXPECT_NE(QueryLog::open(pre, false, cora_info(), fixed_hooks({ 1791837301123 }, { 0 })), "");
    EXPECT_FALSE(QueryLog::enabled());
    EXPECT_EQ(read_file(pre + "/" + SRV + ".0001.jsonl"), "previous\n");
    EXPECT_EQ(list_dir(pre).size(), 1u);

    // missing directories are created with mode 0700
    std::string deep = base + "/a/b/c";
    ASSERT_EQ(QueryLog::open(deep, false, cora_info()), "");
    EXPECT_TRUE(QueryLog::enabled());
    EXPECT_EQ(mode_of(base + "/a"), 0700u);
    EXPECT_EQ(mode_of(base + "/a/b"), 0700u);
    EXPECT_EQ(mode_of(deep), 0700u);
    // a second open while one is active is refused
    EXPECT_NE(QueryLog::open(base + "/other", false, cora_info()), "");
}

TEST_F(QueryLogTest, ConcurrentQueries)
{
    ASSERT_EQ(QueryLog::open(dir, false, cora_info()), "");
    QueryLog::ready();
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; t++) {
        threads.emplace_back([t] {
            for (int i = 0; i < 200; i++) {
                QueryLog::Entry e;
                e.begin("MATCH (n) RETURN n LIMIT " + std::to_string(i), t, i % 3 == 0);
                if (i % 5 == 0) {
                    QueryLog::note_procedure("gnn_sample_list");
                }
                e.rows(i);
                e.status(QueryLog::Status::ok);
                e.finish();
            }
        });
    }
    for (auto& th : threads)
        th.join();
    QueryLog::close();

    auto lines = all_lines(dir);
    EXPECT_GE(lines.size(), 3201u);
    std::map<std::string, int> starts, ends;
    for (auto& l : lines) {
        ASSERT_EQ(l.rfind("{\"v\":1,\"ev\":\"", 0), 0u) << l;
        ASSERT_EQ(l.back(), '}') << l;
        if (l.find("\"carry\":true") != std::string::npos) {
            continue;
        }
        if (field(l, "ev") == "q_start")
            starts[field(l, "id")]++;
        if (field(l, "ev") == "q_end")
            ends[field(l, "id")]++;
    }
    EXPECT_EQ(starts.size(), 1600u);
    for (auto& [id, n] : starts) {
        EXPECT_EQ(n, 1);
        EXPECT_EQ(ends[id], 1) << id;
    }
    EXPECT_EQ(ends.size(), 1600u);
}

TEST_F(QueryLogTest, RollNeverCarriesFinished)
{
    QueryLog::Hooks h;
    h.segment_bytes = 4096;
    h.keep_segments = 1000000;
    ASSERT_EQ(QueryLog::open(dir, false, cora_info(), h), "");
    QueryLog::ready();
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; t++) {
        threads.emplace_back([t] {
            for (int i = 0; i < 100; i++) {
                QueryLog::Entry e;
                e.begin("CALL gnn_sample_list() YIELD name RETURN name /* " + std::to_string(i) + " */", t, true);
                QueryLog::note_procedure("gnn_sample_list");
                e.status(QueryLog::Status::ok);
                e.finish();
            }
        });
    }
    for (auto& th : threads)
        th.join();

    auto segs = read_segments(dir);
    ASSERT_GT(segs.size(), 5u);
    std::map<std::string, int> start_seg, end_seg;
    std::map<std::string, std::set<int>> carried;
    for (auto& [n, content] : segs) {
        for (auto& l : split_lines(content)) {
            auto ev = field(l, "ev");
            bool carry = l.find("\"carry\":true") != std::string::npos;
            if (ev == "q_start" && carry)
                carried[field(l, "id")].insert(n);
            else if (ev == "q_start")
                start_seg[field(l, "id")] = n;
            else if (ev == "q_end")
                end_seg[field(l, "id")] = n;
        }
    }
    ASSERT_EQ(start_seg.size(), 800u);
    for (auto& [id, s] : start_seg) {
        ASSERT_TRUE(end_seg.count(id)) << id;
        int e = end_seg[id];
        std::set<int> expected;
        for (int m = s + 1; m <= e; m++)
            expected.insert(m);
        EXPECT_EQ(carried[id], expected) << "query " << id << " started in " << s << " ended in " << e;
    }
}

TEST_F(QueryLogTest, LongOpenQueriesDoNotRollEveryLine)
{
    // Open queries with long texts make the carried header larger than the segment cap. Each segment
    // must still take many lines of its own, and no q_end may be lost on a roll.
    QueryLog::Hooks h;
    h.segment_bytes = 16384;
    h.keep_segments = 1000000;
    ASSERT_EQ(QueryLog::open(dir, false, cora_info(), h), "");
    const std::string long_text(4000, 'x');
    std::vector<std::unique_ptr<QueryLog::Entry>> open_queries;
    auto open_long = [&](int n) {
        for (int i = 0; i < n; i++) {
            open_queries.push_back(std::make_unique<QueryLog::Entry>());
            open_queries.back()->begin(long_text, 1, true);
        }
    };
    auto short_queries = [](int n) {
        for (int i = 0; i < n; i++) {
            simple_query("RETURN " + std::to_string(i), 0, false);
        }
    };
    auto carried_starts = [](const std::string& segment) {
        std::vector<std::string> res;
        for (auto& l : split_lines(segment)) {
            // the short query whose line made the segment roll may be carried as well
            if (field(l, "ev") == "q_start" && field(l, "carry") == "true" && field(l, "text_len") == "4000") {
                res.push_back(l);
            }
        }
        return res;
    };

    // 10 open: the full header (about 42 KB) passes half the cap, the shortened one fits in it
    open_long(10);
    size_t before = read_segments(dir).size();
    short_queries(200);
    auto segs = read_segments(dir);
    EXPECT_LT(segs.size() - before, 25u);
    auto carried = carried_starts(segs.back().second);
    ASSERT_EQ(carried.size(), 10u);
    for (auto& l : carried) {
        EXPECT_TRUE(field(l, "text") == std::string(256, 'x')) << field(l, "text").size();
        EXPECT_EQ(field(l, "text_len"), "4000");
        EXPECT_EQ(field(l, "text_cut"), "true");
    }

    // 50 open: even the shortened header passes the cap
    open_long(40);
    before = read_segments(dir).size();
    short_queries(200);
    segs = read_segments(dir);
    EXPECT_LT(segs.size() - before, 40u);
    EXPECT_EQ(carried_starts(segs.back().second).size(), 50u);

    for (auto& e : open_queries) {
        e->status(QueryLog::Status::ok);
        e->finish();
    }

    // every query has one q_start and one q_end, and is carried exactly by the segments after its
    // q_start up to the one with its q_end
    segs = read_segments(dir);
    std::map<std::string, int> start_seg, end_seg;
    std::map<std::string, std::set<int>> carried_in;
    for (auto& [n, content] : segs) {
        for (auto& l : split_lines(content)) {
            auto ev = field(l, "ev");
            bool carry = field(l, "carry") == "true";
            if (ev == "q_start" && carry) {
                carried_in[field(l, "id")].insert(n);
            } else if (ev == "q_start") {
                EXPECT_TRUE(start_seg.emplace(field(l, "id"), n).second) << l;
            } else if (ev == "q_end") {
                EXPECT_TRUE(end_seg.emplace(field(l, "id"), n).second) << l;
            }
        }
    }
    ASSERT_EQ(start_seg.size(), 450u);
    for (auto& [id, s] : start_seg) {
        ASSERT_TRUE(end_seg.count(id)) << id;
        std::set<int> expected;
        for (int m = s + 1; m <= end_seg[id]; m++)
            expected.insert(m);
        EXPECT_EQ(carried_in[id], expected) << "query " << id;
    }
    // the q_end keeps the text of the q_start, not the shortened copy
    auto ends = lines_with(all_lines(dir), "q_end");
    EXPECT_TRUE(field(ends.back(), "text") == long_text) << field(ends.back(), "text").size();
}

TEST_F(QueryLogTest, ProcedureDedup)
{
    ASSERT_EQ(QueryLog::open(dir, false, cora_info()), "");
    {
        QueryLog::Entry e;
        e.begin("MATCH (n) CALL gnn_hnsw_search('i', n.embedding, 5) YIELD node RETURN node", 0, true);
        for (int i = 0; i < 2708; i++)
            QueryLog::note_procedure("gnn_hnsw_search");
        e.status(QueryLog::Status::ok);
        e.finish();
    }
    {
        QueryLog::Entry e;
        e.begin("CALL many()", 0, true);
        for (int i = 0; i < 20; i++) {
            char name[8];
            std::snprintf(name, sizeof name, "p%02d", i);
            QueryLog::note_procedure(name);
        }
        e.status(QueryLog::Status::ok);
        e.finish();
    }
    auto lines = all_lines(dir);
    auto procs = lines_with(lines, "q_proc");
    auto ends = lines_with(lines, "q_end");
    ASSERT_EQ(ends.size(), 2u);
    int first = 0, second = 0;
    for (auto& l : procs) {
        (field(l, "id") == "1" ? first : second)++;
    }
    EXPECT_EQ(first, 1);
    EXPECT_EQ(second, 20);
    EXPECT_NE(ends[0].find("\"proc\":[\"gnn_hnsw_search\"],\"proc_calls\":2708,\"status\":"), std::string::npos) << ends[0];
    std::string sixteen = "\"proc\":[";
    for (int i = 0; i < 16; i++) {
        char name[16];
        std::snprintf(name, sizeof name, "%s\"p%02d\"", i ? "," : "", i);
        sixteen += name;
    }
    sixteen += "],\"proc_more\":4,\"proc_calls\":20,\"status\":";
    EXPECT_NE(ends[1].find(sixteen), std::string::npos) << ends[1];
}

TEST_F(QueryLogTest, WriteFailureDisables)
{
    // ENOSPC on the third write: the log stops writing for good and says so once on fd 2.
    auto calls = std::make_shared<int>(0);
    auto after_failure = std::make_shared<int>(0);
    auto err = std::make_shared<std::string>();
    QueryLog::Hooks h;
    h.write_fn = [calls, after_failure, err](int fd, const void* buf, size_t n) -> ssize_t {
        if (fd == 2) {
            err->append(static_cast<const char*>(buf), n);
            return static_cast<ssize_t>(n);
        }
        (*calls)++;
        if (*calls == 3) {
            errno = ENOSPC;
            return -1;
        }
        if (*calls > 3) {
            (*after_failure)++;
        }
        return ::write(fd, buf, n);
    };
    ASSERT_EQ(QueryLog::open(dir, false, cora_info(), h), "");
    QueryLog::ready();
    simple_query("RETURN 1", 0, false);
    simple_query("RETURN 2", 0, false);
    QueryLog::ready();
    {
        QueryLog::Entry e;
        e.begin("CALL x()", 0, true);
        QueryLog::note_procedure("x");
        e.finish();
    }
    EXPECT_EQ(*calls, 3);
    EXPECT_EQ(*after_failure, 0);
    EXPECT_EQ(*err, "query log disabled: " + dir + ": " + std::strerror(ENOSPC) + "\n");
    QueryLog::close();
    EXPECT_EQ(*after_failure, 0);
}

TEST_F(QueryLogTest, NoQueryFileAfterDisable)
{
    // Query 1 writes its q_end; before it creates its per-query file, another worker fails to write
    // its q_start and turns the log off. Query 1 must not create its file after that.
    auto err = std::make_shared<std::string>();
    auto failing = std::make_shared<bool>(false);
    QueryLog::Hooks h = fixed_hooks({ 1791837301123 }, { 0 });
    h.write_fn = [err, failing](int fd, const void* buf, size_t n) -> ssize_t {
        if (fd == 2) {
            err->append(static_cast<const char*>(buf), n);
            return static_cast<ssize_t>(n);
        }
        if (*failing) {
            errno = EIO;
            return -1;
        }
        return ::write(fd, buf, n);
    };
    h.before_file_open = [failing] {
        *failing = true;
        std::thread([] {
            QueryLog::Entry other;
            other.begin("RETURN 2", 1, false);
        }).join();
        *failing = false;
    };
    ASSERT_EQ(QueryLog::open(dir, true, cora_info(), h), "");
    simple_query("RETURN 1", 0, false);

    EXPECT_EQ(*err, "query log disabled: " + dir + ": " + std::strerror(EIO) + "\n");
    EXPECT_TRUE(list_dir(dir + "/" + SRV).empty());
    auto ends = lines_with(all_lines(dir), "q_end");
    ASSERT_EQ(ends.size(), 1u);
    EXPECT_EQ(field(ends[0], "id"), "1");
}

TEST_F(QueryLogTest, FailedQueryFileIsRemoved)
{
    // The disk fills while query 1 writes its per-query file: the partial file is removed and the
    // JSONL goes on, so query 2 is still logged and gets its file.
    auto err = std::make_shared<std::string>();
    auto file_writes = std::make_shared<int>(0);
    QueryLog::Hooks h = fixed_hooks({ 1791837301123 }, { 0 });
    h.write_fn = [err, file_writes](int fd, const void* buf, size_t n) -> ssize_t {
        if (fd == 2) {
            err->append(static_cast<const char*>(buf), n);
            return static_cast<ssize_t>(n);
        }
        char link[64], target[4096];
        std::snprintf(link, sizeof link, "/proc/self/fd/%d", fd);
        ssize_t len = ::readlink(link, target, sizeof target - 1);
        std::string path = len > 0 ? std::string(target, static_cast<size_t>(len)) : "";
        if (path.size() >= 7 && path.compare(path.size() - 7, 7, "/q1.log") == 0) {
            if (++(*file_writes) == 1) {
                return ::write(fd, buf, std::min<size_t>(n, 20));
            }
            errno = ENOSPC;
            return -1;
        }
        return ::write(fd, buf, n);
    };
    ASSERT_EQ(QueryLog::open(dir, true, cora_info(), h), "");
    simple_query("RETURN 1", 0, false);
    simple_query("RETURN 2", 0, false);

    EXPECT_EQ(*file_writes, 2);
    EXPECT_EQ(*err, "");
    EXPECT_EQ(list_dir(dir + "/" + SRV), (std::vector<std::string> { "q2.log" }));
    EXPECT_EQ(lines_with(all_lines(dir), "q_end").size(), 2u);
}

TEST_F(QueryLogTest, InterruptedWriteAndShortWriteDoNotDisable)
{
    auto calls = std::make_shared<int>(0);
    auto err = std::make_shared<std::string>();
    auto hooks = reference_hooks();
    hooks.write_fn = [calls, err](int fd, const void* buf, size_t n) -> ssize_t {
        if (fd == 2) {
            err->append(static_cast<const char*>(buf), n);
            return static_cast<ssize_t>(n);
        }
        (*calls)++;
        if (*calls == 2) {
            errno = EINTR;
            return -1;
        }
        if (*calls == 4 && n > 10) {
            return ::write(fd, buf, n / 2);
        }
        return ::write(fd, buf, n);
    };
    ASSERT_EQ(QueryLog::open(dir, true, cora_info(), hooks), "");
    QueryLog::ready();
    run_reference_query();
    EXPECT_EQ(read_file(segment(SRV, 1)), FIVE_LINES);
    EXPECT_EQ(*err, "");
}

namespace {

// Hooks whose wall clock throws std::bad_alloc on its call number `throw_at` (call 1 is open) and
// that keep what is written to fd 2.
QueryLog::Hooks throwing_clock(int throw_at, std::shared_ptr<std::string> err)
{
    QueryLog::Hooks h = fixed_hooks({ 1791837301123 }, { 0 });
    auto calls = std::make_shared<int>(0);
    h.now_ms = [calls, throw_at]() -> int64_t {
        if (++(*calls) == throw_at) {
            throw std::bad_alloc();
        }
        return 1791837301123;
    };
    h.write_fn = [err](int fd, const void* buf, size_t n) -> ssize_t {
        if (fd == 2) {
            err->append(static_cast<const char*>(buf), n);
            return static_cast<ssize_t>(n);
        }
        return ::write(fd, buf, n);
    };
    return h;
}

std::vector<std::string> events(const std::vector<std::string>& lines)
{
    std::vector<std::string> res;
    for (auto& l : lines) {
        res.push_back(field(l, "ev") + (field(l, "id").empty() ? "" : " " + field(l, "id")));
    }
    return res;
}

} // namespace

TEST_F(QueryLogTest, NothingEscapes)
{
    // The monotonic clock throws at the end of begin, after q_start: the exception is handled as a
    // failed write, so the log turns off and says so once; nothing else reaches the caller.
    auto err = std::make_shared<std::string>();
    QueryLog::Hooks h = throwing_clock(0, err);
    h.mono_ms = []() -> double { throw std::bad_alloc(); };
    ASSERT_EQ(QueryLog::open(dir, false, cora_info(), h), "");
    {
        QueryLog::Entry e;
        e.begin("RETURN 1", 0, true);
        e.locked();
        QueryLog::note_procedure("x");
        e.finish();
    }
    {
        QueryLog::Entry e;
        e.begin("RETURN 2", 0, false);
        e.status(QueryLog::Status::ok);
    } // ~Entry
    {
        QueryLog::Entry e;
        e.begin("RETURN 3", 0, false);
        QueryLog::Finish f { e };
    }
    QueryLog::ready();
    QueryLog::close();
    EXPECT_FALSE(QueryLog::enabled());
    EXPECT_EQ(*err, "query log disabled: " + dir + ": " + std::strerror(ENOMEM) + "\n");
    EXPECT_EQ(events(all_lines(dir)), (std::vector<std::string> { "srv_start", "q_start 1" }));
}

TEST_F(QueryLogTest, ExceptionDuringWriteDisables)
{
    // An exception in begin, in note_procedure or in finish before q_end is a failed write: the log
    // turns off with one line on fd 2 and the next query and srv_stop are not written.
    struct Case {
        const char* where;
        int throw_at; // call of the wall clock that throws: 1 open, 2 begin, 3 the next one
        bool with_proc;
        std::vector<std::string> expected;
    };
    const std::vector<Case> cases = {
        { "begin", 2, false, { "srv_start" } },
        { "note_procedure", 3, true, { "srv_start", "q_start 1" } },
        { "finish", 3, false, { "srv_start", "q_start 1" } },
    };
    std::string base = dir.substr(0, dir.rfind('/'));
    for (auto& c : cases) {
        std::string d = base + "/" + c.where;
        auto err = std::make_shared<std::string>();
        ASSERT_EQ(QueryLog::open(d, false, cora_info(), throwing_clock(c.throw_at, err)), "") << c.where;
        {
            QueryLog::Entry e;
            e.begin("RETURN 1", 0, true);
            if (c.with_proc) {
                QueryLog::note_procedure("x");
            }
            e.status(QueryLog::Status::ok);
            e.finish();
        }
        simple_query("RETURN 2", 0, false);
        QueryLog::ready();
        QueryLog::close();
        EXPECT_EQ(*err, "query log disabled: " + d + ": " + std::strerror(ENOMEM) + "\n") << c.where;
        EXPECT_EQ(events(all_lines(d)), c.expected) << c.where;
    }
}

TEST_F(QueryLogTest, InterruptedClassification)
{
    ASSERT_EQ(QueryLog::open(dir, false, cora_info()), "");
    auto past = std::chrono::system_clock::now() - std::chrono::seconds(5);
    auto future = std::chrono::system_clock::now() + std::chrono::hours(1);
    const std::vector<std::pair<bool, std::chrono::system_clock::time_point>> cases = {
        { true, past },
        { false, past },
        { false, future },
    };
    for (auto& [edit, limit] : cases) {
        QueryLog::Entry e;
        e.begin("MATCH (n) RETURN n", 0, edit);
        e.interrupted(limit);
        e.finish();
    }
    auto ends = lines_with(all_lines(dir), "q_end");
    ASSERT_EQ(ends.size(), 3u);
    EXPECT_EQ(field(ends[0], "status"), "cancelled");
    EXPECT_EQ(field(ends[1], "status"), "timeout");
    EXPECT_EQ(field(ends[2], "status"), "cancelled");
}
