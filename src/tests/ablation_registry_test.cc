// Pins the registry's two resolution modes side by side: memoised (text)
// and re-read per call (watch), and the declaration rules of watch.
#include <cstdlib>
#include <sstream>
#include <string>

#include <gtest/gtest.h>

#include "misc/ablation_registry.h"

namespace {

struct EnvGuard {
    const char* name;
    explicit EnvGuard(const char* n) : name(n) { ::unsetenv(name); }
    ~EnvGuard() { ::unsetenv(name); }
    void set(const char* v) { ::setenv(name, v, 1); }
    void clear() { ::unsetenv(name); }
};

std::string report_line(const char* name) {
    std::ostringstream os;
    Ablation::report(os);
    std::string line;
    std::istringstream in(os.str());
    std::string found;
    while (std::getline(in, line)) {
        if (line.find(std::string("[ABLATION] ") + name + "=") == 0) found = line;
    }
    return found;
}

TEST(AblationWatch, ReturnsFallbackWhenUnset) {
    EnvGuard g("MDB_TEST_WATCH_UNSET");
    EXPECT_EQ(Ablation::watch(g.name, "(unset)"), "(unset)");
    EXPECT_NE(report_line(g.name).find("source=default"), std::string::npos);
    EXPECT_NE(report_line(g.name).find("volatile=yes"), std::string::npos);
}

TEST(AblationWatch, FollowsEveryChangeWithinTheProcess) {
    EnvGuard g("MDB_TEST_WATCH_FLIP");
    g.set("1");
    EXPECT_EQ(Ablation::watch(g.name, ""), "1");
    g.set("0");
    EXPECT_EQ(Ablation::watch(g.name, ""), "0");   // a memoised read would still say 1
    g.clear();
    EXPECT_EQ(Ablation::watch(g.name, "fb"), "fb");
    EXPECT_NE(report_line(g.name).find("=fb source=default"), std::string::npos);
}

TEST(AblationWatch, DeclaresOnceUntilTheValueChanges) {
    EnvGuard g("MDB_TEST_WATCH_COUNT");
    g.set("a");
    const std::size_t before = Ablation::resolved_count();
    Ablation::watch(g.name, "");
    EXPECT_EQ(Ablation::resolved_count(), before + 1);   // one entry for the name
    Ablation::watch(g.name, "");
    Ablation::watch(g.name, "");
    EXPECT_EQ(Ablation::resolved_count(), before + 1);   // repeated identical reads add nothing
    g.set("b");
    Ablation::watch(g.name, "");
    EXPECT_EQ(Ablation::resolved_count(), before + 1);   // a change updates the entry in place
    EXPECT_NE(report_line(g.name).find("=b source=env"), std::string::npos);
}

TEST(AblationText, StaysMemoisedByContrast) {
    EnvGuard g("MDB_TEST_TEXT_MEMO");
    g.set("first");
    EXPECT_EQ(Ablation::text(g.name, ""), "first");
    g.set("second");
    EXPECT_EQ(Ablation::text(g.name, ""), "first");   // the documented guarantee
    EXPECT_EQ(report_line(g.name).find("volatile=yes"), std::string::npos);
}

}  // namespace
