#include <gtest/gtest.h>

#include <bitset>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "query/parser/paths/path_atom.h"
#include "query/parser/paths/path_kleene_plus.h"
#include "query/parser/paths/path_kleene_star.h"
#include "query/parser/paths/path_optional.h"
#include "query/parser/paths/path_sequence.h"
#include "query/parser/paths/regular_path_expr.h"

// Every nesting of the path operators over one another, up to three deep, built
// the way the SPARQL and MQL parsers build them. A star constructs its operand
// through PathDenull, which found no rule for a plus and called itself again
// with the same plus, so a star over a plus, as in (p+)*, recursed until the
// stack overflowed. Each nesting must now be built, and the expression built
// must accept the paths its operators say, no more and no fewer: over one edge
// type a path is told by its length, so the test compares the lengths an
// expression accepts with the lengths its operators give, up to MAX_LENGTH.

namespace {

constexpr size_t MAX_LENGTH = 12;

using Lengths = std::bitset<MAX_LENGTH + 1>;

// One operator over a path. The counts of a quantifier are min and max, and
// max < 0 means no maximum.
struct Operator {
    enum Kind { STAR, PLUS, OPTIONAL, QUANTIFIER } kind;
    int min = 0;
    int max = 0;
    // How the operator is written; the repetition forms differ between SPARQL
    // and MQL only in that MQL keeps a repetition of one step as a sequence.
    std::string text;
};

enum class Language { SPARQL, MQL };

std::vector<Operator> operators(Language language)
{
    std::vector<Operator> res {
        { Operator::STAR, 0, 0, "*" },
        { Operator::PLUS, 0, 0, "+" },
        { Operator::OPTIONAL, 0, 0, "?" },
    };
    if (language == Language::SPARQL) {
        res.push_back({ Operator::QUANTIFIER, 1, 1, "{1}" });
        res.push_back({ Operator::QUANTIFIER, 2, 2, "{2}" });
        res.push_back({ Operator::QUANTIFIER, 0, 1, "{0,1}" });
        res.push_back({ Operator::QUANTIFIER, 1, 2, "{1,2}" });
        res.push_back({ Operator::QUANTIFIER, 0, 2, "{,2}" });
        res.push_back({ Operator::QUANTIFIER, 2, -1, "{2,}" });
    } else {
        res.push_back({ Operator::QUANTIFIER, 1, 1, "{1,1}" });
        res.push_back({ Operator::QUANTIFIER, 2, 2, "{2,2}" });
        res.push_back({ Operator::QUANTIFIER, 0, 1, "{0,1}" });
        res.push_back({ Operator::QUANTIFIER, 1, 2, "{1,2}" });
        res.push_back({ Operator::QUANTIFIER, 0, 2, "{0,2}" });
    }
    return res;
}

// What QueryVisitor::visitPathPrimary of SPARQL and the path visitors of MQL
// build for `op` over `path`.
std::unique_ptr<RegularPathExpr> apply(Language language, const Operator& op, std::unique_ptr<RegularPathExpr> path)
{
    switch (op.kind) {
    case Operator::STAR:
        return std::make_unique<PathKleeneStar>(std::move(path));
    case Operator::PLUS:
        return std::make_unique<PathKleenePlus>(std::move(path));
    case Operator::OPTIONAL:
        if (path->nullable()) {
            return path;
        }
        return std::make_unique<PathOptional>(std::move(path));
    case Operator::QUANTIFIER: {
        std::vector<std::unique_ptr<RegularPathExpr>> seq;
        int i = 0;
        for (; i < op.min; i++) {
            seq.push_back(path->clone());
        }
        if (op.max < 0) {
            seq.push_back(std::make_unique<PathKleeneStar>(path->clone()));
        } else {
            for (; i < op.max; i++) {
                seq.push_back(std::make_unique<PathOptional>(path->clone()));
            }
        }
        if (language == Language::SPARQL && seq.size() == 1) {
            return std::move(seq.front());
        }
        return std::make_unique<PathSequence>(std::move(seq));
    }
    }
    return path;
}

// The lengths of a path made of one path of `a` followed by one of `b`.
Lengths concatenate(const Lengths& a, const Lengths& b)
{
    Lengths res;
    for (size_t i = 0; i <= MAX_LENGTH; i++) {
        if (a[i]) {
            res |= b << i;
        }
    }
    return res;
}

// The lengths of zero or more paths of `a` one after another.
Lengths closure(const Lengths& a)
{
    Lengths res;
    res[0] = true;
    while (true) {
        const Lengths next = res | concatenate(res, a);
        if (next == res) {
            return res;
        }
        res = next;
    }
}

Lengths power(const Lengths& a, int n)
{
    Lengths res;
    res[0] = true;
    for (int i = 0; i < n; i++) {
        res = concatenate(res, a);
    }
    return res;
}

// The lengths `op` over a path of lengths `a` accepts, from the meaning of the
// operator alone.
Lengths expected(const Operator& op, const Lengths& a)
{
    switch (op.kind) {
    case Operator::STAR:
        return closure(a);
    case Operator::PLUS:
        return concatenate(a, closure(a));
    case Operator::OPTIONAL: {
        Lengths res = a;
        res[0] = true;
        return res;
    }
    case Operator::QUANTIFIER: {
        if (op.max < 0) {
            return concatenate(power(a, op.min), closure(a));
        }
        Lengths res;
        for (int k = op.min; k <= op.max; k++) {
            res |= power(a, k);
        }
        return res;
    }
    }
    return a;
}

ObjectId edge_type_id(const std::string& name)
{
    static std::unordered_map<std::string, uint64_t> ids;
    return ObjectId(ids.emplace(name, ids.size() + 1).first->second);
}

// The lengths the automaton of `path` accepts over edges of type p.
Lengths accepted(const RegularPathExpr& path)
{
    const RPQ_DFA dfa = path.get_rpq_automaton(&edge_type_id);
    const ObjectId p = edge_type_id("p");
    Lengths res;
    uint32_t state = dfa.start_state;
    for (size_t length = 0; length <= MAX_LENGTH; length++) {
        res[length] = dfa.is_final_state[state];
        bool moved = false;
        for (const auto& transition : dfa.from_to_connections[state]) {
            EXPECT_EQ(transition.type_id.id, p.id);
            EXPECT_FALSE(transition.inverse);
            if (transition.type_id == p && !transition.inverse) {
                EXPECT_FALSE(moved) << "two transitions on p leave state " << state;
                state = transition.to;
                moved = true;
            }
        }
        if (!moved) {
            break;
        }
    }
    return res;
}

std::string describe(const std::vector<Operator>& nesting)
{
    std::string res = "p";
    for (const auto& op : nesting) {
        res = "(" + res + ")" + op.text;
    }
    return res;
}

void check_every_nesting(Language language)
{
    const auto ops = operators(language);
    size_t checked = 0;
    std::vector<std::vector<Operator>> nestings { {} };
    for (size_t depth = 1; depth <= 3; depth++) {
        std::vector<std::vector<Operator>> deeper;
        for (const auto& nesting : nestings) {
            for (const auto& op : ops) {
                auto longer = nesting;
                longer.push_back(op);
                deeper.push_back(std::move(longer));
            }
        }
        nestings = std::move(deeper);

        for (const auto& nesting : nestings) {
            std::unique_ptr<RegularPathExpr> path = std::make_unique<PathAtom>("p", false);
            Lengths lengths;
            lengths[1] = true;
            for (const auto& op : nesting) {
                path = apply(language, op, std::move(path));
                lengths = expected(op, lengths);
            }
            const std::string text = describe(nesting);
            EXPECT_EQ(path->nullable(), static_cast<bool>(lengths[0])) << text << " built as " << path->to_string();
            EXPECT_EQ(accepted(*path), lengths) << text << " built as " << path->to_string();
            // A copy, as a repetition of the whole makes, is built again.
            EXPECT_EQ(accepted(*path->clone()), lengths) << text;
            checked++;
        }
    }
    EXPECT_EQ(checked, ops.size() + ops.size() * ops.size() + ops.size() * ops.size() * ops.size());
}

} // namespace

TEST(PathDenull, EveryNestingOfSparqlPathOperatorsUpToThreeDeep)
{
    check_every_nesting(Language::SPARQL);
}

TEST(PathDenull, EveryNestingOfMqlPathOperatorsUpToThreeDeep)
{
    check_every_nesting(Language::MQL);
}

// The examples of the operators a star removes.
TEST(PathDenull, AStarDropsTheOperatorsItsOperandRepeats)
{
    auto atom = [] { return std::make_unique<PathAtom>("p", false); };
    EXPECT_EQ(PathKleeneStar(std::make_unique<PathKleenePlus>(atom())).to_string(), "(:p)*");
    EXPECT_EQ(PathKleeneStar(std::make_unique<PathKleeneStar>(atom())).to_string(), "(:p)*");
    EXPECT_EQ(PathKleeneStar(std::make_unique<PathOptional>(atom())).to_string(), "(:p)*");
    EXPECT_EQ(
        PathKleeneStar(std::make_unique<PathKleenePlus>(std::make_unique<PathOptional>(atom()))).to_string(),
        "(:p)*"
    );
}
