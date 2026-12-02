#include <gtest/gtest.h>

#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <type_traits>
#include <typeinfo>
#include <vector>

#include "graph_models/common/conversions.h"
#include "query/exceptions.h"
#include "query/optimizer/property_graph_model/expr_to_binding_expr.h"
#include "query/parser/expr/gql/expr_printer.h"
#include "query/parser/expr/gql/exprs.h"
#include "query/query_context.h"
#include "query/rewriter/gql/expr/rewrite_rules/literal_simplification.h"

using namespace GQL;

// Every expression type ExprVisitor declares. A type added to ExprVisitor and
// missing here leaves Exhaustive abstract, and a name here that ExprVisitor
// does not declare fails its override, so the list cannot drift from the
// visitor; make<T> below has no generic definition, so a listed type without
// a sample fails to link.
#define GQL_EXPR_TYPES(X)                                                                          \
    X(ExprAnd) X(ExprOr) X(ExprNot) X(ExprHasNodeLabel) X(ExprHasEdgeLabel) X(ExprWildcardLabel)   \
    X(ExprEquals) X(ExprVar) X(ExprProperty) X(ExprXor) X(ExprConcat) X(ExprGreaterOrEquals)       \
    X(ExprGreater) X(ExprIs) X(ExprLessOrEquals) X(ExprLess) X(ExprNotEquals) X(ExprTerm)          \
    X(ExprAddition) X(ExprSubtraction) X(ExprMultiplication) X(ExprDivision) X(ExprAbs)            \
    X(ExprModulo) X(ExprSin) X(ExprCos) X(ExprTan) X(ExprCot) X(ExprSinh) X(ExprCosh) X(ExprTanh)  \
    X(ExprAsin) X(ExprAcos) X(ExprAtan) X(ExprDegrees) X(ExprRadians) X(ExprLog) X(ExprLog10)      \
    X(ExprLn) X(ExprExp) X(ExprPower) X(ExprSqrt) X(ExprFloor) X(ExprCeil) X(ExprLength)           \
    X(ExprSubStr) X(ExprFold) X(ExprSingleTrim) X(ExprMultiTrim) X(ExprNormalize) X(ExprNullIf)    \
    X(ExprCoalesce) X(ExprSimpleCase) X(ExprSearchedCase) X(ExprCast) X(ExprAggCountAll)           \
    X(ExprAggCount) X(ExprAggAvg) X(ExprAggMax) X(ExprAggMin) X(ExprAggSum) X(ExprAggStddevPop)    \
    X(ExprAggStddevSamp) X(ExprAggCollect) X(ExprAggPercentileCont) X(ExprAggPercentileDisc)       \
    X(ExprAggProject) X(ExprLabels) X(ExprElementId) X(ExprProperties) X(ExprIn)                   \
    X(ExprCosineDistance)

namespace {

#define GQL_EXPR_VISIT(T) \
    void visit(T&) override { }
class Exhaustive final : public ExprVisitor {
public:
    GQL_EXPR_TYPES(GQL_EXPR_VISIT)
};
#undef GQL_EXPR_VISIT

std::ostream& print_oid(std::ostream& os, ObjectId oid)
{
    return os << "#" << oid.id;
}

// Hands out the arguments of a sample, always in the order make<T> asks for
// them. In Vars mode every argument is a variable of its own, so the
// variables a correct expression declares are exactly the ones its printed
// form shows; aggregate_at puts COUNT(*) in one argument instead. In Literals
// mode every argument is the integer 1, except the argument at variable_at,
// which is a variable.
class Filler {
public:
    enum class Mode { Vars, Literals };

    Filler(QueryContext& ctx, Mode mode, bool optionals_present = true, int aggregate_at = -1, int variable_at = -1) :
        ctx(ctx),
        mode(mode),
        optionals_present(optionals_present),
        aggregate_at(aggregate_at),
        variable_at(variable_at)
    { }

    std::unique_ptr<Expr> slot()
    {
        int index = slots_++;
        if (mode == Mode::Literals) {
            if (index == variable_at) {
                return std::make_unique<ExprVar>(fresh());
            }
            return std::make_unique<ExprTerm>(Common::Conversions::pack_int(1));
        }
        if (index == aggregate_at) {
            return std::make_unique<ExprAggCountAll>(fresh());
        }
        return std::make_unique<ExprVar>(fresh());
    }

    std::unique_ptr<Expr> optional()
    {
        return optionals_present ? slot() : nullptr;
    }

    std::vector<std::unique_ptr<Expr>> list()
    {
        std::vector<std::unique_ptr<Expr>> v;
        v.push_back(slot());
        v.push_back(slot());
        return v;
    }

    VarId own() { return fresh(); }    // a variable the expression holds by itself
    VarId output() { return fresh(); } // the variable an aggregate writes
    int slots() const { return slots_; }

private:
    VarId fresh() { return ctx.get_or_create_var("v" + std::to_string(ctx.get_var_size())); }

    QueryContext& ctx;
    Mode mode;
    bool optionals_present;
    int aggregate_at;
    int variable_at;
    int slots_ = 0;
};

struct Sample {
    std::unique_ptr<Expr> expr;
    // A printed variable that the expression declares under another one.
    std::map<VarId, VarId> declared_as;
};

template<class T>
Sample make(Filler& f);

#define UNARY(T)                                       \
    template<>                                         \
    Sample make<T>(Filler & f)                         \
    {                                                  \
        auto e = f.slot();                             \
        return { std::make_unique<T>(std::move(e)), {} }; \
    }
UNARY(ExprAbs) UNARY(ExprAcos) UNARY(ExprAsin) UNARY(ExprAtan) UNARY(ExprCeil) UNARY(ExprCos)
UNARY(ExprCosh) UNARY(ExprCot) UNARY(ExprDegrees) UNARY(ExprExp) UNARY(ExprFloor) UNARY(ExprLength)
UNARY(ExprLn) UNARY(ExprLog10) UNARY(ExprNot) UNARY(ExprRadians) UNARY(ExprSin) UNARY(ExprSinh)
UNARY(ExprSqrt) UNARY(ExprTan) UNARY(ExprTanh)
#undef UNARY

#define BINARY(T)                                                         \
    template<>                                                            \
    Sample make<T>(Filler & f)                                            \
    {                                                                     \
        auto lhs = f.slot();                                              \
        auto rhs = f.slot();                                              \
        return { std::make_unique<T>(std::move(lhs), std::move(rhs)), {} }; \
    }
BINARY(ExprAddition) BINARY(ExprConcat) BINARY(ExprCosineDistance) BINARY(ExprDivision)
BINARY(ExprEquals) BINARY(ExprGreater) BINARY(ExprGreaterOrEquals) BINARY(ExprIn) BINARY(ExprIs)
BINARY(ExprLess) BINARY(ExprLessOrEquals) BINARY(ExprLog) BINARY(ExprModulo) BINARY(ExprMultiplication)
BINARY(ExprNotEquals) BINARY(ExprNullIf) BINARY(ExprPower) BINARY(ExprSubtraction) BINARY(ExprXor)
#undef BINARY

#define AGGREGATE(T)                                                   \
    template<>                                                         \
    Sample make<T>(Filler & f)                                         \
    {                                                                  \
        auto e = f.slot();                                             \
        return { std::make_unique<T>(std::move(e), false, f.output()), {} }; \
    }
AGGREGATE(ExprAggAvg) AGGREGATE(ExprAggCollect) AGGREGATE(ExprAggCount) AGGREGATE(ExprAggMax)
AGGREGATE(ExprAggMin) AGGREGATE(ExprAggStddevPop) AGGREGATE(ExprAggStddevSamp) AGGREGATE(ExprAggSum)
#undef AGGREGATE

#define PERCENTILE(T)                                                                    \
    template<>                                                                           \
    Sample make<T>(Filler & f)                                                           \
    {                                                                                    \
        auto e = f.slot();                                                               \
        auto p = f.slot();                                                               \
        return { std::make_unique<T>(std::move(e), std::move(p), false, f.output()), {} }; \
    }
PERCENTILE(ExprAggPercentileCont) PERCENTILE(ExprAggPercentileDisc)
#undef PERCENTILE

template<> Sample make<ExprAggCountAll>(Filler& f) { return { std::make_unique<ExprAggCountAll>(f.output()), {} }; }

template<> Sample make<ExprAggProject>(Filler& f)
{
    auto name = f.slot();
    auto source = f.optional();
    auto target = f.optional();
    return { std::make_unique<ExprAggProject>(std::move(name), f.output(), ProjectionOptions(), std::move(source), std::move(target)), {} };
}

template<> Sample make<ExprAnd>(Filler& f) { return { std::make_unique<ExprAnd>(f.list()), {} }; }
template<> Sample make<ExprOr>(Filler& f) { return { std::make_unique<ExprOr>(f.list()), {} }; }
template<> Sample make<ExprCoalesce>(Filler& f) { return { std::make_unique<ExprCoalesce>(f.list()), {} }; }

template<> Sample make<ExprCast>(Filler& f)
{
    auto e = f.slot();
    return { std::make_unique<ExprCast>(std::move(e), GQL_OID::GenericType::STRING), {} };
}

template<> Sample make<ExprFold>(Filler& f)
{
    auto e = f.slot();
    return { std::make_unique<ExprFold>(std::move(e), true), {} };
}

template<> Sample make<ExprNormalize>(Filler& f)
{
    auto e = f.slot();
    return { std::make_unique<ExprNormalize>(std::move(e), "NFC"), {} };
}

template<> Sample make<ExprSubStr>(Filler& f)
{
    auto s = f.slot();
    auto n = f.slot();
    return { std::make_unique<ExprSubStr>(std::move(s), std::move(n), true), {} };
}

template<> Sample make<ExprSingleTrim>(Filler& f)
{
    auto s = f.slot();
    auto c = f.optional();
    return { std::make_unique<ExprSingleTrim>(std::move(s), std::move(c), "BOTH"), {} };
}

template<> Sample make<ExprMultiTrim>(Filler& f)
{
    auto s = f.slot();
    auto d = f.optional();
    return { std::make_unique<ExprMultiTrim>(std::move(s), std::move(d), "BTRIM"), {} };
}

template<> Sample make<ExprSimpleCase>(Filler& f)
{
    auto operand = f.slot();
    std::vector<std::pair<std::pair<std::string, std::vector<std::unique_ptr<Expr>>>, std::unique_ptr<Expr>>> clauses;
    for (const char* op : { "=", ">" }) {
        auto operands = f.list();
        auto result = f.slot();
        clauses.emplace_back(std::make_pair(std::string(op), std::move(operands)), std::move(result));
    }
    auto otherwise = f.optional();
    return { std::make_unique<ExprSimpleCase>(std::move(operand), std::move(clauses), std::move(otherwise)), {} };
}

template<> Sample make<ExprSearchedCase>(Filler& f)
{
    std::vector<std::pair<std::unique_ptr<Expr>, std::unique_ptr<Expr>>> clauses;
    for (int i = 0; i < 2; i++) {
        auto condition = f.slot();
        auto result = f.slot();
        clauses.emplace_back(std::move(condition), std::move(result));
    }
    auto otherwise = f.optional();
    return { std::make_unique<ExprSearchedCase>(std::move(clauses), std::move(otherwise)), {} };
}

template<> Sample make<ExprVar>(Filler& f) { return { std::make_unique<ExprVar>(f.own()), {} }; }
template<> Sample make<ExprTerm>(Filler&) { return { std::make_unique<ExprTerm>(Common::Conversions::pack_int(1)), {} }; }

template<> Sample make<ExprProperty>(Filler& f)
{
    VarId object = f.own();
    VarId value = f.own();
    return { std::make_unique<ExprProperty>(object, Common::Conversions::pack_int(7), value, VarType::Node), { { object, value } } };
}

template<> Sample make<ExprHasNodeLabel>(Filler& f) { return { std::make_unique<ExprHasNodeLabel>(f.own(), Common::Conversions::pack_int(3)), {} }; }
template<> Sample make<ExprHasEdgeLabel>(Filler& f) { return { std::make_unique<ExprHasEdgeLabel>(f.own(), Common::Conversions::pack_int(3)), {} }; }
template<> Sample make<ExprWildcardLabel>(Filler& f) { return { std::make_unique<ExprWildcardLabel>(f.own(), VarType::Node), {} }; }
template<> Sample make<ExprLabels>(Filler& f) { return { std::make_unique<ExprLabels>(f.own(), VarType::Node), {} }; }
template<> Sample make<ExprElementId>(Filler& f) { return { std::make_unique<ExprElementId>(f.own()), {} }; }
template<> Sample make<ExprProperties>(Filler& f) { return { std::make_unique<ExprProperties>(f.own(), VarType::Node), {} }; }

// Prints like ExprPrinter and counts what the printer reached.
class Audit : public ExprPrinter {
public:
    explicit Audit(std::ostream& os) : ExprPrinter(os) { }
    using ExprPrinter::visit;

    void visit(ExprTerm& e) override
    {
        literal_leaves++;
        ExprPrinter::visit(e);
    }

    void visit(ExprVar& e) override
    {
        var_leaves++;
        ExprPrinter::visit(e);
    }

    void visit(ExprAggCountAll& e) override
    {
        aggregate_leaves++;
        ExprPrinter::visit(e);
    }

    int literal_leaves = 0;
    int var_leaves = 0;
    int aggregate_leaves = 0;
};

struct Printed {
    std::string text;
    int literal_leaves;
    int var_leaves;
    int aggregate_leaves;
};

Printed print(Expr& e)
{
    std::ostringstream os;
    Audit audit(os);
    e.accept_visitor(audit);
    return { os.str(), audit.literal_leaves, audit.var_leaves, audit.aggregate_leaves };
}

std::set<VarId> printed_vars(QueryContext& ctx, const std::string& text, const std::map<VarId, VarId>& declared_as)
{
    std::set<VarId> vars;
    std::regex var_re("\\?(v[0-9]+)");
    for (auto it = std::sregex_iterator(text.begin(), text.end(), var_re); it != std::sregex_iterator(); ++it) {
        bool found = false;
        VarId var = ctx.get_var((*it)[1].str(), &found);
        EXPECT_TRUE(found) << (*it)[1].str();
        auto renamed = declared_as.find(var);
        vars.insert(renamed == declared_as.end() ? var : renamed->second);
    }
    return vars;
}

const char* optionals_trace(bool optionals_present)
{
    return optionals_present ? "optional arguments present" : "optional arguments absent";
}

template<class T>
void check_variables(QueryContext& ctx, bool optionals_present)
{
    SCOPED_TRACE(typeid(T).name());
    SCOPED_TRACE(optionals_trace(optionals_present));
    Filler f(ctx, Filler::Mode::Vars, optionals_present);
    Sample s = make<T>(f);
    const Expr* built = s.expr.get();
    ASSERT_TRUE(typeid(*built) == typeid(T));
    Printed p = print(*s.expr);
    if (!std::is_same<T, ExprTerm>::value) {
        EXPECT_EQ(p.literal_leaves, 0) << "fill every argument through Filler: " << p.text;
    }
    const int expected_var_leaves = f.slots() + (std::is_same<T, ExprVar>::value ? 1 : 0);
    EXPECT_EQ(p.var_leaves, expected_var_leaves) << "the printer skips an argument: " << p.text;
    std::set<VarId> declared;
    ASSERT_NO_THROW(declared = s.expr->get_all_vars()) << p.text;
    EXPECT_EQ(declared, printed_vars(ctx, p.text, s.declared_as)) << p.text;
}

template<class T>
void check_aggregation(QueryContext& ctx, bool is_aggregate, bool optionals_present)
{
    SCOPED_TRACE(typeid(T).name());
    SCOPED_TRACE(optionals_trace(optionals_present));
    Filler probe(ctx, Filler::Mode::Vars, optionals_present);
    Sample base = make<T>(probe);
    bool aggregates = false;
    ASSERT_NO_THROW(aggregates = base.expr->has_aggregation()) << print(*base.expr).text;
    EXPECT_EQ(aggregates, is_aggregate) << print(*base.expr).text;
    for (int i = 0; i < probe.slots(); i++) {
        Filler f(ctx, Filler::Mode::Vars, optionals_present, i);
        Sample s = make<T>(f);
        Printed p = print(*s.expr);
        ASSERT_EQ(p.aggregate_leaves, 1) << "argument " << i << ": " << p.text;
        EXPECT_TRUE(s.expr->has_aggregation()) << "argument " << i << ": " << p.text;
    }
}

class GqlExprInvariant : public ::testing::Test {
protected:
    void SetUp() override
    {
        QueryContext::set_query_ctx(&ctx);
        QueryContext::_debug_print = &print_oid;
    }

    QueryContext ctx;
};

} // namespace

// Every type runs with and without its optional arguments: an optional
// argument declared through slot() instead of optional_slot() throws only
// when it is absent.
#define GQL_EXPR_CHECK(T)                                                                        \
    for (bool optionals_present : { true, false }) {                                             \
        check_variables<T>(ctx, optionals_present);                                              \
        check_aggregation<T>(ctx, std::string(#T).rfind("ExprAgg", 0) == 0, optionals_present); \
    }

TEST_F(GqlExprInvariant, EveryArgumentIsDeclared)
{
    Exhaustive registered;
    (void) registered;
    GQL_EXPR_TYPES(GQL_EXPR_CHECK)

    // The checks above read only the variables of the printed text, so a
    // printer that writes the wrong operator passes them.
    ExprLessOrEquals at_most(
        std::make_unique<ExprVar>(ctx.get_or_create_var("a")),
        std::make_unique<ExprVar>(ctx.get_or_create_var("b"))
    );
    EXPECT_EQ(print(at_most).text, "?a <= ?b");
}

TEST_F(GqlExprInvariant, MissingMandatoryArgumentIsASemanticError)
{
    ExprAddition broken(std::make_unique<ExprVar>(ctx.get_or_create_var("x")), nullptr);
    EXPECT_THROW(broken.get_all_vars(), QuerySemanticException);
    EXPECT_THROW(broken.has_aggregation(), QuerySemanticException);

    ExprSingleTrim no_character(std::make_unique<ExprVar>(ctx.get_or_create_var("y")), nullptr, "BOTH");
    EXPECT_EQ(no_character.get_all_vars().size(), 1u);

    // Every COALESCE argument is mandatory: the NULL literal is a term, not an
    // empty argument, so an empty one is a construct the builder did not build.
    std::vector<std::unique_ptr<Expr>> arguments;
    arguments.push_back(nullptr);
    arguments.push_back(std::make_unique<ExprVar>(ctx.get_or_create_var("z")));
    ExprCoalesce empty_first(std::move(arguments));
    EXPECT_THROW(empty_first.get_all_vars(), QuerySemanticException);
}

namespace {
template<class T>
void check_clone(QueryContext& ctx)
{
    SCOPED_TRACE(typeid(T).name());
    for (bool optionals_present : { true, false }) {
        SCOPED_TRACE(optionals_trace(optionals_present));
        Filler f(ctx, Filler::Mode::Vars, optionals_present);
        Sample s = make<T>(f);
        std::unique_ptr<Expr> copy = s.expr->clone();
        ASSERT_NE(copy, nullptr);
        const Expr* copied = copy.get();
        EXPECT_TRUE(typeid(*copied) == typeid(T));
        Printed p = print(*s.expr);
        EXPECT_EQ(print(*copy).text, p.text);
        std::set<VarId> copied_vars;
        std::set<VarId> original_vars;
        ASSERT_NO_THROW(copied_vars = copy->get_all_vars()) << p.text;
        ASSERT_NO_THROW(original_vars = s.expr->get_all_vars()) << p.text;
        EXPECT_EQ(copied_vars, original_vars) << p.text;
    }
}
} // namespace

#define GQL_EXPR_CLONE(T) check_clone<T>(ctx);

TEST_F(GqlExprInvariant, CloneKeepsEveryArgument)
{
    GQL_EXPR_TYPES(GQL_EXPR_CLONE)
}

namespace {
// An addition that claims to have no arguments. The folding rule must still
// refuse it: its conversion reads a variable.
class LyingAddition : public ExprAddition {
public:
    using ExprAddition::ExprAddition;
    void describe(ExprParts&) const override { }
};
} // namespace

TEST_F(GqlExprInvariant, FoldingRefusesABindingReadThatTheArgumentListHides)
{
    std::unique_ptr<Expr> lying = std::make_unique<LyingAddition>(
        std::make_unique<ExprVar>(ctx.get_or_create_var("x")),
        std::make_unique<ExprTerm>(Common::Conversions::pack_int(1))
    );
    ASSERT_TRUE(lying->get_all_vars().empty());
    LiteralSimplification rule;
    EXPECT_FALSE(rule.is_possible_to_regroup(lying));
}

TEST_F(GqlExprInvariant, FoldingStillFoldsConstants)
{
    std::unique_ptr<Expr> sum = std::make_unique<ExprAddition>(
        std::make_unique<ExprTerm>(Common::Conversions::pack_int(2)),
        std::make_unique<ExprTerm>(Common::Conversions::pack_int(3))
    );
    LiteralSimplification rule;
    ASSERT_TRUE(rule.is_possible_to_regroup(sum));
    auto folded = rule.regroup(std::move(sum));
    auto* term = dynamic_cast<ExprTerm*>(folded.get());
    ASSERT_NE(term, nullptr);
    EXPECT_EQ(term->term.id, Common::Conversions::pack_int(5).id);
}

TEST_F(GqlExprInvariant, FoldingDeclinesAConversionThatLeavesNothingToEvaluate)
{
    // An empty OR converts to no binding expression, so there is nothing to evaluate.
    std::unique_ptr<Expr> empty = std::make_unique<ExprOr>(std::vector<std::unique_ptr<Expr>>{});
    LiteralSimplification rule;
    EXPECT_FALSE(rule.is_possible_to_regroup(empty));
}

namespace {
// True when the constant-only conversion refuses the expression. It converts a
// copy, because the conversion moves strings out of the expression it converts.
bool refused_as_constant(const Expr& e)
{
    auto copy = e.clone();
    ExprToBindingExpr conversion;
    conversion.constant_only = true;
    try {
        copy->accept_visitor(conversion);
    } catch (const ExprToBindingExpr::NotConstant&) {
        return true;
    }
    return false;
}

// Returns whether the literal sample of T, with its optional arguments present,
// is refused. The test below counts those refusals.
template<class T>
bool check_constant_conversion(QueryContext& ctx)
{
    SCOPED_TRACE(typeid(T).name());
    bool literal_refused = false;
    for (bool optionals_present : { true, false }) {
        SCOPED_TRACE(optionals_trace(optionals_present));
        Filler probe(ctx, Filler::Mode::Literals, optionals_present);
        Sample base = make<T>(probe);
        const bool reads_binding = !base.expr->get_all_vars().empty() || base.expr->has_aggregation();
        const bool refused = refused_as_constant(*base.expr);
        EXPECT_EQ(refused, reads_binding) << print(*base.expr).text;
        if (optionals_present) {
            literal_refused = refused;
        }
        // A variable at each argument and literals elsewhere: the conversion
        // must reach that argument and refuse the whole sample.
        for (int i = 0; i < probe.slots(); i++) {
            Filler f(ctx, Filler::Mode::Literals, optionals_present, -1, i);
            Sample s = make<T>(f);
            EXPECT_TRUE(refused_as_constant(*s.expr)) << "argument " << i << ": " << print(*s.expr).text;
        }
    }
    return literal_refused;
}
} // namespace

#define GQL_EXPR_CONSTANT(T) refused_literal_samples += check_constant_conversion<T>(ctx);

TEST_F(GqlExprInvariant, ConstantConversionRefusesEveryBindingRead)
{
    int refused_literal_samples = 0;
    GQL_EXPR_TYPES(GQL_EXPR_CONSTANT)
    // The eight leaves that read a binding by construction and the twelve aggregates.
    EXPECT_EQ(refused_literal_samples, 20);
}
