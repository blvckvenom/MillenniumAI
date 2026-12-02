#include "query/parser/expr/gql/expr.h"

#include "query/exceptions.h"

namespace GQL {

const char* const MISSING_EXPRESSION_MESSAGE =
    "an expression has no value: the parser accepted a construct the query builder does not support";

void require_expr(const std::unique_ptr<Expr>& expr)
{
    if (expr == nullptr) {
        throw QuerySemanticException(MISSING_EXPRESSION_MESSAGE);
    }
}

void ExprParts::slot(const std::unique_ptr<Expr>& child)
{
    require_expr(child);
    children_.push_back(child.get());
}

void ExprParts::optional_slot(const std::unique_ptr<Expr>& child)
{
    if (child != nullptr) {
        children_.push_back(child.get());
    }
}

void ExprParts::slots(const std::vector<std::unique_ptr<Expr>>& children)
{
    for (const auto& child : children) {
        slot(child);
    }
}

void ExprParts::own_var(VarId var)
{
    own_vars_.push_back(var);
}

void ExprParts::aggregate()
{
    is_aggregate_ = true;
}

// Adds to one set the variables of an expression and its arguments. Building a
// set per argument and copying it into its parent's would cost, for a chain of
// n nested arguments such as a.k0 + a.k1 + ..., a copy of every variable once
// per level above it: n squared insertions per call, and n cubed for the
// rewriting rules that ask at every level of the chain.
static void collect_vars(const Expr& expr, std::set<VarId>& vars)
{
    ExprParts parts;
    expr.describe(parts);
    vars.insert(parts.own_vars().begin(), parts.own_vars().end());
    for (const Expr* child : parts.children()) {
        collect_vars(*child, vars);
    }
}

std::set<VarId> Expr::get_all_vars() const
{
    std::set<VarId> res;
    collect_vars(*this, res);
    return res;
}

bool Expr::has_aggregation() const
{
    ExprParts parts;
    describe(parts);
    if (parts.is_aggregate()) {
        return true;
    }
    for (const Expr* child : parts.children()) {
        if (child->has_aggregation()) {
            return true;
        }
    }
    return false;
}

} // namespace GQL
