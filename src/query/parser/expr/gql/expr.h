#pragma once

#include <memory>
#include <set>
#include <vector>

#include "query/parser/expr/gql/expr_visitor.h"
#include "query/var_id.h"

namespace GQL {
class Expr;

// Message of the 400 a query gets when the query builder left an expression,
// or an argument of one, empty: the grammar accepted a construct the builder
// does not support.
extern const char* const MISSING_EXPRESSION_MESSAGE;

// Throws QuerySemanticException with MISSING_EXPRESSION_MESSAGE when expr is
// null.
void require_expr(const std::unique_ptr<Expr>& expr);

// What an expression is made of: the arguments it evaluates, the variables it
// reads by itself, and whether it computes a group value. Every expression
// type fills it in describe(), next to its members, and the variable and
// aggregation queries of Expr are derived from it, so they cannot leave out an
// argument that describe() lists.
class ExprParts {
public:
    // An argument the expression always has.
    void slot(const std::unique_ptr<Expr>& child);

    // An argument that may be absent, such as the ELSE of a CASE.
    void optional_slot(const std::unique_ptr<Expr>& child);

    // A list of arguments the expression always has.
    void slots(const std::vector<std::unique_ptr<Expr>>& children);

    // A variable the expression reads without an argument expression.
    void own_var(VarId var);

    // The expression is an aggregate.
    void aggregate();

    const std::vector<const Expr*>& children() const { return children_; }
    const std::vector<VarId>& own_vars() const { return own_vars_; }
    bool is_aggregate() const { return is_aggregate_; }

private:
    std::vector<const Expr*> children_;
    std::vector<VarId> own_vars_;
    bool is_aggregate_ = false;
};

class Expr {
public:
    virtual ~Expr() = default;

    virtual std::unique_ptr<Expr> clone() const = 0;

    virtual void accept_visitor(ExprVisitor&) = 0;

    // Lists the arguments, own variables and aggregation of this expression.
    virtual void describe(ExprParts& parts) const = 0;

    // The variables this expression and its arguments read.
    std::set<VarId> get_all_vars() const;

    // Whether this expression or one of its arguments is an aggregate.
    bool has_aggregation() const;
};
} // namespace GQL
