#pragma once

#include "query/parser/expr/gql/expr.h"

namespace GQL {
class ExprAggStddevPop : public Expr {
public:
    std::unique_ptr<Expr> expr;
    bool distinct;
    VarId var;

    ExprAggStddevPop(std::unique_ptr<Expr> expr, bool distinct, VarId var) :
        expr(std::move(expr)),
        distinct(distinct),
        var(var)
    { }

    virtual std::unique_ptr<Expr> clone() const override
    {
        return std::make_unique<ExprAggStddevPop>(expr->clone(), distinct, var);
    }

    void accept_visitor(ExprVisitor& visitor) override
    {
        visitor.visit(*this);
    }

    void describe(ExprParts& parts) const override
    {
        parts.aggregate();
        parts.slot(expr);
    }
};
} // namespace GQL
