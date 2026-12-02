#pragma once

#include "query/parser/expr/gql/expr.h"

namespace GQL {
class ExprAggPercentileDisc : public Expr {
public:
    std::unique_ptr<Expr> expr;
    std::unique_ptr<Expr> percentile;
    bool distinct;
    VarId var;

    ExprAggPercentileDisc(
        std::unique_ptr<Expr> expr,
        std::unique_ptr<Expr> percentile,
        bool distinct,
        VarId var
    ) :
        expr(std::move(expr)),
        percentile(std::move(percentile)),
        distinct(distinct),
        var(var)
    { }

    virtual std::unique_ptr<Expr> clone() const override
    {
        return std::make_unique<ExprAggPercentileDisc>(expr->clone(), percentile->clone(), distinct, var);
    }

    void accept_visitor(ExprVisitor& visitor) override
    {
        visitor.visit(*this);
    }

    void describe(ExprParts& parts) const override
    {
        parts.aggregate();
        parts.slot(expr);
        parts.slot(percentile);
    }
};
} // namespace GQL
