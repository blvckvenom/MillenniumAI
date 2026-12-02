#pragma once

#include "query/parser/expr/gql/expr.h"

namespace GQL {
class ExprFold : public Expr {
public:
    std::unique_ptr<Expr> expr;
    bool upper;

    ExprFold(std::unique_ptr<Expr> expr, bool upper) :
        expr(std::move(expr)),
        upper(std::move(upper))
    { }

    virtual std::unique_ptr<Expr> clone() const override
    {
        return std::make_unique<ExprFold>(expr->clone(), upper);
    }

    void accept_visitor(ExprVisitor& visitor) override
    {
        visitor.visit(*this);
    }

    void describe(ExprParts& parts) const override
    {
        parts.slot(expr);
    }
};
} // namespace GQL
