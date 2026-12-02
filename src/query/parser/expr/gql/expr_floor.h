#pragma once

#include "query/parser/expr/gql/expr.h"

namespace GQL {
class ExprFloor : public Expr {
public:
    std::unique_ptr<Expr> expr;

    ExprFloor(std::unique_ptr<Expr> expr) :
        expr(std::move(expr))
    { }

    virtual std::unique_ptr<Expr> clone() const override
    {
        return std::make_unique<ExprFloor>(expr->clone());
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
