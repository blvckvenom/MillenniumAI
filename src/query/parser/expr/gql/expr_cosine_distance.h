#pragma once

#include "query/parser/expr/gql/expr.h"

namespace GQL {
class ExprCosineDistance : public Expr {
public:
    std::unique_ptr<Expr> lhs;
    std::unique_ptr<Expr> rhs;

    ExprCosineDistance(std::unique_ptr<Expr> lhs, std::unique_ptr<Expr> rhs) :
        lhs(std::move(lhs)),
        rhs(std::move(rhs))
    { }

    virtual std::unique_ptr<Expr> clone() const override
    {
        return std::make_unique<ExprCosineDistance>(lhs->clone(), rhs->clone());
    }

    void accept_visitor(ExprVisitor& visitor) override
    {
        visitor.visit(*this);
    }

    void describe(ExprParts& parts) const override
    {
        parts.slot(lhs);
        parts.slot(rhs);
    }
};
} // namespace GQL
