#pragma once

#include "query/parser/expr/gql/expr.h"

namespace GQL {
class ExprMultiplication : public Expr {
public:
    std::unique_ptr<Expr> lhs;
    std::unique_ptr<Expr> rhs;

    ExprMultiplication(std::unique_ptr<Expr> lhs, std::unique_ptr<Expr> rhs) :
        lhs(std::move(lhs)),
        rhs(std::move(rhs))
    { }

    virtual std::unique_ptr<Expr> clone() const override
    {
        return std::make_unique<ExprMultiplication>(lhs->clone(), rhs->clone());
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
