#pragma once

#include <string>

#include "query/parser/expr/gql/expr.h"

namespace GQL {
class ExprNormalize : public Expr {
public:
    std::unique_ptr<Expr> expr;
    std::string form;

    ExprNormalize(std::unique_ptr<Expr> expr, std::string form) :
        expr(std::move(expr)),
        form(std::move(form))
    { }

    virtual std::unique_ptr<Expr> clone() const override
    {
        return std::make_unique<ExprNormalize>(expr->clone(), form);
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
