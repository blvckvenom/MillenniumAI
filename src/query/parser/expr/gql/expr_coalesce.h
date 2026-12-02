#pragma once

#include <vector>

#include "query/parser/expr/gql/expr.h"

namespace GQL {
class ExprCoalesce : public Expr {
public:
    std::vector<std::unique_ptr<Expr>> exprs;

    ExprCoalesce(std::vector<std::unique_ptr<Expr>> expressions) :
        exprs(std::move(expressions))
    { }

    virtual std::unique_ptr<Expr> clone() const override
    {
        std::vector<std::unique_ptr<Expr>> cloned_expressions;

        for (const auto& expr : exprs) {
            cloned_expressions.push_back(expr ? expr->clone() : nullptr);
        }

        return std::make_unique<ExprCoalesce>(std::move(cloned_expressions));
    }

    void accept_visitor(ExprVisitor& visitor) override
    {
        visitor.visit(*this);
    }

    void describe(ExprParts& parts) const override
    {
        parts.slots(exprs);
    }
};
} // namespace GQL
