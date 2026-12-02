#pragma once

#include <vector>

#include "query/parser/expr/gql/expr.h"

namespace GQL {
class ExprOr : public Expr {
public:
    std::vector<std::unique_ptr<Expr>> exprs;

    ExprOr(std::vector<std::unique_ptr<Expr>>&& or_list) :
        exprs(std::move(or_list))
    { }

    void accept_visitor(ExprVisitor& visitor) override
    {
        visitor.visit(*this);
    }

    void describe(ExprParts& parts) const override
    {
        parts.slots(exprs);
    }

    virtual std::unique_ptr<Expr> clone() const override
    {
        std::vector<std::unique_ptr<Expr>> or_list_clone;
        or_list_clone.reserve(exprs.size());
        for (auto& child_expr : exprs) {
            or_list_clone.push_back(child_expr->clone());
        }
        return std::make_unique<ExprOr>(std::move(or_list_clone));
    }
};
} // namespace GQL
