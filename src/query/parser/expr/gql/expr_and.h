#pragma once

#include <vector>

#include "query/parser/expr/gql/expr.h"

namespace GQL {
class ExprAnd : public Expr {
public:
    std::vector<std::unique_ptr<Expr>> exprs;

    ExprAnd(std::vector<std::unique_ptr<Expr>>&& and_list) :
        exprs(std::move(and_list))
    { }

    virtual std::unique_ptr<Expr> clone() const override
    {
        std::vector<std::unique_ptr<Expr>> and_list_clone;
        and_list_clone.reserve(exprs.size());
        for (auto& child_expr : exprs) {
            and_list_clone.push_back(child_expr->clone());
        }
        return std::make_unique<ExprAnd>(std::move(and_list_clone));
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
