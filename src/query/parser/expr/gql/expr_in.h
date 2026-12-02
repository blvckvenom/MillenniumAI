#pragma once

#include "graph_models/object_id.h"
#include "query/parser/expr/gql/expr.h"

namespace GQL {
class ExprIn : public Expr {
public:
    std::unique_ptr<Expr> lhs;
    std::unique_ptr<Expr> rhs;

    ExprIn(std::unique_ptr<Expr> lhs, std::unique_ptr<Expr> rhs) :
        lhs(std::move(lhs)),
        rhs(std::move(rhs))
    { }

    void accept_visitor(ExprVisitor& visitor) override
    {
        visitor.visit(*this);
    }

    void describe(ExprParts& parts) const override
    {
        parts.slot(lhs);
        parts.slot(rhs);
    }

    virtual std::unique_ptr<Expr> clone() const override
    {
        return std::make_unique<ExprIn>(lhs->clone(), rhs->clone());
    }
};
} // namespace GQL
