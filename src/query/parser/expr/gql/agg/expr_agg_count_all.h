#pragma once

#include "query/parser/expr/gql/expr.h"

namespace GQL {
class ExprAggCountAll : public Expr {
public:
    VarId var;

    ExprAggCountAll(VarId var) :
        var(var)
    { }

    virtual std::unique_ptr<Expr> clone() const override
    {
        return std::make_unique<ExprAggCountAll>(var);
    }

    void accept_visitor(ExprVisitor& visitor) override
    {
        visitor.visit(*this);
    }

    void describe(ExprParts& parts) const override
    {
        parts.aggregate();
    }
};
} // namespace GQL
