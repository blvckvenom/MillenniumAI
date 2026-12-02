#pragma once

#include "query/parser/expr/gql/expr.h"

namespace GQL {
class ExprVar : public Expr {
public:
    VarId id;

    ExprVar(VarId id) :
        id(id)
    { }

    virtual std::unique_ptr<Expr> clone() const override
    {
        return std::make_unique<ExprVar>(id);
    }

    void accept_visitor(ExprVisitor& visitor) override
    {
        visitor.visit(*this);
    }

    void describe(ExprParts& parts) const override
    {
        parts.own_var(id);
    }
};
} // namespace GQL
