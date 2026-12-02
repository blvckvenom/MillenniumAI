#pragma once

#include "query/parser/expr/gql/expr.h"
#include "query/rewriter/gql/op/var_type.h"

namespace GQL {
class ExprProperties : public Expr {
public:
    VarId var;
    VarType::Type type;

    ExprProperties(VarId var, VarType::Type type) :
        var(var),
        type(type)
    { }

    virtual std::unique_ptr<Expr> clone() const override
    {
        return std::make_unique<ExprProperties>(var, type);
    }

    void accept_visitor(ExprVisitor& visitor) override
    {
        visitor.visit(*this);
    }

    void describe(ExprParts& parts) const override
    {
        parts.own_var(var);
    }
};
} // namespace GQL
