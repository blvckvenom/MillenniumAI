#pragma once

#include "graph_models/gql/conversions.h"
#include "query/parser/expr/gql/expr.h"

namespace GQL {
class ExprCast : public Expr {
public:
    std::unique_ptr<Expr> expr;
    GQL_OID::GenericType targetType;

    ExprCast(std::unique_ptr<Expr> operand, GQL_OID::GenericType targetType) :
        expr(std::move(operand)),
        targetType(std::move(targetType))
    { }

    virtual std::unique_ptr<Expr> clone() const override
    {
        return std::make_unique<ExprCast>(expr->clone(), targetType);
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
