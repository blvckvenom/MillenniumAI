#pragma once

#include "query/parser/expr/gql/expr.h"

namespace GQL {
// ELEMENT_ID(variable): the identifier of the node or edge the variable is
// bound to, as the string the result writer prints for it. The grammar has
// accepted the function since the GQL parser was generated; until now no
// visitor built an expression for it, so the query reached the rewriter with
// a null expression and the server crashed on the first dereference.
class ExprElementId : public Expr {
public:
    VarId var;

    ExprElementId(VarId var) :
        var(var)
    { }

    virtual std::unique_ptr<Expr> clone() const override
    {
        return std::make_unique<ExprElementId>(var);
    }

    void accept_visitor(ExprVisitor& visitor) override
    {
        visitor.visit(*this);
    }

    bool has_aggregation() const override
    {
        return false;
    }

    std::set<VarId> get_all_vars() const override
    {
        return { var };
    }
};
} // namespace GQL
