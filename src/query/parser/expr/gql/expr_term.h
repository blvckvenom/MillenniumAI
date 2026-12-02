#pragma once

#include "graph_models/object_id.h"
#include "query/parser/expr/gql/expr.h"

namespace GQL {
class ExprTerm : public Expr {
public:
    ObjectId term;

    ExprTerm(ObjectId term) :
        term(term)
    { }

    virtual std::unique_ptr<Expr> clone() const override
    {
        return std::make_unique<ExprTerm>(term);
    }

    void accept_visitor(ExprVisitor& visitor) override
    {
        visitor.visit(*this);
    }

    void describe(ExprParts&) const override { }
};
} // namespace GQL
