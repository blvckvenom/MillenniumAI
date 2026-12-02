#pragma once

#include <memory>

#include "graph_models/gql/conversions.h"
#include "query/executor/binding_iter/binding_expr/binding_expr.h"

namespace GQL {
class BindingExprModulo : public BindingExpr {
public:
    std::unique_ptr<BindingExpr> lhs;
    std::unique_ptr<BindingExpr> rhs;

    BindingExprModulo(std::unique_ptr<BindingExpr> lhs, std::unique_ptr<BindingExpr> rhs) :
        lhs(std::move(lhs)),
        rhs(std::move(rhs))
    { }

    ObjectId eval(const Binding& binding) override
    {
        auto lhs_oid = lhs->eval(binding);
        auto rhs_oid = rhs->eval(binding);

        auto optype = Conversions::calculate_optype(lhs_oid, rhs_oid);

        switch (optype) {
        case Conversions::OpType::INTEGER: {
            auto divisor = Conversions::to_integer(rhs_oid);
            if (divisor == 0) {
                // The remainder by zero has no value, and on x86-64 the integer
                // division would trap and end the process.
                return ObjectId::get_null();
            }
            // Stored integers have 56 bits, so no dividend makes % overflow.
            auto dividend = Conversions::to_integer(lhs_oid);
            return Conversions::pack_int(dividend % divisor);
        }
        case Conversions::OpType::DECIMAL:
        case Conversions::OpType::FLOAT:
        case Conversions::OpType::DOUBLE:
        case Conversions::OpType::INVALID:
        default:
            return ObjectId::get_null();
        }
    }

    void accept_visitor(BindingExprVisitor& visitor) override
    {
        visitor.visit(*this);
    }

    void print(std::ostream& os, std::vector<BindingIter*>& ops) const override
    {
        os << '(';
        lhs->print(os, ops);
        os << " % ";
        rhs->print(os, ops);
        os << ')';
    }
};
} // namespace GQL
