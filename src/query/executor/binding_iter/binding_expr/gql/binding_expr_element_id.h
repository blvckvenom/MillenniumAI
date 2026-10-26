#pragma once

#include <sstream>

#include "graph_models/gql/conversions.h"
#include "graph_models/gql/gql_object_id.h"
#include "query/executor/binding_iter/binding_expr/binding_expr.h"

namespace GQL {
// ELEMENT_ID(x): the identifier the result writer prints for a node or an
// edge (_n<id>, _e<id>, _u<id>), as a string, so a query can name one element
// (WHERE ELEMENT_ID(n) = '_n163'). NULL for anything that is not a node or an
// edge, including an unbound variable.
class BindingExprElementId : public BindingExpr {
public:
    VarId object_var;

    BindingExprElementId(VarId object) :
        object_var(object)
    { }

    ObjectId eval(const Binding& binding) override
    {
        ObjectId object_id = binding[object_var];
        switch (GQL_OID::get_type(object_id)) {
        case GQL_OID::Type::NODE:
        case GQL_OID::Type::DIRECTED_EDGE:
        case GQL_OID::Type::UNDIRECTED_EDGE: {
            std::ostringstream os;
            Conversions::debug_print(os, object_id);
            return Conversions::pack_string_simple(os.str());
        }
        default:
            return ObjectId::get_null();
        }
    }

    void accept_visitor(BindingExprVisitor& visitor) override
    {
        visitor.visit(*this);
    }

    void print(std::ostream& os, std::vector<BindingIter*>&) const override
    {
        os << "ElementId(" << object_var << ")\n";
    }
};
} // namespace GQL
