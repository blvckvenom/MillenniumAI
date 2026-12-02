#pragma once

#include <cassert>
#include <memory>
#include <set>

#include "graph_models/object_id.h"
#include "query/optimizer/property_graph_model/expr_to_binding_expr.h"
#include "query/parser/expr/gql/expr_term.h"
#include "query/rewriter/gql/expr/rewrite_rules/expr_rewrite_rule.h"

namespace GQL {

class LiteralSimplification : public ExprRewriteRule {
private:
    ObjectId resulting_object_id;

public:
    bool is_possible_to_regroup(std::unique_ptr<Expr>& unknown_expr) override
    {
        // Already simplified.
        if (is_castable_to<ExprTerm>(unknown_expr)) {
            return false;
        }
        if (!unknown_expr->get_all_vars().empty() || unknown_expr->has_aggregation()) {
            return false;
        }

        // Second check, independent of the argument list get_all_vars reads:
        // the conversion that builds what eval runs refuses every expression
        // that reads a binding. It works on a copy because it moves strings out
        // of the expression it converts, and the fold may still be declined.
        auto copy = unknown_expr->clone();
        ExprToBindingExpr expr_to_binding_expr;
        expr_to_binding_expr.constant_only = true;
        try {
            copy->accept_visitor(expr_to_binding_expr);
        } catch (const ExprToBindingExpr::NotConstant&) {
            return false;
        }

        // Both checks passed, so nothing reads the binding and it stays empty.
        Binding empty_binding;
        // A conversion that leaves nothing to evaluate cannot be folded.
        if (expr_to_binding_expr.tmp == nullptr) {
            return false;
        }
        resulting_object_id = expr_to_binding_expr.tmp->eval(empty_binding);
        return true;
    }

    std::unique_ptr<Expr> regroup(std::unique_ptr<Expr>) override
    {
        return std::make_unique<ExprTerm>(resulting_object_id);
    }
};

} // namespace GQL
