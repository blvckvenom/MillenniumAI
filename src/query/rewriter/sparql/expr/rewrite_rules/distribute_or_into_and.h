#pragma once

#include <cassert>
#include <memory>
#include <set>

#include "query/query_context.h"
#include "query/rewriter/sparql/op/rewrite_rules/union_distribution_budget.h"
#include "expr_rewrite_rule.h"

namespace SPARQL {
/**
 * E1 OR (E2 AND E3) = (E1 OR E2) AND (E1 OR E3)
 *
 * E1 goes into both clauses, and a disjunction of n conjunctions ends with
 * 2^n clauses, so each copy of E1 is charged to the budget of path steps for
 * the paths its EXISTS and NOT EXISTS hold.
 */
class DistributeOrIntoAnd : public ExprRewriteRule {
private:
    UnionDistributionBudget& budget;

public:
    explicit DistributeOrIntoAnd(UnionDistributionBudget& budget) :
        budget(budget)
    { }

    bool is_possible_to_regroup(std::unique_ptr<Expr>& unknown_expr) override {
        if (!is_castable_to<ExprOr>(unknown_expr)) {
            return false;
        }
        auto or_expr = dynamic_cast<ExprOr*>(unknown_expr.get());
        return (is_castable_to<ExprAnd>(or_expr->rhs));
    }

    std::unique_ptr<Expr> regroup(std::unique_ptr<Expr> unknown_expr) override {
        auto or_expr = cast_to<ExprOr>(std::move(unknown_expr));
        auto and_expr = cast_to<ExprAnd>(std::move(or_expr->rhs));
        // E1 itself goes into the first clause and a copy into the second.
        budget.charge_clause_copy(*or_expr->lhs);
        auto lhs_copy = or_expr->lhs->clone();
        return std::make_unique<ExprAnd>(
                    std::make_unique<ExprOr>(
                        std::move(or_expr->lhs),
                        std::move(and_expr->lhs)
                    ),
                    std::make_unique<ExprOr>(
                        std::move(lhs_copy),
                        std::move(and_expr->rhs)
                        )
                );
    }
};
} // namespace SPARQL
