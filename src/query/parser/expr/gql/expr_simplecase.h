#pragma once

#include <vector>

#include "query/parser/expr/gql/expr.h"

namespace GQL {
class ExprSimpleCase : public Expr {
public:
    std::unique_ptr<Expr> case_operand;
    std::vector<std::pair<std::pair<std::string, std::vector<std::unique_ptr<Expr>>>, std::unique_ptr<Expr>>>
        when_clauses;
    std::unique_ptr<Expr> else_expr;

    ExprSimpleCase(
        std::unique_ptr<Expr> case_operand,
        std::vector<
            std::pair<std::pair<std::string, std::vector<std::unique_ptr<Expr>>>, std::unique_ptr<Expr>>>
            when_clauses,
        std::unique_ptr<Expr> else_expr
    ) :
        case_operand(std::move(case_operand)),
        when_clauses(std::move(when_clauses)),
        else_expr(std::move(else_expr))
    { }

    virtual std::unique_ptr<Expr> clone() const override
    {
        std::vector<
            std::pair<std::pair<std::string, std::vector<std::unique_ptr<Expr>>>, std::unique_ptr<Expr>>>
            cloned_when_clauses;

        for (const auto& clause : when_clauses) {
            std::vector<std::unique_ptr<Expr>> cloned_vector;
            for (const auto& expr : clause.first.second) {
                cloned_vector.push_back(expr ? expr->clone() : nullptr);
            }

            std::unique_ptr<Expr> cloned_expr = clause.second ? clause.second->clone() : nullptr;

            cloned_when_clauses.emplace_back(
                std::make_pair(clause.first.first, std::move(cloned_vector)),
                std::move(cloned_expr)
            );
        }

        return std::make_unique<ExprSimpleCase>(
            case_operand->clone(),
            std::move(cloned_when_clauses),
            else_expr != nullptr ? else_expr->clone() : nullptr
        );
    }

    void accept_visitor(ExprVisitor& visitor) override
    {
        visitor.visit(*this);
    }

    void describe(ExprParts& parts) const override
    {
        parts.slot(case_operand);
        for (const auto& clause : when_clauses) {
            for (const auto& operand : clause.first.second) {
                parts.slot(operand);
            }
            parts.slot(clause.second);
        }
        parts.optional_slot(else_expr);
    }
};
} // namespace GQL
