#pragma once

#include <vector>

#include "query/parser/expr/gql/expr.h"

namespace GQL {
class ExprSearchedCase : public Expr {
public:
    std::vector<std::pair<std::unique_ptr<Expr>, std::unique_ptr<Expr>>> when_clauses;
    std::unique_ptr<Expr> else_clause;

    ExprSearchedCase(
        std::vector<std::pair<std::unique_ptr<Expr>, std::unique_ptr<Expr>>> when_clauses,
        std::unique_ptr<Expr> else_clause
    ) :
        when_clauses(std::move(when_clauses)),
        else_clause(std::move(else_clause))
    { }

    virtual std::unique_ptr<Expr> clone() const override
    {
        std::vector<std::pair<std::unique_ptr<Expr>, std::unique_ptr<Expr>>> cloned_when_clauses;

        for (const auto& clause : when_clauses) {
            auto cloned_condition = clause.first->clone();
            auto cloned_result = clause.second->clone();

            cloned_when_clauses.emplace_back(
                std::make_pair(std::move(cloned_condition), std::move(cloned_result))
            );
        }

        return std::make_unique<ExprSearchedCase>(
            std::move(cloned_when_clauses),
            else_clause != nullptr ? else_clause->clone() : nullptr
        );
    }

    void accept_visitor(ExprVisitor& visitor) override
    {
        visitor.visit(*this);
    }

    void describe(ExprParts& parts) const override
    {
        for (const auto& clause : when_clauses) {
            parts.slot(clause.first);
            parts.slot(clause.second);
        }
        parts.optional_slot(else_clause);
    }
};
} // namespace GQL
