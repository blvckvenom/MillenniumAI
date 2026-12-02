#pragma once

#include <string>

#include "query/parser/expr/gql/expr.h"

namespace GQL {
class ExprSingleTrim : public Expr {
public:
    std::unique_ptr<Expr> str;
    // single_char may be nullptr
    std::unique_ptr<Expr> single_char;
    std::string specification;

    ExprSingleTrim(std::unique_ptr<Expr> str, std::unique_ptr<Expr> single_char, std::string specification) :
        str(std::move(str)),
        single_char(std::move(single_char)),
        specification(std::move(specification))
    { }

    virtual std::unique_ptr<Expr> clone() const override
    {
        return std::make_unique<ExprSingleTrim>(
            str->clone(),
            single_char != nullptr ? single_char->clone() : nullptr,
            specification
        );
    }

    void accept_visitor(ExprVisitor& visitor) override
    {
        visitor.visit(*this);
    }

    void describe(ExprParts& parts) const override
    {
        parts.slot(str);
        parts.optional_slot(single_char);
    }
};
} // namespace GQL
