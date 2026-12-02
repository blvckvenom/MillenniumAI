#pragma once

#include <string>

#include "query/parser/expr/gql/expr.h"

namespace GQL {
class ExprMultiTrim : public Expr {
public:
    std::unique_ptr<Expr> trim_src;
    // delim_str may be nullptr
    std::unique_ptr<Expr> delim_str;
    std::string specification;

    ExprMultiTrim(std::unique_ptr<Expr> trim_src, std::unique_ptr<Expr> delim_str, std::string specification) :
        trim_src(std::move(trim_src)),
        delim_str(std::move(delim_str)),
        specification(std::move(specification))
    { }

    virtual std::unique_ptr<Expr> clone() const override
    {
        return std::make_unique<ExprMultiTrim>(
            trim_src->clone(),
            delim_str != nullptr ? delim_str->clone() : nullptr,
            specification
        );
    }

    void accept_visitor(ExprVisitor& visitor) override
    {
        visitor.visit(*this);
    }

    void describe(ExprParts& parts) const override
    {
        parts.slot(trim_src);
        parts.optional_slot(delim_str);
    }
};
} // namespace GQL
