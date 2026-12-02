#pragma once

#include "query/parser/expr/gql/exprs.h"
#include "query/parser/op/gql/graph_pattern/op_linear_pattern.h"

namespace GQL {
class ExtractPropertiesFromExpr : public ExprVisitor {
public:
    std::vector<Property> properties;

    std::unique_ptr<Expr> tmp;

    void clear_properties()
    {
        properties.clear();
    }

    void visit(ExprAnd& and_expr)
    {
        std::vector<std::unique_ptr<Expr>> and_exprs;
        for (auto& expr : and_expr.exprs) {
            expr->accept_visitor(*this);

            if (tmp != nullptr) {
                and_exprs.push_back(std::move(tmp));
            }
        }

        if (and_exprs.size() > 1) {
            tmp = std::make_unique<ExprAnd>(std::move(and_exprs));
        } else if (and_exprs.size() == 1) {
            tmp = std::move(and_exprs[0]);
        }
    }

    // An equality becomes a property of the element only when it compares a
    // property with a constant directly. Any other equality stays a
    // predicate, also one whose operand is itself a comparison, such as
    // (a.k = 0) = (a.k = 1) or the chain 1 = a.k0 = a.k1: the inner
    // comparisons are values being compared, not conditions the element
    // must meet, and pulling them out would change the answer.
    void visit(ExprEquals& expr_equals)
    {
        auto property = dynamic_cast<ExprProperty*>(expr_equals.lhs.get());
        auto term = dynamic_cast<ExprTerm*>(expr_equals.rhs.get());
        if (property == nullptr || term == nullptr) {
            property = dynamic_cast<ExprProperty*>(expr_equals.rhs.get());
            term = dynamic_cast<ExprTerm*>(expr_equals.lhs.get());
        }

        if (property != nullptr && term != nullptr) {
            properties.emplace_back(
                property->object,
                property->key,
                property->value,
                term->term,
                property->type
            );
            tmp = nullptr;
        } else {
            tmp = expr_equals.clone();
        }
    }

    void visit(ExprProperty& expr_property)
    {
        tmp = expr_property.clone();
    }

    void visit(ExprTerm& expr_term)
    {
        tmp = expr_term.clone();
    }

    void visit(ExprLabels& expr)
    {
        tmp = std::make_unique<ExprLabels>(expr.var, expr.type);
    }

    void visit(ExprElementId& expr)
    {
        tmp = std::make_unique<ExprElementId>(expr.var);
    }

    void visit(ExprProperties& expr)
    {
        tmp = std::make_unique<ExprProperties>(expr.var, expr.type);
    }

    void visit(ExprOr& expr_or)
    {
        tmp = expr_or.clone();
    }

    void visit(ExprHasNodeLabel& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprHasEdgeLabel& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprWildcardLabel& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprVar& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprXor& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprConcat& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprGreaterOrEquals& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprGreater& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprIs& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprLessOrEquals& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprLess& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprNotEquals& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprAddition& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprSubtraction& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprMultiplication& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprDivision& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprNot& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprAbs& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprModulo& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprSin& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprCos& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprTan& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprCot& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprSinh& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprCosh& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprTanh& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprAsin& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprAcos& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprAtan& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprDegrees& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprRadians& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprLog& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprLog10& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprLn& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprExp& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprPower& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprSqrt& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprFloor& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprCeil& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprLength& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprSubStr& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprFold& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprSingleTrim& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprMultiTrim& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprNormalize& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprNullIf& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprCoalesce& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprSimpleCase& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprSearchedCase& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprCast& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprIn& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprAggCountAll& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprAggCount& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprAggAvg& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprAggMax& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprAggMin& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprAggSum& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprAggStddevPop& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprAggStddevSamp& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprAggCollect& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprAggPercentileCont& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprAggPercentileDisc& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprAggProject& expr)
    {
        tmp = expr.clone();
    }

    void visit(ExprCosineDistance& expr)
    {
        tmp = expr.clone();
    }
};
} // namespace GQL
