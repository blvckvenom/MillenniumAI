#include "expr_printer.h"

#include "query/parser/expr/gql/exprs.h"

namespace GQL {

void ExprPrinter::print_child(Expr* child)
{
    if (child == nullptr) {
        os << "<missing expression>";
    } else {
        child->accept_visitor(*this);
    }
}

void ExprPrinter::visit(ExprNot& expr)
{
    os << "NOT(";
    print_child(expr.expr.get());
    os << ")";
}

void ExprPrinter::visit(ExprAnd& expr)
{
    os << "AND(";
    print_child(expr.exprs[0].get());
    for (size_t i = 1; i < expr.exprs.size(); ++i) {
        os << ", ";
        print_child(expr.exprs[i].get());
    }
    os << ')';
}

void ExprPrinter::visit(ExprOr& expr)
{
    os << "OR(";
    print_child(expr.exprs[0].get());
    for (size_t i = 1; i < expr.exprs.size(); ++i) {
        os << ", ";
        print_child(expr.exprs[i].get());
    }
    os << ')';
}

void ExprPrinter::visit(ExprHasNodeLabel& expr)
{
    os << "HasNodeLabel(";
    os << expr.node_id << ", " << expr.label_id;
    os << ')';
}

void ExprPrinter::visit(ExprHasEdgeLabel& expr)
{
    os << "HasEdgeLabel(";
    os << expr.edge_id << ", " << expr.label_id;
    os << ')';
}

void ExprPrinter::visit(ExprWildcardLabel& expr)
{
    os << "WildcardLabel(" << expr.var_id << ")";
}

void ExprPrinter::visit(ExprEquals& expr)
{
    print_child(expr.lhs.get());
    os << " = ";
    print_child(expr.rhs.get());
}

void ExprPrinter::visit(ExprNotEquals& expr)
{
    print_child(expr.lhs.get());
    os << " != ";
    print_child(expr.rhs.get());
}

void ExprPrinter::visit(ExprXor& expr)
{
    print_child(expr.lhs.get());
    os << " XOR ";
    print_child(expr.rhs.get());
}

void ExprPrinter::visit(ExprConcat& expr)
{
    print_child(expr.lhs.get());
    os << " || ";
    print_child(expr.rhs.get());
}

void ExprPrinter::visit(ExprGreaterOrEquals& expr)
{
    print_child(expr.lhs.get());
    os << " >= ";
    print_child(expr.rhs.get());
}

void ExprPrinter::visit(ExprGreater& expr)
{
    print_child(expr.lhs.get());
    os << " > ";
    print_child(expr.rhs.get());
}

void ExprPrinter::visit(ExprLess& expr)
{
    print_child(expr.lhs.get());
    os << " < ";
    print_child(expr.rhs.get());
}

void ExprPrinter::visit(ExprLessOrEquals& expr)
{
    print_child(expr.lhs.get());
    os << " <= ";
    print_child(expr.rhs.get());
}

void ExprPrinter::visit(ExprIs& expr)
{
    print_child(expr.lhs.get());
    os << " IS ";
    print_child(expr.rhs.get());
}

void ExprPrinter::visit(ExprAddition& expr)
{
    print_child(expr.lhs.get());
    os << " + ";
    print_child(expr.rhs.get());
}

void ExprPrinter::visit(ExprSubtraction& expr)
{
    print_child(expr.lhs.get());
    os << " - ";
    print_child(expr.rhs.get());
}

void ExprPrinter::visit(ExprMultiplication& expr)
{
    print_child(expr.lhs.get());
    os << " * ";
    print_child(expr.rhs.get());
}

void ExprPrinter::visit(ExprDivision& expr)
{
    print_child(expr.lhs.get());
    os << " / ";
    print_child(expr.rhs.get());
}

void ExprPrinter::visit(ExprAbs& expr)
{
    os << "ABS(";
    print_child(expr.expr.get());
    os << ")";
}

void ExprPrinter::visit(ExprModulo& expr)
{
    print_child(expr.lhs.get());
    os << " % ";
    print_child(expr.rhs.get());
}

void ExprPrinter::visit(ExprSin& expr)
{
    os << "SIN(";
    print_child(expr.expr.get());
    os << ")";
}

void ExprPrinter::visit(ExprCos& expr)
{
    os << "COS(";
    print_child(expr.expr.get());
    os << ")";
}

void ExprPrinter::visit(ExprTan& expr)
{
    os << "TAN(";
    print_child(expr.expr.get());
    os << ")";
}

void ExprPrinter::visit(ExprCot& expr)
{
    os << "COT(";
    print_child(expr.expr.get());
    os << ")";
}

void ExprPrinter::visit(ExprSinh& expr)
{
    os << "SINH(";
    print_child(expr.expr.get());
    os << ")";
}

void ExprPrinter::visit(ExprCosh& expr)
{
    os << "COSH(";
    print_child(expr.expr.get());
    os << ")";
}

void ExprPrinter::visit(ExprTanh& expr)
{
    os << "TANH(";
    print_child(expr.expr.get());
    os << ")";
}

void ExprPrinter::visit(ExprAsin& expr)
{
    os << "ASIN(";
    print_child(expr.expr.get());
    os << ")";
}

void ExprPrinter::visit(ExprAcos& expr)
{
    os << "ACOS(";
    print_child(expr.expr.get());
    os << ")";
}

void ExprPrinter::visit(ExprAtan& expr)
{
    os << "ATAN(";
    print_child(expr.expr.get());
    os << ")";
}

void ExprPrinter::visit(ExprDegrees& expr)
{
    os << "DEGREES(";
    print_child(expr.expr.get());
    os << ")";
}

void ExprPrinter::visit(ExprRadians& expr)
{
    os << "RADIANS(";
    print_child(expr.expr.get());
    os << ")";
}

void ExprPrinter::visit(ExprLog& expr)
{
    os << "LOG(";
    print_child(expr.lhs.get());
    os << ", ";
    print_child(expr.rhs.get());
    os << ")";
}

void ExprPrinter::visit(ExprLog10& expr)
{
    os << "LOG10(";
    print_child(expr.expr.get());
    os << ")";
}

void ExprPrinter::visit(ExprLn& expr)
{
    os << "LN(";
    print_child(expr.expr.get());
    os << ")";
}

void ExprPrinter::visit(ExprExp& expr)
{
    os << "EXP(";
    print_child(expr.expr.get());
    os << ")";
}

void ExprPrinter::visit(ExprPower& expr)
{
    os << "POWER(";
    print_child(expr.lhs.get());
    os << ", ";
    print_child(expr.rhs.get());
    os << ")";
}

void ExprPrinter::visit(ExprSqrt& expr)
{
    os << "SQRT(";
    print_child(expr.expr.get());
    os << ")";
}

void ExprPrinter::visit(ExprFloor& expr)
{
    os << "FLOOR(";
    print_child(expr.expr.get());
    os << ")";
}

void ExprPrinter::visit(ExprCeil& expr)
{
    os << "CEIL(";
    print_child(expr.expr.get());
    os << ")";
}

void ExprPrinter::visit(ExprLength& expr)
{
    os << "CHAR_LENGTH(";
    print_child(expr.expr.get());
    os << ")";
}

void ExprPrinter::visit(ExprSubStr& expr)
{
    if (expr.left) {
        os << "LEFT";
    } else {
        os << "RIGHT";
    }
    os << "(";
    print_child(expr.expr.get());
    os << ",";
    print_child(expr.str_len.get());
    os << ")";
}

void ExprPrinter::visit(ExprFold& expr)
{
    if (expr.upper) {
        os << "UPPER";
    } else {
        os << "LOWER";
    }
    os << "(";
    print_child(expr.expr.get());
    os << ")";
}

void ExprPrinter::visit(ExprSingleTrim& expr)
{
    os << "TRIM(";
    os << expr.specification;
    if (expr.single_char == nullptr) {
        os << " ";
    } else {
        print_child(expr.single_char.get());
    }
    os << "FROM";
    print_child(expr.str.get());
    os << ")";
}

void ExprPrinter::visit(ExprMultiTrim& expr)
{
    os << expr.specification;
    os << "(";
    print_child(expr.trim_src.get());
    os << ",";
    if (expr.delim_str == nullptr) {
        os << " ";
    } else {
        print_child(expr.delim_str.get());
    }
    os << ")";
}

void ExprPrinter::visit(ExprNormalize& expr)
{
    os << "NORMALIZE(";
    print_child(expr.expr.get());
    os << ",";
    os << expr.form;
    os << ")";
}

void ExprPrinter::visit(ExprNullIf& expr)
{
    os << "NULLIF(";
    print_child(expr.lhs.get());
    os << ", ";
    print_child(expr.rhs.get());
    os << ")";
}

void ExprPrinter::visit(ExprCoalesce& expr)
{
    os << "COALESCE(";
    for (const auto& expression : expr.exprs) {
        print_child(expression.get());
        os << ", ";
    }
    os << ')';
}

void ExprPrinter::visit(ExprSimpleCase& expr)
{
    os << "CASE ";
    print_child(expr.case_operand.get());
    for (const auto& clauses : expr.when_clauses) {
        os << " WHEN ";
        for (const auto& clause : clauses.first.second) {
            os << clauses.first.first;
            print_child(clause.get());
            os << ", ";
        }
        os << " THEN ";
        print_child(clauses.second.get());
    }
    os << " ELSE ";
    if (expr.else_expr == nullptr) {
        os << "NULL";
    } else {
        print_child(expr.else_expr.get());
    }
}

void ExprPrinter::visit(ExprSearchedCase& expr)
{
    os << "CASE ";
    for (const auto& clause : expr.when_clauses) {
        os << " WHEN ";
        print_child(clause.first.get());
        os << " THEN ";
        print_child(clause.second.get());
    }
    os << " ELSE ";
    if (expr.else_clause == nullptr) {
        os << "NULL";
    } else {
        print_child(expr.else_clause.get());
    }
}

void ExprPrinter::visit(ExprCast& expr)
{
    os << "CAST(";
    print_child(expr.expr.get());
    os << " AS ";
    if (expr.targetType == GQL_OID::GenericType::BOOL) {
        os << "BOOL";
    } else if (expr.targetType == GQL_OID::GenericType::NUMERIC) {
        os << "NUMERIC";
    } else if (expr.targetType == GQL_OID::GenericType::DATE) {
        os << "DATE";
    } else if (expr.targetType == GQL_OID::GenericType::STRING) {
        os << "STRING";
    }
    os << ")";
}

void ExprPrinter::visit(ExprLabels& expr)
{
    os << "LABELS(" << expr.var << ")";
}

void ExprPrinter::visit(ExprElementId& expr)
{
    os << "ELEMENT_ID(" << expr.var << ")";
}

void ExprPrinter::visit(ExprProperties& expr)
{
    os << "PROPERTIES(" << expr.var << ")";
}

void ExprPrinter::visit(ExprIn& expr)
{
    print_child(expr.lhs.get());
    os << " IN ";
    print_child(expr.rhs.get());
}

void ExprPrinter::visit(ExprCosineDistance& expr)
{
    os << "COSINEDISTANCE(";
    print_child(expr.lhs.get());
    os << ", ";
    print_child(expr.rhs.get());
    os << ")";
}

void ExprPrinter::visit(ExprAggCountAll&)
{
    os << "COUNT(*)";
}

void ExprPrinter::visit(ExprAggCount& expr)
{
    os << "COUNT(" << (expr.distinct ? "DISTINCT " : "");
    print_child(expr.expr.get());
    os << ')';
}

void ExprPrinter::visit(ExprAggAvg& expr)
{
    os << "AVG(" << (expr.distinct ? "DISTINCT " : "");
    print_child(expr.expr.get());
    os << ')';
}

void ExprPrinter::visit(ExprAggMax& expr)
{
    os << "MAX(" << (expr.distinct ? "DISTINCT " : "");
    print_child(expr.expr.get());
    os << ')';
}

void ExprPrinter::visit(ExprAggMin& expr)
{
    os << "MIN(" << (expr.distinct ? "DISTINCT " : "");
    print_child(expr.expr.get());
    os << ')';
}

void ExprPrinter::visit(ExprAggSum& expr)
{
    os << "SUM(" << (expr.distinct ? "DISTINCT " : "");
    print_child(expr.expr.get());
    os << ')';
}

void ExprPrinter::visit(ExprAggStddevPop& expr)
{
    os << "STDDEV_POP(" << (expr.distinct ? "DISTINCT " : "");
    print_child(expr.expr.get());
    os << ')';
}

void ExprPrinter::visit(ExprAggStddevSamp& expr)
{
    os << "STDDEV_SAMP(" << (expr.distinct ? "DISTINCT " : "");
    print_child(expr.expr.get());
    os << ')';
}

void ExprPrinter::visit(ExprAggCollect& expr)
{
    os << "COLLECT(" << (expr.distinct ? "DISTINCT " : "");
    print_child(expr.expr.get());
    os << ')';
}

void ExprPrinter::visit(ExprAggPercentileCont& expr)
{
    os << "PERCENTILE_CONT(" << (expr.distinct ? "DISTINCT " : "");
    print_child(expr.expr.get());
    os << ',';
    print_child(expr.percentile.get());
    os << ')';
}

void ExprPrinter::visit(ExprAggPercentileDisc& expr)
{
    os << "PERCENTILE_DISC(" << (expr.distinct ? "DISTINCT " : "");
    print_child(expr.expr.get());
    os << ',';
    print_child(expr.percentile.get());
    os << ')';
}

void ExprPrinter::visit(ExprVar& expr)
{
    os << expr.id;
}

void ExprPrinter::visit(ExprProperty& expr)
{
    os << expr.object << "." << expr.key;
}

void ExprPrinter::visit(ExprTerm& expr)
{
    os << expr.term;
}

void ExprPrinter::visit(ExprAggProject& expr)
{
    os << "PROJECT(";
    print_child(expr.projection_name_expr.get());
    if (expr.source_node_expr != nullptr) {
        os << ", ";
        print_child(expr.source_node_expr.get());
    }
    if (expr.target_node_expr != nullptr) {
        os << ", ";
        print_child(expr.target_node_expr.get());
    }
    os << ')';
}

} // namespace GQL
