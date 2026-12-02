"""Every GQL function and operator the fuzzer generates, with the expression types each one builds.

Templates use {0}, {1}... for arguments; the generator parenthesizes every composite argument, so
a template is valid wherever the grammar asks for an expressionAtom. Argument types: int, num
(int or float), str, bool, any, node, edge, label, and lit:<type> for a literal of that type
(list elements). coverage.py checks this file against expr_visitor.h and the function name lists
of GQLParser.g4.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Form:
    name: str
    template: str
    args: tuple[str, ...]
    returns: str
    expr_types: tuple[str, ...]
    aggregate: bool = False


ONE_ARG_NUMERIC = {
    "ABS": "ExprAbs", "SIN": "ExprSin", "COS": "ExprCos", "TAN": "ExprTan", "COT": "ExprCot",
    "SINH": "ExprSinh", "COSH": "ExprCosh", "TANH": "ExprTanh", "ASIN": "ExprAsin", "ACOS": "ExprAcos",
    "ATAN": "ExprAtan", "DEGREES": "ExprDegrees", "RADIANS": "ExprRadians", "LOG10": "ExprLog10",
    "LN": "ExprLn", "EXP": "ExprExp", "SQRT": "ExprSqrt", "FLOOR": "ExprFloor", "CEIL": "ExprCeil",
    "CEILING": "ExprCeil",
}
AGGREGATES = {
    "COUNT": "ExprAggCount", "AVG": "ExprAggAvg", "MAX": "ExprAggMax", "MIN": "ExprAggMin",
    "SUM": "ExprAggSum", "STDDEV_POP": "ExprAggStddevPop", "STDDEV_SAMP": "ExprAggStddevSamp",
    "COLLECT": "ExprAggCollect",
}

FORMS: list[Form] = [
    *[Form(name.lower(), f"{name}({{0}})", ("num",), "num", (expr,)) for name, expr in ONE_ARG_NUMERIC.items()],
    Form("char_length", "CHAR_LENGTH({0})", ("str",), "int", ("ExprLength",)),
    Form("character_length", "CHARACTER_LENGTH({0})", ("str",), "int", ("ExprLength",)),
    Form("log", "LOG({0}, {1})", ("num", "num"), "num", ("ExprLog",)),
    Form("mod", "MOD({0}, {1})", ("int", "int"), "int", ("ExprModulo",)),
    Form("power", "POWER({0}, {1})", ("num", "num"), "num", ("ExprPower",)),
    Form("add", "{0} + {1}", ("num", "num"), "num", ("ExprAddition",)),
    Form("subtract", "{0} - {1}", ("num", "num"), "num", ("ExprSubtraction",)),
    Form("multiply", "{0} * {1}", ("num", "num"), "num", ("ExprMultiplication",)),
    Form("divide", "{0} / {1}", ("num", "num"), "num", ("ExprDivision",)),
    Form("concat", "{0} || {1}", ("str", "str"), "str", ("ExprConcat",)),
    Form("eq", "{0} = {1}", ("any", "any"), "bool", ("ExprEquals",)),
    Form("ne", "{0} <> {1}", ("any", "any"), "bool", ("ExprNotEquals",)),
    Form("lt_num", "{0} < {1}", ("num", "num"), "bool", ("ExprLess",)),
    Form("gt_num", "{0} > {1}", ("num", "num"), "bool", ("ExprGreater",)),
    Form("le_num", "{0} <= {1}", ("num", "num"), "bool", ("ExprLessOrEquals",)),
    Form("ge_num", "{0} >= {1}", ("num", "num"), "bool", ("ExprGreaterOrEquals",)),
    Form("lt_str", "{0} < {1}", ("str", "str"), "bool", ("ExprLess",)),
    Form("ge_str", "{0} >= {1}", ("str", "str"), "bool", ("ExprGreaterOrEquals",)),
    Form("and", "{0} AND {1}", ("bool", "bool"), "bool", ("ExprAnd",)),
    Form("or", "{0} OR {1}", ("bool", "bool"), "bool", ("ExprOr",)),
    Form("xor", "{0} XOR {1}", ("bool", "bool"), "bool", ("ExprXor",)),
    Form("not", "NOT {0}", ("bool",), "bool", ("ExprNot",)),
    Form("is_true", "{0} IS TRUE", ("bool",), "bool", ("ExprIs",)),
    Form("is_not_false", "{0} IS NOT FALSE", ("bool",), "bool", ("ExprNot", "ExprIs")),
    Form("is_unknown", "{0} IS UNKNOWN", ("bool",), "bool", ("ExprIs",)),
    Form("is_null", "{0} IS NULL", ("any",), "bool", ("ExprIs",)),
    Form("is_not_null", "{0} IS NOT NULL", ("any",), "bool", ("ExprNot", "ExprIs")),
    # A list is built as a constant while parsing, so its elements are literals ("lit:" args).
    Form("in", "{0} IN [{1}, {2}]", ("num", "lit:num", "lit:num"), "bool", ("ExprIn",)),
    # Unary minus: a numeric literal stays a literal, anything else is 0 - x.
    Form("negate", "- {0}", ("num",), "num", ("ExprSubtraction",)),
    Form("left", "LEFT({0}, {1})", ("str", "int"), "str", ("ExprSubStr",)),
    Form("right", "RIGHT({0}, {1})", ("str", "int"), "str", ("ExprSubStr",)),
    Form("upper", "UPPER({0})", ("str",), "str", ("ExprFold",)),
    Form("lower", "LOWER({0})", ("str",), "str", ("ExprFold",)),
    Form("trim", "TRIM({0})", ("str",), "str", ("ExprSingleTrim",)),
    Form("trim_both", "TRIM(BOTH {1} FROM {0})", ("str", "str"), "str", ("ExprSingleTrim",)),
    Form("trim_leading", "TRIM(LEADING {1} FROM {0})", ("str", "str"), "str", ("ExprSingleTrim",)),
    Form("trim_trailing", "TRIM(TRAILING {1} FROM {0})", ("str", "str"), "str", ("ExprSingleTrim",)),
    Form("btrim", "BTRIM({0})", ("str",), "str", ("ExprMultiTrim",)),
    Form("btrim_delim", "BTRIM({0}, {1})", ("str", "str"), "str", ("ExprMultiTrim",)),
    Form("ltrim_delim", "LTRIM({0}, {1})", ("str", "str"), "str", ("ExprMultiTrim",)),
    Form("rtrim_delim", "RTRIM({0}, {1})", ("str", "str"), "str", ("ExprMultiTrim",)),
    Form("normalize", "NORMALIZE({0})", ("str",), "str", ("ExprNormalize",)),
    Form("normalize_nfd", "NORMALIZE({0}, NFD)", ("str",), "str", ("ExprNormalize",)),
    Form("nullif", "NULLIF({0}, {1})", ("any", "any"), "any", ("ExprNullIf",)),
    Form("coalesce", "COALESCE({0}, {1}, {2})", ("any", "any", "any"), "any", ("ExprCoalesce",)),
    Form("case_searched", "CASE WHEN {0} THEN {1} ELSE {2} END", ("bool", "any", "any"), "any", ("ExprSearchedCase",)),
    Form("case_searched_no_else", "CASE WHEN {0} THEN {1} END", ("bool", "any"), "any", ("ExprSearchedCase",)),
    Form("case_simple", "CASE {0} WHEN {1} THEN {2} ELSE {3} END", ("num", "num", "any", "any"), "any", ("ExprSimpleCase",)),
    Form("case_simple_no_else", "CASE {0} WHEN {1} THEN {2} END", ("num", "num", "any"), "any", ("ExprSimpleCase",)),
    Form("cast_string", "CAST({0} AS STRING)", ("any",), "str", ("ExprCast",)),
    Form("cast_boolean", "CAST({0} AS BOOLEAN)", ("any",), "bool", ("ExprCast",)),
    Form("cast_int", "CAST({0} AS INT64)", ("any",), "num", ("ExprCast",)),
    Form("labels", "LABELS({0})", ("node",), "any", ("ExprLabels",)),
    Form("element_id", "ELEMENT_ID({0})", ("node",), "str", ("ExprElementId",)),
    Form("properties", "PROPERTIES({0})", ("node",), "any", ("ExprProperties",)),
    Form("has_label", "{0}:{1}", ("node", "label"), "bool", ("ExprHasNodeLabel",)),
    Form("is_labeled", "{0} IS LABELED {1}", ("node", "label"), "bool", ("ExprHasNodeLabel",)),
    Form("has_any_label", "{0}:%", ("node",), "bool", ("ExprWildcardLabel",)),
    Form("edge_has_label", "{0}:E", ("edge",), "bool", ("ExprHasEdgeLabel",)),
    *[Form(name.lower(), f"{name}({{0}})", ("num",), "num", (expr,), aggregate=True) for name, expr in AGGREGATES.items()],
    *[Form(name.lower() + "_distinct", f"{name}(DISTINCT {{0}})", ("num",), "num", (expr,), aggregate=True)
      for name, expr in AGGREGATES.items()],
    Form("count_all", "COUNT(*)", (), "int", ("ExprAggCountAll",), aggregate=True),
    Form("percentile_cont", "PERCENTILE_CONT({0}, {1})", ("num", "num"), "num", ("ExprAggPercentileCont",), aggregate=True),
    Form("percentile_disc", "PERCENTILE_DISC({0}, {1})", ("num", "num"), "num", ("ExprAggPercentileDisc",), aggregate=True),
]

# Expression types no form builds, each with the reason.
EXCLUDED = {
    "ExprVar": "every query references variables, outside any function form",
    "ExprTerm": "every literal",
    "ExprProperty": "every property reference",
    "ExprAggProject": "PROJECT writes a projection: an editable query, outside read-only fuzzing",
    "ExprCosineDistance": "needs tensor properties and data/fuzz.gql has none",
}

# Constructs the server must refuse with a 400 since the fixes for unbuilt expressions.
NOT_SUPPORTED_QUERIES = [
    "MATCH (a:A) WHERE PROPERTY_EXISTS(a, i) RETURN a.i",
    "MATCH (a:A) WHERE a.s IS NORMALIZED RETURN a.i",
    "MATCH (a:A)-[e:E]->(b) WHERE e IS DIRECTED RETURN a.i",
    "MATCH (a:A)-[e:E]->(b) WHERE a IS SOURCE OF e RETURN a.i",
    "MATCH (a:A)-[e:E]->(b) WHERE ALL_DIFFERENT(a, b) RETURN a.i",
    "MATCH (a:A)-[e:E]->(b) WHERE SAME(a, b) RETURN a.i",
    "MATCH (a:A) WHERE EXISTS { (a)-[:E]->(b) } RETURN a.i",
    "MATCH (a:A) WHERE $p = 1 RETURN a.i",
    "MATCH (a:A) WHERE a.i > 0 AND BYTE_LENGTH(a.s) > 0 RETURN a.i",
    "RETURN OCTET_LENGTH('abc') AS v",
    "MATCH p = (a:A)-[e:E]->(b) RETURN PATH_LENGTH(p) AS v",
    "RETURN DURATION('P1D') AS v",
    "RETURN DURATION_BETWEEN(DATE('2020-01-01'), DATE('2020-01-02')) AS v",
    "RETURN DATE '2020-01-01' AS v",
    "RETURN X'0A' AS v",
    "RETURN LET x = 1 IN x + 1 END AS v",
    "RETURN VALUE { RETURN 1 } AS v",
    "RETURN TRIM([1, 2, 3], 1) AS v",
    "MATCH (a:A) WHERE a.i IN [a.n, 1] RETURN a.i",
    "MATCH (a:A) RETURN !a.i AS v",
]

# SELECT statements. The grammar accepts each form, and QueryVisitor::visitSelectStatement refuses
# it before it reads any item or graph name, so each answers 400. The items are constants or read a
# variable that the FROM match binds; the refusal comes before either is checked.
SELECT_QUERIES = [
    "SELECT 1",
    "SELECT *",
    "SELECT {0} AS v0",
    "SELECT {0} AS v0, {1} AS v1",
    "SELECT a.i AS k FROM g MATCH (a:A)",
    "SELECT * FROM g MATCH (a)-[e:E]->(b)",
]
