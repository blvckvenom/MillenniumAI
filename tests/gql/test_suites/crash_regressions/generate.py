#!/usr/bin/env python3
"""Writes the crash_regressions suite: its data and every query with its expected result.

Each case is a read query that crashed the server, or reaches a defect that would crash it, before
the fix its folder is named after. Expected results come from reading the evaluation code, not from
running a server. Run it from anywhere; it rewrites the suite in place.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
QUERIES = HERE / "queries"
INTEGER_MAX = 72057594037927935  # largest integer an ObjectId stores (56 bits)

BASE_DATA = """R0 :R k:0 c:"x"
R1 :R k:1 c:"x"
R2 :R k:2 c:"x"
R3 :R k:5 c:"x"
S0 :S w:"  hi  "
S1 :S w:"hi"
S2 :S w:"xxhixx"
R0->R1 :E
R1->R2 :E
R2->R3 :E
R3->R0 :E
"""
# 129 distinct integers near the 56-bit limit: their sum leaves int64, their mean does not.
BIG_DATA = "".join(f"B{i} :Big v:{INTEGER_MAX - i}\n" for i in range(129))
# 128 times the lowest stored integer and -128: the sum is exactly INT64_MIN, -2**63.
LOW_DATA = "".join(f"L{i} :Low v:-{INTEGER_MAX}\n" for i in range(128)) + "L128 :Low v:-128\n"
# The 129 values of BIG_DATA, their 129 negations and 1295: the sum leaves int64 and comes back to
# 1295, the mean is 5. CrossUp goes up first and CrossDown down first; names sort in file order.
_UP = [INTEGER_MAX - i for i in range(129)]
_DOWN = [-v for v in _UP]
CROSS_DATA = "".join(f"U{i:03d} :CrossUp v:{v}\n" for i, v in enumerate(_UP + _DOWN + [1295])) + "".join(
    f"D{i:03d} :CrossDown v:{v}\n" for i, v in enumerate(_DOWN + _UP + [1295]))
# 64 times the largest stored integer: 2**62 - 64, beyond 56 bits and within int64.
BAND_DATA = "".join(f"N{i:02d} :Band v:{INTEGER_MAX}\n" for i in range(64))
# 258 distinct values near the limit: a total of 20 digits, more than a Decimal holds, that 258
# does not divide.
WIDE_DATA = "".join(f"W{i:03d} :Wide v:{INTEGER_MAX - i}\n" for i in range(258))
# Two values whose total is beyond 10^17 and odd: the mean ends in .5.
PAIR_DATA = f"P0 :Pair v:{INTEGER_MAX}\nP1 :Pair v:{INTEGER_MAX - 1}\n"

# The most values one row of a sort holds (TupleCollectionPage::MAX_TUPLE_SIZE): a page of 4096
# bytes keeps its rows from its start and their count, 8 bytes, at its end, a value is 8 bytes and a
# row never spans two pages. The cases at it must follow the C++ constant.
MAX_SORT_ROW = (4096 - 8) // 8

# The most values one DISTINCT row holds (DistinctBindingHashBucket::MAX_TUPLE_SIZE): a bucket is one
# page of 4096 bytes that keeps its rows, one 8-byte hash per row, and 9 bytes for its row count and
# depth, a value is 8 bytes and a row never spans two buckets. The cases at it must follow the C++
# constant.
MAX_DISTINCT_ROW = (4096 - 9 - 8) // 8

# The plan builder's bound on the base plans the join optimizer receives over one query
# (PathBindingIterConstructor::MAX_JOIN_STEPS): the cases at it must follow the C++ constant.
MAX_JOIN_STEPS = 300

R_LEFT = 'n.k,s\n0,""\n1,"a"\n2,"ab"\n5,"abc"\n'
R_RIGHT = 'n.k,s\n0,""\n1,"c"\n2,"bc"\n5,"abc"\n'
S_HI = 'n.w\n"  hi  "\n"hi"\n'


CROSS_QUERY = (
    "MATCH (n:{label})\nRETURN SUM(n.v) AS s, SUM(DISTINCT n.v) AS sd,\n"
    "    'avg ' || CAST(AVG(n.v) AS STRING) AS a, 'avg ' || CAST(AVG(DISTINCT n.v) AS STRING) AS ad")
CROSS_EXPECTED = 's,sd,a,ad\n1295,1295,"avg 5.0","avg 5.0"\n'


def per_r(value: str) -> str:
    return "".join(f"{k},{value}\n" for k in (0, 1, 2, 5))


def int_list(values) -> str:
    return "[" + ", ".join(str(v) for v in values) + "]"


def list_csv(column: str, values) -> str:
    """The answer of a query that returns one list of integers in one column."""
    return f'{column}\n"[' + ",".join(str(v) for v in values) + ']"\n'


def wide_distinct(values: int) -> str:
    """RETURN DISTINCT over every pair of :R nodes, n.k and then the constants 1 to values - 1: the
    16 pairs repeat each of the four rows four times."""
    return "MATCH (n:R), (m:R)\nRETURN DISTINCT n.k AS c0, " + ", ".join(f"{i} AS c{i}" for i in range(1, values))


CASES: dict[str, tuple[str, str | None]] = {
    # A: an argument missing from get_all_vars made the expression look constant.
    "a_fold/left_return.mql": ("MATCH (n:R)\nRETURN n.k, LEFT('abc', n.k) AS s", R_LEFT),
    "a_fold/right_return.mql": ("MATCH (n:R)\nRETURN n.k, RIGHT('abc', n.k) AS s", R_RIGHT),
    "a_fold/left_where.mql": ("MATCH (n:R)\nWHERE LEFT('abc', n.k) = 'ab'\nRETURN n.k", "n.k\n2\n"),
    "a_fold/right_let.mql": ("MATCH (n:R)\nLET s = RIGHT('abc', n.k)\nRETURN n.k, s", R_RIGHT),
    "a_fold/left_order_by_statement.mql": (
        "MATCH (n:R)\nLET k = n.k\nORDER BY LEFT('abc', k)\nRETURN k", "k\n0\n1\n2\n5\n"),
    "a_fold/btrim_return.mql": ("MATCH (n:R)\nRETURN n.k, BTRIM('xxaxx', n.c) AS t", "n.k,t\n" + per_r('"a"')),
    "a_fold/ltrim_return.mql": ("MATCH (n:R)\nRETURN n.k, LTRIM('xxaxx', n.c) AS t", "n.k,t\n" + per_r('"axx"')),
    "a_fold/rtrim_return.mql": ("MATCH (n:R)\nRETURN n.k, RTRIM('xxaxx', n.c) AS t", "n.k,t\n" + per_r('"xxa"')),
    "a_fold/trim_both_return.mql": (
        "MATCH (n:R)\nRETURN n.k, TRIM(BOTH n.c FROM 'xxaxx') AS t", "n.k,t\n" + per_r('"a"')),
    "a_fold/trim_leading_return.mql": (
        "MATCH (n:R)\nRETURN n.k, TRIM(LEADING n.c FROM 'xxaxx') AS t", "n.k,t\n" + per_r('"axx"')),
    "a_fold/trim_trailing_return.mql": (
        "MATCH (n:R)\nRETURN n.k, TRIM(TRAILING n.c FROM 'xxaxx') AS t", "n.k,t\n" + per_r('"xxa"')),
    # The query that brought the shared test server down; a negative length is an execution error.
    "a_fold/server_7879_query.survive.mql": ("MATCH (n:R)\nRETURN n.k, LEFT('abc', n.k - 100) AS s\nLIMIT 3", None),
    "a_fold/undefined_variable.reject.mql": ("MATCH (n:R)\nRETURN LEFT('abc', y.k) AS s", None),
    "a_fold/aggregate_argument.mql": ("MATCH (n:R)\nRETURN LEFT('abcdef', count(*)) AS s", 's\n"abcd"\n'),
    "a_fold/percentile_cont_undefined.reject.mql": ("MATCH (n:R)\nRETURN PERCENTILE_CONT(n.k, y.k) AS p", None),
    "a_fold/percentile_disc_undefined.reject.mql": ("MATCH (n:R)\nRETURN PERCENTILE_DISC(n.k, y.k) AS p", None),
    "a_fold/left_multibyte.survive.mql": ("RETURN LEFT('Ñuñoa', 1) AS s", None),
    # C: clone() dereferenced an absent optional argument.
    "c_clone/trim_where.mql": ("MATCH (n:S)\nWHERE TRIM(n.w) = 'hi'\nRETURN n.w", S_HI),
    "c_clone/btrim_where.mql": ("MATCH (n:S)\nWHERE BTRIM(n.w) = 'hi'\nRETURN n.w", S_HI),
    "c_clone/searched_case_where.mql": ("MATCH (n:R)\nWHERE CASE WHEN n.k = 1 THEN true END\nRETURN n.k", "n.k\n1\n"),
    "c_clone/simple_case_where.mql": ("MATCH (n:R)\nWHERE CASE n.k WHEN 2 THEN true END\nRETURN n.k", "n.k\n2\n"),
    "c_clone/trim_in_or.mql": ("MATCH (n:S)\nWHERE n.w = 'zzz' OR TRIM(n.w) = 'hi'\nRETURN n.w", S_HI),
    "c_clone/trim_filter.mql": ("MATCH (n:S)\nFILTER TRIM(n.w) = 'hi'\nRETURN n.w", S_HI),
    "c_clone/trim_call_argument.mql": ("CALL graph_exists(TRIM('  nope  ')) YIELD exists\nRETURN exists", "exists\nfalse\n"),
    # D: the query builder left an expression empty, or kept a stale one.
    "d_unbuilt/null_equals_where.mql": ("MATCH (n:R)\nWHERE n.k = NULL\nRETURN n.k", "n.k\n"),
    "d_unbuilt/null_return.mql": ("RETURN NULL AS c", "c\nNULL\n"),
    "d_unbuilt/null_in_coalesce.mql": ("MATCH (n:R)\nRETURN n.k, COALESCE(n.missing, NULL, 7) AS c", "n.k,c\n" + per_r("7")),
    "d_unbuilt/ceiling.mql": ("MATCH (n:R)\nRETURN n.k, CEILING(n.k) AS c", "n.k,c\n0,0\n1,1\n2,2\n5,5\n"),
    "d_unbuilt/byte_length_where.reject.mql": ("MATCH (n:R)\nWHERE BYTE_LENGTH(n.c) > 0\nRETURN n.k", None),
    "d_unbuilt/octet_length.reject.mql": ("MATCH (n:R)\nWHERE OCTET_LENGTH(n.c) > 0\nRETURN n.k", None),
    "d_unbuilt/property_exists.reject.mql": ("MATCH (n:R)\nWHERE PROPERTY_EXISTS(n, k)\nRETURN n.k", None),
    "d_unbuilt/parameter_where.reject.mql": ("MATCH (n:R)\nWHERE $p = 1\nRETURN n.k", None),
    "d_unbuilt/parameter_star.reject.mql": ("MATCH (n:R)\nWHERE $p = 1\nRETURN *", None),
    "d_unbuilt/parameter_return.reject.mql": ("RETURN $p + 1 AS v", None),
    "d_unbuilt/normalized.reject.mql": ("MATCH (n:S)\nWHERE n.w IS NORMALIZED\nRETURN n.w", None),
    "d_unbuilt/all_different.reject.mql": ("MATCH (a:R)-[e:E]->(b:R)\nWHERE ALL_DIFFERENT(a, b)\nRETURN a.k", None),
    "d_unbuilt/same.reject.mql": ("MATCH (a:R)-[e:E]->(b:R)\nWHERE SAME(a, b)\nRETURN a.k", None),
    "d_unbuilt/directed.reject.mql": ("MATCH (a:R)-[e:E]->(b:R)\nWHERE e IS DIRECTED\nRETURN a.k", None),
    "d_unbuilt/source_of.reject.mql": ("MATCH (a:R)-[e:E]->(b:R)\nWHERE a IS SOURCE OF e\nRETURN a.k", None),
    "d_unbuilt/exists.reject.mql": ("MATCH (a:R)\nWHERE EXISTS { (a)-[:E]->(b) }\nRETURN a.k", None),
    "d_unbuilt/let_expression.reject.mql": ("RETURN LET x = 1 IN x + 1 END AS v", None),
    "d_unbuilt/value_query.reject.mql": ("RETURN VALUE { RETURN 1 } AS v", None),
    "d_unbuilt/list_trim.reject.mql": ("RETURN TRIM([1, 2, 3], 1) AS v", None),
    "d_unbuilt/elements.reject.mql": ("MATCH p = (a:R)-[e:E]->(b:R)\nRETURN ELEMENTS(p) AS v", None),
    "d_unbuilt/duration.reject.mql": ("RETURN DURATION('P1D') AS v", None),
    "d_unbuilt/duration_between.reject.mql": (
        "RETURN DURATION_BETWEEN(DATE('2020-01-01'), DATE('2020-01-02')) AS v", None),
    "d_unbuilt/graph_reference.reject.mql": ("RETURN GRAPH g AS v", None),
    "d_unbuilt/binding_table.reject.mql": ("RETURN TABLE { RETURN 1 } AS v", None),
    "d_unbuilt/date_literal.reject.mql": ("RETURN DATE '2020-01-01' AS v", None),
    "d_unbuilt/duration_literal.reject.mql": ("RETURN DURATION 'P1D' AS v", None),
    "d_unbuilt/byte_string_literal.reject.mql": ("MATCH (n:R)\nWHERE n.c = X'0A'\nRETURN n.k", None),
    # A statement without a builder left no operation in the statement list.
    "d_unbuilt/for_statement.reject.mql": ("FOR x IN [1, 2]\nRETURN x", None),
    "d_unbuilt/for_after_match.reject.mql": ("MATCH (n:R)\nFOR x IN [1, 2]\nRETURN n.k", None),
    # FINISH ends a query without RETURN; the builder visited the RETURN it does not have.
    "d_unbuilt/finish_after_match.reject.mql": ("MATCH (n:R)\nFINISH", None),
    "d_unbuilt/finish.reject.mql": ("FINISH", None),
    # DATE of a record builds nothing; COALESCE skipped an empty argument and answered 7.
    "d_unbuilt/coalesce_date_record.reject.mql": ("RETURN COALESCE(DATE({year: 2020, month: 1, day: 1}), 7) AS c", None),
    # An element that builds nothing reused the term before it: [1,1] and {a: 1, b: 1}.
    "d_unbuilt/list_date_record.reject.mql": ("RETURN [1, DATE({year: 2020, month: 1, day: 1})] AS l", None),
    "d_unbuilt/record_date_record.reject.mql": ("RETURN {a: 1, b: DATE({year: 2020, month: 1, day: 1})} AS r", None),
    # The record forms of DATE, TIME and DATETIME: DATE built nothing, the others answered NULL.
    "d_unbuilt/date_record.reject.mql": ("RETURN DATE({year: 2020, month: 1, day: 1}) AS d", None),
    "d_unbuilt/zoned_time_record.reject.mql": ("RETURN ZONED_TIME({hour: 1}) AS t", None),
    "d_unbuilt/local_datetime_record.reject.mql": ("RETURN LOCAL_DATETIME({year: 2020}) AS t", None),
    # A bare variable as a function argument built nothing and the query was refused.
    "d_unbuilt/abs_variable.mql": ("MATCH (n:R)\nLET x = n.k - 3\nRETURN n.k, ABS(x) AS a", "n.k,a\n0,3\n1,2\n2,1\n5,2\n"),
    "d_unbuilt/mod_variable.mql": ("MATCH (n:R)\nLET x = n.k\nRETURN n.k, MOD(x, 2) AS m", "n.k,m\n0,0\n1,1\n2,0\n5,1\n"),
    "d_unbuilt/cosine_distance_variable.mql": (
        "MATCH (n:R)\nLET a = n.k, b = n.k\nRETURN n.k, COSINEDISTANCE(a, b) AS d", "n.k,d\n" + per_r("NULL")),
    # A predicate as a simple CASE operand was dropped, so the ELSE branch answered.
    "d_unbuilt/simple_case_is_null.reject.mql": (
        "MATCH (n:R)\nRETURN n.k, CASE n.missing WHEN IS NULL THEN 1 ELSE 2 END AS c", None),
    "d_unbuilt/simple_case_label.reject.mql": ("MATCH (n:R)\nRETURN n.k, CASE n WHEN :R THEN 1 ELSE 2 END AS c", None),
    # A list is built as a constant; an element that is not a literal used to vanish silently.
    "d_unbuilt/list_with_property.reject.mql": ("MATCH (n:R)\nWHERE n.k IN [n.k, 99]\nRETURN n.k", None),
    # E: integer arithmetic that traps or overflows.
    "e_arith/mod_zero_constant.mql": ("RETURN MOD(5, 0) AS m", "m\nNULL\n"),
    "e_arith/mod_zero_property.mql": ("MATCH (n:R)\nRETURN n.k, MOD(7, n.k) AS m", "n.k,m\n0,NULL\n1,0\n2,1\n5,2\n"),
    "e_arith/multiplication_overflow_constant.mql": (f"RETURN {INTEGER_MAX} * {INTEGER_MAX} AS m", "m\nNULL\n"),
    "e_arith/multiplication_overflow_property.mql": (
        f"MATCH (n:R)\nRETURN n.k, n.k * {INTEGER_MAX} * {INTEGER_MAX} AS m", "n.k,m\n0,0\n1,NULL\n2,NULL\n5,NULL\n"),
    # 2**32 squared wraps to exactly 0 in int64, so the old code answered 0 on any build.
    "e_arith/multiplication_wraps_to_zero.mql": ("RETURN 4294967296 * 4294967296 AS m", "m\nNULL\n"),
    # Integer sums are exact. A Decimal result is compared as text, since the harness compares
    # numbers with a dot within 1 and a double cannot tell these totals apart anyway. The :Big
    # total, 9295429630892695359, has 19 significant digits, one more than Decimal arithmetic
    # keeps, so SUM has no value; added to itself as a Decimal it wrapped to 144115188075839102.
    "e_arith/big_sum.mql": ("MATCH (n:Big)\nRETURN SUM(n.v) AS s", "s\nNULL\n"),
    "e_arith/big_sum_distinct.mql": ("MATCH (n:Big)\nRETURN SUM(DISTINCT n.v) AS s", "s\nNULL\n"),
    "e_arith/big_sum_plus_sum.mql": ("MATCH (n:Big)\nRETURN SUM(n.v) + SUM(n.v) AS s", "s\nNULL\n"),
    "e_arith/band_sum_plus_sum.mql": (
        "MATCH (n:Band)\nRETURN 'sum ' || CAST(SUM(n.v) + SUM(n.v) AS STRING) AS s", 's\n"sum 9223372036854775680.0"\n'),
    "e_arith/big_avg.mql": (
        "MATCH (n:Big)\nRETURN 'avg ' || CAST(AVG(n.v) AS STRING) AS a", 'a\n"avg 72057594037927871.0"\n'),
    "e_arith/big_avg_distinct.mql": (
        "MATCH (n:Big)\nRETURN 'avg ' || CAST(AVG(DISTINCT n.v) AS STRING) AS a", 'a\n"avg 72057594037927871.0"\n'),
    # A sum of exactly INT64_MIN: its mean became a Decimal by negating it, which overflows.
    "e_arith/avg_int64_min.mql": ("MATCH (n:Low)\nRETURN AVG(n.v) < -71000000000000000 AS near_min", "near_min\ntrue\n"),
    # INT64_MIN, -9223372036854775808, has 19 significant digits: SUM has no value.
    "e_arith/sum_int64_min.mql": ("MATCH (n:Low)\nRETURN SUM(n.v) AS s", "s\nNULL\n"),
    # From a total of 10^17 on, Decimal division truncates to an integer: 144115188075855869 / 2 was
    # 72057594037927934; the quotient plus the remainder over the count keeps the half.
    "e_arith/avg_pair_near_max.mql": (
        "MATCH (n:Pair)\nRETURN 'avg ' || CAST(AVG(n.v) AS STRING) AS a", 'a\n"avg 72057594037927934.5"\n'),
    # Rows that leave int64 and come back give the same integer in either order.
    "e_arith/sum_cross_up.mql": (CROSS_QUERY.format(label="CrossUp"), CROSS_EXPECTED),
    "e_arith/sum_cross_down.mql": (CROSS_QUERY.format(label="CrossDown"), CROSS_EXPECTED),
    # A total beyond 56 bits and within int64 was NULL, while a larger one had a value.
    "e_arith/sum_band.mql": (
        "MATCH (n:Band)\nRETURN 'sum ' || CAST(SUM(n.v) AS STRING) AS s", 's\n"sum 4611686018427387840.0"\n'),
    # A total no Decimal holds: SUM has no value, AVG is the quotient plus the remainder over the
    # count, 72057594037927806 + 129 / 258.
    "e_arith/avg_wide_total.mql": (
        "MATCH (n:Wide)\nRETURN SUM(n.v) AS s, 'avg ' || CAST(AVG(n.v) AS STRING) AS a,\n"
        "    'avg ' || CAST(AVG(DISTINCT n.v) AS STRING) AS ad",
        's,a,ad\nNULL,"avg 72057594037927806.5","avg 72057594037927806.5"\n'),
    # Integer literals wider than 56 bits have no value, like any arithmetic result that wide.
    # 2**63 reached pack_int as INT64_MIN, whose negation overflows; 2**64 - 1 became -1.
    "e_arith/integer_literal_2_63.mql": ("RETURN 9223372036854775808 AS v", "v\nNULL\n"),
    "e_arith/negative_integer_literal_2_63.mql": ("RETURN -9223372036854775808 AS v", "v\nNULL\n"),
    "e_arith/integer_literal_2_64_minus_1.mql": ("RETURN 18446744073709551615 AS v", "v\nNULL\n"),
    "e_arith/integer_literal_beyond_uint64.mql": ("RETURN 18446744073709551616 AS v", "v\nNULL\n"),
    # Unary minus parsed its operand's text as an unsigned integer: -2.25 was -2 (the harness
    # compares floats within 1, so the case compares instead), and -n.k or -(1 + 2) was a 500.
    "e_arith/negative_float_literal.mql": ("RETURN -2.25 < -2.1 AS v", "v\ntrue\n"),
    "e_arith/negative_property.mql": ("MATCH (n:R)\nRETURN n.k, -n.k AS m", "n.k,m\n0,0\n1,-1\n2,-2\n5,-5\n"),
    "e_arith/negative_expression.mql": ("RETURN -(1 + 2) AS v", "v\n-3\n"),
    # A negated literal stays a literal, so a list that holds one is still a list of literals. The
    # literal beyond 56 bits has no value and neither has its negation, so the element is NULL.
    "e_arith/negative_literal_in_list.mql": ("RETURN [-9223372036854775808, 1] AS l", 'l\n"[NULL,1]"\n'),
    # The prefixed forms skipped the sign, so -0x10 was 16; unary plus on a property was a 500.
    "e_arith/negative_hex_literal.mql": ("RETURN -0x10 AS v", "v\n-16\n"),
    # The lexer ignores case, but the prefixes were compared in lower case: 0X10 was read as 0.
    "e_arith/uppercase_prefix_literals.mql": ("RETURN 0X10 AS x, 0O17 AS o, 0B101 AS b", "x,o,b\n16,15,5\n"),
    "e_arith/uppercase_prefix_limit.mql": ("MATCH (n:R)\nRETURN n.k\nORDER BY n.k\nLIMIT 0X2", "n.k\n0\n1\n"),
    "e_arith/positive_property.mql": ("MATCH (n:R)\nRETURN n.k, +n.k AS p", "n.k,p\n0,0\n1,1\n2,2\n5,5\n"),
    # Unary ! returned its operand unchanged, so !5 was 5.
    "e_arith/unary_exclamation.reject.mql": ("RETURN !5 AS v", None),
    # F: nesting deep enough to exhaust a worker's stack.
    "f_nesting/parens_250.mql": ("RETURN " + "(" * 250 + "1" + ")" * 250 + " AS v", "v\n1\n"),
    "f_nesting/parens_1000.reject.mql": ("RETURN " + "(" * 1000 + "1" + ")" * 1000 + " AS v", None),
    "f_nesting/parens_10000.reject.mql": ("RETURN " + "(" * 10000 + "1" + ")" * 10000 + " AS v", None),
    "f_nesting/not_10000.reject.mql": ("RETURN " + "NOT " * 10000 + "true AS v", None),
    "f_nesting/sum_20000.reject.mql": ("RETURN " + "1 + " * 20000 + "1 AS v", None),
    "f_nesting/case_400.reject.mql": ("RETURN " + "CASE WHEN true THEN " * 400 + "1" + " END" * 400 + " AS v", None),
    "f_nesting/or_800.mql": ("MATCH (n:R)\nWHERE " + " OR ".join(["n.k = 1"] * 800) + "\nRETURN n.k", "n.k\n1\n"),
    # Exactly at the limit of 1000 levels and one past it: a chain the parser loops over, whose
    # tree is measured once built (979 sums), and a recursion it descends (978 NOT).
    "f_nesting/sum_979.mql": ("RETURN " + "1 + " * 979 + "1 AS v", "v\n980\n"),
    "f_nesting/sum_980.reject.mql": ("RETURN " + "1 + " * 980 + "1 AS v", None),
    "f_nesting/not_978.mql": ("RETURN " + "NOT " * 978 + "true AS v", "v\ntrue\n"),
    "f_nesting/not_979.reject.mql": ("RETURN " + "NOT " * 979 + "true AS v", None),
    # Deep enough that the parser itself runs out of stack before the tree exists, so only the
    # count of open rules while parsing can refuse it; the tree check comes too late.
    "f_nesting/not_100000.reject.mql": ("RETURN " + "NOT " * 100000 + "true AS v", None),
    # Input that never closes its brackets must end at the bracket guard, not in the parser: 200000
    # of them take half a second to refuse, where millions grew the server to gigabytes.
    "f_nesting/unclosed_200000.reject.mql": ("RETURN " + "(" * 200000, None),
    # Flat lists that nest the plan instead: each statement wraps the operators of the ones before
    # it, each path pattern is joined with the ones before it, each path element extends the ones
    # before it, and each property and label of an element pattern is one more join step. A query
    # takes at most 1000 of them in all. MATCH (n:R) is four (statement, pattern, element, label):
    # 996 FILTER after it make 1000 and pass, 997 make 1001, and 20000 exhausted the stack.
    "f_nesting/filter_996.mql": ("MATCH (n:R)\n" + "FILTER n.k = 1\n" * 996 + "RETURN n.k", "n.k\n1\n"),
    "f_nesting/filter_997.reject.mql": ("MATCH (n:R)\n" + "FILTER n.k = 1\n" * 997 + "RETURN n.k", None),
    "f_nesting/filter_20000.reject.mql": ("MATCH (n:R)\n" + "FILTER true\n" * 20000 + "RETURN n.k", None),
    # MATCH (n {k: 1}) is four and each further (n) two: 100 patterns are 202, and 798 FILTER after
    # them make 1000; 101 patterns make 1002. Every pattern is at least one join step, so the 499
    # patterns that alone would make 1000 are past the bound on join steps below: FILTER fill in.
    "f_nesting/patterns_100.mql": (
        "MATCH (n {k: 1})" + ", (n)" * 99 + "\n" + "FILTER n.k = 1\n" * 798 + "RETURN n.k", "n.k\n1\n"),
    "f_nesting/patterns_101.reject.mql": (
        "MATCH (n {k: 1})" + ", (n)" * 100 + "\n" + "FILTER n.k = 1\n" * 798 + "RETURN n.k", None),
    "f_nesting/patterns_20000.reject.mql": ("MATCH " + ", ".join(["(n:R {k: 1})"] * 20000) + "\nRETURN n.k", None),
    # After MATCH (a {k: 1}), each -[:E]->{1,1}() is three (edge, label, node), and three join steps:
    # 98 make 298 items and 295 steps, and 702 FILTER after them make 1000; 99 make 301 items and 298
    # steps, both under the 300-step bound, so 99 with 702 FILTER (1003 items) is refused by the text
    # budget alone.
    "f_nesting/qpath_98.mql": (
        "MATCH (a {k: 1})" + "-[:E]->{1,1}()" * 98 + "\n" + "FILTER a.k = 1\n" * 702 + "RETURN a.k",
        "a.k\n1\n"),
    "f_nesting/qpath_99.reject.mql": (
        "MATCH (a {k: 1})" + "-[:E]->{1,1}()" * 99 + "\n" + "FILTER a.k = 1\n" * 702 + "RETURN a.k", None),
    "f_nesting/qpath_2000.reject.mql": ("MATCH (a {k: 1})" + "-[:E]->{1,1}()" * 2000 + "\nRETURN a.k", None),
    # A property or label counts once per occurrence, even repeated: MATCH (n) is three.
    "f_nesting/props_997.mql": ("MATCH (n {" + ", ".join(["k: 1"] * 997) + "})\nRETURN n.k", "n.k\n1\n"),
    "f_nesting/props_998.reject.mql": ("MATCH (n {" + ", ".join(["k: 1"] * 998) + "})\nRETURN n.k", None),
    "f_nesting/labels_997.mql": ("MATCH (n:" + "&".join(["R"] * 997) + ")\nRETURN n.k", "n.k\n0\n1\n2\n5\n"),
    "f_nesting/labels_998.reject.mql": ("MATCH (n:" + "&".join(["R"] * 998) + ")\nRETURN n.k", None),
    # Property equalities ANDed in a WHERE become properties of the element too, so every AND
    # counts. MATCH (a WHERE ...)-[:E]->(b WHERE ...) is six (statement, pattern, three elements,
    # the label): 994 AND make 1000 and 995 make 1001. The third is two elements of 960 distinct
    # equalities each, about 1921 join steps that kept a Debug optimizer busy past 300 s.
    "f_nesting/and_eqs_994.mql": (
        "MATCH (a WHERE " + " AND ".join(["a.k = 1"] * 498) + ")-[:E]->(b WHERE "
        + " AND ".join(["b.k = 2"] * 498) + ")\nRETURN a.k, b.k", "a.k,b.k\n1,2\n"),
    "f_nesting/and_eqs_995.reject.mql": (
        "MATCH (a WHERE " + " AND ".join(["a.k = 1"] * 499) + ")-[:E]->(b WHERE "
        + " AND ".join(["b.k = 2"] * 498) + ")\nRETURN a.k, b.k", None),
    "f_nesting/and_eqs_1918.reject.mql": (
        "MATCH (a WHERE " + " AND ".join(f"a.k{i} = 1" for i in range(960)) + ")-[:E]->(b WHERE "
        + " AND ".join(f"b.k{i} = 1" for i in range(960)) + ")\nRETURN a.k0", None),
    # A rewriting rule asks every level of a chain for the variables below it, and the variables
    # were collected by copying each argument's set into its parent's: two chains of 900 distinct
    # properties cost the Debug server over a minute before planning. Each sum is null.
    "f_nesting/deep_vars_2x900.mql": (
        "MATCH (a:R {k: 1})\nRETURN (" + " + ".join(f"a.k{i}" for i in range(900)) + ") IS NULL AS v, ("
        + " + ".join(f"a.k{i}" for i in range(900)) + ") IS NULL AS w", "v,w\ntrue,true\n"),
    # Only an equality between a property and a constant becomes a join step. One whose operand is a
    # comparison is a predicate: the chain 1 = a.k0 = a.k1 = ... (1920 steps before, no row now,
    # as every link compares with a missing property), and (a.k = 0) = (a.k = 1), which is true
    # where both sides are false and returned no row when pulled apart into k = 0 and k = 1.
    "f_nesting/chain_2x960.mql": (
        "MATCH (a WHERE 1 = " + " = ".join(f"a.k{i}" for i in range(960)) + ")-[:E]->(b WHERE 1 = "
        + " = ".join(f"b.k{i}" for i in range(960)) + ")\nRETURN a.k0", "a.k0\n"),
    "f_nesting/eq_of_eqs.mql": ("MATCH (a WHERE (a.k = 0) = (a.k = 1))\nRETURN a.k", "a.k\n2\n5\n"),
    "f_nesting/eq_of_eqs_filter.mql": ("MATCH (a) FILTER (a.k = 0) = (a.k = 1)\nRETURN a.k", "a.k\n2\n5\n"),
    # The rewriting pushes each equality and label of a WHERE into every path pattern that holds its
    # variable, and the plan builder refuses a query that gives the join optimizer more than
    # MAX_JOIN_STEPS base plans in all. Each (n) sharing the two equalities is two steps, and the
    # label of (n:R) one more: half as many (n) as the limit make it exactly, and with the label
    # in place of one of them, one past it.
    f"f_nesting/join_steps_{MAX_JOIN_STEPS}.mql": (
        "MATCH " + ", ".join(["(n)"] * (MAX_JOIN_STEPS // 2))
        + '\nWHERE n.k = 1 AND n.c = "x"\nRETURN n.k', "n.k\n1\n"),
    f"f_nesting/join_steps_{MAX_JOIN_STEPS + 1}.reject.mql": (
        "MATCH (n:R), " + ", ".join(["(n)"] * (MAX_JOIN_STEPS // 2 - 1))
        + '\nWHERE n.k = 1 AND n.c = "x"\nRETURN n.k', None),
    # 125 patterns sharing 750 equalities: exactly 1000 counted items, 93750 join steps.
    "f_nesting/shared_where_125x750.reject.mql": (
        "MATCH " + ", ".join(["(n)"] * 125) + " WHERE " + " AND ".join(f"n.k{i} = 1" for i in range(750))
        + "\nRETURN n.k0", None),
    # G: the query builder has no operation for SELECT, so the plan stayed empty and was
    # dereferenced; with FROM, the plan was the bare MATCH, without the SELECT items.
    "g_select/select_1.reject.mql": ("SELECT 1", None),
    "g_select/select_star.reject.mql": ("SELECT *", None),
    "g_select/select_from_match.reject.mql": ("SELECT 1 FROM g MATCH (n:R)", None),
    # H: a temporary list kept its size in one byte and was read through a buffer of 256 bytes, so
    # 33 elements overflowed the heap and 256 or more came back as their count modulo 256.
    "h_long_lists/return_list_33.mql": (f"RETURN {int_list(range(33))} AS l", list_csv("l", range(33))),
    # The size byte holds 255 at most: 255 overflowed the buffer, 256 read back as an empty list and
    # 257 as one element.
    "h_long_lists/return_list_255.mql": (f"RETURN {int_list(range(255))} AS l", list_csv("l", range(255))),
    "h_long_lists/return_list_256.mql": (f"RETURN {int_list(range(256))} AS l", list_csv("l", range(256))),
    "h_long_lists/return_list_257.mql": (f"RETURN {int_list(range(257))} AS l", list_csv("l", range(257))),
    "h_long_lists/return_list_300.mql": (f"RETURN {int_list(range(300))} AS l", list_csv("l", range(300))),
    # The size of this list wrapped to 0, so no node matched; only the 2 is a value of k.
    "h_long_lists/in_list_256.mql": (
        f"MATCH (n:R)\nWHERE n.k IN {int_list([*range(10, 265), 2])}\nRETURN n.k", "n.k\n2\n"),
    # Only the last of the 5000 elements is a value of k; modulo 256, 136 elements were left.
    "h_long_lists/in_list_5000.mql": (
        f"MATCH (n:R)\nWHERE n.k IN {int_list([*range(10, 5009), 2])}\nRETURN n.k", "n.k\n2\n"),
    # The 258 :Wide values end at INTEGER_MAX - 257; IN does not depend on the order of the rows.
    "h_long_lists/collect_258.mql": (
        f"MATCH (n:Wide)\nRETURN {INTEGER_MAX - 257} IN COLLECT(n.v) AS found_low,\n"
        f"    {INTEGER_MAX - 258} IN COLLECT(n.v) AS found_below", "found_low,found_below\ntrue,false\n"),
    # A path is a temporary list of its nodes and edges: 40 edges around the cycle of the four :R
    # nodes, the first four nodes and edges of the data, which the answer names by their ids.
    "h_long_lists/path_40_edges.mql": (
        "MATCH p = (a:R {k: 0})" + "-[:E]->()" * 39 + "-[:E]->(b)\nRETURN b.k, p",
        "b.k,p\n0,(_n0)" + "".join(f"-[_e{i % 4}]->(_n{(i + 1) % 4})" for i in range(40)) + "\n"),
    # I: a row of a sort wider than a page was written past its end. RETURN n.v keeps only n.v,
    # which is the last key too, so the keys are the whole row. The properties no node has are
    # NULL and tie, so n.v decides: the :Wide values ascending, or descending.
    f"i_wide_sort/order_by_{MAX_SORT_ROW}_values.mql": (
        "MATCH (n:Wide)\nRETURN n.v\nORDER BY " + ", ".join(f"n.p{i}" for i in range(MAX_SORT_ROW - 1)) + ", n.v",
        "n.v\n" + "".join(f"{INTEGER_MAX - i}\n" for i in reversed(range(258)))),
    f"i_wide_sort/order_by_{MAX_SORT_ROW + 1}_values.reject.mql": (
        "MATCH (n:Wide)\nRETURN n.v\nORDER BY " + ", ".join(f"n.p{i}" for i in range(MAX_SORT_ROW)) + ", n.v", None),
    # Five rows of 100 values per page: the merge of 52 sorted pages, descending.
    "i_wide_sort/order_by_100_values_desc.mql": (
        "MATCH (n:Wide)\nRETURN n.v\nORDER BY " + ", ".join(f"n.p{i}" for i in range(99)) + ", n.v DESC",
        "n.v\n" + "".join(f"{INTEGER_MAX - i}\n" for i in range(258))),
    # The query of the review: 511 keys, and n.k, which RETURN keeps besides, make 512 values.
    "i_wide_sort/order_keys_511.reject.mql": (
        "MATCH (n:R)\nRETURN n.k\nORDER BY " + ", ".join(f"n.p{i}" for i in range(511)), None),
    # J: a repeated order key kept one copy but both directions, so the directions no longer matched
    # the keys. The first occurrence and its direction win.
    "j_repeated_order_key/repeat.mql": ("MATCH (n:R)\nRETURN n.k\nORDER BY n.k, n.k", "n.k\n0\n1\n2\n5\n"),
    "j_repeated_order_key/asc_then_desc.mql": (
        "MATCH (n:R)\nRETURN n.k\nORDER BY n.k ASC, n.k DESC", "n.k\n0\n1\n2\n5\n"),
    "j_repeated_order_key/desc_then_asc.mql": (
        "MATCH (n:R)\nRETURN n.k\nORDER BY n.k DESC, n.k ASC", "n.k\n5\n2\n1\n0\n"),
    # Every :R node has c = "x", so n.k decides; shifted, it took the DESC of the repeated n.c.
    "j_repeated_order_key/repeat_before_key.mql": (
        "MATCH (n:R)\nRETURN n.k\nORDER BY n.c, n.c DESC, n.k", "n.k\n0\n1\n2\n5\n"),
    # The ORDER BY statement over a variable builds the same sort.
    "j_repeated_order_key/statement_desc_then_asc.mql": (
        "MATCH (n:R)\nLET k = n.k\nORDER BY k DESC, k ASC\nRETURN k", "k\n5\n2\n1\n0\n"),
    # K: a DISTINCT row wider than a bucket of the distinct hash fits no bucket, and every insert
    # split buckets and doubled the directory without end.
    f"k_wide_distinct/distinct_{MAX_DISTINCT_ROW}.mql": (
        wide_distinct(MAX_DISTINCT_ROW),
        ",".join(f"c{i}" for i in range(MAX_DISTINCT_ROW)) + "\n"
        + "".join(f"{k}," + ",".join(str(i) for i in range(1, MAX_DISTINCT_ROW)) + "\n" for k in (0, 1, 2, 5))),
    f"k_wide_distinct/distinct_{MAX_DISTINCT_ROW + 1}.reject.mql": (wide_distinct(MAX_DISTINCT_ROW + 1), None),
}


def main() -> None:
    (HERE / "crash_regressions.gql").write_text(
        BASE_DATA + BIG_DATA + LOW_DATA + CROSS_DATA + BAND_DATA + WIDE_DATA + PAIR_DATA, encoding="utf-8")
    for old in QUERIES.glob("**/*"):
        if old.is_file():
            old.unlink()
    for rel, (query, expected) in CASES.items():
        path = QUERIES / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(query, encoding="utf-8")
        if expected is not None:
            path.with_suffix(".csv").write_text(expected, encoding="utf-8")


if __name__ == "__main__":
    main()
