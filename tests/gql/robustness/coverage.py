"""Static check that the GQL grammar's expression constructs have a builder.

check_grammar: every #gql... alternative label of GQLParser.g4 has a QueryVisitor::visit method,
except the pass-through labels whose only child builds the expression, and every rule that is a
literal value has one too. A construct without a builder used to leave a null expression behind
and crash the server at its first use. Comments in query_visitor.cc are removed before matching,
so a commented-out visitor does not count.

Its limit: it sees only the #gql labels and the literal rules listed below. An alternative that a
visitor dispatches by hand, such as the operands of a simple CASE or the parameters of a function,
is not checked, so a branch missing there stays invisible to it.

check_expr_types: every expression type that expr_visitor.h declares has a form in catalog.py or
an exclusion with its reason, so the fuzzer cannot silently stop generating one.

check_function_names: every function name of the grammar's name lists (NAME_RULES) appears in a
catalog template or in a query the server must refuse (NOT_SUPPORTED_QUERIES).

A check whose source no longer has the shape it matches (a renamed rule, a reformatted header)
reports that as a problem instead of passing with nothing to check.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
GRAMMAR = ROOT / "src/query/parser/grammar/gql/GQLParser.g4"
VISITOR = ROOT / "src/query/parser/grammar/gql/query_visitor.cc"
EXPR_VISITOR = ROOT / "src/query/parser/expr/gql/expr_visitor.h"
NAME_RULES = ["oneArgNumericFunctionName", "twoArgNumericFunctionName", "generalSetFunctionType", "binarySetFunctionType"]

# Labels whose single child sets the expression, so the default visitChildren is right.
PASS_THROUGH_LABELS = {
    "gqlAtomExpression": "expressionAtom builds it",
    "gqlFunctionExpression": "functionCall builds it",
    "gqlLiteralExpression": "unsignedLiteral builds it",
    "gqlPredicateExpression": "expressionPredicate builds it",
}

# Rules that are literal values: each needs its own visit, or the literal is never built.
VALUE_LITERAL_RULES = [
    "nullLiteral", "booleanLiteral", "byteStringLiteral", "dateLiteral", "timeLiteral",
    "datetimeLiteral", "sqlDatetimeLiteral", "durationLiteral", "sqlIntervalLiteral", "pathValueConstructor",
]


def visit_name(rule_or_label: str) -> str:
    return "visit" + rule_or_label[0].upper() + rule_or_label[1:]


# A C++ string or character literal, or a comment; only comments are removed.
_CPP_TOKEN = re.compile(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|//[^\n]*|/\*.*?\*/', re.DOTALL)


def strip_comments(cpp_text: str) -> str:
    """Removes // and /* */ comments, keeping string literals and the line count."""
    def replace(match: re.Match) -> str:
        token = match.group(0)
        return "\n" * token.count("\n") if token.startswith("/") else token
    return _CPP_TOKEN.sub(replace, cpp_text)


def check_grammar(grammar_text: str, visitor_text: str) -> list[str]:
    visitor_text = strip_comments(visitor_text)
    visited = set(re.findall(r"QueryVisitor::(visit[A-Za-z0-9_]+)\(", visitor_text))
    # query_visitor.cc defines the visitors of the constructs it refuses through a macro,
    # GQL_NOT_SUPPORTED(Name, What), whose text never spells QueryVisitor::visitName(.
    visited |= {visit_name(name) for name in
                re.findall(r"^GQL_NOT_SUPPORTED\(([A-Za-z0-9_]+),", visitor_text, re.MULTILINE)}
    labels = sorted(set(re.findall(r"#\s*(gql[A-Za-z0-9_]+)", grammar_text)))
    missing = [f"label {label}: no {visit_name(label)}" for label in labels
               if label not in PASS_THROUGH_LABELS and visit_name(label) not in visited]
    missing += [f"literal rule {rule}: no {visit_name(rule)}" for rule in VALUE_LITERAL_RULES
                if visit_name(rule) not in visited]
    stale = [f"pass-through label {label} is not in the grammar any more" for label in PASS_THROUGH_LABELS
             if label not in labels]
    return missing + stale


def check_expr_types(visitor_header: str) -> list[str]:
    from catalog import EXCLUDED, FORMS

    declared = set(re.findall(r"virtual void visit\(GQL::(Expr[A-Za-z0-9]+)&\) = 0;", visitor_header))
    if not declared:
        return ["expr_visitor.h: no 'virtual void visit(GQL::ExprX&) = 0;' declaration found"]
    covered = {t for f in FORMS for t in f.expr_types} | set(EXCLUDED)
    problems = [f"expression type {t}: no catalog form and no exclusion" for t in sorted(declared - covered)]
    problems += [f"catalog names expression type {t}, which expr_visitor.h does not declare"
                 for t in sorted(covered - declared)]
    return problems


def check_function_names(grammar_text: str) -> list[str]:
    from catalog import FORMS, NOT_SUPPORTED_QUERIES

    corpus = " ".join([f.template for f in FORMS] + NOT_SUPPORTED_QUERIES)
    problems = []
    for rule in NAME_RULES:
        body = re.search(rf"^{rule}\s*:(.*?)^\s*;", grammar_text, flags=re.M | re.S)
        names = re.findall(r"\b([A-Z][A-Z0-9_]+)\b", body.group(1)) if body else []
        if not names:
            problems.append(f"name rule {rule}: not in the grammar, or it lists no names")
        problems += [f"function {n} ({rule}): not in the catalog nor in NOT_SUPPORTED_QUERIES"
                     for n in names if not re.search(rf"\b{n}\b", corpus)]
    return problems


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="run every check and fail on any gap")
    parser.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).parent))
    grammar_text = GRAMMAR.read_text(encoding="utf-8")
    problems = check_grammar(grammar_text, VISITOR.read_text(encoding="utf-8"))
    problems += check_expr_types(EXPR_VISITOR.read_text(encoding="utf-8"))
    problems += check_function_names(grammar_text)
    for p in problems:
        print(p)
    print(f"{len(problems)} coverage problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
