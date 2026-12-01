#!/usr/bin/env python3
"""Recompute the summary statistics of the papers from the per-run TSV files of this folder.

Reads one TSV file of results/, skips its '#' header lines and the summary rows some files append
(rows with a field equal to mean, sd, median, min, max, total or sum, alone or followed by '_' and a
qualifier such as mean_epochs_1_2), keeps the rows that match every --where filter, and prints, for
each requested column, the number of rows with a numeric value, their mean, sample standard deviation
(n - 1), minimum, maximum and median. With --by, it prints one line per value of that column. It uses
only the Python standard library.

Examples:
  python3 results/summarize.py results/amw2026/papers100m_training_runs.tsv \
      test_acc_at_best_val best_val_acc --where 'group~sampling_seed'
  python3 results/summarize.py results/amw2026/papers100m_training_runs.tsv train_call_wall_s mean_epoch_s

A filter is COLUMN=VALUE (equal), COLUMN!=VALUE (different) or COLUMN~TEXT (contains TEXT). The
column name ends at the first operator, so VALUE and TEXT may themselves contain '=', '!=' or '~'.
"""

import argparse
import csv
import math
import re
import statistics
import sys

SUMMARY_LABEL = re.compile(r"^(mean|sd|median|min|max|total|sum)(_\w+)?$")
FILTER = re.compile(r"^([^=!~]+)(!=|=|~)(.*)$", re.DOTALL)


def read_rows(path):
    with open(path, newline="") as fh:
        lines = [line for line in fh if line.strip() and not line.startswith("#")]
    reader = csv.DictReader(lines, delimiter="\t")
    rows = []
    for row in reader:
        if any(SUMMARY_LABEL.match((value or "").strip().lower()) for value in row.values()
               if isinstance(value, str)):
            continue
        rows.append(row)
    return reader.fieldnames, rows


def parse_filter(text):
    match = FILTER.match(text)
    if not match:
        raise SystemExit(f"bad filter {text!r}: use COLUMN=VALUE, COLUMN!=VALUE or COLUMN~TEXT")
    return match.group(1), match.group(2), match.group(3)


def keep(row, filters):
    for col, op, val in filters:
        cell = row.get(col)
        if cell is None:
            raise SystemExit(f"no column {col!r} in the file")
        if op == "=" and cell != val:
            return False
        if op == "!=" and cell == val:
            return False
        if op == "~" and val not in cell:
            return False
    return True


def number(text):
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def stats(values):
    n = len(values)
    if n == 0:
        return n, None, None, None, None, None
    mean = sum(values) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else None
    return n, mean, sd, min(values), max(values), statistics.median(values)


def fmt(value):
    return "" if value is None else f"{value:.6g}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", help="a TSV file of results/")
    parser.add_argument("columns", nargs="+", help="numeric columns to summarize")
    parser.add_argument("--where", action="append", default=[], help="filter, repeatable")
    parser.add_argument("--by", help="group the rows by this column")
    args = parser.parse_args()

    fields, rows = read_rows(args.file)
    for col in args.columns + ([args.by] if args.by else []):
        if col not in fields:
            raise SystemExit(f"no column {col!r} in {args.file}; columns: {', '.join(fields)}")
    filters = [parse_filter(f) for f in args.where]
    rows = [r for r in rows if keep(r, filters)]

    groups = {}
    for row in rows:
        groups.setdefault(row[args.by] if args.by else "", []).append(row)

    out = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    out.writerow(([args.by] if args.by else []) + ["column", "n", "mean", "sd", "min", "max", "median"])
    for key, members in groups.items():
        for col in args.columns:
            values = [v for v in (number(r[col]) for r in members) if v is not None]
            n, mean, sd, lo, hi, median = stats(values)
            out.writerow(([key] if args.by else []) + [col, n, fmt(mean), fmt(sd), fmt(lo), fmt(hi), fmt(median)])


if __name__ == "__main__":
    main()
