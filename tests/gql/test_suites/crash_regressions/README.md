# crash_regressions

Every GQL read query that crashes the server, or that reaches the same defect by a different
route, kept as a permanent regression. `scripts/run-tests` runs the suite against the Debug build
with AddressSanitizer and UndefinedBehaviorSanitizer, so a query that corrupts memory or hits
undefined behaviour fails the run even when the server happens to survive it.

The suite is written by `generate.py`. That file is the source: it holds the data, every query and
every expected result. Do not edit `crash_regressions.gql` or anything under `queries/` by hand,
change `generate.py` and run it again. It rewrites the suite in place and can be run from anywhere:

```bash
tests/.venv/bin/python3 tests/gql/test_suites/crash_regressions/generate.py
tests/.venv/bin/python3 tests/gql/scripts/test.py --suite crash_regressions
```

When `crash_regressions.gql` changes, delete `tests/gql/tmp/dbs/crash_regressions`. The harness
reuses a database that already exists (`create_db` in `tests/gql/scripts/testing/server_utils.py`),
so a stale one would keep serving the old data.

## Kinds of case

| File | Passes when |
|---|---|
| `name.mql` with `name.csv` | the result equals the CSV (floats within the harness tolerance) |
| `name.survive.mql` | the server answers anything, including an error, and still answers `RETURN 1` afterwards |
| `name.reject.mql` | the server answers HTTP 400, that is, refuses the query as a user error |

## How the expected results were derived

They come from reading the evaluation code, never from the output of a fixed binary. A case that
ends in `.reject.mql` or `.survive.mql` has no result to derive: it asserts only how the query ends.

## Classes

| Folder | Class | Cause | Where |
|---|---|---|---|
| `a_fold/` | A | `get_all_vars()` and `has_aggregation()` forget an argument, so the expression looks constant and the folding rule evaluates it with an empty `Binding` | `expr_substr.h:28-36`, `expr_singletrim.h:31-39`, `expr_multitrim.h:31-39`, `agg/expr_agg_percentile_cont.h:35-38`, `literal_simplification.h:16,20-34`, `binding.h:17,57-59` |
| `c_clone/` | C | `clone()` dereferences the optional argument when it is absent, and is called by the push down of properties and labels from WHERE, OR, FILTER and CALL arguments | `expr_singletrim.h:23`, `expr_multitrim.h:23`, `expr_simplecase.h:47-51`, `expr_searchedcase.h:34` |
| `d_unbuilt/` | D | the query builder leaves an expression empty: 16 labels without a visitor, `nullLiteral` and other literal rules without a visitor, `BYTE_LENGTH`, `OCTET_LENGTH`, `PATH_LENGTH` and `CEILING` without a branch; and a list whose elements are not literals loses them silently | `visitGqlOneArgScalarFunction` and `visitListValueConstructor` in `query_visitor.cc` |
| `e_arith/` | E | `MOD` by zero (the guard compares the operand pointer, so it is dead, and the division traps), integer products and sums that overflow, the negation of `INT64_MIN`, integer literals wider than 56 bits, and unary minus that reads its operand as text | `eval` of `BindingExprModulo` and `BindingExprMultiplication`, `process` of `AggSum`, `AggSumDistinct`, `AggAvg` and `AggAvgDistinct`, `pack_int` in `common/conversions.h`, `Decimal(int64_t)` in `common/datatypes/decimal.h`, `visitIntegerLiteral` and `visitGqlUnaryExpression` in `query_visitor.cc` |
| `f_nesting/` | F | unbounded recursion in the parser, the builder and the visitors; the request body admits 16 MiB; work that grows with the cube of the nesting or of the join steps | `session_dispatcher.cc:27`, `get_all_vars` in `expr.cc`, `visit(ExprEquals)` in `extract_properties_from_expr.h`, `visit(OpLinearPattern)` in `binding_list_iter_constructor.cc` |
| `g_select/` | G | the grammar accepts SELECT and the query builder has no operation for it: the plan stayed empty, and the parser printed and checked it through a null pointer, or held only the MATCH of a FROM | `visitSelectStatement` in `query_visitor.cc`, `get_query_plan` in `gql_query_parser.h` |
| `h_long_lists/` | H | a temporary list (a list literal, `COLLECT`, a path) kept its size in one byte and was read back through a buffer of 256 bytes | `TmpLists::insert` and `TmpLists::get` in `tmp_lists.cc` |
| `i_wide_sort/` | I | a row of a sort, its keys and the variables kept besides, wider than one page of the sort was written past the page's end | `TupleCollectionPage::add` in `tuple_collection.cc`, the constructor of `OrderBy` in `order_by.cc` |
| `j_repeated_order_key/` | J | an order key that repeats an earlier one kept one copy of the key and both directions, so the directions no longer matched the keys | the constructor of `OrderInfo` in `tuple_collection.h` |
| `k_wide_distinct/` | K | a DISTINCT row wider than a bucket of the distinct hash fits no bucket, so every insert split buckets and doubled the directory without end | `DistinctBindingHashBucket` in `distinct_binding_hash_bucket.cc`, `DistinctBindingHash::is_in_or_insert` in `distinct_binding_hash.cc` |

Crash B, the race in `VisitorLogger`, is not a query. Its regression is the concurrency smoke test
and the `#define` check that `scripts/run-tests` runs.

## a_fold

A query with an argument hidden from `get_all_vars()` must return one value per row, not one value
computed once.

* LEFT and RIGHT with a length above the string size return the whole string
  (`binding_expr_substr.h:36-38`), so `LEFT('abc', n.k)` is `""`, `"a"`, `"ab"`, `"abc"` for
  `k` = 0, 1, 2, 5, and `RIGHT` takes the suffix of the same length.
* TRIM, BTRIM, LTRIM and RTRIM remove every character of the set, from the start, the end or both
  (`find_first_not_of` and `find_last_not_of` in `binding_expr_singletrim.h` and
  `binding_expr_multitrim.h`), so trimming `'xxaxx'` by `"x"` gives `"a"`, `"axx"` or `"xxa"`.
* `a_fold/server_7879_query.survive.mql` is the query that brought a shared test server down. A
  negative length is an execution error (`binding_expr_substr.h:30-32`), so the server answers an
  error and must stay up.
* An undefined variable among the arguments, in LEFT or in a percentile, is refused with a 400.
* `LEFT('abcdef', count(*))` has four rows to count, so the length is 4 and the result is `"abcd"`.
* `LEFT('Ñuñoa', 1)` cuts a multibyte string by bytes and may answer bytes that are not UTF-8. The
  case only asks the harness to decode with replacement and the server to stay up.

## c_clone

Each case puts an expression with an absent optional argument (TRIM without a character, CASE
without ELSE) where a clone is taken. The expected result is the one the expression has without the
clone: `TRIM` with no character removes spaces, so `"  hi  "` and `"hi"` both match `'hi'`;
`CASE WHEN n.k = 1 THEN true END` is true for `k` = 1 and NULL elsewhere, and a NULL condition
filters the row out; `graph_exists('nope')` is false.

## d_unbuilt

* NULL compared with anything is NULL (`binding_expr_equals.h`), so `WHERE n.k = NULL` keeps no
  row. `RETURN NULL` is NULL, and COALESCE skips a NULL argument and returns the first non-NULL
  one (`binding_expr_coalesce.h`).
* CEILING is CEIL. The integer 5 has ceiling 5, and an integer stays an integer
  (`binding_expr_ceil.h`).
* Constructs the query builder does not build (parameters, `EXISTS { }`, `LET ... IN`,
  `VALUE { }`, DURATION, DATE and byte string literals, `BYTE_LENGTH`, `OCTET_LENGTH` and the rest
  of the list in `d_unbuilt/`) have no value to derive. The expected outcome is a refusal with a
  400, never a crash and never a silent answer.
* A statement the query builder does not build, such as `FOR`, is refused with a 400. It used to
  leave an empty operation in the statement list, which the checks of the query dereferenced.
  A query that ends in `FINISH` is refused too: the builder visited the RETURN it does not have.
* A list element that is not a literal is refused with a 400. Before the fix `[n.k, 99]` was built
  as `[99]` (`visitListValueConstructor` in `query_visitor.cc`) and the query answered something
  else without a word. An element or a record value that builds nothing, such as `DATE` of a record,
  reused the term of the one before: `[1, DATE({...})]` was `[1,1]`.
* A bare variable as a function argument built nothing, so the query was refused; with the
  variable built, each case has a value. ABS of an integer is its absolute value
  (`binding_expr_abs.h`), so `ABS(n.k - 3)` is 3, 2, 1, 2 for `k` = 0, 1, 2, 5. MOD of two
  integers is the remainder (`binding_expr_modulo.h`), so `MOD(n.k, 2)` is 0, 1, 0, 1.
  COSINEDISTANCE has a value only between two tensors of the same size and is NULL for anything
  else (`binding_expr_cosine_distance.h`), so with integers it is NULL on every row.

## e_arith

* MOD by zero has no value, so it is NULL, as division by zero is
  (`tests/gql/test_suites/simple/queries/division_by_zero.csv`). `MOD(7, n.k)` is `NULL, 0, 1, 2`
  for `k` = 0, 1, 2, 5.
* A product beyond 56 bits is NULL, as `pack_int` makes it (`common/conversions.h`). With
  `k` = 0 the product is 0, with `k` = 1 the product overflows `int64_t`, and with `k` = 2 or 5 the
  first product is already NULL and NULL times anything is NULL.
* When every row is an integer, SUM and AVG add them exactly, in 128 bits (`integer_sum.h`), so the
  total does not depend on the order of the rows. For SUM, a total within 56 bits is an integer, a
  wider total is its exact Decimal when it has at most 18 significant digits, the precision Decimal
  arithmetic keeps (`decimal.h` adds two significands without an overflow check, so two 19-digit
  values can wrap), and a total with more digits has no value, never a rounded one. AVG of integer
  rows always has a value: when the count divides the total the mean is exact, a total below 10^17
  in magnitude keeps the Decimal division AVG always used, and from 10^17 on, where that division
  truncates to an integer, the mean is the quotient plus the remainder over the count (the
  quotient, a mean of stored integers, fits an `int64_t`). Once a Decimal row arrives, the integer
  total becomes its exact Decimal (or the result has no value if it has more than 18 digits), and
  the remaining rows add in Decimal, as before, so a mix of integer and Decimal rows still depends
  on their order.
* 258 values near the limit (`:Wide`) total 18590859261785374077, 20 digits: SUM is NULL, and AVG
  is 72057594037927806 + 129 / 258 = 72057594037927806.5, with or without DISTINCT.
* The 129 values near the limit sum to 129 times 72057594037927935 minus 8256 (0 + 1 + ... + 128),
  that is 9295429630892695359. It has 19 significant digits, so SUM is NULL, with or without
  DISTINCT (the values differ), and so is SUM + SUM, which as two such Decimals wrapped to
  144115188075839102. Their mean is 72057594037927935 minus 64, that is 72057594037927871, exact
  because 129 divides the total. Decimal results are compared as text,
  `'avg ' || CAST(... AS STRING)`: the harness compares numbers with a dot within 1, and a double
  cannot tell these values apart. The old Decimal sum kept 18 digits and gave 9295429630892695350
  and 72057594037927870.
* `:Pair` holds 72057594037927935 and 72057594037927934. Their total, 144115188075855869, is above
  10^17, where Decimal division keeps no fraction, so AVG was 72057594037927934; it is
  72057594037927934 + 1 / 2 = 72057594037927934.5.
* Those 129 values, their 129 negations and 1295 leave `int64_t` and come back: SUM is the integer
  1295 and AVG is 1295 / 259 = 5, going up first (`CrossUp`) or down first (`CrossDown`). The
  Decimal sum gave 1796 and 794. 64 times 72057594037927935 is 4611686018427387840, beyond 56 bits
  and within `int64_t`, with 18 significant digits: it was NULL, and it is now that Decimal. SUM +
  SUM over it adds two 18-digit significands without wrapping: 9223372036854775680.
* 128 times the lowest stored integer and -128 sum to exactly `INT64_MIN`, -2^63, without
  overflowing. It has 19 significant digits, so SUM is NULL. AVG is the quotient plus the
  remainder over 129, about -7.15e16, so it is below -71000000000000000. Building a Decimal from
  that sum used to negate it, and the negation of `INT64_MIN` overflowed (`Decimal(int64_t)` in
  `common/datatypes/decimal.h`).
* An integer literal beyond 56 bits has no value, like an arithmetic result that wide. That covers
  2^63, which reached `pack_int` as `INT64_MIN` (whose negation overflows), 2^64 - 1, which became
  -1, and a literal beyond `uint64_t`.
* Unary minus negates a numeric literal as a value and computes 0 - x otherwise. It used to read the
  text of its operand with `stoull`, so `-2.25` was `-2`, and `-n.k` and `-(1 + 2)` answered 500.
  The harness compares floats within 1, so the float case compares `-2.25 < -2.1` instead.
* A negated literal stays a literal, so a list that holds one is still a list of literals
  (`visitListValueConstructor` refuses any other element). The literal 2^63 has no value and
  neither has its negation, so `[-9223372036854775808, 1]` is `[NULL,1]`.
* The prefixed forms of a negated literal skipped the sign, so `-0x10` was 16; it is -16. Unary
  plus returns its operand, so `+n.k` is `n.k`. Unary `!` returned its operand unchanged, so `!5`
  was 5; it is refused with a 400.
* The lexer ignores case, so `0X10`, `0O17` and `0B101` are prefixed literals, but the prefix was
  compared in lower case and the text read in base 10, which stops at the letter: all three were 0,
  and `LIMIT 0X2` returned no row. They are 16, 15 and 5, and the limit keeps 2 rows.

## f_nesting

Depths of 250 parentheses and 800 ORs are valid queries and return their value. Deeper nesting
(1000 and 10000 parentheses, 10000 NOT, 20000 sums, 400 CASE) must be refused with a 400 before
the recursion can exhaust the stack of a worker thread.

The limits are 250 open brackets, counted on the tokens, and 1000 levels of grammar rules, counted
twice: the rules open at once while the parser descends, and the depth of the finished parse tree.
The second count is the one that sees a chain such as `1 + 1 + 1`, which the parser reads in a
loop but builds one level deeper per operator. `sum_979` and `not_978` are exactly 1000 levels
deep and must still return their value; `sum_980` and `not_979` are one level past the limit.
`not_100000` is 100000 NOT: the parser's own recursion exhausts the stack before the tree is
built, so only the count while parsing can refuse it, and it does in under a second.

Within those bounds an expression can still nest about 1000 levels, and the rewriting asks every
level of it for the variables below. They were collected by copying the set of each argument into
its parent's, so a chain of n distinct properties cost n cubed insertions: `deep_vars_2x900`, two
sums of 900 properties, kept the Debug server 114 s before planning. Collected into one set, it
answers in 2 s.

Some items sit in flat lists, or in chains of AND that the depth bounds allow, but nest the plan,
and printing, evaluating and destroying the plan recurse once per item: each statement wraps the
operators of the ones before it, each path pattern of a `MATCH` is joined with the patterns before
it, each element of a path extends the elements before it, and each property of an element
pattern, each label of a conjunction and each property equality ANDed in a `WHERE` is one more
step of a join. 20000 `FILTER` statements exhausted the stack while the Debug server printed the
plan, and so did, on a 1 MiB stack, 20000 path patterns and 2000 quantified edges. One query takes
at most 1000 of these items in all. Labels and AND operators count wherever they appear, also
where they add no step (label alternatives, `IS LABELED` in a `FILTER`, an AND in `RETURN`), and a
repeated property or label still counts once per occurrence:

* `MATCH (n:R)` is four items (the statement, its pattern, its element and the label), so
  `filter_996` (996 `FILTER` after it) has 1000 and must return its row, and `filter_997` (1001)
  and `filter_20000` must be refused.
* `MATCH (n {k: 1})` is four and each further `(n)` two: `patterns_100`, 100 patterns and 798
  `FILTER`, has 1000, `patterns_101` has 1002, and `patterns_20000` repeats `(n:R {k: 1})`. Every
  pattern is at least one join step, so the 499 patterns that alone would make 1000 are past the
  bound on join steps below.
* After `MATCH (a {k: 1})`, each `-[:E]->{1,1}()` is three (the edge, its label and the node), and
  three join steps: `qpath_98`, with 702 `FILTER`, has 1000 items and 295 steps and must return its
  row; `qpath_99`, with 702 `FILTER` too, has 1003 items and 298 steps, so only the text budget
  refuses it; `qpath_2000` is the path that exhausted the stack.
* `MATCH (n ...)` with nothing else is three: `props_997` and `labels_997` have 1000,
  `props_998` and `labels_998` 1001.
* `MATCH (a WHERE ...)-[:E]->(b WHERE ...)` is six (the statement, its pattern, its three elements
  and the label) and one more per AND: `and_eqs_994` has 1000 and must return its row,
  `and_eqs_995` has 1001, and `and_eqs_1918` is the two elements of 960 equalities.

A query past the limit is refused at the item where the count crossed it. A list is counted whole
when the check reaches it, before the lists inside its items, and a chain of AND from its last
operator back, so that item is not always the 1001st in reading order: `filter_997` is refused at
the label of `MATCH (n:R)`.

That count is of the text and does not bound the join steps. The rewriting pushes each property
equality and label of a `WHERE` into every path pattern that holds its variable, so
`shared_where_125x750`, 125 patterns of `(n)` sharing 750 equalities and exactly 1000 counted
items, gave the join optimizer 93750 steps and kept a Release server in it for 442 s. The greedy
optimizer clones the plan built so far for every candidate at every step, so one call takes time
that grows with the cube of its steps, and nothing interrupts it. The plan builder counts the
steps it gives the optimizer over the whole query, after that rewriting, and refuses the query
with a 400 past 300: `join_steps_300` (150 patterns of `(n)` sharing two equalities) has exactly
300 and must return its row, `join_steps_301` (the label of `(n:R)` in place of one `(n)`) is
refused, and so is `shared_where_125x750`, at its first pattern. However a query splits its steps
among patterns, it costs at most what all of them cost in one pattern, and the slowest measured
shape, `MATCH (s)-[]->()` repeated 300 times (unlabeled edges in a row), takes about 1.03 s of a
Release optimizer. The largest count in the other GQL suites is 6.

An equality of a `WHERE` becomes a property of the element, and a join step, only when it compares
a property with a constant. The extraction used to pull equalities out of a comparison whose
operand is another comparison: the chain `1 = a.k0 = a.k1 = ...` of `chain_2x960` became 1920 join
steps, 45 s of a Release optimizer, and `(a.k = 0) = (a.k = 1)` became the two conditions k = 0 and
k = 1, which no node meets together, so `eq_of_eqs` returned no row where `eq_of_eqs_filter`, the
same predicate in a `FILTER`, returns 2 and 5. Both are predicates now: `chain_2x960` returns no
row, since every link compares with a property the nodes lack, in about 2 s on the Debug server,
and `eq_of_eqs` returns 2 and 5.

The other flat lists of the grammar do not nest the plan and are not counted: the items of
`RETURN`, `ORDER BY`, `LET` and `CALL`, the clauses of `CASE`, the arguments of `COALESCE`, the
values of a list or a record, and the branches of a path union, whose elements count anyway.

`unclosed_200000` is 200000 opening parentheses and nothing else. The bracket guard refuses it
at the 251st in half a second; a query of 4 million of them, measured before the guard existed,
took the server to 4 GB in a minute.

## g_select

SELECT, with or without FROM, is refused with a 400, since the query builder has no operation for
it. `SELECT 1` and `SELECT *` left the plan empty, and the Debug server stopped on the null pointer
the parser printed. `SELECT 1 FROM g MATCH (n:R)` built only the MATCH, without the SELECT items,
and was refused only because `g` is not a projection. Any other query that leaves no operation is
refused too, before the plan is used.

## h_long_lists

The lists a query builds (list literals, `COLLECT`, paths) are kept in a temporary file of the
worker. Each list kept its size in one byte, and reading it copied the elements into a buffer of
256 bytes: a list of 33 elements or more overflowed the heap (32 elements are exactly 256 bytes),
and a list of 256 or more read back only its size modulo 256, so `[0, ..., 299]` had 44 elements.
A list is now its size in eight bytes followed by its elements, read straight into the result.

* `RETURN [0, ..., 32]` and `RETURN [0, ..., 299]` return every element in order.
* `RETURN` of 255, 256 and 257 elements returns each one whole, the sizes around the point where
  the size byte wrapped. `n.k IN [10, ..., 264, 2]`, a list of 256 elements, keeps the node with
  `k` = 2, the only value in it.
* `n.k IN [10, ..., 5008, 2]` has 5000 elements, and only the last one is a value of `k`, so it
  keeps exactly the node with `k` = 2. Read back modulo 256, the list lost that element.
* `COLLECT(n.v)` over the 258 `:Wide` nodes holds 72057594037927935 - 257, the smallest value,
  and not 72057594037927935 - 258, which no node has. `IN` does not depend on the order of the
  collected rows.
* A path is kept as the list of its nodes and edges. 40 edges around the cycle of the four `:R`
  nodes end where they start, at `k` = 0, and the answer names each node and edge by its id: the
  four nodes and the four edges are the first of the data, so the path is `(_n0)-[_e0]->(_n1)`
  and so on, ten times around.

## i_wide_sort

A sort writes whole rows into pages of 4096 bytes that end in the number of rows they hold, and a
row never spans two pages, so a row holds at most (4096 - 8) / 8 = 511 values: the keys of the
order and the other variables the query still needs, each counted once. A wider row was written
past the end of its page, and the merge read past it. Such a row is refused with a 400 while the
plan is built: wider rows would need sorted runs and a merge whose rows span pages, only for
queries that sort by hundreds of keys.

* `RETURN n.v` with `ORDER BY n.p0, ..., n.p509, n.v` sorts rows of exactly 511 values. No node
  has the 510 properties, so they are NULL and tie, and `n.v` decides: the 258 `:Wide` values come
  back ascending, one row per page, from the merge of 258 pages.
* With 99 properties and `n.v DESC` a row has 100 values and a page holds five: the merge of 52
  pages gives the values descending.
* One more property makes rows of 512 values, refused. So is the query that showed the overflow,
  `RETURN n.k` with 511 keys, since `n.k` is kept besides.

## j_repeated_order_key

An order key that repeats an earlier one compares only rows the earlier one already found equal,
so it never changes the order: the first occurrence and its direction win, as in SQL. The sort kept
one copy of the key but both directions, so the directions no longer matched the keys. A Debug
server stopped on the assertion that checks them, and a Release server gave the direction of the
repeated key to the key after it.

* `ORDER BY n.k, n.k` and `ORDER BY n.k ASC, n.k DESC` return 0, 1, 2, 5, and
  `ORDER BY n.k DESC, n.k ASC` returns 5, 2, 1, 0, also as an ORDER BY statement over a variable.
* Every `:R` node has the same `c`, so in `ORDER BY n.c, n.c DESC, n.k` the key `n.k` decides,
  ascending: 0, 1, 2, 5. A Release server returned 5, 2, 1, 0, with the descending direction of
  the repeated `n.c` on `n.k`.

## k_wide_distinct

RETURN DISTINCT keeps every row it has seen in an extendible hash whose buckets are pages of 4096
bytes. A bucket keeps whole rows from its start, an 8-byte hash per row, and 9 bytes for its row
count and depth, and a row never spans two buckets, so a row holds at most (4096 - 9 - 8) / 8 = 509
values, one per returned column. A bucket for wider rows holds none: every insert asked for a split,
the split made room for nothing, and the directory doubled until memory ran out (a Release server
took 4.8 GB in two seconds, a Debug one was killed at 28 GB). Such a row is refused with a 400 while
the plan is built, like a sort row wider than a page.

* `RETURN DISTINCT n.k AS c0, 1 AS c1, ..., 508 AS c508` over the 16 pairs of `:R` nodes keeps
  rows of exactly 509 values: each of the four rows comes four times and is kept once.
* One more constant makes rows of 510 values, refused.
