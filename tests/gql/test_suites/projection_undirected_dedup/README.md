# projection_undirected_dedup

Four `Paper` nodes and five directed `CITES` edges, with one reciprocal pair (1 <-> 2) and one
self-loop (3 -> 3), plus one `KNOWS` edge that exists only so the two-type refusal can be
exercised. An UNDIRECTED projection keeps 5 relationships without `deduplicateUndirected` and 4
with it, and `count(e)` over the deduplicated projection agrees. Query 04 asks the base graph how
many reciprocal pairs it holds (1), so query 01 minus query 04 is what query 02 must report. Each
file under `bad_queries` exercises exactly one precondition of
`NativeProjectionBuilder::validate_undirected_dedup_preconditions_`: orientation not UNDIRECTED,
more than one relationship type, an aggregation other than SINGLE, an `indexSet` other than
GNN_MINIMAL, and relationship properties.
