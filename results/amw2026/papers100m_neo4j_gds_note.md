# Neo4j GDS on ogbn-papers100M

This is the record of the Neo4j GDS attempt on ogbn-papers100M behind the rows of `papers100m_baselines.tsv` and the
statement of Section "Scale" of the VLDB 2027 submission. It was measured by hand on 2026-07-26, on the same desktop
as every other run (30 GiB of RAM available), before the measurement harness that keeps the logs of each run existed,
so its Neo4j logs were not kept. The text below is the note written that day, unchanged except for the name of the
machine.

---

Heap raised to 24g (from the 21g used for the small-dataset runs) so a failure cannot be blamed on an ungenerous
configuration. Neo4j 2026.06.0, GDS 2026.06.0.

| Stage | Result |
|---|---|
| `neo4j-admin database import full` | **SUCCEEDS**: 111,059,956 nodes, 1,615,685,872 relationships, 222,119,912 properties, 14m55s, **peak 2.697 GiB** (off-heap, disk-based) |
| `gds.graph.project` topology only (UNDIRECTED) | **SUCCEEDS**: 3,231,371,744 relationships, 279,760 ms |
| `gds.graph.project` with `properties:['feat']` | **FAILS**: `java.lang.OutOfMemoryError: Java heap space` after 56 s |

GDS's own memory estimate, for the same two projections:
- topology only: [10758 MiB ... 17 GiB]
- with the `feat` property: [11606 MiB ... 18 GiB]

The delta is 848 MiB, and 111,059,956 x 8 B = 847 MiB, so the estimator counts `feat` as ONE double per node rather
than a 128-element array. It underestimates the feature payload by 128x. Both estimates fit the 24 GiB heap, so the
projection failed AGAINST Neo4j's own capacity planning.

Conclusion for the paper: Neo4j GDS stores ogbn-papers100M without difficulty. What it cannot do is build the in-heap
projection that GraphSAGE needs. This is a measured result on the real dataset, superseding the earlier arithmetic
bound and the synthetic gds.graph.generate probe.
