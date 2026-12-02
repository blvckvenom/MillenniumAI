# Neo4j final benchmark results

## Products

- Implementation: Neo4jGPUCachedFS
- Training duration: 8051.39 s
- Validation accuracy: 0.8971085895759789
- Test accuracy: 0.7512027141625465
- Training batches measured: 192
- Batch fetch total: 1852.3553350931033 s
- Model processing total: 19.443312482908368 s
- Topology fetch total: 1273.1597878653556 s
- Feature fetch total: 296.349921383895 s

## papers100M — NoCache memory tuned

- Implementation: Neo4jNoCacheFS
- Training duration: 6629.87 s
- Validation accuracy: 0.26953125
- Test accuracy: 0.18295868816388366
- Training batches: 123
- Seed nodes: 125952
- Batch fetch total: 6575.485900136642 s
- Model processing total: 4.517198985442519 s
- Topology fetch total: 4020.5691748363897 s
- Feature fetch total: 2531.6169448327273 s

## Memory tuning effect

- Before: 8420.68 s
- After: 6629.87 s
- Training-time reduction: 21.27%

## GPU cache on papers100M

- The Products-selected GPU cache could not complete initialization on papers100M.
- Prefill capacity requested: 690,699 nodes.
- Neo4j aborted the global out-degree ranking after reaching the transaction-memory limit (4.6 GiB).
