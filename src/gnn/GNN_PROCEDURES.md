# GNN Procedure Reference

All procedures require `ENABLE_GNN=ON` at build time. Procedure names use
underscores in GQL queries: `CALL gnn_hnsw_create(...)`, not `gnn.hnsw.create`.

YIELD column names are **camelCase** (e.g., `indexName`, `nodeCount`).

---

## HNSW Index Procedures

### gnn_hnsw_create

Create an HNSW index over a registered FeatureMatrix.

```gql
CALL gnn_hnsw_create('index_name', 'tensor_key', {metric: 'cosine', M: 16, efConstruction: 200})
YIELD indexName, dimension, nodeCount, buildTimeMs
RETURN indexName, dimension, nodeCount, buildTimeMs
```

**Parameters:**
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| indexName | STRING | yes | — | Filesystem-safe name for the index |
| tensorKey | STRING | yes | — | Registered feature name (e.g., `'node_features'`) |
| options | MAP | no | `{}` | See below |

**Options:** `metric` ('cosine'|'euclidean'|'manhattan', default 'cosine'),
`M` (1-256, default 16), `efConstruction` (positive, default 200),
`threads` (1-cores, default all).

**YIELD columns:** `indexName` (STRING), `dimension` (INT), `nodeCount` (INT), `buildTimeMs` (INT)

---

### gnn_hnsw_find_similar

Query k nearest neighbors from an HNSW index.

```gql
CALL gnn_hnsw_find_similar('index_name', 42, 10, 100)
YIELD similar_node, distance
RETURN similar_node, distance
```

**Parameters:** indexName (STRING), nodeId (INT, 0-based), k (INT), ef (INT, should be >= k).

**YIELD columns:** `similar_node` (NODE), `distance` (FLOAT). Returns k rows sorted by distance ascending.

---

### gnn_hnsw_info

```gql
CALL gnn_hnsw_info('index_name')
YIELD indexName, dimension, nodeCount, metric
RETURN *
```

---

### gnn_hnsw_list

```gql
CALL gnn_hnsw_list()
YIELD indexName, dimension, nodeCount, metric
RETURN *
```

---

### gnn_hnsw_drop

```gql
CALL gnn_hnsw_drop('index_name')
YIELD success
RETURN success
```

---

## Sampling Procedures

### gnn_offline_sample

Pre-compute mini-batches via k-hop neighborhood sampling on a projection.

```gql
CALL gnn_offline_sample('projection_name', 'sample_name', [15, 10], {
    batchSize: 1024, trainRatio: 0.7, validationRatio: 0.15,
    testRatio: 0.15, randomSeed: 42, orientation: 'REVERSE'
})
YIELD sampleName, projectionName, totalBatches, trainBatches,
      validationBatches, testBatches, uniqueNodes, computeMillis
RETURN *
```

**Parameters:**
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| projectionName | STRING | yes | — | Source graph projection |
| sampleName | STRING | yes | — | Name for the sample set |
| fanouts | LIST\<INT\> | yes | — | Neighbors per layer, e.g. `[15, 10]` for 2-hop |
| options | MAP | no | `{}` | See below |

**Options:** `batchSize` (default 1024), `trainRatio` (default 0.7),
`validationRatio` (default 0.15), `testRatio` (default 0.15),
`randomSeed` (default 42), `orientation` ('NATURAL'|'REVERSE'|'UNDIRECTED', default 'REVERSE'),
`usePredefinedSplits` (BOOL, default false).

Ratios must sum to 1.0 (tolerance ±0.001). When `usePredefinedSplits` is true,
`trainRatio`/`validationRatio`/`testRatio` are ignored and splits are read from the
`splits.bin` file produced by `graph_project` when `splitProperty` is configured.

**YIELD columns:** `sampleName`, `projectionName`, `totalBatches`, `trainBatches`,
`validationBatches`, `testBatches`, `uniqueNodes`, `computeMillis` (all STRING/INT).

---

### gnn_sample_info

```gql
CALL gnn_sample_info('sample_name')
YIELD sampleName, projectionName, totalBatches, trainBatches,
      validationBatches, testBatches, uniqueNodes, totalEdges,
      batchSize, numLayers, fanouts, randomSeed
RETURN *
```

`fanouts` is returned as a comma-separated string (e.g., `"15,10"`).

---

### gnn_sample_list

```gql
CALL gnn_sample_list()
YIELD sampleName, projectionName, totalBatches, uniqueNodes
RETURN *
```

---

### gnn_sample_drop

```gql
CALL gnn_sample_drop('sample_name')
YIELD success, message
RETURN success, message
```

---

### gnn_materialize_batches

Materialize packed feature batches from offline sampling output (L3 MinHash
reordering + L4 packed batch files). Bridges sampling → training.

```gql
CALL gnn_materialize_batches('sample_name', 'node_features', {
    reorder: 1, strategy: 'SEGMENTED', numHashes: 2, segmentSize: 100, force: 0
})
YIELD sampleName, featureName, totalBatches, reordered,
      reorderTimeMs, packTimeMs, totalTimeMs, packedDir
RETURN *
```

**Parameters:** sampleName (STRING), featureName (STRING), options (MAP optional).

**Options:** `reorder` (0/1, default 1), `strategy` ('SEGMENTED'|'MULTIPASS_BOUNDED'),
`numHashes` (INT, default 2), `segmentSize` (INT, default 100), `force` (0/1, default 0).

**Outputs on disk:**
- `gnn_features/<name>_reordered.fmat` — L3 reordered FeatureMatrix (if reorder=1)
- `gnn_features/<name>_reordered.rmap` — L3 reordered RowMapping (if reorder=1)
- `samples/<sampleName>/packed/batch_NNNNNN.bin` — L4 per-batch packed files

---

### gnn_build_feature_store

Build a four-level hierarchical feature store (DiskGNN-faithful). Classifies nodes
by access frequency into L1 (GPU), L2 (CPU), L3 (shared), and L4 (unique) tiers,
then writes cache files and slim packed batches.

```gql
CALL gnn_build_feature_store('sample_name', 'node_features', {
    gpu_budget_mb: 0, cpu_budget_mb: 100, reorder: 1, force: 0
})
YIELD sampleName, featureName, l1Nodes, l2Nodes, l3Nodes, l4Nodes,
      gpuAvailable, buildTimeMs
RETURN *
```

**Parameters:**
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| sampleName | STRING | yes | — | Existing sample set name |
| featureName | STRING | yes | — | Registered feature name |
| options | MAP | no | `{}` | See below |

**Options:**
| Option | Type | Default | Description |
|--------|------|---------|-------------|
| gpu_budget_mb | INT | 2048 | GPU memory budget in MB (0 = skip L1) |
| cpu_budget_mb | INT | 4096 | CPU memory budget in MB |
| reorder | BOOL | 1 | Use MinHash reordering for L3 |
| force | BOOL | 0 | Overwrite existing feature store files |
| strategy | STRING | 'SEGMENTED' | MinHash strategy ('SEGMENTED' or 'MULTIPASS_BOUNDED') |
| numHashes | INT | 64 | Hash functions for MinHash |
| segmentSize | INT | 50 | Batches per segment (SEGMENTED strategy) |

**YIELD columns:**
| Column | Type | Description |
|--------|------|-------------|
| sampleName | STRING | Echo of input sample name |
| featureName | STRING | Echo of input feature name |
| l1Nodes | INT | Nodes in GPU cache (L1) |
| l2Nodes | INT | Nodes in CPU cache (L2) |
| l3Nodes | INT | Shared nodes (L3, freq > 1) |
| l4Nodes | INT | Unique nodes (L4, freq == 1) |
| gpuAvailable | BOOL | Whether CUDA was available |
| buildTimeMs | INT | Total build time in milliseconds |

**Outputs on disk:**
- `gnn_features/<name>_gpu_cache.bin` — L1 GPU cache (GNNC format)
- `gnn_features/<name>_cpu_cache.bin` — L2 CPU cache (GNNC format)
- `gnn_features/<name>_store.meta` — Store metadata (GFLS format)
- `gnn_features/<name>_reordered.fmat` — L3 reordered FeatureMatrix (if reorder=1)
- `gnn_features/<name>_reordered.rmap` — L3 reordered RowMapping (if reorder=1)
- `samples/<sampleName>/packed_slim/batch_NNNNNN.bin` — L4 slim packed batches (GNNB v2)

---

## Training Procedures

### gnn_train

Train a GraphSAGE model on a pre-computed sample set. Requires a projection
created with `includeFeatures`, `labelProperty`, and/or `splitProperty`.

```gql
CALL gnn_train('sample_name', 'node_features', {
    model: 'graphsage', hiddenDim: 256, dropout: 0.5,
    epochs: 50, lr: 0.01, patience: 5, tolerance: 0.0001,
    normalize: false, randomSeed: 42,
    outputDir: 'experiment_1', exportEmbeddings: true
})
YIELD modelName, ranEpochs, didConverge, bestValAccuracy, testAccuracy, trainSeconds
RETURN *
```

**Parameters:**
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| sampleName | STRING | yes | — | Existing sample set (from `gnn_offline_sample`) |
| featureName | STRING | yes | — | Registered feature name (from `--with-tensors`) |
| options | MAP | no | `{}` | See below |

**Options:**
| Key | Type | Default | Description |
|-----|------|---------|-------------|
| model | STRING | 'graphsage' | Model type (only 'graphsage' currently) |
| hiddenDim | INT | 256 | Hidden layer dimension |
| dropout | FLOAT | 0.5 | Dropout rate (training only) |
| epochs | INT | 50 | Maximum training epochs |
| lr | FLOAT | 0.01 | Learning rate (Adam optimizer) |
| weightDecay | FLOAT | 0.0 | L2 regularization |
| patience | INT | 5 | Epochs without improvement before early stopping |
| tolerance | FLOAT | 0.0001 | Loss convergence threshold |
| normalize | BOOL | false | L2-normalize layer outputs |
| randomSeed | INT | -1 | Seed for reproducibility (-1 = non-deterministic) |
| outputDir | STRING | 'default' | Subdirectory name for outputs |
| exportEmbeddings | BOOL | true | Generate embeddings.npy after training |

**YIELD columns:**
| Column | Type | Description |
|--------|------|-------------|
| modelName | STRING | Model identifier |
| ranEpochs | INT | Number of epochs executed |
| didConverge | BOOL | Whether training converged or was early-stopped |
| bestValAccuracy | FLOAT | Best validation accuracy observed |
| testAccuracy | FLOAT | Test set accuracy (-1 if no labels) |
| trainSeconds | FLOAT | Total training time in seconds |

**Outputs on disk:**
- `projections/{proj}/gnn_output/{outputDir}/model.pt` — Serialized model checkpoint
- `projections/{proj}/gnn_output/{outputDir}/embeddings.npy` — [N, hidden_dim] float32
- `projections/{proj}/gnn_output/{outputDir}/training_log.json` — Training metrics and config

Requires `ENABLE_GNN=ON` at build time and LibTorch.

---

### gnn_embed

Compute the embedding of every node of a projection from a saved checkpoint, one layer at
a time, export them and/or write them back as a node property. Each layer scans the edge
B+Trees once in ObjectId order, draws each node's neighbours with the same keyed draw as
`gnn_predict`'s `extraNodes`, and writes the layer to a scratch file, so each node is computed
once per layer and host memory holds only chunks. The final layer streams to its outputs node
by node: nothing per node is kept in memory, with or without the write-back.

```gql
CALL gnn_embed('sample_name', 'node_features', 'best_model', {
    seed: 42, threads: 8, batchSize: 2048, outputDir: 'all_nodes',
    scratchDir: '/data/nvme/scratch', scratchPrecision: 'float32',
    writeProperty: 'embedding'
})
YIELD nodesEmbedded, nodesWritten, embeddingDim, exportDir, totalMillis, propertyMillis, peakScratchBytes
RETURN *
```

**Parameters:** the arguments of `gnn_predict`. The sample supplies the projection, the
default fanouts and the base of a relative checkpoint path; its batches and feature store are
not read.

**Options:**
| Key | Type | Default | Description |
|-----|------|---------|-------------|
| fanouts | LIST<INT> | the sample's | Neighbours per hop, in DGL order like `gnn_offline_sample`; -1 takes a whole neighbourhood |
| fanoutsNearestFirst | BOOL | false | Read `fanouts` in hop order (first element = hop next to the node) |
| seed | INT | 42 | Seed of the neighbour draws; the same seed gives the same embeddings |
| threads | INT | 8 | Workers that gather rows and average neighbours |
| batchSize | INT | 2048 | Nodes per chunk |
| outputDir | STRING | 'default' | Export directory under `gnn_output/` |
| export | BOOL | true | Write the export; `false` is accepted only with `writeProperty` |
| writeProperty | STRING | none | Write every node's embedding as a tensor value of this node property of the projection, the records `gnn_predict`'s `writeProperty` writes |
| scratchDir | STRING | `{outputDir}/scratch` | Absolute path for the intermediate layers; keep it on NVMe |
| scratchPrecision | STRING | 'float32' | 'float16' halves the scratch; the export stays float32 |

**YIELD columns:** `checkpointPath`, `nodesEmbedded`, `nodesWritten`, `embeddingDim`,
`numLayers`, `exportDir`, `totalMillis`, `scanMillis`, `gatherMillis`, `computeMillis`,
`writeMillis`, `propertyMillis`, `peakScratchBytes`. `nodesWritten` is the number of nodes
whose embedding reached the property (0 without `writeProperty`); it is reported only after
both property indexes pass their structural check, as in `gnn_predict`. `writeMillis` covers
the scratch rows and every output; `propertyMillis` is the part spent on the property records
alone. `exportDir` is empty with `export: false`.

**Outputs on disk**, one row per node in ascending ObjectId order:
- `projections/{proj}/gnn_output/{outputDir}/node_ids.npy` — [N] uint64 ObjectId values
- `projections/{proj}/gnn_output/{outputDir}/node_embeddings.npy` — [N, hidden_dim] float32

The scratch holds at most two intermediate layers of [N, hidden_dim] at once, and is removed
when the call ends.

**Write-back (`writeProperty`).** Each embedding is stored as a float tensor in the
database's tensor store (`tensors.dat`) and bound to its node by one record in each property
index of the projection, `node_key_value` and `key_value_node`, inserted one node at a time
in ascending ObjectId order while the last layer is computed. The property then reads like
any other: `USE proj MATCH (n) RETURN n.embedding`, `cosineDistance(a.embedding, b.embedding)`,
and `gnn_hnsw_create_property('idx', 'embedding', {projection: 'proj'})` indexes it. A node's
earlier values under the property are removed before the new record goes in, so running the
call again leaves one record per node, and `gnn_predict` with the same `writeProperty` keeps
working on the projection afterwards. The tensor store is append-only but deduplicates
identical bytes: a rerun that produces the same vectors (same checkpoint, fanouts, `seed` and
`batchSize`) stores nothing new, while one that produces other vectors leaves the previous
copies as dead space in `tensors.dat`, which nothing compacts. Each embedding costs its
`hidden_dim * 4` bytes plus a 2-byte size prefix in the store (1,026 B at width 256) and two
24-byte index records. The export and the write-back come from one inference run; with
`export: false` only the property is written.

---

## graph_project GNN Extension

The standard `graph_project` procedure (see `GQL-Projections.md`) accepts optional GNN
configuration fields in its 4th parameter map. When set, the projection directory will
contain additional binary files consumed by `gnn_offline_sample` and `gnn_train`.

**GNN Configuration (optional, in the 4th parameter map):**
| Key | Type | Default | Description |
|-----|------|---------|-------------|
| includeFeatures | STRING | '' | Name of registered FeatureMatrix to associate |
| labelProperty | STRING | '' | Node property containing classification labels |
| splitProperty | STRING | '' | Node property containing train/val/test splits |

**Additional YIELD columns when GNN fields are set:**
| Column | Type | Description |
|--------|------|-------------|
| featureDim | INT | Feature dimension (0 if not set) |
| numClasses | INT | Number of unique classes found (0 if not set) |

**Outputs on disk (in the projection directory):**
- `gnn_meta.bin` — GNN metadata (feature name, label/split property names, featureDim, numClasses)
- `labels.bin` — Per-node label array (present when `labelProperty` is set)
- `splits.bin` — Per-node split assignment (present when `splitProperty` is set); consumed
  by `gnn_offline_sample` when `usePredefinedSplits: true`

---

## Binary File Formats

### FeatureMatrix (.fmat)
`[Header: 64B][Data: N×D×dtype_size]`
Header: magic=0x474E4E46 ("GNNF"), version=1, num_rows(u64), num_cols(u64), dtype(u8), reserved(39B).

### RowMapping (.rmap)
`[Header: 16B][Data: N×8B]`
Header: magic=0x524D4150 ("RMAP"), version=1, count(u64).

### SampleCatalog (catalog.dat in samples/)
Magic=0x534E4E47 ("GNNS"), version=2. See `src/gnn/sampling/sample_catalog.h` for full offset table.

### Batch Index (batches.idx)
`[Header: 16B][Entries: N×16B]`
Header: magic=0x58444E49 ("INDX"), version=1, count(u64). Each entry: offset(u64), size(u64).

### Frequency (frequency.dat)
`[Header: 16B][Entries: N×16B]`
Header: magic=0x51455246 ("FREQ"), version=1, count(u64). Each entry: node_oid(u64), count(u64).

### Batch Data (batches.dat)
`[Header: 8B][GraphSample blobs...]`
Header: magic=0x48435442 ("BTCH"), version=1. Each blob: magic=0x4D534E47 ("GNSM"), version=2.
See `src/gnn/sampling/graph_sample.cc` for GraphSample serialization layout.

### PackedBatchStore (.bin per batch) — GNNB v1
`[Header: 32B][Data: N×D×dtype_size]`
Header: magic=0x474E4E42 ("GNNB"), version=1, num_nodes(u64), feature_dim(u64), dtype(u8), reserved(7B).

### PackedBatchStore v2 (.bin per batch) — GNNB v2
`[Header: 32B][ObjectId table: N×8B][Data: N×D×dtype_size]`
Same header as v1 but version=2. ObjectId table between header and data enables
node identification without external index. Used by `packed_slim` files from
`gnn_build_feature_store`. v1 files remain readable (v1 has no OID table).

### Cache File (.bin) — GNNC Format
Used for gpu_cache.bin and cpu_cache.bin.
```
Offset  Size       Field
0       4B         magic: 0x474E4E43 ("GNNC")
4       4B         version: uint32 = 1
8       8B         num_nodes: uint64
16      8B         feature_dim: uint64
24      1B         dtype: uint8
25      7B         reserved
32      N×8B       ObjectId table
32+N×8  N×D×dtype  Feature rows (contiguous)
```

### Store Metadata — GFLS Format
Written by `gnn_build_feature_store`, read by FourLevelStore runtime constructor.
```
Offset  Size   Field
0       4B     magic: 0x47464C53 ("GFLS")
4       4B     version: uint32 = 1
8       8B     l1_count: uint64
16      8B     l2_count: uint64
24      8B     l3_count: uint64
32      8B     l4_count: uint64
40      8B     feature_dim: uint64
48      1B     dtype: uint8
49      1B     gpu_available: uint8
50      6B     reserved
56      256B   packed_slim_dir (null-terminated path)
```
Total: 312 bytes.
