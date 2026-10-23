# Reproducing the ogbn-papers100M results of the AMW 2026 paper

This guide explains, step by step, how to run again the ogbn-papers100M experiment of the paper *Native Graph Neural
Network Training in MillenniumDB* (AMW 2026). It gives the order of the steps, the commands and the exact text of every
query.

## 1. What is reproduced

The paper trains a GraphSAGE model inside MillenniumDB on ogbn-papers100M, a citation graph between scientific papers
with 111,059,956 nodes and 1,615,685,872 edges. The task is to predict the subject area of each paper among 172
classes.

The work has four stages, each one a query to the server:

1. **Graph projection** (`graph_project`). Copies the graph into an on-disk structure built for fast traversal,
   together with the node features, the labels and the train, validation and test split. It also writes the undirected
   copy of the topology that the GPU sampler reads.
2. **Sampling** (`gnn_offline_sample`). For every batch of 1,024 seed nodes it picks, hop by hop, a fixed number of
   random neighbours, and stores the samples on disk.
3. **Feature store** (`gnn_build_feature_store`). Places the features of the sampled nodes in GPU memory, in RAM or on
   disk, according to how often each node appears in the samples.
4. **Training** (`gnn_train`). Trains the model for 50 epochs and measures the accuracy on the test set.

## 2. Which code to use

Two versions of the code run these queries:

- **The amw2026 release** of this repository, file `MillenniumDB-amw2026.tar.gz`. It is the code the paper measured,
  commit `1ff6b6602bbd48faa1057c222ff68a55b4390ef7`, plus one change: `graph_project` writes the undirected copy of the
  topology by itself (section 7). Use it to repeat the paper's runs as they were made. The archive holds the complete
  source, except internal working notes that take no part in the build.
- **The `main` branch**, which carries later code and the same change to `graph_project`.

The two versions read the list of fanouts in opposite orders. The paper writes `[10,15,20]` in the order of DGL and
DiskGNN, with the hop next to the seeds last. `main` reads that order, so the paper's queries run on it as printed. The
release reads the list from the seeds outwards, so on the release the same configuration is written `[20,15,10]`.
Section 8 gives the sampling call for each version.

## 3. Hardware used

- NVIDIA RTX 5070 Ti GPU with 16 GB of memory.
- 30 GiB of RAM and 20 CPU cores.
- NVMe disk.

The running times depend on the machine.

## 4. Build

For the release:

```bash
tar xzf MillenniumDB-amw2026.tar.gz
cd MillenniumDB-amw2026
```

For `main`, clone this repository and work from its root directory. Then, in either case:

```bash
# Four dependencies are not in the repository and go inside third_party/, as a directory or a link:
#   third_party/boost_1_82   Boost 1.82
#   third_party/libtorch     LibTorch, the C++ distribution of PyTorch
#   third_party/libnpy       libnpy, header-only reader of .npy files
#   third_party/ska_sort     ska_sort, header-only radix sort
cmake -B build/Release -D CMAKE_BUILD_TYPE=Release -D ENABLE_GNN=ON
cmake --build build/Release -j "$(nproc)"
build/Release/bin/mdb help
```

`third_party/DEPENDENCIES.md` gives where to download each of the four and how to place it. `ENABLE_GNN=ON` builds the
graph neural network training. CMake finds CUDA by itself and builds the GPU part. The general setup is in
`docs/MillenniumDB.wiki/Setup.md`.

## 5. Prepare the database

1. **Download the dataset** from the Open Graph Benchmark (ogbn-papers100M, about 50 GB compressed), with
   `python scripts/gnn_datasets/download_ogb.py` or directly from the OGB site.
2. **Convert it to the MillenniumDB format.** The converter reads the OGB archive in chunks, so its memory stays around
   500 MB:

   ```bash
   python scripts/gnn_datasets/stream_convert_ogb.py \
       --raw-dir ogb_data/ogbn_papers100M/raw/ \
       --split-dir ogb_data/ogbn_papers100M/split/time/ \
       --output data/example/gql/ogbn-papers100M/ \
       --dataset-name papers100M \
       --directed
   ```

   It writes the graph as text (`papers100M.gql`), the feature matrix (`papers100M_features.npy`, 128 values per node)
   and the labels.
3. **Import it.** The database must end up with the feature property and with the `label` and `split` properties,
   which carry the official OGB split:

   ```bash
   build/Release/bin/mdb import data/example/gql/ogbn-papers100M/papers100M.gql data/dbs/gql/papers100M \
       --with-tensors data/example/gql/ogbn-papers100M/papers100M_features.npy
   ```

   The import names the feature property `node_features`, whatever the `.npy` file is called, and the queries below
   use that name.

## 6. Start the server and send queries

```bash
build/Release/bin/mdb server data/dbs/gql/papers100M -p 7952 -t 14400
```

`-p` is the port and `-t` the longest time a query may run, in seconds; four hours cover the longest stage. Each query
is sent over HTTP as plain text:

```bash
curl -s --fail-with-body -X POST "http://localhost:7952/gql" \
     -H "Content-Type: text/plain" --data-binary "CALL ... RETURN *"
```

With `--fail-with-body`, a server error makes the command exit with a non-zero code and still prints the message.

## 7. The undirected copy of the topology

The sampler treats the graph as undirected: each paper is linked both to the papers it cites and to the papers that
cite it. It reads those links from `topology_sym.csr`, a file in the projection's directory that holds, for every node,
its outgoing and incoming neighbours merged into one list.

`graph_project` writes that file by itself whenever the call asks for features, labels or splits, as the call of
step 1 does, and its time is part of the `projectMillis` the call reports. No separate query is needed. Two options
change this:

- `buildSymmetricSnapshot: false` skips the file. The first sampling call then writes it before sampling.
- `buildTopologySnapshot: true` also writes `topology_fwd.csr` and `topology_rev.csr`, one file per direction. The
  steps below do not read them; they serve a sampler running on the CPU or following a single direction.

## 8. The queries, in order

Send each query after the previous one has finished. They are laid out over several lines to be readable; line breaks
and indentation do not change a query, so each block can be sent as it is. In the calls, `'Node'` is the node label,
`'CITES'` the edge label and `'node_features'` the name of the feature property the import created.

**Step 1. Graph projection.** Builds the projection `papers100M` with the minimal set of indexes the training reads
(`GNN_MINIMAL`), the features, and the label and split properties.

```sql
CALL graph_project(
    'papers100M',
    'Node',
    'CITES',
    {
        indexSet: 'GNN_MINIMAL',
        includeFeatures: 'node_features',
        labelProperty: 'label',
        splitProperty: 'split'
    }
)
YIELD
    graphName, nodeCount, relationshipCount, projectMillis, featureDim, numClasses,
    topologySnapshotBytes
RETURN *
```

**Step 2. Sampling.** Batches of 1,024 seeds with the official split, the graph treated as undirected, and random seed
42. The sampler runs on the GPU over the file of section 7.

On `main`, the fanouts are written as in the paper:

```sql
CALL gnn_offline_sample(
    'papers100M',
    'cites_sample',
    [10,15,20],
    {
        batchSize: 1024,
        orientation: 'UNDIRECTED',
        usePredefinedSplits: true,
        randomSeed: 42,
        numWorkers: 16
    }
)
YIELD totalBatches, uniqueNodes, sampleContentFp
RETURN *
```

On the release, write `[20,15,10]` in place of `[10,15,20]` and leave the rest as it is. Copying `[10,15,20]` into the
release samples the other configuration: 10 neighbours next to the seeds and 20 at the third hop.

The runs behind the paper also passed `useFourLevelTopologyStore`, `useAdjacencyCache` and `useL3MmapSidecar` set to
`true`, which are their default values, and `l1CacheMb: 512` and `l2CacheMb: 6144`, which only size the topology cache
of the CPU sampler.

**Step 3. Feature store.** Places the features according to the memory it finds (`autoCache`) and prepares every batch
on disk, ready to be read (`bakeBlocks`).

```sql
CALL gnn_build_feature_store(
    'cites_sample',
    'node_features',
    {
        autoCache: true,
        force: true,
        bakeBlocks: true
    }
)
YIELD
    sampleName, featureName, l1Nodes, l2Nodes, l3Nodes, l4Nodes, gpuAvailable, buildTimeMs, slimMb,
    reorderedMb, gpuCacheMb, cpuCacheMb, totalDiskMb, overBudget, addrTablesMb, addrTablesBuiltOk,
    blocksMb, blocksBuiltOk, packedFullMb
RETURN *
```

**Step 4. Training.** GraphSAGE with a hidden layer of 256, 50 epochs, learning rate 0.001, dropout 0.2, seed 42, and
batches prepared ahead of time by 8 threads.

```sql
CALL gnn_train(
    'cites_sample',
    'node_features',
    {
        model: 'graphsage',
        hiddenDim: 256,
        epochs: 50,
        lr: 0.001,
        dropout: 0.2,
        normalize: false,
        patience: 999,
        tolerance: 0,
        randomSeed: 42,
        useAsyncPrefetcher: true,
        prefetchNumWorkers: 8,
        prefetchQueueSize: 6,
        sampleCacheMb: 2048,
        saveOnBestVal: true,
        saveFinal: true,
        exportEmbeddings: false,
        trackTestAtBestVal: true,
        outputDir: 'cites_t50'
    }
)
YIELD
    modelName, ranEpochs, didConverge, bestValAccuracy, testAccuracy, testAccuracyAtBestVal,
    bestValEpoch, trainSeconds, assembleSeconds, forwardSeconds, backwardSeconds, l1HitRatio,
    l2HitRatio, l3Reads, l4Reads, l3BytesDisk, l4BytesDisk, totalBytesDisk, l3ReadAmplification,
    nodesWritten, nodesInferred, inferenceMillis, writeMillis, bestCheckpointPath,
    finalCheckpointPath, resumedFromEpoch, effectivePrefetchWorkers, peakVramMb,
    recommendedL1CacheMb, useAddrTablesEffective, addrTableLoadUs
RETURN *
```

## 9. Reading the results

- `nodeCount` and `relationshipCount` of step 1 give the size of the projection.
- `totalBatches` of step 2 counts the batches of the three splits together. Training reads the train batches,
  validation picks the best epoch and the test batches give the reported accuracy.
- `testAccuracyAtBestVal` of step 4 is the accuracy on the test set at the epoch with the best validation accuracy
  (`bestValAccuracy`). It is the figure the paper reports.
- `projectMillis`, `buildTimeMs` and `trainSeconds` give the time of each stage on the machine used.
