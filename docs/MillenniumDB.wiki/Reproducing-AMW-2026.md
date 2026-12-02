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

The per-run results of every table and figure of the paper are in `results/amw2026/`, described in
`results/README.md`. Only the ogbn-papers100M procedure is given here as runnable queries: the scripts that ran the
baselines (PyG, DGL, DiskGNN, Neo4j GDS) and the runs on the smaller graphs are not included, and the configuration of
each of those runs is in the header and columns of its file.

## 2. Which code to use

The same code runs these queries in two forms:

- **The amw2026 release** of this repository, file `MillenniumDB-amw2026.tar.gz`, published with the `amw2026` tag. Besides
  the four queries of the procedure, it answers the paper's hybrid queries, which combine a search over the embeddings
  written back by training with a graph pattern: a `CALL` composes with the `MATCH` that follows it, `ELEMENT_ID` names a
  node or an edge, and an edge pattern over a projection answers both orientations. `graph_project` writes the
  undirected copy of the topology by itself (section 7). The archive holds the complete source, except editor settings
  that take no part in the build.
- **The `amw2026` tag** of this repository, which holds the same code. The `main` branch has changed since that tag
  and does not.

Both read the list of fanouts in the order of DGL and DiskGNN, as the paper writes it: `[10,15,20]`, with the hop next
to the seeds last. The paper's listings run on either as printed, but they are abbreviated: the measured runs used the
full options of section 8 (for example `prefetchNumWorkers: 8`, `prefetchQueueSize: 6`, `sampleCacheMb: 2048` and
`exportEmbeddings: false` in `gnn_train`) and the server settings of section 6.

**The code the paper measured.** The ogbn-papers100M runs of the paper (sampling, feature store and training) were
made on commit `1ff6b6602bbd48faa1057c222ff68a55b4390ef7`, an earlier state of this code that read the list of fanouts
from the seeds outwards, so those runs wrote it `[20,15,10]`. That commit is not in the history of this repository; its
source is the asset `MillenniumDB-amw2026-measured-1ff6b66.tar.gz` of the `amw2026` release. The queries of section 8
were not tested on it. `results/README.md` says which code made the other parts of the results.

The code of this release has not been measured again on ogbn-papers100M, so its times and accuracy may differ from the
paper's. In particular, `projectMillis` now includes writing `topology_sym.csr` (section 7). In the measured runs that
file was already in the projection, written on 2026-06-25 before the runs began, so neither the projection time nor
the sampling times of Figure 2 include it.

## 3. Hardware used

- NVIDIA RTX 5070 Ti GPU with 16 GB of memory.
- 32 GB of RAM (MemTotal 30.96 GiB) and 20 CPU cores.
- NVMe disk.

The running times depend on the machine.

## 4. Build

For the release:

```bash
tar xzf MillenniumDB-amw2026.tar.gz
cd MillenniumDB-amw2026
```

For the tag, clone this repository, run `git checkout amw2026` and work from its root directory. Then, in either case:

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

Place Boost as `docs/MillenniumDB.wiki/Setup.md` describes, with the headers under
`third_party/boost_1_82/include/boost` (option 1 of the `third_party/DEPENDENCIES.md` shipped in the release archive
leaves them one level too high). libnpy and ska_sort go where `third_party/DEPENDENCIES.md` says. The paper's runs used
Boost 1.82, LibTorch 2.7.0 built for CUDA 12.8 (`2.7.0+cu128`) and the CUDA 12.8 toolkit; the `2.5.1+cu124` that the
archive's `third_party/DEPENDENCIES.md` names as tested is older. `ENABLE_GNN=ON` builds the graph neural network
training. CMake finds CUDA by itself and builds the GPU part. The general setup is in `docs/MillenniumDB.wiki/Setup.md`.

## 5. Prepare the database

1. **Download the dataset** from the Open Graph Benchmark (ogbn-papers100M, about 50 GB compressed). The script needs
   only wget and unzip and leaves the dataset in `ogb_data/ogbn_papers100M/`:

   ```bash
   scripts/download-dataset.sh papers100M
   ```

   `scripts/gnn_datasets/download_ogb.py` is not suited to this graph: it needs the `ogb` package and loads the whole
   dataset into memory.
2. **Convert it to the MillenniumDB format.** The converter needs numpy, installed here in a virtual environment
   (package `python3-venv`; Ubuntu 24.04 refuses `pip install` outside one). It reads the OGB archive in chunks, so
   its memory stays around 500 MB:

   ```bash
   python3 -m venv .venv && . .venv/bin/activate
   pip install -r scripts/gnn_datasets/requirements.txt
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
MDB_GNN_FREEZE_NODE_COUNTS=1 build/Release/bin/mdb server data/dbs/gql/papers100M -p 7952 -t 14400 \
    --browser false --versioned-buffer 3GB
```

These are the settings of the paper's runs. `-p` is the port and `-t` the longest time a query may run, in seconds;
four hours cover the longest stage. `--versioned-buffer 3GB` sets the versioned page buffer to 3 GB. Without it the
server takes the size that the import wrote to the database's `db.config` (16 GB on the paper's machine); the
built-in default of 1 GB applies only when `db.config` sets none. `--browser false` leaves out the web interface. `MDB_GNN_FREEZE_NODE_COUNTS=1` keeps the sampler from rewriting the
per-node visit counts of the projection (`node_counts.bin`) once that file exists, so that one sample does not change
the next. Each query is sent over HTTP as plain text:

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

Figure 1 of the paper shows the measured code, in which the symmetric file was built by sampling and the projection
also carried the per-direction files. In this code `graph_project` writes `topology_sym.csr`, and `topology_fwd.csr`
and `topology_rev.csr` are written only with `buildTopologySnapshot: true`.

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

The fanouts are written as in the paper:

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
