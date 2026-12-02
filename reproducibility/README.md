# Reproducing the experiments of MillenniumAI (VLDB 2027)

This folder explains how to check the results of the VLDB 2027 submission *MillenniumAI* at four levels, from
reading the measured numbers to running the paper's experiments again. Each level needs more time and hardware than
the one before it. The values to compare against are in [`results/`](../results/): this guide gives the procedure,
the results folder gives the numbers.

| Level | What it checks | Needs | Time |
|---|---|---|---|
| 1. Read the results | how every number of the paper follows from the runs | Python 3 | minutes |
| 2. Smoke test | that the build trains a model end to end | the build, Python 3 with numpy and requests | minutes |
| 3. One first run on ogbn-papers100M | the cost breakdown and the accuracy of the final system | the hardware below | about 1.5 h after the import |
| 4. The experiments of the paper | each table and figure | the hardware below, the baselines | days |

The ogbn-papers100M procedure of the workshop paper (AMW 2026), on which this one builds, is in
[`docs/MillenniumDB.wiki/Reproducing-AMW-2026.md`](../docs/MillenniumDB.wiki/Reproducing-AMW-2026.md). Its results
are in [`results/amw2026/`](../results/amw2026/).

## Code

Every run of the submission used one binary, built in Release mode with `-D ENABLE_GNN=ON` from commit
`2a26fe42311802fc275a4edc9b8f2f4c65c44efa` of the development history of this code. The source of that commit that
builds and runs it is published as `MillenniumAI-vldb2027-src.tar.gz`, an asset of the release
[`vldb2027`](https://github.com/blvckvenom/MillenniumAI/releases/tag/vldb2027), with this SHA-256 (also in the
release's `SHA256SUMS`):

```
02a1c8fc796c34e698a298db3484617e6f7233c7493fb494ceef1d4366caa561  MillenniumAI-vldb2027-src.tar.gz
```

The archive holds `src/`, `tests/`, `CMakeLists.txt`, `LICENSE`, `README.md`, `Contributors.md`, `third_party/`
without the four downloaded dependencies, the wiki `docs/MillenniumDB.wiki/`, the files of `scripts/` that `main`
also has, and the four helpers those scripts load (`scripts/lib/mdb_bin.sh`, `scripts/lib/servidores_mdb.sh`,
`scripts/check_mdb_home.sh` and `scripts/check_process_match.sh`). Each file is byte for byte as in that commit
except two headers, `src/graph_models/gql/projection/native_projection_builder.h` and `native_scanner.h`, which
differ only in a corrected comment. The command `zcat MillenniumAI-vldb2027-src.tar.gz | git get-tar-commit-id`
prints the commit. Within those folders, the release notes list the ten documentation and helper files of that
commit that the archive leaves out; none takes part in the build. The rest of the commit is not in the archive
either: the web interface of the server (`browser/`), the example data and empty database folders (`data/`), the
packaging and editor files, and the development notes and measurement scripts of that history.

The tag [`vldb2027`](https://github.com/blvckvenom/MillenniumAI/tree/vldb2027) points to a commit of `main` that
holds this guide, [`results/`](../results/) and the same code: its `src/`, `tests/`, `CMakeLists.txt`, `LICENSE` and
ANTLR runtime are byte for byte those of the archive, except three test READMEs that keep the version `main` already
published, and its `scripts/` hold the measured version of every script `main` already had plus the two helpers of
`scripts/lib/`. The tag also holds what the archive leaves out (`browser/`, `data/`, the packaging files) and the
versions of `README.md`, `third_party/DEPENDENCIES.md` and some wiki pages that `main` corrected. Building a clone of
the tag or the archive gives the same code.

`main` has changed since the tag. The commits from `809b76f43d8f180d7260a3bdf13af16769b5d075` to
`a7de6e9acbd5023a9b6f77569e05703761bfa54d` added `gnn_embed`, the procedure that computes the embedding of every node
one layer at a time. It takes part in no measured run, and a binary built from `main` at or after the first of those
commits is not the measured binary: its `src/` and `CMakeLists.txt` differ from the tag's. To build the measured
code, use the tag or the archive, not `main`.

That change does not alter any result reported here. Besides the new procedure, it only reorganizes the code that
writes embeddings as a property, exposes one layer of the model, rewrites the row lookup of the feature mapping
without changing the rows it returns, and relaxes the B+tree consistency check, which no query runs. On Cora, a
binary built from `main` writes byte-identical embeddings with `gnn_train` and `gnn_predict` and gives the same
accuracy in `scripts/cora_fastloop.sh` (0.8648649) as the measured binary. To compute the embedding of every node,
build `main` and follow the `gnn_embed` section of
[Creating and running a GNN database](../docs/MillenniumDB.wiki/Creating-and-running-a-GNN-database.md).

The SHA-256 of the binary is the `binary_sha256` column of
[`results/vldb2027/first_run.tsv`](../results/vldb2027/first_run.tsv). A binary built from the same tree with the
same toolchain does not reproduce that hash byte for byte, since the build uses `-march=native`; it runs the same
code.

**Build it** from the root of the unpacked archive. The system packages, on Ubuntu 24.04:

```bash
sudo apt install git g++ cmake libssl-dev libncurses-dev less python3 python3-venv libicu-dev \
    libtbb-dev liburing-dev liblz4-dev
```

TBB, liburing and LZ4 are optional for CMake, but without them the build sorts sequentially, reads through `preadv`
instead of `io_uring` and does not compress the spill files of the projection: install them to build the code that
was measured. Four dependencies are not in the archive and go inside `third_party/`:

```bash
# Boost 1.82, with its headers under third_party/boost_1_82/include, as docs/MillenniumDB.wiki/Setup.md does
# (the Boost step of third_party/DEPENDENCIES.md leaves them where CMake does not look)
wget https://archives.boost.io/release/1.82.0/source/boost_1_82_0.tar.gz
tar -xf boost_1_82_0.tar.gz
mkdir -p third_party/boost_1_82/include
mv boost_1_82_0/boost third_party/boost_1_82/include
# LibTorch 2.7.0 for CUDA 12.8 (third_party/DEPENDENCIES.md names an older version); unpacks as third_party/libtorch
wget https://download.pytorch.org/libtorch/cu128/libtorch-cxx11-abi-shared-with-deps-2.7.0%2Bcu128.zip
unzip libtorch-cxx11-abi-shared-with-deps-2.7.0+cu128.zip -d third_party
# libnpy and ska_sort, one header each
mkdir -p third_party/libnpy third_party/ska_sort
wget -O third_party/libnpy/npy.hpp https://raw.githubusercontent.com/llohse/libnpy/master/include/npy.hpp
wget -O third_party/ska_sort/ska_sort.hpp https://raw.githubusercontent.com/skarupke/ska_sort/master/ska_sort.hpp

cmake -B build/Release -D CMAKE_BUILD_TYPE=Release -D ENABLE_GNN=ON
cmake --build build/Release -j "$(nproc)"
```

The two headers come from the `master` branch of their repositories, so a later download may differ from the files
of the paper's runs, which had these SHA-256:

```
fd05f4c2b9edcf6c42048034850144138062b81129de3ea3270dd7928db63109  third_party/libnpy/npy.hpp
440456435f9052998bd48fbc501870ce3975bcff400b906783768694f37264ca  third_party/ska_sort/ska_sort.hpp
```

The toolchain of the paper's runs:

| Component | Version |
|---|---|
| Operating system | Ubuntu 24.04, Linux kernel 7.0.0 |
| Compiler | g++ 13.3.0 |
| CMake | 3.28 |
| CUDA | 12.8 (nvcc 12.8.61), NVIDIA driver 580.173.02 |
| LibTorch | 2.7.0 for CUDA 12.8 |
| Boost | 1.82 |
| Optional libraries the build found | TBB 2021.11, liburing 2.5, LZ4 1.9.4, ICU 74 |

## Hardware

The paper's runs used one desktop: a 20-core Intel Core Ultra 7 265, 32 GB of RAM (MemTotal 30.96 GiB), an
NVIDIA RTX 5070 Ti with 16 GB of memory and NVMe drives. The running times depend on the machine. The memory
figures depend mostly on the dataset; the limits of each run are in the `memory_max` and `swap_max` columns of its
file in [`results/vldb2027/`](../results/vldb2027/).

Level 3 repeats the measured run only on a GPU with about 14.6 GB of free memory: the sampler copies the 13.8 GB
undirected topology of ogbn-papers100M into GPU memory when it fits with a margin of 768 MiB (`samplingPlanReason`
of the sampling call). Otherwise the GPU sampler reads the topology from pinned host memory, which on this machine
took 14,223 s against 1,044 s for the CPU sampler with 16 workers. With a smaller GPU the CPU sampler is the faster
choice: the CPU runs of [`results/vldb2027/topology_tiering_runs.tsv`](../results/vldb2027/topology_tiering_runs.tsv)
forced it with `MDB_GNN_SAMPLING_BACKEND=cpu` in the environment of the server and the options of their
`call_options` column.

Disk space for ogbn-papers100M, as measured on that machine, in decimal gigabytes:

| What | Size |
|---|---|
| OGB download, unpacked (`raw/`, `split/` and `mapping/`) | 60 GB |
| Converted files, the input of the import | about 100 GB |
| Imported database (graph, features, labels, splits) | about 110 GB |
| Undirected topology written by `graph_project` | 13.8 GB |
| Feature store (`totalDiskMb` of `gnn_build_feature_store`, which counts in MiB) | 118 GB |
| Free space one first run took on the drive of the database, at its peak | 285 GB |
| Written to disk during one first run, temporary files included | 382 GB |

Keep the database and the files the procedures write on an NVMe drive.

## Level 1. Read the results

[`results/README.md`](../results/README.md) lists every file and the table or figure it backs.
`results/summarize.py` recomputes the means and spreads the paper prints. For example, the cost breakdown and the
accuracy of the final system come from one row:

```bash
python3 results/summarize.py results/vldb2027/first_run.tsv \
    preparation_wall_s training_wall_s first_run_wall_s test_acc_at_best_val
```

and the projection arms of one ablation campaign from the runs of its block, next to the bases of the same campaign:

```bash
python3 results/summarize.py results/vldb2027/ablation_runs.tsv value_s \
    --where block=P --where stage=P --where campaign=2026-11-19-reablacion-d --by switches
```

The filters keep one stage of one campaign: block P also holds rows of stage C, whose metric is the time of other
calls, and each campaign has its own bases. The arm `MDB_PROJECTION_SYMMETRIC_SLICE=0`
shortens the projection because it leaves the undirected topology to two later calls (arm P29 of
[`results/vldb2027/ablation.tsv`](../results/vldb2027/ablation.tsv)). `ablation.tsv` gives each ratio with its
interval.

## Level 2. Smoke test on Cora

Levels 2 and 3 run from the root of the build, either a clone of the tag `vldb2027` or the unpacked archive. Level 3
also reads the files of this repository's `reproducibility/` folder through relative paths; the archive does not hold
that folder, so when building the archive copy it there first, for example with
`cp -r <clone of the tag vldb2027>/reproducibility .`. The Python packages go in a
virtual environment, since Ubuntu 24.04 refuses `pip install` outside one; level 3 uses the same environment.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install numpy requests
python3 scripts/download_gnn_datasets.py --dataset cora   # writes data/example/gql/cora/
OMP_NUM_THREADS=20 MKL_NUM_THREADS=20 scripts/cora_fastloop.sh
```

The script imports Cora into a temporary database under `/tmp`, starts a server on port 7878, runs the projection,
sampling, feature store and training, trains a second time with the same seed, and exits with status 0 when the
test accuracy is above 0.70 and the two trainings agree. It takes the binary from `MDB_BIN`, or from
`build/Release/bin/mdb` when that variable is not set. It trains on the CPU, and the model depends on the number of
LibTorch threads: with the 20 threads above, a build of the archive on the paper's machine printed
`testAccuracy run1=0.8648649 run2=0.8648649`.

The download of Cora can stop with a certificate error: the server that hosts it, linqs-data.soe.ucsc.edu, does not
send its intermediate certificate, and both `requests` and `curl` reject the connection. In that case download
https://linqs-data.soe.ucsc.edu/public/lbc/cora.tgz with a browser, check that its MD5 is
`2fc040bee8ce3d920e4204effd1e9214` (the value the script checks), unpack it with
`mkdir -p data/example/gql/.cache/cora && tar xzf cora.tgz -C data/example/gql/.cache/cora`, so that
`data/example/gql/.cache/cora/cora/cora.content` exists, and run the download command again: the script converts
that copy instead of downloading.

## Level 3. One first run on ogbn-papers100M

A first run is the four procedures of the pipeline sent in order to one server, on the imported graph plus the
GPU memory calibration that an earlier training left in the database (see below). It produces the row of
[`results/vldb2027/first_run.tsv`](../results/vldb2027/first_run.tsv): the preparation time (projection, sampling
and feature store), the training time and the accuracy.

**Prepare the database** as section 5 of the AMW 2026 guide explains, with these commands. The download needs only
wget and unzip and leaves the dataset in `ogb_data/ogbn_papers100M/`; the converter needs numpy, installed in the
virtual environment of level 2:

```bash
scripts/download-dataset.sh papers100M
pip install -r scripts/gnn_datasets/requirements.txt
python3 scripts/gnn_datasets/stream_convert_ogb.py \
    --raw-dir ogb_data/ogbn_papers100M/raw/ \
    --split-dir ogb_data/ogbn_papers100M/split/time/ \
    --output data/example/gql/ogbn-papers100M/ \
    --dataset-name papers100M \
    --directed
mkdir -p data/dbs/gql
build/Release/bin/mdb import data/example/gql/ogbn-papers100M/papers100M.gql data/dbs/gql/papers100M \
    --with-tensors data/example/gql/ogbn-papers100M/papers100M_features.npy
```

`scripts/gnn_datasets/download_ogb.py`, which section 5 of the AMW 2026 guide also advises against, needs the `ogb`
package and loads the whole dataset into memory. ogbn-papers100M is a dataset of the Open Graph Benchmark (Hu et al.,
NeurIPS 2020), distributed under the ODC-BY license.

**Copy the GPU memory calibration** of the measured run into the database:

```bash
mkdir -p data/dbs/gql/papers100M/gnn_features
cp reproducibility/vldb2027/node_features_vram_calib.txt data/dbs/gql/papers100M/gnn_features/
```

With `autoCache: true`, `gnn_build_feature_store` does not measure the memory of the machine: it sizes the GPU
feature cache from `<database>/gnn_features/node_features_vram_calib.txt`, a file that every `gnn_train` writes at
its end from the GPU memory it used. Without that file the store keeps its static budgets, 2 GB of GPU memory and
4 GB of pinned host memory, and builds another cache, so the store and the training take other times. The measured
run started from a copy of a database that already held the file of
[`vldb2027/node_features_vram_calib.txt`](vldb2027/node_features_vram_calib.txt), written by an earlier training on
the same machine (`recommended_l1_cache_mb=4120`, the 4,120 MB GPU budget of the run), and an earlier projection of
the graph that the four calls do not read. Its own training then rewrote the file with a recommendation of 5,253
MB, so copy the file again before repeating the run.

**Start the server** on a machine with nothing else running, with the page cache dropped, the environment of
[`vldb2027/server.env`](vldb2027/server.env), and a memory limit of 28 GiB without swap:

```bash
sync && sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches'
set -a; . reproducibility/vldb2027/server.env; set +a
systemd-run --user --scope -p MemoryMax=28G -p MemorySwapMax=0 \
    build/Release/bin/mdb server data/dbs/gql/papers100M -p 7952 -t 14400 --versioned-buffer 3GB --browser false
```

`--versioned-buffer 3GB` is what the runs passed: without it the server takes the buffer size that the import
wrote to the database's `db.config`, 16 GB on this 32 GB machine, and the buffer grows in anonymous memory as pages
are read, under the same 28 GiB limit. `--browser false` turns off the web interface, which the archive does not
include. `systemd-run --user --scope` needs a user systemd instance with the memory controller delegated to it, as
recent desktop distributions provide; without it, start the server without the limit. The four variables of
`server.env` are the ones the paper's runs set: `MDB_BENCHMARK=1` prints the time of each phase of the projection,
`MDB_FORCE_CPU_SORT=1` sorts the projection on the CPU, `MDB_GNN_FREEZE_NODE_COUNTS=1` keeps fixed the node
counts the CPU sampler carries from one sample to the next, and `MDB_GNN_TOPOLOGY_UINT32=1` writes the directional
topology files in a narrow 32-bit layout. The last two change nothing in these runs: the sampler runs on the GPU,
and `graph_project` writes only the undirected topology, not the directional files.

**Send the four calls** of [`vldb2027/`](vldb2027/), in order, each after the previous one has finished:

```bash
for q in reproducibility/vldb2027/1_graph_project.gql \
         reproducibility/vldb2027/2_gnn_offline_sample.gql \
         reproducibility/vldb2027/3_gnn_build_feature_store.gql \
         reproducibility/vldb2027/4_gnn_train.gql; do
  curl -s --fail-with-body -X POST "http://localhost:7952/gql" \
       -H "Content-Type: text/plain" --data-binary @"$q" || break
  echo
done
```

The four files hold the exact text of the calls of the paper's first run; only the names of the projection, the
sample and the training output differ, and names do not change what a procedure computes. They are:

1. `graph_project` builds the projection `papers100M` with the five indexes training needs (`GNN_MINIMAL`), the
   features, the labels and the official split, and writes the undirected topology the GPU sampler reads.
2. `gnn_offline_sample` samples every mini-batch once: batches of 1,024 seeds, fanouts `[10,15,20]` in the order of
   DGL and DiskGNN (the last element is the hop next to the seeds), the graph treated as undirected, the official
   split, random seed 42 and 16 workers. `useFourLevelTopologyStore`, `useAdjacencyCache` and `useL3MmapSidecar`
   are passed with their default values; `l1CacheMb` and `l2CacheMb` only size the topology cache of the CPU
   sampler.
3. `gnn_build_feature_store` places the features in GPU memory, pinned host memory or disk, with the GPU cache
   sized from the calibration file (`autoCache`), and bakes each mini-batch with its features (`bakeBlocks`).
4. `gnn_train` trains a three-layer GraphSAGE with hidden width 256 for 50 epochs (learning rate 0.001 on a cosine
   schedule, dropout 0.2, seed 42), with eight threads preparing batches ahead of the GPU.

**Read the result.** `testAccuracyAtBestVal` of the last call is the accuracy the paper reports: the test
accuracy at the epoch with the best validation accuracy (`bestValAccuracy`, at the zero-based epoch
`bestValEpoch`). The time of each stage is the wall time of its call; `projectMillis`, `computeMillis`,
`buildTimeMs` and `trainSeconds` are the times the procedures report themselves. Compare them with
`results/vldb2027/first_run.tsv`.

**Repeat it** on a fresh copy of the imported database, or after `CALL graph_drop('papers100M') YIELD success RETURN *`:
`graph_project` refuses a projection name that already exists. In both cases copy the calibration file again first.

**Other options of the measured calls.** Listings 1 to 4 of the paper show the options that define the
configuration. The calls of the measured run, in [`vldb2027/`](vldb2027/), also pass:

- in `graph_project` (Listing 1), `orientation: 'NATURAL'` and `buildTopologySnapshot: false`, both defaults;
- in `gnn_offline_sample` (Listing 2), `useFourLevelTopologyStore`, `useAdjacencyCache` and `useL3MmapSidecar` with
  their default values, `l1CacheMb: 512` and `l2CacheMb: 6144`, which only size the topology cache of the CPU
  sampler, and `force: true`, which replaces a sample of the same name;
- in `gnn_build_feature_store` (Listing 3), `force: true`, which rebuilds a store that already exists;
- in `gnn_train` (Listing 4), `exportEmbeddings: false`. By default `gnn_train` ends with one more inference pass over
  every batch and writes the embeddings of the sampled nodes to `.npy` files, which adds to the training time. The
  call also passes `prefetchQueueSize: 6` and `sampleCacheMb: 2048`, which give the values the defaults give with
  eight prefetch workers and at least 8 GB of free memory (the queue is raised to the number of workers, and the
  sample cache takes a quarter of the free memory up to 2 GB when there is more than one worker), `normalize: false`,
  `useAsyncPrefetcher: true` and `saveFinal: true`, which are defaults, and `outputDir: 'cites_t50'`, a name.

The `gnn_predict` call of Listing 4 is not part of the first run: the write-back of the embeddings was measured in
another run (`results/vldb2027/embeddings_cost.tsv`). Use the files of `vldb2027/` to repeat a measurement.

**The trained model.** The checkpoint of this run at its best validation epoch, `best_model.pt` with
`best_model.ckptmeta`, is an asset of the release `vldb2027`. Its note in the release explains how to load it: the
checkpoint only loads into a projection with the name it was trained on, which differs from the name in
`vldb2027/1_graph_project.gql`.

## Level 4. The experiments of the paper

The runs of MillenniumAI's final binary on ogbn-papers100M in `results/vldb2027/` follow the protocol of level 3: one
binary, a fresh server per run, the page cache dropped before it starts, nothing else running on the machine (the
runs also waited for free memory, a cool GPU and no dirty pages before starting). The `memory_max` and `swap_max`
columns of each file give the memory limits of each run.

[`results/README.md`](../results/README.md) maps each table and figure of the paper to its files. The experiments
differ in which stage they run and in what they change:

- **Cost breakdown and accuracy** (Sections "Cost Breakdown" and "Scale"): the first run of level 3
  (`first_run.tsv`), and its sampling, feature store and training calls repeated with three sampling seeds over one
  projection, each in a fresh server (`variance_runs.tsv`).
- **Ablation** (Section "Ablation Study"): each optimization is turned off by an environment variable of the server
  or an option of a call, listed in the `switches` column of
  [`results/vldb2027/ablation_runs.tsv`](../results/vldb2027/ablation_runs.tsv). Each arm runs one stage with the
  optimization off, interleaved with runs of the full system of its block (`switches` = `-`), with up to three looks
  of a stopping rule, and is compared only with the bases of its block and campaign, on the logarithm of the stage
  time. [`results/vldb2027/ablation.tsv`](../results/vldb2027/ablation.tsv) gives each ratio with its interval and
  the statistic in its header. Blocks P (projection), M (sampling) and F (feature store) start a server per stage
  over the outputs of the previous stages; block K sends the stages to one server, as level 3 does. The topology
  tiering of the same section forces the CPU sampler (`topology_tiering_runs.tsv`).
- **Memory budgets** (Section "Memory Budgets"): the feature store's GPU and host caches are set with the
  `gpuBudgetMb` and `cpuBudgetMb` options of `gnn_build_feature_store` (with `autoCache: false`), and the host memory
  with the `MemoryMax` of the server's scope (28, 24, 16, 12 and 8 GiB), always without swap
  (`memory_budget_runs.tsv`).
- **Scalability** (Section "Scalability"): the configuration of the first run on Cora, ogbn-arxiv and ogbn-products
  (`small_graphs_runs.tsv`, `products_runs.tsv`).
- **Embeddings in the database** (Section "Using the Embeddings in the Database"): the write-back with `gnn_predict`,
  the HNSW index and the hybrid queries (`embeddings_cost.tsv`, `hybrid_queries.tsv`, `hybrid_exactness.tsv`).
- **DiskGNN** (Section "Comparison to DiskGNN"), described below.

### DiskGNN

DiskGNN ([github.com/Liu-rj/DiskGNN](https://github.com/Liu-rj/DiskGNN); Liu et al., "DiskGNN: Bridging I/O
Efficiency and Model Accuracy for Out-of-Core GNN Training", Proc. ACM Manag. Data 3(1), 2025) ran at commit
`2a6e1f52e6c01dcec478745047ddcc8fc4ed7671`, on the same machine, with Python 3.11, PyTorch 2.7.0 for CUDA 12.8 and
DGL 2.5. Its checkout differs from that commit in three entries: the dataset folder of `examples/prepare_dataset.py`,
which converts the dataset once before the runs, and two untracked paths of its native build (`liburing/` and
`python/offgs/liboffgs.so`). No file of DiskGNN that the runs execute differs from the commit (`executed_files_changed` of
[`results/vldb2027/diskgnn_runs.tsv`](../results/vldb2027/diskgnn_runs.tsv)). Each run sampled, packed and trained
with DiskGNN's example scripts and the environment variable `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`. For the default
cache of 5 GB, with `DG` the checkout of DiskGNN and `DG_DIR` the folder that holds the dataset as
`examples/prepare_dataset.py` converts it (`ogbn-papers100M-offgs/`):

```bash
python "$DG/examples/sampling.py" --dataset ogbn-papers100M --fanout 10,15,20 --store-path "$DG_DIR" --ratio 1.0
python "$DG/examples/batched_packing.py" --dataset ogbn-papers100M --fanout 10,15,20 --feat-cache-size 5e9 \
    --store-path "$DG_DIR" --ratio 1.0 --blowup -1
python "$DG/examples/train_multi_thread.py" --dataset ogbn-papers100M --fanout 10,15,20 --hidden 256 \
    --dropout 0.2 --model SAGE --gpu-cache-size 2e9 --cpu-cache-size 3e9 --dir "$DG_DIR" --ratio 1.0 --blowup -1 \
    --device 0 --num-epoch 50
```

Three conditions differ from the runs of MillenniumAI:

- **Memory.** The packing stage needs more memory than the machine has. The runs had a memory limit of the machine's
  RAM minus 2 GiB with no swap limit, and two swap files of 32 and 64 GiB besides the 8 GiB of the machine. Two
  stages had other limits: the training of the run `d_mm` had 15 GiB, and the packing of `d_p5`, a run of the
  memory budgets, had 28 GiB and no swap and was killed. Training used no swap in the 50-epoch runs with the 5 GB cache; the runs with the 10 GB
  and 15 GB caches and one of the two runs with the cache of MillenniumAI (`r6_dg2`) used 9 to 28 GiB of swap while
  training (`peak_swap_mib_training`).
- **Cache.** The ten 50-epoch runs used DiskGNN's default cache of 5 GB (2 GB of GPU memory and 3 GB of host memory);
  other runs used 8.6, 10 and 15 GB. `diskgnn_runs.tsv` gives the cache, the limits and the outcome of each run.
- **Accuracy.** DiskGNN evaluates only in its `--debug` mode, which pins the whole 53 GB feature matrix and does not
  fit in this machine's memory. The ten runs `dv_r01` to `dv_r10` therefore trained through a wrapper that imports
  `examples/train_multi_thread.py` unchanged, replaces its `SAGE` class with a subclass that saves the model's
  `state_dict()` of the previous epoch as `ckpt_after_epNN.pt` each time the training loop calls `train()` at the
  top of an epoch, calls `start(args)` as the script's own entry point does, and saves the last epoch when it
  returns. The save at the top of an epoch falls inside that epoch's `Epoch Time`. The wrapper is
  [`vldb2027/diskgnn/diskgnn_captura.py`](vldb2027/diskgnn/diskgnn_captura.py), byte for byte the one the runs used
  (`captura_sha256` of the run summaries in `results/vldb2027/logs/diskgnn/`,
  `aa82948c4517f1f1c47d3b65e7a2552d80ae342627d6c9ccd62bdd7aad723cfe`). It takes its own two options first and passes
  the rest to the parser of `train_multi_thread.py`, which it repeats option by option, so the training command above
  becomes:

  ```bash
  python reproducibility/vldb2027/diskgnn/diskgnn_captura.py --ejemplos "$DG/examples" --ckpts <folder of the checkpoints> \
      --dataset ogbn-papers100M --fanout 10,15,20 --hidden 256 --dropout 0.2 --model SAGE --gpu-cache-size 2e9 \
      --cpu-cache-size 3e9 --dir "$DG_DIR" --ratio 1.0 --blowup -1 --device 0 --num-epoch 50
  ```

  [`vldb2027/diskgnn/DISKGNN_LICENSE.txt`](vldb2027/diskgnn/DISKGNN_LICENSE.txt) holds DiskGNN's license, which
  covers the options the wrapper repeats. Each saved epoch was then scored with
  [`vldb2027/diskgnn/diskgnn_puntuar.py`](vldb2027/diskgnn/diskgnn_puntuar.py), in DiskGNN's Python environment;
  it uses DiskGNN's own sampler, dataset class and model:

  ```bash
  DISKGNN_EXAMPLES="$DG/examples" \
      python reproducibility/vldb2027/diskgnn/diskgnn_puntuar.py --dir "$DG_DIR" --ckpts <folder of the checkpoints> \
      --out curve.csv --cada 1 --modo juntos
  ```

  `--cada N` scores every N-th epoch and the last one (1 scores all of them), and `--modo juntos` scores every
  selected checkpoint on each sampled batch of one pass over each split (`uno` makes one pass per checkpoint). The
  best epoch is the first one with the highest validation accuracy, and the reported test accuracy is the one of
  that epoch. The script is the one the runs used (`puntuar_sha256` of the run summaries,
  `22a65ded34ac457496741bd48ac74dd62dc9bc899727f86847f88d73439e1531`) except for its docstring and the default
  of `--ejemplos`, the examples folder of the checkout, which named a folder of the measurement machine and is now
  read from `DISKGNN_EXAMPLES`; the runs passed `--ejemplos` explicitly.

  In the docstrings of the two scripts, "July" and "the paper" mean the DiskGNN measurement of the AMW 2026 paper
  (test accuracy 0.6504,
  [`results/amw2026/papers100m_diskgnn_accuracy.tsv`](../results/amw2026/papers100m_diskgnn_accuracy.tsv)). That run
  trained through and was scored by earlier, unversioned forms of these two scripts; its scoring is the mode `uno`
  with `--cada 5`. The runs of the VLDB 2027 submission used the files given here.

### Not in this release

The scripts that launched the campaigns and checked the machine before each run, the launch scripts and environments
of the baselines (PyG, DGL, Neo4j GDS and the Neo4j-based pipeline of Pekkari et al.), and the scripts that turned
the raw logs into the rows of `results/` are not published. The raw logs of every run are in
`results/vldb2027/logs/`, and the header of each file of `results/vldb2027/` describes its columns.
