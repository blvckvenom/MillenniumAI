# Results

The measured numbers behind the tables and figures of the papers below, as tab-separated files (TSV). Each file opens
with `#` lines that say which table, figure or paragraph it backs and how every column was obtained. The files hold
one row per run (or per epoch of a run). The raw logs of the runs of `vldb2027/` are in `vldb2027/logs/`; for
`amw2026/`, the kernel and systemd lines of `amw2026/baselines_memory_log.txt` are included.

| Folder | Paper |
|---|---|
| [`amw2026/`](amw2026/) | *Native Graph Neural Network Training in MillenniumDB*, AMW 2026 (camera-ready version) |
| [`vldb2027/`](vldb2027/) | *MillenniumAI*, VLDB 2027 submission |

The graphs are Cora (Sen et al., AI Magazine 2008; the workshop tables use the Planetoid public split of Yang et al.,
ICML 2016) and three graphs of the Open Graph Benchmark (Hu et al., NeurIPS 2020): ogbn-arxiv and ogbn-papers100M,
distributed under the ODC-BY license, and ogbn-products, under the Amazon license that the benchmark names. Some
files and logs of `vldb2027/` list node identifiers of ogbn-papers100M.

Every file that reports a training run gives, per run, the test accuracy at the epoch with the best validation
accuracy, the best validation accuracy and that epoch, so the accuracy of every table can be recomputed from the
rows. The header of each file says whether its epoch numbers start at 0 or at 1.

## Recomputing a figure

`summarize.py` prints the count, mean, sample standard deviation, minimum, maximum and median of any numeric column,
with optional filters and grouping. It skips the summary rows some files append (a row with a field such as `mean`,
`sum` or `mean_epochs_1_2`). It needs only Python 3. From the root of this repository:

```bash
# AMW 2026, Table 1, ogbn-papers100M: test accuracy at the best-validation epoch over the ten sampling seeds
python3 results/summarize.py results/amw2026/papers100m_training_runs.tsv \
    test_acc_at_best_val best_val_acc --where 'group~sampling_seed'

# AMW 2026, Table 1, Cora: one line per system
python3 results/summarize.py results/amw2026/small_graphs_runs.tsv test_acc_at_best_val \
    --where dataset=Cora --where in_table1=yes --by system

# AMW 2026, training time and epoch time over the 19 training runs
python3 results/summarize.py results/amw2026/papers100m_training_runs.tsv train_call_wall_s mean_epoch_s

# AMW 2026, Table 2, ogbn-arxiv: median run time of PyG and DGL (column median)
python3 results/summarize.py results/amw2026/small_graphs_runs.tsv time_s \
    --where dataset=ogbn-arxiv --where in_table2=yes --by system
```

The commands for the VLDB 2027 submission are in [Where each part of the paper is](#where-each-part-of-the-paper-is).
The TSV files also open in any spreadsheet; skip the lines that start with `#`.

## amw2026/

| File | Backs |
|---|---|
| `table1_accuracy.tsv` | Table 1 (test accuracy at the best-validation epoch), one row per cell |
| `table2_runtime.tsv` | Table 2 (execution time), one row per cell |
| `small_graphs_runs.tsv` | every run on Cora, ogbn-arxiv and ogbn-products behind Tables 1 and 2, all systems |
| `small_graphs_stage_times.tsv` | the time of each stage (import, projection, sampling, feature store, training) of the MillenniumDB runs of `small_graphs_runs.tsv`, with the epochs each one trained |
| `papers100m_training_runs.tsv` | the 19 training runs on ogbn-papers100M: accuracy, time, feature-cache hits, memory peaks |
| `papers100m_preparation_runs.tsv` | sampling and feature-store build for each of the ten sampling seeds |
| `figure2_test_accuracy.tsv` | Figure 2, top right |
| `figure2_epoch_curves.tsv` | Figure 2, top left and bottom right (per epoch: validation accuracy, epoch time) |
| `figure2_stage_times.tsv` | Figure 2, bottom left, and the ogbn-papers100M cells of Table 2 |
| `figure2_peak_memory.tsv` | Figure 2, bottom centre |
| `papers100m_diskgnn_accuracy.tsv` | DiskGNN's accuracy on ogbn-papers100M on the same machine (Table 1) |
| `papers100m_diskgnn_epoch_times.tsv` | DiskGNN's epoch times and cache sweep on ogbn-papers100M (Table 2 and text) |
| `papers100m_baselines.tsv` | PyG, DGL and Neo4j GDS on ogbn-papers100M, and DiskGNN's published values |
| `papers100m_neo4j_gds_note.md` | the note written on the day of the Neo4j GDS attempt on ogbn-papers100M, with GDS's own memory estimate |
| `baselines_memory_log.txt` | the kernel and systemd log lines behind the memory statements of `papers100m_baselines.tsv` and `small_graphs_runs.tsv` |
| `hybrid_queries.tsv` | the write-back, the HNSW index and the hybrid queries of the camera-ready version |

The paper's figures are the means and spreads of these rows: for example, the 0.6579 +- 0.0009 of Table 1 is the
mean and sample standard deviation of `test_acc_at_best_val` over the ten rows of `papers100m_training_runs.tsv`
whose `group` contains `sampling_seed` (the same ten values as `figure2_test_accuracy.tsv`).

The ogbn-papers100M runs follow
[Reproducing-AMW-2026.md](../docs/MillenniumDB.wiki/Reproducing-AMW-2026.md), with the sampling seed of step 2
changed for each of the ten runs (7, 42, 123, 133, 555, 777, 1001, 2024, 4242, 31337; training seed 42).

### Which code each part comes from

| Part | Code |
|---|---|
| ogbn-papers100M sampling, feature store and training (`papers100m_*_runs.tsv`, `figure2_*`) | commit `1ff6b6602bbd48faa1057c222ff68a55b4390ef7`, published as the asset `MillenniumDB-amw2026-measured-1ff6b66.tar.gz` of the release `amw2026` |
| ogbn-papers100M projection time (`figure2_stage_times.tsv`) | a development build of 2026-06-15 (see the header of that file) |
| MillenniumDB on Cora, ogbn-arxiv and ogbn-products (`small_graphs_*.tsv`) | a development commit of July 2026, named in the `source_commit` column of `small_graphs_stage_times.tsv` |
| hybrid queries (`hybrid_queries.tsv`) | a development build of 2026-09-22 |

### Not in amw2026/

- **The topology-tiering ablation** (the 3.81x speedup of the abstract, 62.03 +- 20.83 against 16.30 +- 0.53 min,
  3.40 TB against 376.5 GB) and **the 81-run ablation of the ogbn-arxiv gap** (0.6961 +- 0.0017) have no per-run
  file here.
- **The scripts that ran the baselines** (PyG, DGL, DiskGNN, Neo4j GDS) and the small-graph runs. The configuration
  of every run is in the header and columns of its file. DiskGNN's accuracy was scored by an earlier form of the
  scoring script published for the VLDB runs in
  [`reproducibility/vldb2027/diskgnn/`](../reproducibility/vldb2027/diskgnn/), in its mode `uno` with `--cada 5`.
  The ogbn-papers100M procedure is given as runnable queries in
  [Reproducing-AMW-2026.md](../docs/MillenniumDB.wiki/Reproducing-AMW-2026.md).
- **The raw logs** of the runs, except the kernel and systemd lines of `amw2026/baselines_memory_log.txt`.

## vldb2027/

Everything in this folder is about ogbn-papers100M unless a file says otherwise.

### How to read these files

- **One binary.** Every run of MillenniumAI in this folder but those of the three `ablation_previous_binary*` files
  used one binary, SHA-256 `73af42cd0f3e372dfbf2b143f3992c3fa52842d81f8cf2536e1c0d0aabe3b6de`. The table under "Which code
  each part comes from" says how each file states it, and [reproducibility/README.md](../reproducibility/README.md),
  section "Code", says where its source is.
- **One machine.** A desktop with a 20-core Intel Core Ultra 7 265, 32 GB of RAM (MemTotal 30.96 GiB), a 16 GB NVIDIA
  RTX 5070 Ti and NVMe drives, on Ubuntu 24.04 with CUDA 12.8.
- **Memory limits.** Each runs file gives the limits of its runs in `memory_max` and `swap_max` (`memory_max_gib` in
  `first_run.tsv`, `memory_max_bytes` in `frameworks_small_runs.tsv`), and its header says how the server was
  started. The runs of the final binary on ogbn-papers100M start a fresh server with the page cache dropped, inside a
  systemd scope with `MemoryMax=28G` and `MemorySwapMax=0`; `-` in those columns means a server without a scope. The
  DiskGNN runs sat in a scope whose `MemoryMax` was the machine's RAM minus 2 GiB (30367660K), with no swap limit and
  two extra swap files switched on;
  DiskGNN used swap while packing, and while training in `d10_r1`, `d10_r2`, `d15_a`, `d15_b` and `r6_dg2`, whose
  caches were larger than its default 5 GB (`peak_swap_mib_packing`, `peak_swap_mib_training`). In the campaigns of
  `frameworks_small_runs.tsv` and `indb_runs.tsv`, every system ran in its own systemd service with the same memory
  limit, 24 GiB, on the same six cores, CPUs 2 to 7. The runs of the `ablation_previous_binary*` files record their
  scope in the `alcance` keys of the `resumen.txt` of their log folders.
- **One row per run.** A file ending in `_runs.tsv` has one row per run or per call, and one ending in `_epochs.tsv`
  one row per epoch. The figures the paper prints are means of those rows; the header of each file says how every
  column was obtained.
- **Two clocks per call.** `*_wall_s` is the time the client measured for the call; `*_millis`, `*_ms` and
  `train_seconds` are what the procedure reports itself. The exception is the `metric` column of
  `ablation_runs.tsv` and `ablation_previous_binary_runs.tsv`: there `call_wall_s` and `calls_wall_s` are the server
  time of the call or calls (Parser, Optimizer and Execution of `servidor.log`), 0.1 to 0.2 s below the time the
  client measured, as their headers say.
- **Two clocks per epoch.** `epoch_train_mean_2_to_E_s` is the training part of an epoch, without validation.
  `epoch_wall_mean_s` adds the validation of every epoch and the test evaluation of the epochs that improve it. The
  49 s per epoch of the workshop paper is the second clock; DiskGNN's Epoch Time is the first one.
- **Epoch numbers.** Columns named `*_epoch_0based` count from 0, as the procedures yield them. The `epoch` column of
  the per-epoch files counts from 1, as the server log prints it, and so do columns named `*_epoch_1based`.
- **Fingerprints.** Equal `sample_fingerprint` values mean byte-identical sampled mini-batches. The CPU and GPU
  sampling backends draw with different random generators, so their fingerprints differ by design.
- **Drives.** `read_bytes_data_disk` is what a run read from the NVMe drive that holds the data, and
  `read_bytes_usb` what it read from the two USB drives plugged into the machine.
- **Outcome.** An exit code of 0 means the run ended well. A run that failed or was killed is kept as a row with its
  code, and the header of its file says how to read it. `frameworks_small_runs.tsv` and `indb_runs.tsv` also give the
  status their harness recorded (`status`; `harness_status` and `admitted_status`).
- **Raw logs.** A table with a `log_dir` or `log_dirs` column names the folder of the logs of each row, as a path
  from the root of this repository (`results/vldb2027/logs/...`). Not every table has one. The logs of every run of
  `ablation_runs.tsv` that started are under `logs/ablation/<campaign>/<run>/`; the run of `first_run.tsv` and
  `first_run_epochs.tsv` is `k_c01` of campaign `2026-10-26-head-mejoras`, and the runs of `ablation_chain_runs.tsv`
  are the six `k_*` runs of that campaign. The logs of the `ablation_previous_binary*` files are in
  `logs/ablation_previous_binary/<run>/`, found by run identifier, except that the DiskGNN rows of those files (stage
  `diskgnn`) have theirs in `logs/diskgnn/<run>/`, and the Cora rehearsal (block I), `d_debug` and `r3_amw` have none;
  `r3_amw_rep`, the repeat of `r3_amw` in a campaign of its own, has its own row and folder. The rows of
  `frameworks_small_runs.tsv`, `indb_runs.tsv` and `indb_papers100m.tsv` name theirs in `log_dir`, under
  `logs/frameworks_small/` and `logs/indb/`; these two folders are published with placeholders in place of paths and
  names (section "Raw logs"). `hybrid_queries.tsv` and `hybrid_exactness.tsv` belong to the one run of
  `embeddings_cost.tsv`. The per-epoch files are joined to their runs file by `run`. The section "Raw logs" says what
  the log files hold.

### Which code each part comes from

| Part | Code that produced it | Where it says so |
|---|---|---|
| The files of this folder not named in the rows below, and their logs | the final binary of the submission, SHA-256 `73af42cd…`, built from commit `2a26fe423` | the `binary_sha256` column of the runs files (`first_run.tsv`, `variance_runs.tsv`, `products_runs.tsv`, `small_graphs_runs.tsv`, `ablation_runs.tsv`, `topology_tiering_runs.tsv`, `matched_cache_runs.tsv`, `memory_budget_runs.tsv`, `embeddings_cost.tsv`); the header of the files without that column, which names the runs file they belong to; and the `binario_sha256` key of the `resumen.txt` of each of the 291 log folders of those runs |
| `ablation_previous_binary*.tsv` and `logs/ablation_previous_binary/` | four earlier binaries: two builds of the code before the final one and two of the workshop code | the file name, the note that opens each file with the four hashes, and the `version` column |
| `diskgnn_runs.tsv`, `diskgnn_epochs.tsv` and `logs/diskgnn/` | DiskGNN, commit `2a6e1f52`, with no change to the files it executes; the ten runs `dv_r01` to `dv_r10` trained through our wrapper `diskgnn_captura.py`, and their checkpoints were scored with our `diskgnn_puntuar.py`, both in [reproducibility/vldb2027/diskgnn/](../reproducibility/vldb2027/diskgnn/) | the file name and the `diskgnn_commit` and `executed_files_changed` columns; `captura_sha256` and `puntuar_sha256` of the logs. The `binario_sha256` of those logs is the Python interpreter that ran DiskGNN |
| `frameworks_small_runs.tsv`, `frameworks_small_epochs.tsv` and `logs/frameworks_small/` | MillenniumAI: the final binary, SHA-256 `73af42cd…`, which the harness recorded for the path of the binary before the campaign started. PyG 2.8.0 (pyg_lib 0.5.0, torch_sparse 0.6.18), DGL 2.5 and torch 2.7.0+cu128 under Python 3.11.15, one environment for the three baselines. DiskGNN, commit `2a6e1f52` (offgs 0.1), through the adapter of the workshop paper, copied into each DiskGNN log folder | the `library_versions` and `code` columns and the header of `frameworks_small_runs.tsv`; `campaign/ready.log` and `campaign/effective-native.json` of `logs/frameworks_small/` |
| `indb_runs.tsv`, `indb_papers100m.tsv` and `logs/indb/` | the pipeline of Pekkari et al. with three changes in its Python code (training on the GPU, a GraphSAGE-mean model, a GPU feature cache that fills its budget), on Neo4j 2026.06.0 with APOC 2026.06.0 and, for the Java sampler, the pipeline's procedure plugin `neo4j-gcn-plugin` 1.0.0, under Python 3.12 with PyTorch 2.7.1+cu128 and PyG 2.7.0, the versions of the pipeline's installed environment; for the ogbn-papers100M run, the pipeline at commit `69e56e2` (`pipeline_commit`), whose two configuration files a later commit, `cbc1512`, adds. MillenniumAI: the final binary `73af42cd…`, run from a copy linked against its own LibTorch 2.7.0+cu128 | the headers of the two files; `trainer/config.json` of each pipeline run; `ldd.log` of each MillenniumAI run, the binary path in its `commands.jsonl`, the same in the three campaigns, and the SHA-256 of that path in `products_multiseed_54hU7LIU/preparation-validation.json`; `final_consolidation/environment.txt` and `pipeline_config_cbc1512/` in `logs/indb/overnight_papers_20261030_200906/` |
| [`amw2026/`](amw2026/) | the code of the workshop paper and development builds of the same period | the section "Which code each part comes from" under amw2026/ above |
| `src/`, `tests/` and `CMakeLists.txt` of `main` | the code of the final binary, which the tag `vldb2027` holds, plus the procedure `gnn_embed`, added after that tag | [reproducibility/README.md](../reproducibility/README.md), section "Code" |

### Files

| File | Backs |
|---|---|
| `first_run.tsv` | the MillenniumAI row of the execution-time table for ogbn-papers100M and the cost breakdown: the four calls in one server |
| `first_run_epochs.tsv` | the same run, one row per epoch |
| `ablation.tsv` | the ablation on the final binary: one row per arm and campaign. The campaign of 2026-10-26 measured the optimizations added since the workshop version; those of 2026-11-19 and 2026-11-20 measured on the final binary the arms of the campaign of 2026-10-19 (`ablation_previous_binary.tsv`). Read the `campaign` note of its header |
| `ablation_runs.tsv` | every run behind `ablation.tsv`, bases included; a run is named by `campaign` and `run` together |
| `logs/ablation/<campaign>/<run>/` | the raw logs of every run of the four campaigns that started; `2026-10-26-head-mejoras/k_c01/` is the first run |
| `ablation_chain_runs.tsv` | the runs of block K (all stages in one server), with the memory figures of the paragraph "Other optimizations" |
| `topology_tiering_runs.tsv` | the topology-tiering ablation, the worker scaling of CPU sampling, the reproducibility of the sample across tier layouts and the UVA probe: one row per sampling call |
| `logs/topology_tiering/` | the raw logs of those seventeen runs |
| `variance_runs.tsv` | the accuracy and the cost of the final system on ogbn-papers100M over three sampling seeds: per seed, sampling, feature store and 50-epoch training |
| `variance_epochs.tsv` | the same three training runs, one row per epoch |
| `products_runs.tsv` | the final system on ogbn-products with the configuration of the ogbn-papers100M runs (three layers, batches of 1,024 seeds), three chains: the ogbn-products row of `tab:scalability` |
| `products_epochs.tsv` | the same three training runs, one row per epoch |
| `logs/variance/`, `logs/products/` | the raw logs of every stage of those runs |
| `small_graphs_runs.tsv` | the final system on Cora, ogbn-arxiv and ogbn-products, measured on 2026-11-23: each graph with the configuration of the ogbn-papers100M runs (the Cora and ogbn-arxiv rows of `tab:scalability`) and with the one it had in the workshop tables, 29 runs |
| `small_graphs_epochs.tsv` | the same runs, one row per epoch |
| `small_graphs_imports.tsv` | the measured import of each of the three graphs, three imports each |
| `logs/small_graphs/<campaign>/<stage>/` | the raw logs of the four stages of every one of those runs, with the telemetry the harness sampled every second |
| `diskgnn_runs.tsv` | DiskGNN on the same desktop: ten 50-epoch runs with its default 5 GB cache, three earlier ones, the 10 GB and 15 GB runs, two runs with the cache of the final system and one under a 15 GiB memory limit; times, memory per stage and the accuracy of the scored checkpoints |
| `diskgnn_epochs.tsv` | the same runs, one row per epoch: epoch time and, where scored, validation and test accuracy |
| `logs/diskgnn/` | the raw logs of those runs and of the five packing runs of the DiskGNN memory budgets (`d_p5`, `d_h28a`, `d_g0`, `d_g8`, `d_g12`): `resumen.txt` and, where the run had that step, `muestreo.log` (sampling), `empaquetado.log` (packing), `entreno.log.gz` (training) and `puntuacion.log` (scoring) |
| `matched_cache_runs.tsv` | the final system with DiskGNN's default 5 GB feature cache: the feature store rebuilt with that cache and two 7-epoch training runs, next to two runs with its own default caches |
| `logs/matched_cache/` | the raw logs of those five runs |
| `memory_budget_runs.tsv` | the final system under memory budgets: training under host-memory limits from 28 to 8 GiB, training with other cache sizes, and the projection, sampling and feature store stages under 16 and 8 GiB; every run with its outcome |
| `logs/memory_budget/` | the raw logs of those runs |
| `embeddings_cost.tsv` | writing the learned embeddings back into the database and indexing them: one server, the write-back call and the index build |
| `hybrid_queries.tsv` | 540 hybrid queries over those embeddings: 30 anchors, two templates, three algorithms and three values of k, with their latency |
| `hybrid_exactness.tsv` | how exact the two index-driven algorithms are against the exact one, query by query |
| `logs/embeddings/` | the raw logs of that server and the campaign's own tables of the queries |
| `ablation_previous_binary.tsv` | the ablation of the main campaign of 2026-10-19, measured with the binary before the final one: one row per arm |
| `ablation_previous_binary_runs.tsv` | every run behind it, bases included |
| `ablation_previous_binary_versions.tsv` | time of each stage with that binary and with the code of the workshop paper |
| `logs/ablation_previous_binary/` | the raw logs of the 123 runs of that campaign that left a log folder, and of `r3_amw_rep`, the repeat of the run `r3_amw` in a campaign of its own |
| `frameworks_small_runs.tsv` | the Cora, ogbn-arxiv and ogbn-products columns of `tab:accuracy` and `tab:runtime`, rows MillenniumAI, PyG, DGL and DiskGNN, and the text of "Comparison to General Frameworks": the two-layer model of the workshop paper, 50 epochs, seeds 42, 7 and 13, one row per run, 39 runs. 36 come from campaign `table2_amw_50e_KnCSuLAV` (2026-11-29) and 3 from its follow-up `cora-planetoid-50e` (2026-11-30), MillenniumAI on Cora with the Planetoid public split; `in_paper` marks the 36 rows of the tables |
| `frameworks_small_epochs.tsv` | the same 39 runs, one row per epoch, numbered from 1 |
| `logs/frameworks_small/` | the raw logs of those runs and of their campaign, with a README.md that says what each folder holds |
| `indb_runs.tsv` | table `tab:indb` and the paragraphs on Cora, ogbn-arxiv and ogbn-products of "Sampling Inside a Graph Database": the Neo4j-based pipeline of Pekkari et al. with its Cypher (APOC) sampler on the CPU and on the GPU and with its Java sampler on the GPU, and MillenniumAI, all with the same small model; ten seeds on Cora and ogbn-arxiv and one on ogbn-products, 84 runs |
| `indb_papers100m.tsv` | the run of that pipeline on ogbn-papers100M (run_36 of 2026-10-30, 123 mini-batches): the paragraph on ogbn-papers100M of that section, the 18 h per epoch of "Scale" and the statements of the abstract and the introduction on that pipeline |
| `logs/indb/` | the raw logs of those runs, with a README.md; the `trainer/measurements_by_epoch.tsv` of each run of the pipeline is derived from the pipeline's event file, reduced to one row per epoch |

### Where each part of the paper is

This map follows the submitted version of the paper (2026-12-01). Sections are named by their titles and tables,
figures and listings by their LaTeX labels, as the headers of the files name them. Files without a folder are in
`vldb2027/`. The commands below the table recompute the figures from the root of this repository.

| In the paper | File | What it gives |
|---|---|---|
| Abstract and "Introduction" | the files of the rows below | the size of ogbn-papers100M, 111,059,956 nodes and 1,615,685,872 relationships (`node_count`, `relationship_count` of `first_run.tsv`); PyG, DGL and Neo4j GDS out of memory (`amw2026/papers100m_baselines.tsv`); the share of its training time the pipeline of Pekkari et al. spends fetching the sampled mini-batches, `batch_fetch_s` over `training_duration_s` of `indb_papers100m.tsv`, 99.2 %; DiskGNN's evaluator, its `--debug` mode (run `d_debug` of `ablation_previous_binary_runs.tsv`, status `failed`, and the header of `diskgnn_runs.tsv`); preparation 49.2 min and 50 epochs in 40.4 min (`first_run.tsv`); test accuracy 0.6578 +- 0.0009 (`variance_runs.tsv`), DiskGNN's 0.6555 +- 0.0019 on the desktop (`diskgnn_runs.tsv`, runs `dv_r04` to `dv_r10`) and its published 0.6591 (`amw2026/papers100m_baselines.tsv`); DiskGNN's swap while packing (`peak_swap_mib_packing`) and its epoch over that of MillenniumAI, 54.49 / 39.55 = 1.38; the epoch under each memory cap and without the host cache, 62.32 / 39.43 = 1.58 (`memory_budget_runs.tsv`); topology tiering on the CPU backend, 3.515 times, with the same fingerprint in its six runs (`topology_tiering_runs.tsv`) |
| "System Overview" and figure `fig:gnn-architecture` | `first_run.tsv`, `variance_runs.tsv` | the feature matrix, `node_count` rows of 128 floats, 52.96 GiB; the symmetric CSR, `symmetric_slice_bytes`, 13,800,978,568 bytes (12.85 GiB); the GPU memory peak of training, `peak_vram_mib_reported` of `variance_runs.tsv`, 14,011 MiB (13.68 GiB) over the three seeds. The memory of the machine is in "How to read these files". The figure holds no measured value |
| Listings `lst:project`, `lst:sample`, `lst:store` and `lst:train` | [`reproducibility/vldb2027/`](../reproducibility/vldb2027/), files `1_graph_project.gql` to `4_gnn_train.gql` | the four calls of the first run, with every option they passed; [reproducibility/README.md](../reproducibility/README.md) lists the other options of those calls. The `gnn_predict` call of `lst:train` is the first call in `consultas.log.gz` of `logs/embeddings/h_015/` (`embeddings_cost.tsv`) |
| "Offline Sampling" | `topology_tiering_runs.tsv` | the GPU backend forced to read the CSR from host memory, `uva_s01`, in 14,223 s, and the CPU backend with 16 workers, `hc16`, in 1,044 s (`compute_s`); the fingerprints of the samples (`sample_fingerprint`), with the visit counts frozen or not (`freeze_node_counts`) and the symmetric tier on or off (`symmetric_tier`) |
| "Feature Store" | `first_run.tsv`, `ablation.tsv` (arm F12), the training files | the store, `store_total_disk_mb`, 112,445 MiB (109.8 GiB), and the blocks, `blocks_mb`, 23,603 MiB (23.05 GiB); the L1 of the first run, `gpu_cache_mb`, 4,184 MB; a repeated build that reuses the store, `arm_mean_s` of F12, 35.9 s (the two calls of run `f_b2` of campaign 2026-10-26-head-mejoras), and the build of the first run, `feature_store_wall_s`, 1,639.5 s (27.3 min); the rows read from L3, `l3_reads`, 0 in every training run of `first_run.tsv`, `variance_runs.tsv`, `products_runs.tsv`, `small_graphs_runs.tsv` and `matched_cache_runs.tsv` |
| "Setup" | the section "How to read these files" above; `small_graphs_runs.tsv`, `products_runs.tsv`, `first_run.tsv` (`node_count`, `relationship_count`); `frameworks_small_runs.tsv` (`graph_nodes`, `graph_arcs`, `library_versions`); `indb_runs.tsv` (header); `amw2026/papers100m_baselines.tsv`; `variance_runs.tsv`; the limits of each run in the columns named in "How to read these files" | the machine and the memory scope; the nodes and relationships of the four graphs as MillenniumAI imports them, and the 10,556 arcs of the Cora graph the baselines read, 5,278 edges in both directions; the versions of the baselines (Neo4j GDS 2026.06 in `amw2026/papers100m_baselines.tsv`); the three sampling seeds (42, 7 and 133, training seed 42) with the GPU backend (`sampling_backend` = `GPU_VRAM_COPY`), caches of 4,184 and 4,160 MB (`gpu_cache_mb`, `cpu_cache_mb`) and eight prefetch workers (`prefetch_workers`); the six cores of the runs of "Comparison to General Frameworks" and "Sampling Inside a Graph Database" (`cpu_affinity` of `frameworks_small_runs.tsv` and `indb_runs.tsv`) |
| "Scale", tables `tab:accuracy` and `tab:runtime`, column ogbn-papers100M | `variance_runs.tsv`, `first_run.tsv`, `diskgnn_runs.tsv` (runs `dv_r04` to `dv_r10`), `amw2026/papers100m_baselines.tsv`, `amw2026/baselines_memory_log.txt`, [`amw2026/papers100m_neo4j_gds_note.md`](amw2026/papers100m_neo4j_gds_note.md), `indb_papers100m.tsv` | MillenniumAI 0.6578 +- 0.0009 over three sampling seeds; preparation 2,950.5 s (49.2 min), 50 epochs in 2,425.2 s (40.4 min), first run 5,375.7 s (89.6 min); DiskGNN 0.6555 +- 0.0019, preparation 358.0 s (6.0 min), training 2,735.4 s (45.6 min) and their sum (51.6 min); DiskGNN's published 0.6591; PyG out of memory in two attempts, DGL 61 s into dataset loading, Neo4j GDS import in 14.9 min and topology projection in 280 s before its 24 GB heap ran out; the epoch of the pipeline of Pekkari et al., `extrapolated_epoch_h`, 17.65 h, and its import of the graph, `logs/indb/overnight_papers_20261030_200906/import/` |
| Tables `tab:accuracy` and `tab:runtime`, row Neo4j GDS on Cora, ogbn-arxiv and ogbn-products | `amw2026/table1_accuracy.tsv`, `amw2026/table2_runtime.tsv` | the workshop runs: 0.6100, 0.6596 and 0.6836, means over 10, 10 and 3 runs; 2.1, 21.2 and 97.1 min, the medians of those runs |
| Tables `tab:accuracy` and `tab:runtime`, columns Cora, ogbn-arxiv and ogbn-products, rows MillenniumAI, PyG, DGL and DiskGNN | `frameworks_small_runs.tsv` (rows with `in_paper` = `yes`), `frameworks_small_epochs.tsv` | the two-layer model of the workshop paper, 50 epochs, seeds 42, 7 and 13: `test_acc_at_best_val` (MillenniumAI 0.8083, 0.6828 and 0.7605; PyG 0.8030, 0.7015 and 0.7657; DGL 0.7877, 0.6964 and 0.7691; DiskGNN 0.7987, 0.6986 and 0.7545) and `end_to_end_paper_s`, the end-to-end time by the rule of each system that the header gives (MillenniumAI 3.403 s, 14.453 s and 227.79 s; PyG 2.007 s, 75.431 s and 908.998 s; DGL 13.596 s, 91.231 s and 1,708.23 s; DiskGNN 6.121 s, 26.104 s and 77.938 s) |
| "Comparison to DiskGNN" | `diskgnn_runs.tsv`, `diskgnn_epochs.tsv`, `matched_cache_runs.tsv`, `variance_runs.tsv`, `first_run.tsv`, `amw2026/papers100m_baselines.tsv` | the ten runs `dv_r01` to `dv_r10` with DiskGNN's default 5 GB cache (`feature_cache_bytes`, `cpu_cache_bytes`, `gpu_cache_bytes`), of which `dv_r01` to `dv_r03` read from the USB drives (`read_bytes_usb`); over `dv_r04` to `dv_r10`: test 0.6555 +- 0.0019, best validation 0.6898 +- 0.0013, epoch 54.49 +- 1.66 s, preparation 358.0 s, packing peaks of 28,543 MiB of anonymous memory and 16,871 MiB of swap (means); MillenniumAI: test 0.6578 +- 0.0009, best validation 0.6900 +- 0.0006 and an epoch of 39.55 +- 0.15 s, with caches of `gpu_cache_mb` + `cpu_cache_mb` = 8,344 MB; DiskGNN's published 0.6591 and 0.6908; with DiskGNN's cache, 51.01 s against DiskGNN's 53.21 s on epochs 2 to 5; with the cache of MillenniumAI, DiskGNN 41.56 s (`r6_dg1`, `r6_dg2`) against 39.31 s; DiskGNN's training under 15 GiB (`d_mm`: `memory_max` 15G, `epochs` 0, `exit_code` 7); the projection of the first run, 675.8 s (11.3 min); a first run and a later run of each system, from `preparation_s` and `training_s` and from `first_run.tsv` |
| "Cost Breakdown" and figure `fig:variance` | `first_run.tsv`, `first_run_epochs.tsv`, `variance_runs.tsv`, `variance_epochs.tsv`, `diskgnn_runs.tsv`, `diskgnn_epochs.tsv`, `ablation_runs.tsv` | the first run: projection 11.3, sampling 10.6 and feature store 27.3 min, 1,512 mini-batches over 47,954,438 nodes (`total_batches`, `unique_nodes`); over three seeds: sampling 588.4 +- 11.6 s, feature store 1,686.4 +- 126.7 s, training 2,437.6 +- 27.0 s, an epoch of 48.19 s with validation (`epoch_wall_mean_s`) and 39.55 s of training (`epoch_train_mean_2_to_E_s`); the validation and the test evaluation, `epoch_s` minus `train_s` of `variance_epochs.tsv` on the epochs that print a test accuracy (`test_acc_at_best_val_so_far`) and on the others; the feature rows from the GPU cache and the host cache, `l1_hit_ratio` (0.859) and `l2_hit_ratio` (0.089), the rest from the blocks; the host-memory peaks, `peak_rss_anon_mib_projection` of `first_run.tsv` and `peak_rss_anon_mib_<stage>` of `variance_runs.tsv` (23.6, 10.7, 9.9 and 7.8 GiB); the GPU memory of training, `peak_vram_mib_reported`; on disk, `symmetric_slice_bytes`, `store_total_disk_mb` and `blocks_mb`; the builds that reuse the reordered copy, `f_b1` and `f_b2` of block V1 of campaign 2026-10-26-head-mejoras (855.7 and 855.3 s, `value_s` of `ablation_runs.tsv`), and the build without reordering, `f_f02` (953.8 s). In the figure: the time of each step of both systems (DiskGNN: `sampling_s`, `packing_s` and `training_s` of `dv_r04` to `dv_r10`), the memory peaks above, with `symmetric_slice_bytes` for the GPU memory of sampling, and the validation accuracy per epoch, `val_acc` of `variance_epochs.tsv` and `diskgnn_epochs.tsv` |
| "Comparison to General Frameworks" | `frameworks_small_runs.tsv`, `frameworks_small_epochs.tsv`, `amw2026/table2_runtime.tsv` | the runs of the tables above; the differences of accuracy, 0.8083 - 0.8030 = 0.53 points on Cora (MillenniumAI over PyG; the SD of MillenniumAI is 0.0084), 0.7015 - 0.6828 = 1.87 on ogbn-arxiv (PyG) and 0.7691 - 0.7605 = 0.86 on ogbn-products (DGL); DiskGNN's scoring of its checkpoints on ogbn-products, 1,359.5 s, 22.66 min (`scoring_s`); on ogbn-arxiv, 5.152 s from the import to the store build (`import_to_store_wall_s`), the training call 9.301 s (`training_wall_s`) and its 50 epochs 8.833 s (`train_seconds`); the Neo4j GDS times of 21 and 97 min (`amw2026/table2_runtime.tsv`); every feature row read from the GPU cache on the three graphs, `l1_hit_ratio` 1 in every row of `small_graphs_runs.tsv` |
| "Ablation Study", paragraph "Topology tiering" | `topology_tiering_runs.tsv` (`experiment` = `tiering_ablation`), `memory_budget_runs.tsv` (run `s16`) | CPU sampling in 1,025.8 s (17.10 min) with the four-tier store against 3,605.8 s (60.10 min) without it, 3.515 times, with the 95 % interval [3.041, 4.030] in the header of the file; NVMe reads of 0.51 against 2.54 TB (`read_bytes_data_disk`); the same fingerprint in the six runs; 932,067 nodes in L1 and 17,318,416 in L2 (`l1_nodes`, `l2_nodes`), and the lookups and neighbor entries of each tier (`l1_lookups` to `l3_lookups`, `l1_neighbors` to `l3_neighbors`): L1 and L2 answer 76.8 % of the 303,234,764 lookups and return 92.1 % of the entries; the GPU backend in 616.2 s with 16 workers under 16 GiB |
| "Ablation Study", table `tab:ablation` and paragraph "Other optimizations" | `ablation.tsv`, `ablation_runs.tsv`, `ablation_chain_runs.tsv` (final binary); `ablation_previous_binary.tsv`, `ablation_previous_binary_runs.tsv`, `ablation_previous_binary_versions.tsv` (the binary before the final one and the workshop code) | the 14 rows of the table: P07 (the node membership bitmap), SLICE_BAKE (the symmetric CSR written in the merge pass) and SLICE_COPY (the sequential copy of the CSR to GPU memory) are rows of `ablation.tsv` from campaign 2026-10-26-head-mejoras; P04, P13, P08, P05, P03, S06, T01, T02, T03b, T03a and F11 (block V1, the training row) are rows of `ablation_previous_binary.tsv`; `n_arm` gives the runs of each arm, and the header of each file gives the decision rule at the per-look level of three looks. In the paragraph: the bases of 678 s and 579 s are `base_mean_s` of P07 and SLICE_BAKE and of SLICE_COPY, and the 39.3 s is `base_mean_s` of the training row of F11 of campaign 2026-11-19-reablacion-c2, all in `ablation.tsv`; the 2.0x is P07 of `ablation.tsv`; the 1.7x, 1.6x, 5 % to 28 % (P03 and P08), 3.5x, 2.8x, 2.4x, 2.3x, 1.4x and 17 % are P04, P13, P03 and P08, S06, T01, T02, T03b, T03a and F11 of `ablation_previous_binary.tsv`; 662 against 1,978 s, 2.99x, is its row AMW of stage projection (`ablation_previous_binary_versions.tsv` gives each stage of both versions), and the rows AMW of sampling and training are equivalent; the build without the tiers is arm F01 (run `f_f01`, 27,836 MiB of anonymous memory, stopped at the time cap); the memory each procedure releases is in `ablation_chain_runs.tsv` (6,071 against 10,380 MiB after sampling, feature store peaks of 13,422 against 14,629 MiB), and its times are the rows PROCEDURE_RELEASE of `ablation.tsv`; the build without reordering, 954 s, is F02 (`f_f02`), the 1,339 s are the bases of block F of campaign 2026-10-26-head-mejoras (`base_mean_s` of STORE_RELEASE) and the 1,640 s the build of the first run (`feature_store_wall_s`); `l3_reads` is 0 in every training run |
| "Memory Budgets", table `tab:memory` | `memory_budget_runs.tsv`, `diskgnn_runs.tsv` (run `d_mm`) | with the default caches (store `h_f`), `epoch_train_mean_2_to_E_s` by `memory_max`: 39.43 s under 28 GiB (`h28a`, `h28b`), 39.12 s under 24 GiB and 38.93 s under 16 GiB (`h24*` and `h16*` of both campaigns); under 12 and 8 GiB, `h12a` and `h8a`, killed (`cgroup_oom_kills` 1, `epochs_done` 0); without the host cache (store `ha_f`, `cpuBudgetMb` 1, runs with `sampleCacheMb` 256), 56.70 s under 12 GiB (`ha12`) and 62.32 s under 8 GiB (`ha8`); without L1 (store `g0_f`), 938.95 s, epoch 2 of `g0_t7a` and `g0_t7b`, both stopped at the time limit after two epochs (`run_code` 10); an L1 of 8 or 12 GB (stores `g8_f`, `g12_f`), `run_code` 7 within three epochs, and the GPU memory of training, `peak_vram_mib_reported`; DiskGNN's split of a 10 GB budget (store `z10_f`), 43.38 s; projection, sampling and feature store under 16 GiB in 653.1, 616.2 and 1,372.4 s, and killed under 8 GiB (block C); DiskGNN under a cap, the header of `memory_budget_runs.tsv` and `d_mm` |
| "Scalability", table `tab:scalability` | `small_graphs_runs.tsv` (rows with `configuration` = `papers100m`), `products_runs.tsv`, `products_epochs.tsv`, `first_run.tsv`, `variance_runs.tsv`, `embeddings_cost.tsv`, `topology_tiering_runs.tsv` (rows `worker_scaling`) | for Cora, ogbn-arxiv and ogbn-products, three seeds each: `projection_wall_s`, `sampling_wall_s`, `feature_store_wall_s`, `epoch_train_mean_2_to_E_s`, `training_wall_s` and `test_acc_at_best_val` (0.7937 +- 0.0081, 0.7049 +- 0.0009 and 0.7824 +- 0.0010); for ogbn-papers100M, the projection of the first run, which the three seeds reuse, and the other columns over the seeds of `variance_runs.tsv`; the mini-batches (`total_batches`), the nodes they touch (`unique_nodes`) and the labelled nodes of ogbn-papers100M (`seed_nodes` of `embeddings_cost.tsv`); the test evaluation of the ogbn-products epochs that improve the validation accuracy (`products_epochs.tsv`); the largest `peak_rss_anon_mib_<stage>`, `peak_vram_mib_reported`, and `store_total_disk_mb` + `blocks_mb` on disk; CPU sampling of ogbn-papers100M with 2, 4, 8, 16 and 20 workers in 5,003, 2,800, 1,640, 1,044 and 885 s (`compute_s`) |
| "Sampling Inside a Graph Database", table `tab:indb` and the paragraphs on Cora, ogbn-arxiv and ogbn-products | `indb_runs.tsv` | the pipeline of Pekkari et al. (APOC sampler on the CPU and on the GPU, Java sampler on the GPU) and MillenniumAI with the same small model: accuracy `test_acc_at_best_val`; the "50 epochs" column `epochs50_s`; the whole run `whole_run_s` (Cora 49.69, 51.50 and 5.954 s); the online sampling and loading of the pipeline `online_sampling_s` (Cora 2.94 s on the CPU; ogbn-arxiv 2,885.4 s, 48.1 min) and its evaluation `evaluation_s` (Cora 12.02 s); the imports `import_s` (Neo4j 2.52 s on Cora and 60.14 s on ogbn-arxiv, MillenniumAI 0.601 and 1.616 s); the stages of MillenniumAI (`projection_s`, `sampling_s`, `feature_store_s`, `preparation_s`, `train_seconds`; an epoch of ogbn-arxiv is `train_seconds` / 50, 0.81 s); GPU use `gpu_sm_mean_pct` (ogbn-arxiv 0.094 % for the pipeline on the GPU, 20.64 % for MillenniumAI); peaks `peak_rss_gib`; on ogbn-products the training steps `steps_s` (17.418, 17.232 and 15.245 h for CPU/APOC, GPU/APOC and GPU/Java), the requests for topology and features `topo_fetch_s` and `feat_fetch_s` (14.461 and 1.634 h on the CPU), the optimizer steps `updates` (76,850), the test passes `test_passes` (20, 21, 26 and 22) and their time `test_eval_s` (8.175 h on the CPU), the training and validation of MillenniumAI `train_epochs_rounded_s` and `val_epochs_rounded_s` (229.2 and 44.8 s), and its preparation from the start of the import to the end of the feature store in `commands.jsonl` of `logs/indb/products_multiseed_54hU7LIU/seed-042/millenniumai/millenniumai/` (413.3 s) |
| "Sampling Inside a Graph Database", the paragraph on ogbn-papers100M | `indb_papers100m.tsv`, `variance_runs.tsv` | run_36 of 2026-10-30: 123 mini-batches in 6,629.87 s (`training_duration_s`), 53.90 s each (`s_per_batch`), of which 32.69 s are requests for the sampled topology and 20.58 s fetches of its features (`topo_fetch_s` and `feat_fetch_s` over 123), the model 0.037 s per mini-batch on average (`model_processing_s` over 123), and an epoch of 1,179 mini-batches, 17.65 h (`batches_full_epoch`, `extrapolated_epoch_h`); the 39.5 s of MillenniumAI is `epoch_train_mean_2_to_E_s` of `variance_runs.tsv` |
| "Using the Embeddings in the Database" and listing `lst:hybrid` | `embeddings_cost.tsv`, `hybrid_queries.tsv`, `hybrid_exactness.tsv` | 1,546,783 embeddings written back in 479.5 s (`write_back_wall_s`), of which the inserts take 6.3 s (`write_ms`) and add 1,585,880,912 bytes (`property_bytes_added`, 1.48 GiB), and indexed in 564.6 s into an index of 459,681,585 bytes (`index_build_wall_s`, `index_file_bytes`, 438.4 MiB), from the checkpoint of run `t01_s42` of `amw2026/papers100m_training_runs.tsv`; 540 hybrid queries with three algorithms, their median latency (`latency_s`) and how exact they are. The listing has the form of the queries of algorithm B (query-and-select) in `consultas.log.gz` of `logs/embeddings/h_015/`, with other names for the index and the property |
| "Conclusions" | `first_run.tsv` and the rows above | store, blocks and CSR take 112,445 + 23,603 MiB plus 12.85 GiB, 145.7 GiB, 2.75 times the 52.96 GiB of the feature matrix; embeddings of width 256 for the 111,059,956 nodes, 105.9 GiB; the difference of accuracy with PyG and DGL in `tab:accuracy`, at most 1.87 points; the end-to-end time on Cora, PyG 2.007 s and MillenniumAI 3.403 s (`frameworks_small_runs.tsv`); the slowdowns of `tab:ablation` other than topology tiering, from 1.05x (P03) to 3.45x (S06) |

```bash
# tab:accuracy and "Comparison to DiskGNN": MillenniumAI over the three seeds, DiskGNN over dv_r04 to dv_r10
python3 results/summarize.py results/vldb2027/variance_runs.tsv test_acc_at_best_val best_val_acc epoch_train_mean_2_to_E_s
python3 results/summarize.py results/vldb2027/diskgnn_runs.tsv test_acc_at_best_val best_val_acc epoch_mean_2_to_E_s \
    preparation_s training_s peak_rss_anon_mib_packing peak_swap_mib_packing --where run~dv_r --where read_bytes_usb=0

# "Comparison to DiskGNN": each system with the cache of the other, epochs 2 to 5, and DiskGNN under 15 GiB
python3 results/summarize.py results/vldb2027/matched_cache_runs.tsv epoch_train_mean_2_to_5_s --where stage=training \
    --by cache
python3 results/summarize.py results/vldb2027/diskgnn_runs.tsv epoch_mean_2_to_5_s --where run~dv_r --where read_bytes_usb=0
python3 results/summarize.py results/vldb2027/diskgnn_runs.tsv epoch_mean_2_to_5_s --where run~r6_dg
python3 results/summarize.py results/vldb2027/diskgnn_runs.tsv epochs exit_code --where run=d_mm

# tab:runtime, "Cost Breakdown" and "System Overview": the first run (one row)
python3 results/summarize.py results/vldb2027/first_run.tsv projection_wall_s sampling_wall_s feature_store_wall_s \
    preparation_wall_s training_wall_s first_run_wall_s total_batches unique_nodes symmetric_slice_bytes \
    store_total_disk_mb blocks_mb gpu_cache_mb peak_rss_anon_mib_projection

# "Cost Breakdown": the three seeds, then the epochs that evaluate the test split (they print a test accuracy) and the others
python3 results/summarize.py results/vldb2027/variance_runs.tsv sampling_wall_s feature_store_wall_s training_wall_s \
    epoch_wall_mean_s l1_hit_ratio l2_hit_ratio peak_rss_anon_mib_sampling peak_rss_anon_mib_feature_store \
    peak_rss_anon_mib_training peak_vram_mib_reported
python3 results/summarize.py results/vldb2027/variance_epochs.tsv epoch_s train_s --where 'test_acc_at_best_val_so_far!='
python3 results/summarize.py results/vldb2027/variance_epochs.tsv epoch_s train_s --where 'test_acc_at_best_val_so_far='

# "Cost Breakdown" and "Other optimizations": builds that reuse the reordered copy or skip it, and the bases of block F
python3 results/summarize.py results/vldb2027/ablation_runs.tsv value_s --where campaign=2026-10-26-head-mejoras \
    --where stage=F --by run

# "Offline Sampling", "Topology tiering" and "Scalability": sampling time, NVMe reads and tiers of each experiment
python3 results/summarize.py results/vldb2027/topology_tiering_runs.tsv compute_s read_bytes_data_disk l1_nodes l2_nodes \
    l1_lookups l2_lookups l3_lookups l1_neighbors l2_neighbors l3_neighbors --where experiment=tiering_ablation --by variant
python3 results/summarize.py results/vldb2027/topology_tiering_runs.tsv compute_s --where experiment=worker_scaling --by workers
python3 results/summarize.py results/vldb2027/topology_tiering_runs.tsv compute_s --by run

# tab:ablation: the three rows of the final binary, then the eleven rows of the earlier binary
for a in P07 SLICE_BAKE SLICE_COPY; do
  python3 results/summarize.py results/vldb2027/ablation.tsv ratio ratio_lo ratio_hi n_arm base_mean_s \
      --where campaign=2026-10-26-head-mejoras --where arm=$a --by arm
done
for s in projection sampling training; do
  python3 results/summarize.py results/vldb2027/ablation_previous_binary.tsv ratio ratio_lo ratio_hi n_arm base_mean_s \
      --where stage=$s --by arm
done
python3 results/summarize.py results/vldb2027/ablation_previous_binary.tsv ratio ratio_lo ratio_hi n_arm base_mean_s \
    --where arm=F11 --where block=V1 --by metric

# "Other optimizations": the base of training, the workshop version, the build without tiers, the memory released
python3 results/summarize.py results/vldb2027/ablation.tsv base_mean_s ratio --where arm=F11 --by metric
python3 results/summarize.py results/vldb2027/ablation_previous_binary_versions.tsv mean_s --by version --where phase=projection
python3 results/summarize.py results/vldb2027/ablation_runs.tsv peak_rss_anon_mib --where run=f_f01
python3 results/summarize.py results/vldb2027/ablation_chain_runs.tsv rss_anon_mib_after_sampling \
    peak_rss_anon_mib_feature_store --by switches

# tab:memory: the default caches by cap, the store without the host cache by cap, then each store of other cache sizes
python3 results/summarize.py results/vldb2027/memory_budget_runs.tsv epoch_train_mean_2_to_E_s epochs_done \
    cgroup_oom_kills --where stage=training --where store_run=h_f --by memory_max
python3 results/summarize.py results/vldb2027/memory_budget_runs.tsv epoch_train_mean_2_to_E_s \
    --where store_run=ha_f --by memory_max
python3 results/summarize.py results/vldb2027/memory_budget_runs.tsv epoch_train_mean_2_to_E_s epochs_done run_code \
    peak_vram_mib_reported --where stage=training --by store_run

# "Memory Budgets": projection, sampling and feature store under 16 and 8 GiB
python3 results/summarize.py results/vldb2027/memory_budget_runs.tsv call_wall_s run_code --where block=C --by run

# tab:scalability: Cora and ogbn-arxiv, then ogbn-products (ogbn-papers100M: first_run.tsv and variance_runs.tsv above)
python3 results/summarize.py results/vldb2027/small_graphs_runs.tsv projection_wall_s sampling_wall_s \
    feature_store_wall_s epoch_train_mean_2_to_E_s training_wall_s test_acc_at_best_val total_batches \
    peak_rss_anon_mib_training peak_vram_mib_reported store_total_disk_mb blocks_mb \
    --where configuration=papers100m --by dataset
python3 results/summarize.py results/vldb2027/products_runs.tsv projection_wall_s sampling_wall_s feature_store_wall_s \
    epoch_train_mean_2_to_E_s training_wall_s test_acc_at_best_val total_batches peak_rss_anon_mib_training \
    peak_vram_mib_reported store_total_disk_mb blocks_mb
python3 results/summarize.py results/vldb2027/products_epochs.tsv epoch_s train_s --where 'test_acc_at_best_val_so_far!='

# tab:accuracy and tab:runtime, Cora, ogbn-arxiv and ogbn-products: one block per graph, one line per system
for d in Cora ogbn-arxiv ogbn-products; do
  python3 results/summarize.py results/vldb2027/frameworks_small_runs.tsv test_acc_at_best_val end_to_end_paper_s \
      --where in_paper=yes --where dataset=$d --by system
done

# "Comparison to General Frameworks": the stages of MillenniumAI on ogbn-arxiv, DiskGNN's scoring on ogbn-products
python3 results/summarize.py results/vldb2027/frameworks_small_runs.tsv import_to_store_wall_s training_wall_s \
    train_seconds --where dataset=ogbn-arxiv --where system=MillenniumAI
python3 results/summarize.py results/vldb2027/frameworks_small_runs.tsv scoring_s --where dataset=ogbn-products \
    --where system=DiskGNN

# tab:indb: one block per graph, one line per system (minutes and hours are epochs50_s / 60 and / 3600)
for d in Cora ogbn-arxiv ogbn-products; do
  python3 results/summarize.py results/vldb2027/indb_runs.tsv test_acc_at_best_val epochs50_s whole_run_s \
      --where dataset=$d --by system
done

# "Sampling Inside a Graph Database": the stages and resources of each system on each graph
python3 results/summarize.py results/vldb2027/indb_runs.tsv import_s projection_s sampling_s feature_store_s \
    preparation_s train_seconds online_sampling_s evaluation_s gpu_sm_mean_pct peak_rss_gib --where dataset=Cora --by system
python3 results/summarize.py results/vldb2027/indb_runs.tsv import_s projection_s sampling_s feature_store_s \
    train_seconds online_sampling_s gpu_sm_mean_pct peak_rss_gib --where dataset=ogbn-arxiv --by system
python3 results/summarize.py results/vldb2027/indb_runs.tsv steps_s topo_fetch_s feat_fetch_s updates test_passes \
    test_eval_s sampling_s feature_store_s train_epochs_rounded_s val_epochs_rounded_s peak_rss_gib \
    --where dataset=ogbn-products --by system

# "Sampling Inside a Graph Database", ogbn-papers100M, and the 18 h per epoch of "Scale" (one row)
python3 results/summarize.py results/vldb2027/indb_papers100m.tsv training_duration_s s_per_batch topo_fetch_s \
    feat_fetch_s batch_fetch_s model_processing_s batches_full_epoch extrapolated_epoch_h

# "Using the Embeddings in the Database": the write-back and the index, then the median latency per algorithm and template
python3 results/summarize.py results/vldb2027/embeddings_cost.tsv seed_nodes nodes_written write_back_wall_s write_ms \
    property_bytes_added index_build_wall_s index_file_bytes
python3 results/summarize.py results/vldb2027/hybrid_queries.tsv latency_s --where template=h1 --by algorithm
python3 results/summarize.py results/vldb2027/hybrid_queries.tsv latency_s --where template=h2 --by algorithm
python3 results/summarize.py results/vldb2027/hybrid_exactness.tsv recall --by algorithm
```

### Not in vldb2027/

- **The full telemetry of the runs** (CPU, memory, disk and GPU sampled every second), except for the runs under
  `logs/small_graphs/`, the memory samples of the six block K runs (`rss.tsv`, and for `k_c01` also the GPU samples
  in `gpu.csv`) and the memory, GPU and disk samples of the ogbn-papers100M run of the pipeline of Pekkari et al.
  (`stage/` in `logs/indb/overnight_papers_20261030_200906/run_36_2026-10-30/`); the runs under
  `logs/frameworks_small/` and `logs/indb/` keep the summary their harness made of it (`resources.json`). The
  samples and feature stores themselves are not included either. The checkpoint of the first run is an asset of the
  release `vldb2027` (`best_model.pt`, described in its `CHECKPOINT.md`).
- **Scripts.** The scripts that launched the campaigns and checked the machine before each run, those that ran PyG,
  DGL and Neo4j GDS, the code of the pipeline of Pekkari et al., and the scripts that turned the raw logs into the
  rows of these files are not published. The wrapper through which DiskGNN trained on ogbn-papers100M and our scoring
  script for its checkpoints are in [reproducibility/vldb2027/diskgnn/](../reproducibility/vldb2027/diskgnn/); the
  adapter through which DiskGNN trained on the three smaller graphs (`run_one.sh`, `seeded_run.py`, `capture.py`,
  `evaluate.py`, `prepare_cora.py`) is copied into each `logs/frameworks_small/<dataset>/seed-<NNN>/DiskGNN/` folder;
  the queue script that started the ogbn-papers100M run of the pipeline and its two configuration files are in
  `logs/indb/overnight_papers_20261030_200906/` (`queue.sh`, `pipeline_config_cbc1512/`).

From `amw2026/`, the submission takes the Neo4j GDS rows of tables `tab:accuracy` and `tab:runtime`, the out-of-memory
outcomes of PyG, DGL and Neo4j GDS on ogbn-papers100M, and DiskGNN's published accuracy; the checkpoint behind the
embeddings comes from a training run of that folder. The MillenniumAI cell of ogbn-papers100M in `tab:accuracy` comes
from `variance_runs.tsv`.

### Raw logs

`vldb2027/logs/<experiment>/<run>/` holds the logs of a run as the measurement harness wrote them, unedited, so they
carry the paths of the measurement machine, which include its user name, the host name of the machine in the header of
each `pidstat.txt`, and keys and values in Spanish. The two exceptions, `logs/frameworks_small/` and `logs/indb/`, are
described at the end of this section. The folder of a run of MillenniumAI in the other folders holds:

| File | Content |
|---|---|
| `resumen.txt` | summary of the run, one `key=value` per line: `binario_sha256` (the binary), `llamada1_pared_s` (wall time of the call), `yield_*` (every value the procedure returned), `pico_rss_anon_mib` and `pico_vm_swap_mib` (memory peaks), `leidos_bytes_*` (bytes read per drive) |
| `servidor.log` | log of the server during the run (`servidor.log.gz`, compressed, in `logs/embeddings/` and `logs/ablation_previous_binary/`) |
| `consultas.log` | the exact text of the call and the answer the server sent (`consultas.log.gz` in `logs/embeddings/`) |
| `ablation.txt` | the switches the server declared, with their values |
| `llamada1.txt` | the raw answer of the call; a run that sends several calls to one server has `llamada2.txt` to `llamada4.txt` too. `logs/embeddings/` has none: its calls are in `llamadas.tsv` |

Where a results file has a `log_dir` or `log_dirs` column, it names the folder of each of its rows as a path from the
root of this repository.

The folders under `logs/small_graphs/` also hold what the harness sampled about once per second while the stage ran:

| File | Content |
|---|---|
| `cgroup.tsv` | memory in use and swap of the server's control group, with its memory events |
| `rss.tsv` | resident memory of the server process |
| `gpu.csv` | utilization, memory in use, power draw and temperature of the GPU, as nvidia-smi reports them |
| `meminfo.tsv` | available memory, page cache, dirty pages and swap of the machine |
| `vmstat.txt`, `psi.txt` | CPU, input and output and pressure of the machine |
| `pidstat.txt` | CPU, page faults, memory and disk traffic of the server process |
| `disco.tsv` | free space of the two drives |
| `fases.txt` | the lines of the server log that mark phases and epochs |
| `marcas.tsv` | the time of each step of the harness around the call |

Some folders hold other files:

| Folder | File | Content |
|---|---|---|
| the six block K runs, `logs/ablation/2026-10-26-head-mejoras/k_*/` | `etapas.tsv`, `llamadas.tsv`, `rss.tsv`; `gpu.csv` in `k_c01` only | the wall time and the exit code of each call, its start and end, the memory of the server sampled about once per second, and in `k_c01` the GPU as nvidia-smi reports it; `ablation_chain_runs.tsv` and `first_run.tsv` take their per-stage peaks from them |
| `logs/diskgnn/` | `resumen.txt` and, where the run had that step, `muestreo.log`, `empaquetado.log`, `entreno.log.gz`, `puntuacion.log` | DiskGNN's own output for sampling, packing and training, and the output of the scoring script; no MillenniumAI server ran, so these folders have none of the files above but `resumen.txt` |
| `logs/embeddings/` | `llamadas.tsv` | one row per call of the server: start, end, wall time, exit code and rows returned |
| `logs/embeddings/` | `hibridas.tsv`, `hibridas_exactitud.tsv`, `anclas_hibridas.tsv` | the campaign's own tables of the hybrid queries, which `hybrid_queries.tsv` and `hybrid_exactness.tsv` translate |
| `logs/embeddings/` | `w04_indexadas.tsv` | the ten nearest neighbours the index returned for each of 1,000 anchors, with the latency of the lookup |

Names of campaigns, runs and keys are the internal labels of the measurement harness, in Spanish. The words they use:
`brazo` arm (of the ablation; the projection of the first run was named `brazo_proyeccion`), `mejoras` improvements,
`reablacion` repeated ablation, `memoria` memory, `topologia` topology, `escala` scaling, `posterior` later,
`hibridas` hybrid queries, `reproducibilidad` reproducibility, `chicos` small graphs, `papers` and `amw` the
configuration of the ogbn-papers100M runs and the one of the workshop tables, `dg` DiskGNN, `muestreo` sampling,
`empaquetado` packing, `entreno` training, `puntuacion` scoring, `llamada` call, `consultas` queries, `servidor`
server, `pared` wall time, `pico` peak, `leidos` read, `vaciado` page cache dropped, `alcance` the systemd scope of
the run. `head` names the development code at the time of the campaign (in the campaigns of the final binary, that
binary), and `7jdo` is an internal identifier of the measurement work.

`logs/frameworks_small/` and `logs/indb/` hold the logs of the campaigns behind `frameworks_small_*.tsv`,
`indb_runs.tsv` and `indb_papers100m.tsv`. Other harnesses wrote them, with other files and labels, which the
README.md of each folder describes. They are published with one kind of edit: absolute paths, user names, the host
name, one network address, the GPU's UUID and a numeric user id are replaced by placeholders, always the same way and
in the order of the table below, so a longer path is replaced before the mount point it starts with, and nothing else
is changed, line endings included. The SHA-256 of every original file is kept outside this repository, so each
published file can be traced to its original.

| Folder | Original text | Published as |
|---|---|---|
| `logs/frameworks_small/` | the folder of a thesis dataset on the data drive (the Cora features and graph) | `<data>/graphdata/<thesis_data>` |
| | our working folder on the data drive | `<work>` |
| | the mount point of the data drive | `<data>` |
| | the mount point of an external drive, in early provisioning lines of `campaign/ready.log` | `<usb>` |
| | a user's home folder | `<home>` |
| | the UUID of the GPU, in the provisioning probes of `campaign/ready.log` | `<gpu_uuid>` |
| `logs/indb/` | our working folder on the data drive | `<data2>` |
| | the mount point of the data drive | `<data>` |
| | the home folder of the user who ran the pipeline | `<home>` |
| | that user name, elsewhere | `<user>` |
| | our user name, elsewhere | `<user2>` |
| | the host name of the machine | `<host>` |
| | the broadcast address of the local network that Neo4j prints at start | `<ip>` |
| | the numeric user id in the cgroup paths `user-<uid>.slice` and `user@<uid>.service` | `<uid>` |

`<work>` in the first folder and `<data2>` in the second are the same folder. In `logs/indb/`, the files named
`trainer/measurements_by_epoch.tsv` are derived from the pipeline's event file, not copied (its README.md says how),
and `run_36_2026-10-30/measurements.csv.gz` is the original file compressed.
