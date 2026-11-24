# Results

The measured numbers behind the tables and figures of the papers below, as tab-separated files (TSV). Each file opens
with `#` lines that say which table, figure or paragraph it backs and how every column was obtained. The files
summarize the runs: one row per run (or per epoch of a run), the value the paper prints, and how one becomes the
other. The raw logs of the runs are not included.

| Folder | Paper | Status |
|---|---|---|
| [`amw2026/`](amw2026/) | *Native Graph Neural Network Training in MillenniumDB*, AMW 2026 (camera-ready version) | complete |

Every file that reports a training run gives, per run, the test accuracy at the epoch with the best validation
accuracy, the best validation accuracy and that epoch, so the accuracy of every table can be recomputed from the
rows. The header of each file says whether its epoch numbers start at 0 or at 1.

## Recomputing a figure

`summarize.py` prints the count, mean, sample standard deviation, minimum and maximum of any numeric column, with
optional filters and grouping. It needs only Python 3.

```bash
# AMW 2026, Table 1, ogbn-papers100M: test accuracy at the best-validation epoch over the ten sampling seeds
python3 results/summarize.py results/amw2026/papers100m_training_runs.tsv \
    test_acc_at_best_val best_val_acc --where 'group~sampling_seed'

# AMW 2026, Table 1, Cora: one line per system
python3 results/summarize.py results/amw2026/small_graphs_runs.tsv test_acc_at_best_val \
    --where dataset=Cora --where in_table1=yes --by system

# AMW 2026, training time and epoch time over the 19 training runs
python3 results/summarize.py results/amw2026/papers100m_training_runs.tsv train_call_wall_s mean_epoch_s
```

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
| `baselines_memory_log.txt` | the kernel and systemd log lines that show which of those runs had a memory limit and which were killed because the machine ran out of memory |
| `hybrid_queries.tsv` | the write-back, the HNSW index and the hybrid queries of the camera-ready version |

The paper's figures are the means and spreads of these rows: for example, the 0.6579 +- 0.0009 of Table 1 is the
mean and sample standard deviation of `test_acc_at_best_val` over the ten rows of `papers100m_training_runs.tsv`
whose `group` contains `sampling_seed` (the same ten values as `figure2_test_accuracy.tsv`). Where a recomputed
value differs from the printed one in the last digit, the file's header says so.

The ogbn-papers100M runs follow
[Reproducing-AMW-2026.md](../docs/MillenniumDB.wiki/Reproducing-AMW-2026.md), with the sampling seed of step 2
changed for each of the ten runs (7, 42, 123, 133, 555, 777, 1001, 2024, 4242, 31337; training seed 42).

