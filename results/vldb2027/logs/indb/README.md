# logs/indb

Raw logs of the runs behind `indb_runs.tsv` (table `tab:indb` and Section "Sampling Inside a Graph Database") and
`indb_papers100m.tsv` (the ogbn-papers100M paragraph of that section and the 18 h per epoch of Section "Scale"). The
headers of those two files say what each run is and how every column comes from these logs.

## Substitutions

These logs were written on the measurement machine and carry its paths. They are published with the following
substitutions, applied in this order to every file, and no other change:

| Original text | Published as |
|---|---|
| the path of our own work folder on the data drive | `<data2>` |
| the mount point of the data drive | `<data>` |
| the home folder of the user who ran the pipeline | `<home>` |
| that user name, elsewhere | `<user>` |
| our user name, elsewhere | `<user2>` |
| the host name of the machine | `<host>` |
| the broadcast address of the local network that Neo4j prints at start | `<ip>` |
| the numeric user id of the account in the cgroup paths `user-<uid>.slice` and `user@<uid>.service` | `<uid>` |

The SHA-256 of every original file is kept outside this repository, so each published file can be checked against its
original. `measurements_by_epoch.tsv` is the only derived file (see below), and
`overnight_papers_20261030_200906/run_36_2026-10-30/measurements.csv.gz` is the original compressed.

## Folders

| Folder | Runs | Row of the TSV |
|---|---|---|
| `cora_multiseed_jaqlc2pz/seed-<NNN>/{neo4j_cpu,neo4j_gpu,millenniumai}/` | Cora, ten seeds: the pipeline with the Cypher (APOC) sampler on the CPU and on the GPU, and MillenniumAI | `indb_runs.tsv`, dataset Cora |
| `arxiv_multiseed_cl8c1nrg/seed-<NNN>/{neo4j_cpu,neo4j_gpu,millenniumai}/` | ogbn-arxiv, the same three systems and seeds | `indb_runs.tsv`, dataset ogbn-arxiv |
| `table7_java_udp_5nx8o4ce/{cora,arxiv}/seed-<NNN>/neo4j_java_udp/` | the pipeline with the Java sampler on the GPU, ten seeds of each graph | `indb_runs.tsv`, system GPU/Java |
| `products_neo4j_cpuset42_v89Nfq8s/seed-042/{neo4j_cpu,neo4j_gpu}/` | ogbn-products, the pipeline with the APOC sampler | `indb_runs.tsv`, dataset ogbn-products |
| `products_java_udp_cpuset42_9UK1Ujpt/seed-042/neo4j_java_udp/` | ogbn-products, the pipeline with the Java sampler | `indb_runs.tsv`, dataset ogbn-products |
| `products_multiseed_54hU7LIU/seed-042/millenniumai/` | ogbn-products, MillenniumAI (its audit is `products_neo4j_cpuset42_v89Nfq8s/native-audit.json`) | `indb_runs.tsv`, dataset ogbn-products |
| `overnight_papers_20261030_200906/run_36_2026-10-30/` | ogbn-papers100M, the pipeline on the GPU, 123 mini-batches | `indb_papers100m.tsv` |

The top of each campaign folder holds the records of the campaign that exist for it: `campaign.json` (the planned
runs), `campaign-result.json`, `launch.log`, `timing-contract.txt` (what each timer covers), `resource_policy.json`
(cores, threads, memory cap of the services), `preparation-validation.json` and `dataset_manifest.json`, and, for the
Java campaign, `table7-per-seed.csv` and `table7-result.json` per graph (its own summary). The products folders also
hold the records that tie the three ogbn-products campaigns together (`provenance.json`, `retry-admission.json`,
`graph-snapshot-source.json`, `native-audit.json`).

## Files of a run

Each run folder holds `job.json` (seed and mode), `state.json` (status, exit code, end time), `operational.json` (the
whole-run timer) and `resources.json` (sampled CPU, memory and GPU summary). Under the mode folder:

| File | Content |
|---|---|
| `commands.jsonl` | one line per command or query of the run, with its arguments and wall time; the phases `import`, `projection`, `sampling`, `materialization`, `feature-store` and `training` are the time columns of `indb_runs.tsv` |
| `import.log`, `import-validation/import_validation.json`, `import-reused.json` | the import of the graph, its verification and its times, or the record that the run reused a verified database |
| `prepare-server.log`, `train-server.log` | the database server of the preparation and of the training (Neo4j's console output, or MillenniumAI's server log with one line per epoch) |
| `training.log`, `result.json` | the output of the pipeline's trainer and its summary: accuracies, best epoch, online sampling time, every evaluation |
| `trainer/config.json`, `trainer/epochs.csv`, `trainer/evaluation_stages.csv` | the trainer configuration, one row per epoch, one row per evaluation pass |
| `trainer/measurements_by_epoch.tsv` | derived: the pipeline's event file `trainer/measurements.csv` reduced to one row per epoch (the monotonic start and end of the epoch, its updates, and the sums of batch fetch and batch processing intervals and of the counters `topo_fetch_ms`, `feat_fetch_ms`, `feat_x_etl_ms`, `feat_x_etl_parse_ms` and `topo_etl_ms` inside the epoch, in seconds, with the number of events) and a last row `outside_epochs` with the same counters outside every epoch (the evaluations). The event file itself (1.3 MB per run on Cora, 43 MB on ogbn-arxiv, 250 MB on ogbn-products) is not included |
| `millenniumai/*.gql`, `millenniumai/*.csv` | the exact queries MillenniumAI ran and the rows each one returned |
| `millenniumai/verify-import.log`, `export-sample.log`, `pack-validation.json` | the harness checks of the imported graph and of the sampled mini-batches |
| `ldd.log` (in the run folder) | the libraries the MillenniumAI binary loaded, among them its own LibTorch 2.7.0 |

Not included: the checkpoints, the databases, the evaluation subgraphs shared by the systems of a seed, the per-batch
host stages and per-batch profiles, the per-sample resource, GPU and monitor traces, and Neo4j's own `debug.log`.

`overnight_papers_20261030_200906/` holds the run folder of the pipeline (`config.json`, `measurements.json`,
`measurements.csv.gz`, `validation_accuracies.csv`, `train_profile.txt`), the files of its queue stage in `stage/`
(`run.log`, `summary.txt`, `timing.txt`, `exit_status.txt`, `result_dir.txt`, and `memory.csv`, `gpu.csv` and `disk.csv`,
which `queue.sh` sampled: time, MemAvailable and SwapFree in kB every 5 s; nvidia-smi timestamp, utilization.gpu,
memory.used and memory.total every second; free space in kB of the drive of the queue's working folder, the root
drive, every 30 s), the queue itself (`queue.sh`,
`queue.log`, `resources.log`, `memory_recommendation.txt`, `FINAL_SUMMARY.txt`), the consolidation the pipeline's
author made of it (`final_consolidation/`), the record of the import of the graph into Neo4j (`import/`), and the two
configuration files of the run as a later commit of the pipeline adds them (`pipeline_config_cbc1512/`).

## Labels

The names of folders, modes and keys are the labels of the harness. `neo4j_cpu` and `neo4j_gpu` are the pipeline with
the Cypher (APOC) sampler on the CPU and on the GPU, `neo4j_java_udp` the pipeline with its Java procedure (a
user-defined procedure of Neo4j) on the GPU, `millenniumai` MillenniumAI. `table7` is the harness's name for the Java
campaign, `cpuset42` marks the ogbn-products campaigns pinned to cores 2 to 7 with seed 42, `first` and
`first-recovery` the first 50-epoch run of a campaign and its recovery, `full` the full run after a smoke test.
