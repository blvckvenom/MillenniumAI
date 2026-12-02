# Logs of the comparison with general frameworks on the smaller graphs

The raw logs behind `frameworks_small_runs.tsv` and `frameworks_small_epochs.tsv`: one folder per run, named as the
`run` column, `<dataset>/seed-<NNN>/<system>/`, and the campaign files in `campaign/`. `Cora/seed-<NNN>/MillenniumAI/`
holds the runs of the follow-up `cora-planetoid-50e` (Planetoid public split, the rows with `in_paper` = `yes`);
`Cora/seed-<NNN>/MillenniumAI-positional-split/` holds the earlier Cora runs of MillenniumAI in the same campaign, on
the positional split (the rows with `in_paper` = `no`).

## What was changed in these files

The files are copies of the measurement harness's own output, byte for byte, with one kind of edit: absolute paths of
the measurement machine and the hardware identifier of its GPU are replaced by placeholders, always the same way, in
this order, and nothing else is changed (line endings included).

| Original text | Published as |
|---|---|
| the folder of a thesis dataset under the data drive (the Cora features and graph) | `<data>/graphdata/<thesis_data>` |
| the working folder of one user on the data drive | `<work>` |
| the mount point of the data drive | `<data>` |
| the mount point of an external drive named in early provisioning lines of `ready.log` | `<usb>` |
| a user's home folder | `<home>` |
| the UUID of the GPU that nvidia-smi prints in the provisioning probes of `ready.log` | `<gpu_uuid>` |

So `<work>/mdb_mej_lanzar/build/Release/bin/mdb` is the binary of every MillenniumAI run (SHA-256 `73af42cd…`, see
the header of `frameworks_small_runs.tsv`), and `<data>/graphdata/pvldb/table2_amw_50e_KnCSuLAV/` is the root of the
campaign. The SHA-256 of every original file is kept outside this repository, so each copy can be traced to its
source.

## What each run folder holds

| System | Files |
|---|---|
| all | `result.json` (accuracy, times and epochs as the harness summarized them), `state.json` (status, start and end), `cgroup-memory.json` (limit, peak, memory events and swap of the run's systemd service, before and after the run), `resources.json` (CPU, summed RSS and GPU utilization the harness sampled) |
| MillenniumAI | `native/import-command.json`, `native/import.log`; per stage `P` (projection), `S` (sampling), `F` (feature store) and `T` (training): `server-command.json`, `server.log`, `00/query.gql` (the call), `00/result.csv` (its YIELD), `query_log/*.jsonl` (the server's query log); `native/phases.json` (wall time of the import, of each stage server and of each call, with the YIELD values) |
| PyG, DGL | `framework.csv` (configuration, accuracy, stage times), `framework.log` (one line per epoch), `workspace/logs/*.log` (the script's own log) |
| DiskGNN | `diskgnn.log` (the stages and their times), `diskgnn.csv`, `curve_<dataset>.csv` (validation and test accuracy of every epoch's checkpoint), `logs/<dataset>_s<seed>_{sample,pack,train,eval}.log`, `logs/.t_*` (the seconds of each stage), `logs/csv/*.csv` (DiskGNN's own stage records), and the adapter that ran: `run_one.sh`, `seeded_run.py`, `capture.py`, `evaluate.py`, `prepare_cora.py` |

`campaign/` holds `resource_policy.json` (the CPU pool and the memory limit), `plan-50e.json` (the 36 jobs),
`ready.log` (provisioning and the library versions of the baselines), `effective-native.json` (the MillenniumAI inputs
and the binary hash recorded before the runs), `native-projection-check.json`, `campaign-result.json`,
`supervisor.log`, the campaign's own aggregate `summary/summary.csv` and `summary/per-seed.csv` (written before the
follow-up, so their MillenniumAI Cora row is the positional split), and the follow-up's `split-proof.json`,
`status.json` and `supervisor.log` under `campaign/cora-planetoid-50e/`.

Not included: model checkpoints, the database and sample folders, the per-process and per-CPU telemetry
(`process-resources.jsonl`, `gpu-resources.jsonl`, `monitor/`, `preflight/`, `cohort/`), the PyG and DGL scripts
(`workspace/scripts/`), the harness scripts and bindings, the datasets and the rewritten Cora graph of the follow-up,
and the attempts that did not complete.
