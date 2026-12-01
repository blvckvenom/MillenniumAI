# MillenniumDB

MillenniumDB is a **graph oriented database management system** developed by the [Millennium Institute for Foundational Research on Data (IMFD)](https://imfd.cl/).

The main objective of this project is to create a fully functional and easy-to-extend DBMS that serves as the basis for testing new techniques and algorithms related to databases and graphs. We support multiple graph models and query languages:

- RDF, with a fairly complete support for the SPARQL 1.1 standard. See [this document](https://github.com/MillenniumDB/MillenniumDB/wiki/SPARQL-Implementation-Status) for more info.
- We have two models for property graphs:

  - Property Graphs with a single edge label and directed edges only, with a custom Cypher-like language (we call this Quad Model or QM in the docs).

  - Property Graphs specified by the GQL Standard (undirected edges, 0-N edge labels), with an early implementation of GQL, still missing a lot of functionality and optimizations.

This project is still in active development and is not production ready yet, some functionality is missing and there may be bugs.

To learn more about MillenniumDB and how to use it, see our [Wiki](https://github.com/MillenniumDB/MillenniumDB/wiki).

## Graph neural networks

MillenniumDB can train a graph neural network over a projection of a stored graph,
without exporting it. The pipeline is four GQL procedures (project, sample, build a
feature store and train), and the trained embeddings can be written back as queryable
tensor properties.

The GNN pipeline is compiled out by default. Build it with `-D ENABLE_GNN=ON`, or let
`scripts/onboard.sh` set up the whole environment, and then run a benchmark
end to end with a single command:

```bash
scripts/onboard.sh                # driver, CUDA, LibTorch, Boost, build, tests
scripts/gnn_benchmark.sh cora     # download, import, project, sample, train
```

The Cora archive comes from linqs-data.soe.ucsc.edu, whose server does not send its
intermediate certificate, so the download can stop with a certificate error. In that
case download https://linqs-data.soe.ucsc.edu/public/lbc/cora.tgz with a browser,
check that its MD5 is `2fc040bee8ce3d920e4204effd1e9214`, and unpack it with
`mkdir -p data/example/gql/.cache/cora && tar xzf cora.tgz -C data/example/gql/.cache/cora`
from the root of the repository; the download script then uses that copy.

Four benchmark graphs are supported out of the box (the script's argument in
brackets): Cora (`cora`), ogbn-arxiv (`arxiv`), ogbn-products (`products`) and
ogbn-papers100M (`papers100M`). See
[docs/MillenniumDB.wiki/Setup-GNN.md](docs/MillenniumDB.wiki/Setup-GNN.md) for the
build and [docs/MillenniumDB.wiki/Creating-and-running-a-GNN-database.md](docs/MillenniumDB.wiki/Creating-and-running-a-GNN-database.md)
for the pipeline.

To run again the ogbn-papers100M experiment of the AMW 2026 paper, see
[docs/MillenniumDB.wiki/Reproducing-AMW-2026.md](docs/MillenniumDB.wiki/Reproducing-AMW-2026.md): it explains how to build the `amw2026` release
and lists every query of the run, in order.
The per-run results behind every table and figure of that paper are in [results/](results/README.md).

The experiments of the VLDB 2027 submission *MillenniumAI* can be checked at four levels,
from reading the measured numbers to running them again: see
[reproducibility/README.md](reproducibility/README.md) for the procedure and the code those
experiments measured, and [results/README.md](results/README.md) for their per-run results.
