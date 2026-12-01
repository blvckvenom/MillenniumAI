"""diskgnn_puntuar.py: our scoring of the DiskGNN models that diskgnn_captura.py saved. It is a later
version of the script that scored the DiskGNN accuracy of the AMW 2026 paper (July 2026: every fifth epoch
of one 50-epoch run), whose method is the mode uno below.

    python diskgnn_puntuar.py --dir DG_DIR --ckpts <folder> --out <curve.csv>
                              [--ejemplos <examples folder of the DiskGNN checkout>]
                              [--cada N] [--modo juntos|uno] [--hot-cache-size BYTES] [--limite-lotes K]

--ejemplos defaults to the environment variable DISKGNN_EXAMPLES and is required when it is not set.

Why it is not DiskGNN's own evaluation: DiskGNN evaluates only in its --debug mode, which pins the whole
53 GB feature matrix (train_multi_thread.py:134) and cannot run in this machine's 30 GiB. This script
scores the same models with the same parts of DiskGNN's stack: the GraphBolt sampler of its sampling.py
(create_dataloader, job="evaluate", so no shuffle), its OffgsDataset for the graph, labels and splits, its
SAGE with the captured weights, and the features read from the base's features.bin through a hot cache in
RAM (the most popular nodes by meta_node_popularity.pt, an output of its sampling) plus an mmap for the rest.
Where a feature row is read from does not change it, so it does not change the accuracy.

Two modes, the same numbers in expectation:
- uno is the July script: one pass over the validation split and one over the test split per selected
  checkpoint, each with its own neighbour sample.
- juntos (the default) makes one pass over each split and scores every selected checkpoint on each sampled
  batch. The gather of the input features, which is what the time goes to, happens once per batch instead of
  once per checkpoint, so scoring all 50 epochs costs about what two checkpoints cost in uno. Each epoch is
  still scored on every node of the split, with neighbours drawn by the same sampler; what changes is that
  the epochs share their draw, so the differences between epochs carry less sampling noise.

The selected epochs are those with (epoch + 1) % N == 0, and the last one; N = 1 selects all of them. The
best epoch is the first one with the strictly highest validation accuracy, on unrounded values, as in the
July script and in DiskGNN's own loop, and the reported test accuracy is the one of that epoch.

The CSV has one row per selected epoch: epoch, val_acc, test_acc (fractions, six decimals), val_time_s,
test_time_s (the pass that scored it; in juntos the shared pass), val_nodes, test_nodes,
infer_seeds_per_s and modo. The last line printed is
  PUNTUAR mejor_epoca=E val=V test=T epocas=e1,e2,... modo=M
which the runner reads.
"""
import argparse
import csv
import glob
import mmap as mmap_mod
import os
import re
import sys
import time


def parse(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True)
    p.add_argument("--ckpts", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ejemplos", default=os.environ.get("DISKGNN_EXAMPLES"),
                   required="DISKGNN_EXAMPLES" not in os.environ)
    p.add_argument("--dataset", default="ogbn-papers100M")
    p.add_argument("--fanout", default="10,15,20")
    p.add_argument("--batchsize", type=int, default=1024)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--cada", type=int, default=5)
    p.add_argument("--modo", choices=("juntos", "uno"), default="juntos")
    p.add_argument("--hot-cache-size", type=float, default=5e9)
    p.add_argument("--limite-lotes", type=int, default=0)
    p.add_argument("--device", type=int, default=0)
    a = p.parse_args(argv)
    if a.cada < 1:
        p.error("--cada pide un entero mayor que 0")
    return a


def epocas_elegidas(ckpts, cada):
    """{epoch: path} of the checkpoints, and the sorted epochs to score."""
    encontrados = {}
    for c in glob.glob(os.path.join(ckpts, "ckpt_after_ep*.pt")):
        m = re.search(r"ep(\d+)\.pt$", c)
        if m:
            encontrados[int(m.group(1))] = c
    if not encontrados:
        return encontrados, []
    ultima = max(encontrados)
    return encontrados, sorted(e for e in encontrados if (e + 1) % cada == 0 or e == ultima)


def mejor(filas):
    """(epoch, val, test) of the first row with the strictly highest validation accuracy."""
    b = None
    for e, va, ta in sorted(filas):
        if b is None or va > b[1]:
            b = (e, va, ta)
    return b


def main(argv):
    args = parse(argv)
    encontrados, eps = epocas_elegidas(args.ckpts, args.cada)
    if not eps:
        print("[puntuar] ERROR: no hay checkpoints en %s" % args.ckpts, flush=True)
        return 1

    sys.path.insert(0, os.path.abspath(args.ejemplos))
    import numpy as np
    import torch
    import dgl.graphbolt as gb
    from offgs.dataset import OffgsDataset
    from offgs.utils import SAGE
    from sampling import create_dataloader  # DiskGNN's GraphBolt sampler

    device = torch.device("cuda:%d" % args.device)
    fanout = [int(x) for x in args.fanout.split(",")]
    ds_dir = "%s/%s-offgs" % (args.dir, args.dataset)
    subg_dir = "%s/%s-%d-%s-1.0" % (args.dir, args.dataset, args.batchsize, args.fanout)

    dataset = OffgsDataset(ds_dir)
    print("[puntuar] cargando el grafo y fijandolo en memoria (como sampling.py)...", flush=True)
    g = dataset.graph
    g.pin_memory_()
    labels = dataset.labels
    label_offset = dataset.conf["label_offset"]
    # np.memmap with MADV_RANDOM: without it the kernel's fault-around reads 30 to 100 times the bytes a
    # random gather needs from the 53 GB file. Same bytes, same result.
    arr = np.memmap(dataset.features_path, mode="r", shape=tuple(dataset.conf["features_shape"]),
                    dtype=eval(dataset.conf["features_dtype"].replace("torch", "np")))
    arr._mmap.madvise(mmap_mod.MADV_RANDOM)
    feats_mmap = torch.from_numpy(arr)
    split = dataset.split_idx
    print("[puntuar] splits: val=%d test=%d" % (split["valid"].numel(), split["test"].numel()), flush=True)

    itemsize = dataset.conf["feat_itemsize"]
    k = int(args.hot_cache_size) // (dataset.num_features * itemsize)
    orden = torch.load("%s/meta_node_popularity.pt" % subg_dir, weights_only=True)
    hot_ids, _ = torch.sort(orden[:k])
    t = time.time()
    hot = dataset.mmap_features[hot_ids]
    loc = torch.full((dataset.num_nodes,), -1, dtype=torch.int32)
    loc[hot_ids] = torch.arange(k, dtype=torch.int32)
    print("[puntuar] cache caliente: %d nodos en %.0f s" % (k, time.time() - t), flush=True)

    def gather(inp):
        slot = loc[inp]
        hit = slot >= 0
        out = torch.empty((inp.numel(), dataset.num_features), dtype=hot.dtype)
        out[hit] = hot[slot[hit].long()]
        cold = inp[~hit]
        if cold.numel() > 0:
            cs, perm = torch.sort(cold)
            vals = feats_mmap[cs.long()]
            oc = torch.empty_like(vals)
            oc[perm] = vals
            out[~hit] = oc
        return out

    def modelo(e):
        m = SAGE(dataset.num_features, args.hidden, dataset.num_classes, len(fanout), args.dropout).to(device)
        m.load_state_dict(torch.load(encontrados[e], map_location="cpu", weights_only=True))
        m.eval()
        return m

    @torch.no_grad()
    def pasada(nombre, modelos):
        """One pass over a split: {epoch: accuracy}, seconds, nodes."""
        dl = create_dataloader(graph=g, itemset=gb.ItemSet(split[nombre], "seed_nodes"),
                               batch_size=args.batchsize, fanout=fanout, device=args.device,
                               num_workers=0, job="evaluate")
        correctos = {e: 0 for e in modelos}
        tot = 0
        t0 = time.time()
        for i, data in enumerate(dl):
            if args.limite_lotes and i >= args.limite_lotes:
                break
            x = gather(data.input_nodes.cpu()).to(device)
            y = labels[data.seeds.cpu() - label_offset].long().to(device)
            for e, m in modelos.items():
                correctos[e] += (m(data.blocks, x).argmax(dim=1) == y).sum().item()
            tot += y.shape[0]
        return {e: c / max(tot, 1) for e, c in correctos.items()}, time.time() - t0, tot

    print("[puntuar] %d checkpoints; se puntuan las epocas %s en modo %s" % (len(encontrados), eps, args.modo),
          flush=True)
    filas = []
    with open(args.out, "w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["epoch", "val_acc", "test_acc", "val_time_s", "test_time_s", "val_nodes", "test_nodes",
                    "infer_seeds_per_s", "modo"])
        grupos = [eps] if args.modo == "juntos" else [[e] for e in eps]
        for grupo in grupos:
            modelos = {e: modelo(e) for e in grupo}
            va, vt, vn = pasada("valid", modelos)
            ta, tt, tn = pasada("test", modelos)
            for e in grupo:
                thr = (vn + tn) * len(grupo) / max(vt + tt, 1e-9)
                filas.append((e, va[e], ta[e]))
                w.writerow([e, "%.6f" % va[e], "%.6f" % ta[e], round(vt, 1), round(tt, 1), vn, tn, round(thr),
                            args.modo])
                print("[puntuar] ep %02d  val %.2f%%  test %.2f%%" % (e, va[e] * 100, ta[e] * 100), flush=True)
            f.flush()
            del modelos
    be, bv, bt = mejor(filas)
    print("PUNTUAR mejor_epoca=%d val=%.6f test=%.6f epocas=%s modo=%s"
          % (be, bv, bt, ",".join(str(e) for e in eps), args.modo), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
