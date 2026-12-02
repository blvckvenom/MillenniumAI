"""
G2 generalizado: evalua val/test accuracy de los checkpoints capturados, usando
el sampler GraphBolt del PROPIO repo DiskGNN (create_dataloader de sampling.py,
job="evaluate"), el mismo que genero los batches de entrenamiento.

Cambios respecto del eval_accuracy.py de papers100M:

  - CORRIGE UN CRASH: build_hot_cache calculaba k = cache_bytes // fila sin
    acotarlo al numero de nodos, asi que en cualquier grafo mas chico que el
    cache pedido `loc[hot_ids] = torch.arange(k)` reventaba por shape mismatch
    (arxiv: [9765625] contra [169343]). Ahora k se acota.
  - --seed: el evaluador original no fijaba ninguna semilla, asi que la
    inferencia muestreada por vecinos aportaba ruido no declarado al numero
    publicado. Con esto la evaluacion es reproducible.
  - --examples configurable y --every por defecto 1, porque en grafos chicos
    evaluar todas las epocas es barato y el protocolo pide test en la epoca de
    mejor validacion.
  - Emite una linea de resumen parseable con best-val y test@best-val.
"""
import argparse
import csv
import glob
import mmap as mmap_mod
import os
import random
import re
import sys
import time

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--examples", default="<home>/Desktop/DiskGNN/DiskGNN/examples")
p.add_argument("--dir", required=True)
p.add_argument("--dataset", required=True)
p.add_argument("--fanout", required=True)
p.add_argument("--batchsize", type=int, required=True)
p.add_argument("--hidden", type=int, default=256)
p.add_argument("--dropout", type=float, required=True)
p.add_argument("--seed", type=int, required=True)
p.add_argument("--every", type=int, default=1)
p.add_argument("--hot-cache-size", type=float, default=5e9)
p.add_argument("--ckpt-dir", required=True)
p.add_argument("--out", required=True)
p.add_argument("--limit-batches", type=int, default=0)
p.add_argument("--device", type=int, default=0)
args = p.parse_args()

sys.path.insert(0, args.examples)
os.chdir(args.examples)

import torch
import dgl
import dgl.graphbolt as gb
from offgs.dataset import OffgsDataset
from offgs.utils import SAGE
from sampling import create_dataloader  # sampler GraphBolt del PROPIO repo

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)
dgl.seed(args.seed)


def open_features_random(dataset):
    """np.memmap con MADV_RANDOM: desactiva el fault-around del kernel, que
    amplifica el I/O en gathers aleatorios. Mismos bytes, mismo resultado."""
    arr = np.memmap(
        dataset.features_path,
        mode="r",
        shape=tuple(dataset.conf["features_shape"]),
        dtype=eval(dataset.conf["features_dtype"].replace("torch", "np")),
    )
    arr._mmap.madvise(mmap_mod.MADV_RANDOM)
    return torch.from_numpy(arr)


def build_hot_cache(dataset, subg_dir, cache_bytes):
    feats = dataset.mmap_features
    itemsize = dataset.conf["feat_itemsize"]
    k = int(cache_bytes) // (dataset.num_features * itemsize)
    sorted_idx = torch.load(f"{subg_dir}/meta_node_popularity.pt", weights_only=True)
    # ACOTAR: sin esto, en un grafo mas chico que el cache pedido, sorted_idx[:k]
    # devuelve menos de k elementos y el scatter de abajo revienta.
    k = min(k, sorted_idx.numel(), dataset.num_nodes)
    hot_ids, _ = torch.sort(sorted_idx[:k])  # ascendente => lectura mas secuencial
    gb_size = k * dataset.num_features * itemsize / 1e9
    print(f"[eval] hot cache: {k:,} nodos ({gb_size:.3f} GB)", flush=True)
    hot_feats = feats[hot_ids]
    loc = torch.full((dataset.num_nodes,), -1, dtype=torch.int32)
    loc[hot_ids] = torch.arange(k, dtype=torch.int32)
    return hot_feats, loc


def gather_features(input_nodes_cpu, hot_feats, loc, feats_mmap, num_feats):
    slot = loc[input_nodes_cpu]
    hit = slot >= 0
    out = torch.empty((input_nodes_cpu.numel(), num_feats), dtype=hot_feats.dtype)
    out[hit] = hot_feats[slot[hit].long()]
    cold = input_nodes_cpu[~hit]
    if cold.numel() > 0:
        cs, perm = torch.sort(cold)
        vals = feats_mmap[cs.long()]
        out_cold = torch.empty_like(vals)
        out_cold[perm] = vals
        out[~hit] = out_cold
    return out


@torch.no_grad()
def evaluate_split(model, dl, labels, label_offset, hot_feats, loc, feats_mmap,
                   num_feats, device, limit=0):
    correct, tot = 0, 0
    t0 = time.time()
    for i, data in enumerate(dl):
        if limit and i >= limit:
            break
        blocks = data.blocks
        input_nodes = data.input_nodes.cpu()
        seeds = data.seeds.cpu()
        x = gather_features(input_nodes, hot_feats, loc, feats_mmap, num_feats).to(device)
        y = labels[seeds - label_offset].long().to(device)
        pred = model(blocks, x)
        correct += (pred.argmax(dim=1) == y).sum().item()
        tot += y.shape[0]
    return correct / max(tot, 1), time.time() - t0, tot


def main():
    device = torch.device(f"cuda:{args.device}")
    fanout = [int(x) for x in args.fanout.split(",")]
    ds_dir = f"{args.dir}/{args.dataset}-offgs"
    subg_dir = f"{args.dir}/{args.dataset}-{args.batchsize}-{args.fanout}-1.0"

    dataset = OffgsDataset(ds_dir)
    g = dataset.graph
    g.pin_memory_()  # obligatorio antes de create_dataloader: el datapipe hace
                     # copy_to(device) y el sampler UVA dereferencia host memory
    labels = dataset.labels
    label_offset = dataset.conf["label_offset"]
    feats_mmap = open_features_random(dataset)
    split = dataset.split_idx
    print(f"[eval] splits: val={split['valid'].numel():,} test={split['test'].numel():,}",
          flush=True)

    hot_feats, loc = build_hot_cache(dataset, subg_dir, args.hot_cache_size)
    model = SAGE(dataset.num_features, args.hidden, dataset.num_classes,
                 len(fanout), args.dropout).to(device)

    ckpts = {}
    for c in glob.glob(f"{args.ckpt_dir}/ckpt_after_ep*.pt"):
        m = re.search(r"ep(\d+)\.pt$", c)
        if m:
            ckpts[int(m.group(1))] = c
    if not ckpts:
        print(f"[eval] ERROR: no hay checkpoints en {args.ckpt_dir}")
        sys.exit(1)
    last = max(ckpts)
    eps = sorted(e for e in ckpts if (e + 1) % args.every == 0 or e == last)
    print(f"[eval] {len(ckpts)} ckpts; evaluando {len(eps)} epocas", flush=True)

    new = not os.path.exists(args.out)
    fout = open(args.out, "a")
    w = csv.writer(fout, lineterminator="\n")
    if new:
        w.writerow(["dataset", "seed", "epoch", "val_acc", "test_acc",
                    "val_time_s", "test_time_s", "val_nodes", "test_nodes"])

    best = (0.0, 0.0, -1)  # val, test@best-val, epoch
    for e in eps:
        sd = torch.load(ckpts[e], map_location="cpu", weights_only=True)
        model.load_state_dict(sd)
        model.eval()
        val_dl = create_dataloader(graph=g, itemset=gb.ItemSet(split["valid"], "seed_nodes"),
                                   batch_size=args.batchsize, fanout=fanout,
                                   device=args.device, num_workers=0, job="evaluate")
        va, vt, vn = evaluate_split(model, val_dl, labels, label_offset, hot_feats,
                                    loc, feats_mmap, dataset.num_features, device,
                                    args.limit_batches)
        test_dl = create_dataloader(graph=g, itemset=gb.ItemSet(split["test"], "seed_nodes"),
                                    batch_size=args.batchsize, fanout=fanout,
                                    device=args.device, num_workers=0, job="evaluate")
        ta, tt, tn = evaluate_split(model, test_dl, labels, label_offset, hot_feats,
                                    loc, feats_mmap, dataset.num_features, device,
                                    args.limit_batches)
        if va > best[0]:
            best = (va, ta, e)
        w.writerow([args.dataset, args.seed, e, round(va, 6), round(ta, 6),
                    round(vt, 2), round(tt, 2), vn, tn])
        fout.flush()
    fout.close()

    print(f"[eval] RESUMEN {args.dataset} seed={args.seed} "
          f"best_val={best[0]:.6f} test_at_best_val={best[1]:.6f} best_epoch={best[2]}",
          flush=True)


if __name__ == "__main__":
    main()
