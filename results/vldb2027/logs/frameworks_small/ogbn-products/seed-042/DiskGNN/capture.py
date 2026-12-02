"""
G1 generalizado: entrena con el train_multi_thread.py ORIGINAL del repo DiskGNN y
captura un checkpoint por epoca, sin editar una sola linea de su arbol.

Diferencias con el train_capture.py de papers100M, todas necesarias para que la
fila sea comparable con MillenniumDB / PyG / DGL bajo el protocolo de la campana:

  - dataset, fanout, batch, dropout, hidden, epocas y caches por CLI (antes era
    un Namespace literal cableado a papers100M).
  - --lr: train_multi_thread.py:165 tiene `Adam(..., lr=1e-3)` CABLEADO y no
    expone la tasa. Se intercepta torch.optim.Adam para imponer la del protocolo
    (0.01 en cora/arxiv, 0.005 en products) sin tocar su archivo.
  - --cosine: el repo no tiene scheduler. El hook de captura ya se dispara al
    inicio de cada epoca, que es el final de la anterior, asi que ese es el punto
    exacto donde CosineAnnealingLR debe avanzar para replicar el schedule que
    usan los otros tres sistemas.
  - --seed: no hay NINGUNA semilla en train_multi_thread.py. Sin esto, "10
    semillas" no significa nada.

El entrenamiento ejecutado sigue siendo el del repo: sus hilos, su io_uring, sus
caches empaquetados. Lo unico que inyectamos son hiperparametros.
"""
import argparse
import os
import random
import sys

p = argparse.ArgumentParser()
p.add_argument("--examples", default="<data>/graphdata/entornos/dgl-diskgnn-20261128/DiskGNN/examples")
p.add_argument("--ckpt-dir", required=True)
p.add_argument("--dataset", required=True)
p.add_argument("--dir", required=True)
p.add_argument("--fanout", required=True)
p.add_argument("--batchsize", type=int, required=True)
p.add_argument("--hidden", type=int, default=256)
p.add_argument("--dropout", type=float, required=True)
p.add_argument("--lr", type=float, required=True)
p.add_argument("--num-epoch", type=int, required=True)
p.add_argument("--seed", type=int, required=True)
p.add_argument("--cosine", action="store_true")
p.add_argument("--gpu-cache-size", type=float, required=True)
p.add_argument("--cpu-cache-size", type=float, required=True)
p.add_argument("--device", type=int, default=0)
p.add_argument("--ratio", type=float, default=1.0)
p.add_argument("--blowup", type=float, default=-1.0)
# Los CSV de logs/ del clon quedaron root-owned por las corridas de papers100M
# hechas con sudo, asi que hay que escribir en otro lado o el script muere al
# final con PermissionError.
p.add_argument("--log", default="<home>/diskgnn_small/logs/csv/train.csv")
CLI = p.parse_args()

sys.path.insert(0, CLI.examples)
os.chdir(CLI.examples)  # el script original escribe logs/ relativo a examples/

import numpy as np
import torch
import dgl

# --- semillas: cubren init de pesos, dropout y el sampler de GraphBolt ---
random.seed(CLI.seed)
np.random.seed(CLI.seed)
torch.manual_seed(CLI.seed)
torch.cuda.manual_seed_all(CLI.seed)
dgl.seed(CLI.seed)

import train_multi_thread as tmt  # modulo PRISTINO del repo

os.makedirs(CLI.ckpt_dir, exist_ok=True)
_state = {"train_calls": 0, "model": None, "opt": None, "sched": None}

# --- lr del protocolo + scheduler coseno, inyectados sin tocar el repo ---
_REAL_ADAM = torch.optim.Adam


def _patched_adam(params, *a, **k):
    k["lr"] = CLI.lr
    opt = _REAL_ADAM(params, *a, **k)
    _state["opt"] = opt
    if CLI.cosine:
        _state["sched"] = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=CLI.num_epoch, eta_min=0
        )
    print(f"[capture] Adam interceptado: lr={CLI.lr} cosine={CLI.cosine}", flush=True)
    return opt


torch.optim.Adam = _patched_adam


class CapturingSAGE(tmt.SAGE):
    """Identico a offgs.utils.SAGE. Solo observa, y avanza el scheduler."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        _state["model"] = self

    def train(self, mode=True):
        if mode:
            n = _state["train_calls"]
            _state["train_calls"] += 1
            # La llamada n (0-index) ocurre al INICIO de la epoca n, es decir al
            # FINAL de la epoca n-1. Ese es el punto de corte para ambas cosas.
            if n >= 1:
                sd = {k2: v.detach().cpu().clone() for k2, v in self.state_dict().items()}
                torch.save(sd, f"{CLI.ckpt_dir}/ckpt_after_ep{n - 1:02d}.pt")
                if _state["sched"] is not None:
                    _state["sched"].step()
        return super().train(mode)


tmt.SAGE = CapturingSAGE

args = argparse.Namespace(
    device=CLI.device,
    batchsize=CLI.batchsize,
    dataset=CLI.dataset,
    fanout=CLI.fanout,
    dropout=CLI.dropout,
    hidden=CLI.hidden,
    model="SAGE",
    dir=CLI.dir,
    # int() replica el post-procesamiento del bloque __main__ del script original
    # (train_multi_thread.py:498-499), que start() asume.
    cpu_cache_size=int(CLI.cpu_cache_size),
    gpu_cache_size=int(CLI.gpu_cache_size),
    blowup=CLI.blowup,
    num_epoch=CLI.num_epoch,
    ratio=CLI.ratio,
    log=CLI.log,
    debug=False,
    log_every=1,
)

print(f"[capture] seed={CLI.seed} lanzando tmt.start(): {args}", flush=True)
tmt.start(args)

# Pesos finales (fin de la ultima epoca), que el hook de train() no alcanza a ver.
final = CLI.num_epoch - 1
sd = {k2: v.detach().cpu().clone() for k2, v in _state["model"].state_dict().items()}
torch.save(sd, f"{CLI.ckpt_dir}/ckpt_after_ep{final:02d}.pt")
n_ck = len([f for f in os.listdir(CLI.ckpt_dir) if f.startswith("ckpt_after_ep")])
print(f"[capture] LISTO. {n_ck} checkpoints, ultimo ep{final:02d}.", flush=True)
if _state["train_calls"] != CLI.num_epoch:
    print(
        f"[capture] AVISO: model.train() se llamo {_state['train_calls']} veces "
        f"para {CLI.num_epoch} epocas. El mapeo epoca->checkpoint puede estar corrido.",
        flush=True,
    )
