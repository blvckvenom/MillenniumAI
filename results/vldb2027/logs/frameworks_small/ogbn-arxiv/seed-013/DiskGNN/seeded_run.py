"""Ejecuta un script del repo DiskGNN sin modificarlo, sembrando antes los RNG.

sampling.py no expone --seed y no siembra nada, asi que sin esto las diez
"semillas" compartirian el mismo muestreo offline. runpy corre el script con
run_name="__main__" para que su bloque principal se ejecute igual que siempre.

Uso: seeded_run.py <seed> <script.py> [args...]
"""
import random
import runpy
import sys

seed = int(sys.argv[1])
script = sys.argv[2]
sys.argv = [script] + sys.argv[3:]

import numpy as np
import torch
import dgl

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
dgl.seed(seed)

print(f"[seeded_run] seed={seed} -> {script} {' '.join(sys.argv[1:])}", flush=True)
runpy.run_path(script, run_name="__main__")
