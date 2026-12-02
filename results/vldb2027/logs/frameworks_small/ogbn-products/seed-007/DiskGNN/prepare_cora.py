"""Prepara cora en formato offgs sin tocar el arbol de DiskGNN.

Su prepare_dataset.py hace `dataset.feature.read("node", None, "label")`, pero el
paquete graphbolt `cora-seeds` NO expone las etiquetas como feature de nodo: solo
trae `feat`, y las etiquetas viven dentro de los ItemSets de la tarea, como pares
(nid, label). arxiv y products si traen el feature `label`, por eso solo cora
necesita esto.

Reconstruimos el vector completo de etiquetas a partir de los tres splits y
llamamos a su propia funcion run(), asi los artefactos son bit a bit los que
generaria su script. Los nodos fuera del split publico quedan en -1: nunca son
seeds, asi que no participan de ninguna perdida ni metrica.

El split resultante es el publico de Planetoid (140 train / 500 val / 1000 test
= 1640 nodos), el mismo que usa la campana para los otros sistemas.
"""
import argparse
import os
import sys

EX = "<home>/Desktop/DiskGNN/DiskGNN/examples"
ROOT = "<work>/graphbolt_dataset/datasets"

sys.path.insert(0, EX)
os.chdir(EX)

import torch
import dgl.graphbolt as gb
from prepare_dataset import run

p = argparse.ArgumentParser()
p.add_argument("--store-path", required=True)
p.add_argument("--dataset", default="cora")
cli = p.parse_args()

d = gb.BuiltinDataset("cora-seeds", root=ROOT).load()
graph = d.graph
features = d.feature.read("node", None, "feat")
task = d.tasks[0]
n_classes = task.metadata["num_classes"]

num_nodes = getattr(graph, "total_num_nodes", None) or graph.num_nodes
labels = torch.full((num_nodes,), -1, dtype=torch.int64)
splitted_idx = {}
for name, s in (("train", task.train_set),
                ("valid", task.validation_set),
                ("test", task.test_set)):
    nid, lab = s[:]
    labels[nid.long()] = lab.long()
    splitted_idx[name] = nid
    print(f"[prep-cora] {name}: {nid.numel()} nodos")

print(f"[prep-cora] nodos={num_nodes} clases={n_classes} "
      f"features={tuple(features.shape)} etiquetados={(labels >= 0).sum().item()}")

run(argparse.Namespace(store_path=cli.store_path, dataset=cli.dataset),
    (graph, features, labels, n_classes, splitted_idx), 0)
print("[prep-cora] LISTO")
