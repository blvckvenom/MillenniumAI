#!/usr/bin/env python3
"""Write a copy of the generated cora.gql with the positional split appended.

The generated cora.gql carries no split property, and graph_project refuses a
splitProperty that matches no node. The rule is the one the dataset downloader
uses: the node whose id is below 140 is train, below 640 val, below 1640 test,
and the rest unlabeled. Node ids are read from each node line; the shared
dataset is left untouched.

Usage: gnn_cora_splits.py SOURCE.gql DEST.gql
"""
import re
import sys

NODES = 2708
node = re.compile(r'^(\d+) :')


def split_of(i):
    if i < 140:
        return 'train'
    if i < 640:
        return 'val'
    if i < 1640:
        return 'test'
    return 'unlabeled'


tagged = 0
with open(sys.argv[1]) as src, open(sys.argv[2], 'w') as out:
    for line in src:
        m = node.match(line)
        if m:
            if 'split:' in line:
                sys.exit(f"source node line already has a split: {line[:60]!r}")
            line = line.rstrip('\n') + f' split:"{split_of(int(m.group(1)))}"\n'
            tagged += 1
        out.write(line)

if tagged != NODES:
    sys.exit(f"tagged {tagged} node lines, expected {NODES}")
