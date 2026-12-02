"""Greedy reduction of a failing generated query: replace subexpressions by a same-typed child or a
literal of their type while the failure persists."""
from __future__ import annotations

import copy
from typing import Callable

from generator import LITERALS, GenQuery, Node


def _replacements(node: Node) -> list[Node]:
    out = [c for c in node.children if c.type == node.type and c.type not in ("node", "edge", "label")]
    if node.type in LITERALS and (node.children or node.reads_data):
        out.append(Node(LITERALS[node.type][0], type=node.type))
    return out


def _paths(node: Node, prefix=()):
    yield prefix
    for i, c in enumerate(node.children):
        yield from _paths(c, prefix + (i,))


def _replace(root: Node, path: tuple[int, ...], new: Node) -> Node:
    if not path:
        return new
    root = copy.deepcopy(root)
    parent = root
    for i in path[:-1]:
        parent = parent.children[i]
    parent.children[path[-1]] = new
    return root


def _at(root: Node, path: tuple[int, ...]) -> Node:
    for i in path:
        root = root.children[i]
    return root


def minimize(query: GenQuery, still_fails: Callable[[GenQuery], bool], budget: int = 300) -> GenQuery:
    current = copy.deepcopy(query)
    tries = 0
    improved = True
    while improved and tries < budget:
        improved = False
        for e_index in range(len(current.exprs)):
            for path in list(_paths(current.exprs[e_index])):
                node = _at(current.exprs[e_index], path)
                for candidate_node in _replacements(node):
                    tries += 1
                    candidate = copy.deepcopy(current)
                    candidate.exprs[e_index] = _replace(current.exprs[e_index], path, candidate_node)
                    if still_fails(candidate):
                        current = candidate
                        improved = True
                        break
                if improved or tries >= budget:
                    break
            if improved or tries >= budget:
                break
    return current
