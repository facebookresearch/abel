# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

from collections import defaultdict
import difflib
import json

import fire
from lean_dojo.interaction.parse_goals import Goal, parse_goals
from typing import Dict, List
from dataclasses import dataclass
from textwrap import indent
import difflib


def annotate(proof):
    for tac in proof["traced_tactics"]:
        tac["goals_before"] = parse_goals(tac["state_before"])
        tac["goals_after"] = parse_goals(tac["state_after"])
        tac["delta_ngoals"] = len(tac["goals_after"]) - len(tac["goals_before"])


@dataclass
class Tree:
    initial: Goal
    children: Dict[Goal, List[Goal]]
    tactics: Dict[Goal, str]
    parent: Dict[Goal, Goal]

    def __len__(self) -> int:
        return len(self.tactics)

    def render(self) -> str:
        d = difflib.Differ()
        def visit(goal, level):
            parent = self.parent.get(goal, None)
            parent_pp = parent.pp() if parent else ""
            pre = "    " * level
            if goal in ["PROVED", "???"]:
                return indent(goal, pre)
            diffs = d.compare(parent_pp.splitlines(), goal.pp().splitlines())
            diff = "\n".join(line for line in diffs if not (line.startswith("?") or line.startswith(" ") or line.startswith("- ⊢") or ": Type u" in line))
            return indent(diff, pre) + "\n" + indent(">>> " + self.tactics[goal], pre) + "\n" + "\n".join(visit(child, level+1) for child in self.children[goal])
        return "".join(visit(self.initial, 0))
    
    def sketch_proof(self):
        rendered_proof = self.render()
        lines = rendered_proof.split("\n")
        modified_lines = []
        indent_level = 0
        inside_intro = False
        for line in lines:
            if ">>> intro" in line:
                indent_level = line.count("    ") + 1
                inside_intro = True
                continue
            if line.startswith("    " * (indent_level) + ">>>"):
                inside_intro = False
            if inside_intro:
                continue
            modified_lines.append(line)
        modified_proof = "\n".join(modified_lines)
        return modified_proof


def proof_tree(proof):
    annotate(proof)
    tacs = proof["traced_tactics"]
    if not tacs:
        return "no recorded tactics"

    children = {}
    tactics = {}
    parent = {}

    initials = tacs[0]["goals_before"]
    if len(initials) != 1:
        return "!= 1 initial goals"

    initial = initials[0]
    encountered = set()

    for tac in tacs:
        if len(tac["goals_before"]) != 1:
            print(f"{len(tac['goals_before'])} goals_before")
            return None
        state = tac["goals_before"][0]
        tactics[state] = tac['tactic']
        children[state] = tac["goals_after"] or ["PROVED"]
        for g in tac["goals_after"]:
            parent[g] = state
        encountered |= set(tac["goals_after"])

    # checks
    # for goal in encountered:
    #     assert goal in children, "unclosed goal? (missing children)"
    #     assert goal in tactics, "unclosed goal? (missing tactic)"

    # ad hoc fixes for rendering incorrect trees
    correct = True
    for goal in encountered:
        if goal not in children:
            children[goal] = ["???"]
            correct = False
        if goal not in tactics:
            tactics[goal] = "???"
            correct = False

    tree = Tree(initial, children, tactics, parent)

    if not correct:
        # tree.render()
        return "incorrect tree"

    return tree


def main(path: str = "../data/leandojo_benchmark_4/random/val200.json"):
    with open(path) as f:
        proofs = json.loads(f.read())

    nontrees = defaultdict(int)
    trees = []
    for p in proofs:
        tree = proof_tree(p)
        if isinstance(tree, str):
            nontrees[tree] += 1
        else:
            trees.append(tree)

    print(nontrees)
    print(len(proofs))
    for tree in trees:
        if len(tree) > 1:
            tree.render()
            break
    else:
        print("no tree with > 1 tactics")


if __name__ == "__main__":
    # python -m informalize.tree /fsx-codegen/fgloeckle/data/leandojo_benchmark_4/random/train.json
    fire.Fire(main)