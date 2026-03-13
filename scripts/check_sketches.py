# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.


from math import ceil
import warnings
warnings.simplefilter(action="ignore", category=FutureWarning)

import submitit
import json
import fire
from logging import getLogger
from typing import Any

from xlean.interaction.lean import Pos, Theorem
from xlean.prover.prover import Sketch
from xlean.sketch.sketch import postprocess, render_tree
from xlean.utils import initialize_logger

from xlean.onlinerl.prover import load_splits, names_map
from xlean.prover.args import EvalArgs
from xlean.prover.mock import InteractiveProver, InteractiveTacticGenerator

logger = getLogger()


PROOF = """apply by_contra
  fun h =>
  have h_union : (⋃ i : ι, (u i : Set V)) = ⊤ := sorry
  have h_no_containment : ∀ i : ι, ¬ (u i : Set V) ⊆ ⋃ (j : ι) (hj : j ≠ i), (u j : Set V) := sorry
  have exists_u_elem : ∃ (i : ι) (u_elem : V), u_elem ∈ u i ∧ u_elem ∉ ⋃ (j : ι) (hj : j ≠ i), (u j : Set V) := sorry
  have ⟨i, u_elem, hu_elem_i, hu_elem_not⟩ := exists_u_elem
  have exists_v : ∃ v : V, v ∉ u i := sorry
  have ⟨v, hv_not⟩ := exists_v
  let v_plus_Fu_elem := {x | ∃ c : F, x = v + c • u_elem}
  have h_vFu_ui_empty : v_plus_Fu_elem ∩ (u i : Set V) = ∅ := sorry
  have h_vFu_uj_singleton : ∀ j : ι, j ≠ i → ∃! x : V, x ∈ v_plus_Fu_elem ∩ (u j : Set V) := sorry
  have h_contradiction : False := sorry
  False.elim h_contradiction"""  # last line !


def check_many(tasks: list[tuple[Theorem, Pos, dict[str, Any]]], names_map: dict[tuple[str, str, str], list[str]]):
    initialize_logger()
    tac_gen = InteractiveTacticGenerator()
    prover = InteractiveProver(tac_gen, EvalArgs(max_expansions=100))
    prover.names_map = names_map
    for thm, pos, d in tasks:
        prover.open_search(thm, pos)
        code = d["final"]
        logger.info("Before postprocessing:")
        print(code)
        tree = postprocess(code)
        sketch = Sketch(thm.to_theorem_data(), tree)
        prover.replay_tree(sketch)
        prover.finish_search()
        d["metrics"] = prover.sketch_metrics  # update in-place
    return [x[2] for x in tasks]  # only d's


def check_one(thm: Theorem, pos: Pos, code: str):
    tac_gen = InteractiveTacticGenerator()
    prover = InteractiveProver(tac_gen, EvalArgs(max_expansions=100))
    print(code)
    tree = postprocess(code)
    print(render_tree(tree))
    # prover.open_search(thm, pos)
    # sketch = Sketch(thm.to_theorem_data(), tree)
    # prover.replay_tree(sketch)
    # prover.finish_search()


def main(
    data: str = "/checkpoint/amaia/codegen/fgloeckle/data/proofnet/proofnet/val.jsonl",
    sketches: str = "/checkpoint/amaia/codegen/fgloeckle/data/sketches/proofnet_good.jsonl",
    chunk_size: int = 70,
):
    initialize_logger()
    _, thms, _, splits = load_splits(data)
    names = names_map(thms)
    split = list(splits.values())[0]

    thm_pos = {}
    for thm, pos in split:
        thm_pos[(str(thm.file_path), thm.full_name)] = (thm, pos)
    logger.info(f"Loaded {len(thm_pos)} theorems.")

    with open(sketches) as f:
        ds = [json.loads(line) for line in f]

    tasks = []
    for d in ds:
        thm, pos = thm_pos[(d["raw"]["file_path"], d["raw"]["full_name"])]
        tasks.append((thm, pos, d))

    names_maps = [names] * len(tasks)

    n_chunks = int(ceil(len(tasks) / chunk_size))
    logger.info(f"Chunking {len(tasks)} into {n_chunks} chunks of size <={chunk_size}.")
    chunks = [tasks[i * chunk_size : (i+1) * chunk_size] for i in range(n_chunks)]
    executor = submitit.AutoExecutor(folder="submitit")
    executor.update_parameters(timeout_min=24 * 60, slurm_partition="learn", slurm_qos="lowest", slurm_array_parallelism=2048)
    executor.map_array(check_many, chunks, names_maps)


if __name__ == '__main__':
    fire.Fire(main)