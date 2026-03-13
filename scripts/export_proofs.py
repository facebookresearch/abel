# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

import io
from xlean.interaction.lean import Pos, Theorem, TheoremData
from xlean.onlinerl.distr import load_sketches
from xlean.onlinerl.worker_utils import read_all_results
from pathlib import Path
from datetime import datetime
import fire

from xlean.config import paths, get_data_path, get_output_path
from xlean.onlinerl.prover import load_splits
from xlean.prover.prover import SearchResult
from xlean.prover.hypertree import Status
from xlean.sketch.sketch import render_tree
from xlean.utils import initialize_logger
from logging import getLogger

logger = getLogger()

PUTNAM_URL = "https://github.com/faabian/Putnam"
PUTNAM_COMMIT = "86e3c73f0ba25d1f2f6a7ca3d1c24bdfec7bbf3e"

MINIF2F_URL = "https://github.com/yangky11/miniF2F-lean4"
MINIF2F_COMMIT = "6bcf0b4940fbf17a1ba83db4ed639fbcb26b1a27"

PROOFNET_URL = "https://github.com/faabian/Proofnet"
PROOFNET_COMMIT = "34ffe4867458ea5d6ae5d236bffd676963b98490"

REPOS = {
    "minif2f": (MINIF2F_URL, MINIF2F_COMMIT),
    "putnam": (PUTNAM_URL, PUTNAM_COMMIT),
    "proofnet": (PROOFNET_URL, PROOFNET_COMMIT),
}


def get_split_path(name: str) -> str:
    """Get the path to a split file."""
    return get_data_path(name, "val.jsonl")


def get_repo_path(name: str) -> Path:
    """Get the path to a cloned repo."""
    return paths.get_output_path("repos", name)


def _render(proof, level=0, ast=False, file=None):
    tactic, children = proof[0], proof[1:]
    if ast:
        prefix = "  " * (level-1) + "· "
    else:
        prefix = "  " * level
    print(prefix + tactic, file=file)
    if len(children) == 1:
        _render(children[0], level, False, file)
    else:
        for c in children:
            _render(c, level+1, True, file)


def render(proof) -> str:
    with io.StringIO() as f:
        _render(proof[0], file=f)
        return f.getvalue()


def get_statement_fast(thm: Theorem, pos: Pos, repo_path: Path) -> str:
    with (repo_path / thm.file_path).open() as f:
        lines = f.readlines()

    line = pos.line_nb - 1
    col = pos.column_nb - 1
    first_line = lines[line][col:]
    text = "".join([first_line] + lines[line + 1:])
    return text.split(":=")[0]


def get_statements(split: list[tuple[Theorem, Pos]], dst_path: str) -> dict[TheoremData, str]:
    result = {}
    for thm, pos in split:
        result[thm.to_theorem_data()] = get_statement_fast(thm, pos, dst_path)
    logger.info(f"Got {len(result)} theorem statements.")
    return result


def get_header(file_path: str | Path, repo_path: Path) -> str:
    with (repo_path / file_path).open() as f:
        content = f.read()
    return content.split("theorem", maxsplit=1)[0].strip()


def write_proofs(
    outdir: Path,
    theorems: list[TheoremData],
    result: dict[TheoremData, SearchResult],
    statement: dict[TheoremData, str],
    repo_dir: Path,
    export_all: bool,
):
    proof = {}
    for thm in theorems:
        if thm not in result:
            if export_all:
                proof[thm] = "sorry"
        else:
            proof[thm] = render(result[thm].proof)
            if result[thm].sketch is not None:
                sketch = "/- Sketch:\n" + render_tree(result[thm].sketch.tree) + "\n-/\n"
                proof[thm] = sketch + proof[thm]

    file_paths = set(str(thm.file_path) for thm in theorems)
    for file_path in file_paths:
        text = get_header(file_path, repo_dir)
        for thm in theorems:
            if str(thm.file_path) == file_path and thm in proof:
                text += f"\n\n{statement[thm]} := by\n{proof[thm]}"

        (outdir / file_path).parent.mkdir(exist_ok=True, parents=True)
        with (outdir / file_path).open("w") as f:
            f.write(text + "\n")
        logger.info(f"Wrote to {outdir / file_path}")


def export_sketches(name: str, split_name: str, sketch_path: str, repo_dir: str = ""):
    initialize_logger()

    sketches = load_sketches(sketch_path)
    splitfile = get_split_path(split_name)
    repo_dir = Path(repo_dir) if repo_dir else get_repo_path(split_name)
    splits = load_splits(splitfile)[3]
    split: list[tuple[Theorem, Pos]] = splits[splitfile]
    statement = get_statements(split, repo_dir)

    file_names: set[str] = set(str(thm.file_path) for thm, _ in split)
    logger.info(f"Files: {list(file_names)}")
    for fn in file_names:
        with open(repo_dir / fn) as f:
            content = f.read()
        header = content.split("theorem", maxsplit=1)[0]

        pieces = []
        for thm in sketches:
            if thm.file_path == fn:
                sketch = sketches[thm][0]
                pieces.append(f"{statement[thm]} := by\n{sketch.render()}")

        outfile = repo_dir / name / fn
        outfile.parent.mkdir(exist_ok=True, parents=True)
        with outfile.open("w") as f:
            f.write(header + "\n\n\n".join(pieces) + "\n")
        logger.info(f"Wrote to {outfile}")


def export_proofs(run: str, split_name: str, repo_dir: str = "", dump_dir: str = "", export_all: bool = False):
    initialize_logger()
    url, commit = REPOS[split_name]
    splitfile = get_split_path(split_name)
    dst_path = Path(repo_dir) if repo_dir else get_repo_path(split_name)
    dump_path = Path(dump_dir) if dump_dir else paths.get_output_path("dumps", run[:-7], run)
    results = read_all_results(dump_path)
    logger.info(f"Read {len(results)} searches from {dump_path}.")
    results = [r for r in results if r.theorem.repo.url == url and r.theorem.repo.commit == commit]
    logger.info(f"Out of which {len(results)} on {split_name}.")

    splits = load_splits(splitfile)[3]
    split: list[tuple[Theorem, Pos]] = splits[splitfile]
    theorems = [thm.to_theorem_data() for thm, _ in split]

    statement = get_statements(split, dst_path)

    time = {}
    for r in results:
        time[r] = datetime.fromisoformat(r.created_at).timestamp()

    results = sorted(results, key=lambda x: time[x])
    start = time[results[0]]
    for x in results:
        time[x] -= start

    last_proof = {}
    for x in results:
        if x.status == Status.PROVED:
            last_proof[x.theorem] = x

    first_proof = {}
    for x in results:
        if x.theorem not in first_proof and x.status == Status.PROVED:
            first_proof[x.theorem] = x

    first_dir = dst_path / f"{run}_first"
    last_dir = dst_path / f"{run}_last"

    write_proofs(first_dir, theorems, first_proof, statement, dst_path, export_all)
    write_proofs(last_dir, theorems, last_proof, statement, dst_path, export_all)


if __name__ == '__main__':
    fire.Fire()