# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

import os

import fire
import json
import shutil
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Union
import logging

import lean_dojo
from lean_dojo import *
from lean_dojo.constants import LEAN4_PACKAGES_DIR
from lean_dojo.utils import *

logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.DEBUG)


SPLIT = Dict[str, List[TracedTheorem]]


def split_by_file(
    traced_theorems: List[TracedTheorem],
) -> SPLIT:
    """ Useful for MiniF2F, for instance. """
    return {
        "val": [t for t in traced_theorems if t.file_path.name == "Valid.lean"],
        "test": [t for t in traced_theorems if t.file_path.name == "Test.lean"],
    }


def no_split(traced_theorems: List[TracedTheorem]) -> SPLIT:
    return {"val": traced_theorems}


def split_data(traced_repo: TracedRepo, dataset_name: str) -> Dict[str, SPLIT]:
    # Skip theorems in the Lean 4 repo itself.
    traced_theorems = [
        thm for thm in traced_repo.get_traced_theorems() if not thm.repo.is_lean4
    ]
    logger.info(f"{len(traced_theorems)} theorems in total")

    # could use different split methods here like in original LeanDojo script
    return {dataset_name: no_split(traced_theorems)}


def _get_file_path(traced_repo: TracedRepo, thm: TracedTheorem) -> str:
    if thm.repo == traced_repo.repo:
        # The theorem belongs to the traced repo itself.
        return str(thm.theorem.file_path)
    else:
        # The theorem belongs to one of the dependencies.
        for name, dep in traced_repo.dependencies.items():
            if dep == thm.repo:
                return f"{LEAN4_PACKAGES_DIR}/{name}/{thm.theorem.file_path}"
        raise ValueError(f"Unable to find the dependency {thm.repo}")


def export_proofs(
    splits: Dict[str, SPLIT], dst_path: Path, traced_repo: TracedRepo
) -> None:
    """Export all proofs in a traced repo to ``dst_path''."""
    for strategy, split in splits.items():
        split_dir = dst_path / strategy
        split_dir.mkdir(parents=True)

        for name, theorems in split.items():
            data = []
            num_tactics = 0

            for thm in theorems:
                tactics = [
                    {
                        "tactic": t.tactic,
                        "annotated_tactic": t.get_annotated_tactic(),
                        "state_before": t.state_before,
                        "state_after": t.state_after,
                    }
                    for t in thm.get_traced_tactics()
                    if t.state_before != "no goals"
                    and "·" not in t.tactic  # Ignore "·".
                ]
                num_tactics += len(tactics)
                data.append(
                    {
                        "url": traced_repo.repo.url,
                        "commit": traced_repo.repo.commit,
                        "file_path": _get_file_path(traced_repo, thm),
                        "full_name": thm.theorem.full_name,
                        "start": list(thm.start),
                        "end": list(thm.end),
                        "traced_tactics": tactics,
                    }
                )
            oup_path = split_dir / f"{name}.json"
            json.dump(data, oup_path.open("wt"))
            logger.info(
                f"{len(theorems)} theorems and {num_tactics} tactics saved to {oup_path}"
            )


def export_licenses(traced_repo: TracedRepo, dst_path: Path) -> None:
    """Export the licenses of a traced repo and all its dependencies to ``dst_path``."""
    license_dir = dst_path / "licenses"
    license_dir.mkdir()
    all_repos = [traced_repo.repo] + list(traced_repo.dependencies.values())

    for repo in all_repos:
        lic = repo.get_license()
        if lic is None:
            continue
        with (license_dir / repo.name).open("wt") as oup:
            oup.write(lic)

    with (license_dir / "README.md").open("wt") as oup:
        oup.write(
            "This directory contains licenses of Lean repos used to generate this dataset. The dataset itself is released under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)."
        )


def export_metadata(traced_repo: TracedRepo, dst_path: Path, url: str, **kwargs) -> None:
    """Export the metadata of a traced repo to ``dst_path''."""
    metadata = dict(kwargs)
    metadata["creation_time"] = str(datetime.now())
    metadata["from_repo"] = {
        "url": url,
        "commit": traced_repo.repo.commit,
    }
    metadata["leandojo_version"] = lean_dojo.__version__
    json.dump(metadata, (dst_path / "metadata.json").open("wt"))


def export_data(
    traced_repo: TracedRepo,
    splits: Dict[str, SPLIT],
    dst_path: Union[str, Path],
    url: str,
    **kwargs,
) -> None:
    """Export a traced repo whose theorems have been splitted to ``dst_path``."""
    if isinstance(dst_path, str):
        dst_path = Path(dst_path)
    if dst_path.exists():
        logger.warning(f"{dst_path} already exists. Removing it now.")
        shutil.rmtree(dst_path)

    # Export the proofs.
    export_proofs(splits, dst_path, traced_repo)

    # Export the licenses.
    export_licenses(traced_repo, dst_path)

    # Export metadata.
    export_metadata(traced_repo, dst_path, url, **kwargs)


def fix_url(dst_path: Path, dataset_name: str, url: str):
    path = dst_path / dataset_name / "val.json"

    with path.open() as f:
        ds = json.load(f)

    for d in ds:
        d["url"] = url

    with path.open("w") as f:
        f.write(json.dumps(ds))

    jsonl_path = path = dst_path / dataset_name / "val.jsonl"

    with jsonl_path.open("w") as f:
        f.write("\n".join(json.dumps(d) for d in ds) + "\n")


def main(url: str, commit: str, dataset_name: str, data_path: str = "/checkpoint/amaia/codegen/fgloeckle/data"):
    dst_path = Path(data_path) / dataset_name
    repo = LeanGitRepo(url, commit)
    traced_repo = trace(repo, build_deps=False)
    splits = split_data(traced_repo, dataset_name)
    export_data(traced_repo, splits, dst_path, url, dataset_name=dataset_name)
    fix_url(dst_path, dataset_name, url)


if __name__ == '__main__':
    fire.Fire(main)