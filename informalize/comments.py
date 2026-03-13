# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

from dataclasses import asdict
import json
import fire
from lean_dojo.data_extraction.traced_data import TracedFile
from lean_dojo.utils import to_json_path

from prover.evaluate import _get_theorems

from tqdm import tqdm
from pathlib import Path
import time


def traced_theorem_to_dict(thm):
    return {
        "url": thm.repo.url,
        "commit": thm.repo.commit,
        "file_path": str(thm.file_path),
        "full_name": thm.theorem.full_name,
        "start": tuple(thm.start),
        "end": tuple(thm.end),
        "comments": [asdict(c) for c in thm.comments],
    }


def get_theorems_with_comments(path: str):
    repo, theorems, _ = _get_theorems(path, "all_thms", None, None, None, None)
    print(f"Read {len(theorems)} theorems.")

    cache = {}
    selected = []
    for thm in tqdm(theorems):
        json_path = to_json_path(repo.traced_repo_path, Path(thm.file_path), repo)
        if thm.file_path not in cache:
            start = time.perf_counter()
            traced_file = TracedFile.from_traced_file(
                repo.traced_repo_path, json_path, repo
            )
            cache[thm.file_path] = traced_file
            print(
                f"Built TracedFile for {thm.file_path} in {time.perf_counter() - start:.3} sec (cache size: {len(cache)})"
            )
        else:
            print("cache hit")

        traced_file = cache[thm.file_path]
        traced = traced_file.get_traced_theorem(thm)
        if traced.comments:
            selected.append(traced)

    ds = [traced_theorem_to_dict(thm) for thm in selected]

    out_path = Path(path) / "thms_with_comments.jsonl"
    with open(out_path, "w") as f:
        f.write("\n".join(json.dumps(d) for d in ds) + "\n")

    print(f"Wrote to {out_path}")


def select_docstring_only(thms_with_comments_path: str):
    with open(thms_with_comments_path) as f:
        thms = [json.loads(line) for line in f]

    selected = []

    for thm in thms:
        docstrings = [c for c in thm["comments"] if not c["text"].startswith("--")]
        if docstrings:
            assert len(docstrings) == 1
            thm["docstring"] = docstrings[0]
            selected.append(thm)

    out_path = Path(thms_with_comments_path).parent / "thms_with_docstring.jsonl"
    with open(out_path, "w") as f:
        f.write("\n".join(json.dumps(d) for d in selected) + "\n")

    print(f"Wrote to {out_path}")


if __name__ == "__main__":
    fire.Fire(get_theorems_with_comments)  # call on "random/" path