# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

from functools import cache
import json
from pathlib import Path
import fire


def thm_name(thm):
    return f"{thm['file_path']}:{thm['full_name']}"


def def_name(thm):
    return f"{thm['def_path']}:{thm['full_name']}"


def get_dependencies(thm):
    res = set()
    for tac in thm["traced_tactics"]:
        res |= set(def_name(x) for x in tac["annotated_tactic"][1])
    return res


def get_metadata(thm):
    res = thm.copy()
    del res["traced_tactics"]
    return res


def get_exclusive_premises(path: str):
    path = Path(path)
    with (path / "all.json").open() as f:
        all_thms = json.loads(f.read())

    with (path / "thms_with_docstring.jsonl").open() as f:
        leaf_thms = [json.loads(line) for line in f]

    theorems = {thm_name(thm): thm for thm in all_thms}
    metadata = {thm_name(thm): get_metadata(thm) for thm in all_thms}
    dependencies = {thm_name(thm): get_dependencies(thm) for thm in all_thms}
    deps = sorted(list(dependencies.items()), key=lambda x: len(x[1]))

    @cache
    def transitive(nm):
        "Compute transitive dependencies."
        direct = set(d for d in dependencies[nm] if d in dependencies)
        return direct.union(*[transitive(d) for d in direct])

    for nm, _ in deps:
        transitive(nm)  # compute into cache

    # retrieve the cache
    trans = {nm: transitive(nm) for nm in theorems}

    leafs = {thm_name(thm): thm for thm in leaf_thms}

    @cache
    def exclusive_deps(nm):
        others = set().union(*[trans[x] for x in leafs if x != nm])
        return trans[nm] - others

    for nm, thm in leafs.items():
        thm["exclusive_premises"] = list(exclusive_deps(nm))

    out_path = path / "thms_with_docstring.jsonl"  # overwrites!
    with open(out_path, "w") as f:
        f.write("\n".join(json.dumps(d) for d in leafs.values()) + "\n")

    print(f"Wrote to {out_path}")


if __name__ == "__main__":
    fire.Fire(get_exclusive_premises)