# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

import json
from pathlib import Path
import fire
from xlean.prover.trainer import TEMPLATE


def read_tacs(fn, repo_dir: str):
    repo = Path(repo_dir)
    with fn.open() as f:
        res = json.loads(f.read())
    tacs = []
    for x in res:
        file = repo / x["file_path"]
        with file.open() as f:
            lines = f.readlines()
        lines = lines[x['start'][0] - 1 : x['end'][0]]
        lines[0] = lines[0][x['start'][1] - 1 :]
        lines[-1] = lines[-1][:x['end'][1]]
        lean = "".join(lines)
        statement = lean.split(":=")[0].strip()
        for t in x['traced_tactics']:
            t['file_path'] = x['file_path']
            t['full_name'] = x['full_name']
            t['full_lean'] = lean
            t['statement'] = statement
            t['provable'] = 1

            tacs.append(t)

    for t in tacs:
        t["text"] = TEMPLATE.format(**t)
        t["parts"] = {
            "name": "NAME: {full_name}\n".format(**t),
            "file": "FILE: {file_path}\n".format(**t),
            "statement": "STATEMENT: {statement}\n".format(**t),
            "state": "STATE: {state_before}\n".format(**t),
            "provable": "PROVABLE: 1\n",
            "tactic": "TACTIC: {tactic}\n".format(**t),
            "result": "RESULT: {state_after}\n".format(**t)
        }

    return tacs


def main(path: str, repo_dir: str):
    """Format training data from JSON files.

    Args:
        path: Directory containing JSON files to process
        repo_dir: Path to the mathlib4 repository
    """
    for fn in Path(path).glob("*.json"):
        print(fn)
        tacs = read_tacs(fn, repo_dir)
        with (fn.parent / (fn.name + "l")).open("w") as f:
            f.write("\n".join(json.dumps(t) for t in tacs) + "\n")


if __name__ == "__main__":
    fire.Fire(main)