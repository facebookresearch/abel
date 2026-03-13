# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

from datetime import datetime
import json
from typing import Dict, List, Set
from reprover.prover.evaluate import _get_theorems
from reprover.utils import initialize_logger
from pathlib import Path
from collections import defaultdict
import subprocess
import shlex
import re
import concurrent.futures
import time
import fire
import submitit

logger = initialize_logger()


def thm_name(thm):
    return f"{thm['file_path']}:{thm['full_name']}"


TEMPLATE = """import Lean

{content}

open Lean Elab Command Term Meta PrettyPrinter Expr

def getAllConstants : Expr → MetaM (HashSet Name)
| .const name _ => pure $ mkHashSet.insert name
| .app f a => do
  let fConsts ← getAllConstants f
  let aConsts ← getAllConstants a
  pure $ fConsts.merge aConsts
| .lam _ ty body _ => do
  let tyConsts ← getAllConstants ty
  let bodyConsts ← getAllConstants body
  pure $ tyConsts.merge bodyConsts
| .forallE _ ty body _ => do
  let tyConsts ← getAllConstants ty
  let bodyConsts ← getAllConstants body
  pure $ tyConsts.merge bodyConsts
| .letE _ ty val body _ => do
  let tyConsts ← getAllConstants ty
  let valConsts ← getAllConstants val
  let bodyConsts ← getAllConstants body
  pure $ (tyConsts.merge valConsts).merge bodyConsts
| .proj name _ e => do pure $ (mkHashSet.insert name).merge (← getAllConstants e)
| .mdata _ expr => getAllConstants expr
| _ => pure mkHashSet

def defValue? : ConstantInfo → Option Expr
| .defnInfo {{value := r, ..}} => some r
| _                          => none

elab "#dump_env" : command => liftTermElabM do
  let env : Environment := ← getEnv
  let md := env.header.moduleNames
  for (c, i) in env.constants.map₂.toList do
    if i.hasValue && !i.isUnsafe then
      let delabed ← delab i.type
      let nms ← HashSet.toArray <$> (getAllConstants i.type)
      let ids := nms.map (Option.get! ∘ env.getModuleIdxFor?)
      let value := defValue? i
      let mnms := ids.map md.get!
      logInfo m!"{{c}} : {{delabed}} := {{value}} -- {{nms}} -- {{mnms}}\\n\\n"

#dump_env
"""


def patch_file(path: Path) -> Path:
    new_name = path.name.replace(".lean", "_2.lean")
    with path.open() as f:
        content = f.read()
    new_path = path.with_name(new_name)
    with new_path.open("w") as f:
        f.write(TEMPLATE.format(content=content))
    return new_path


def run(path: Path, mathlib_dir: str) -> str:
    full_path = Path(mathlib_dir) / path
    new_path = patch_file(full_path)
    print(f"Patched {new_path}")
    cmd = f"lake env lean {new_path}"
    proc = subprocess.run(
        shlex.split(cmd),
        universal_newlines=True,
        encoding="utf-8",
        text=True,
        cwd=mathlib_dir,
        capture_output=True,
    )
    new_path.unlink()
    return proc.stdout


def parse_list(s):
    stripped = s.strip("[]")
    return [element.strip() for element in stripped.split(",")]


def get_decls(path: Path, mathlib_dir: str) -> Dict[str, str]:
    decl = {}
    text = run(path, mathlib_dir).strip()
    blocks = text.split("\n\n")
    for block in blocks:
        block = block.strip()
        match = re.match(
            r"(\S+) : (.*) := (.*) -- (.*) -- (.*)", block, flags=re.DOTALL
        )
        assert match, (block, text)
        name, typ, value, consts, mods = match.groups()
        value = value.strip()
        if value == "<not-available>":
            value = None
        consts = parse_list(consts)
        mods = parse_list(mods)
        premises = [
            f"{mod.replace('.', '/')}.lean:{const}"
            for mod, const in zip(mods, consts, strict=True)
        ]
        decl[f"{path}:{name}"] = (typ, value, premises)
    return decl


def process_file(path: Path, req: Set[str] | None, mathlib_dir: str) -> Dict[str, str]:
    try:
        ds = get_decls(path, mathlib_dir)
    except AssertionError as ex:
        print(f"Caught AssertionError: {ex}, ignoring file {path}.")
        ds = {}

    if req is None:
        return ds

    got = set(ds.keys())
    if len(req & got) < len(req):
        print(f"{len(req & got)} / {len(req)} ({len(got)} total)")
    return {t: ds[t] for t in req & got}


def process_batch(
    paths: List[Path], reqs: List[Set[str] | None], mathlib_dir: str
) -> Dict[str, str]:
    res = {}
    for path, req in zip(paths, reqs, strict=True):
        res.update(process_file(path, req, mathlib_dir))
    return res


def map_local(thms_by_file: Dict[str, list], mathlib_dir: str):
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as executor:
        results = {}
        future_to_path = {
            executor.submit(
                process_file,
                path,
                set(thm_name(t) for t in thms_by_file[path]),
                mathlib_dir,
            ): path
            for path in thms_by_file
        }
        start = time.perf_counter()
        received = 0
        for future in concurrent.futures.as_completed(future_to_path):
            p = future_to_path[future]
            received += 1
            now = time.perf_counter()
            per = (now - start) / received
            print(
                f"Received {received} / {len(future_to_path)}, took {now-start:.2f} sec, {per:.2f} sec/it."
            )
            try:
                res = future.result()
                results.update(res)
            except Exception as ex:
                print(f"Caught exception on {p}: {ex}")


def chunk_list(lst, chunk_size):
    for i in range(0, len(lst), chunk_size):
        yield lst[i : i + chunk_size]


def get_declarations(paths, reqs, mathlib_dir, batch_size):
    def _exec(paths, reqs):
        return process_batch(paths, reqs, mathlib_dir)

    path_batches = list(chunk_list(paths, batch_size))
    req_batches = list(chunk_list(reqs, batch_size))

    date_str = datetime.now().strftime("%y%m%d-%H%M")
    log_folder = Path(f"/fsx-codegen/fgloeckle/submitit/lean4_decls/{date_str}")
    log_folder.mkdir(parents=True)

    executor = submitit.AutoExecutor(folder=log_folder)
    executor.update_parameters(
        slurm_array_parallelism=512,
        timeout_min=60,
        slurm_qos="codegen_high",
    )
    jobs = executor.map_array(_exec, path_batches, req_batches)

    start = time.perf_counter()
    while True:
        time.sleep(2)
        done = sum(job.done() for job in jobs)
        [job.result() for job in jobs if job.done()]  # fail early on errors
        now = time.perf_counter()
        per = (now - start) / done if done else float("nan")
        print(
            f"{done} / {len(jobs)} jobs completed, took {now-start:.2f} sec, {per:.2f} sec/job."
        )
        if done == len(jobs):
            break

    outputs = [job.result() for job in jobs]
    return {k: v for res in outputs for k, v in res.items()}


def get_theorems(data_dir, mathlib_dir, batch_size):
    with (Path(data_dir) / "all_thms.json").open() as f:
        all_thms = json.loads(f.read())
    thms_by_file = defaultdict(list)

    theorems = {thm_name(thm): thm for thm in all_thms}
    for thm in all_thms:
        thms_by_file[thm["file_path"]].append(thm)

    paths = list(thms_by_file.keys())
    reqs = [set(thm_name(t) for t in thms_by_file[path]) for path in thms_by_file]

    decls = get_declarations(paths, reqs, mathlib_dir, batch_size)

    for nm in theorems:
        if nm in decls:
            theorems[nm]["decl_type"] = decls[nm]
        else:
            theorems[nm]["decl_type"] = None

    out_path = Path(data_dir) / "theorem_declarations.jsonl"  # overwrites!
    with open(out_path, "w") as f:
        f.write("\n".join(json.dumps(d) for d in theorems.values()) + "\n")

    print(f"Wrote to {out_path}")


def get_all(mathlib_dir, batch_size):
    paths = list(Path(mathlib_dir).glob(".lake/packages/lean4/src/lean/Init/**/*.lean"))
    paths += list(Path(mathlib_dir).glob("Mathlib/**/*.lean"))
    reqs = [None] * len(paths)

    decls = get_declarations(paths, reqs, mathlib_dir, batch_size)
    res = []
    for nm, (typ, value, prems) in decls.items():
        res.append(
            {
                "id": nm,
                "file_path": nm.split(":")[0],
                "full_name": nm.split(":")[1],
                "decl_type": typ,
                "value": value,
                "premises": prems,
            }
        )

    # dump in current directory
    with open("all_declarations.jsonl", "w") as f:  # overwrites!
        f.write("\n".join(json.dumps(d) for d in res) + "\n")

    print(f"Wrote to all_declarations.jsonl")


def main(mathlib_dir: str, data_dir: str | None = None, batch_size: int = 2):
    """
    Get declarations from mathlib4 contained in `mathlib_dir`.

    If `data_dir` is set, only get those relating to theorems  in `all_thms.json`
    there, otherwise all.
    """
    if data_dir:
        get_theorems(data_dir, mathlib_dir, batch_size)
    else:
        get_all(mathlib_dir, batch_size)


if __name__ == "__main__":
    # conda activate dojo
    # python -m informalize.declarations /fsx-codegen/fgloeckle/mathlib4/
    fire.Fire(main)