# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

from collections import defaultdict
import json
from pathlib import Path
import queue
import re
import sys
from logging import getLogger
import os
import threading
import time
from typing import Any
import numpy as np
from time import perf_counter as timer

from xlean.codegen.xlformers.src.data.tokenizer import build_tokenizer
from xlean.interaction.lean import LeanGitRepo, Pos, Theorem
from xlean.metrics import MetricLogger
from xlean.onlinerl.distr import Buffer, ProverComms, ZMQQueue, ResponsiveQueue
from xlean.onlinerl.args import ORLTrainerArgs
from xlean.prover.htps import HTPSProver
from xlean.utils import Metrics
from xlean.prover.hypertree import Status
from xlean.prover.llama import LlamaTacticGenerator


logger = getLogger()


# NOTE: leandojo allows a single split file to be comprised of different
# repos, but we don't!


def load_tasks(data: str) -> tuple[dict[str, list[dict[str, Any]]], np.ndarray]:
    seen: set[str] = set()
    theorems = {}
    weights = []
    for x in data.split(","):
        if "," not in data and ":" not in data:
            path, weight = x, "1"
        else:
            path, weight = x.split(":")
        assert path not in seen
        assert re.fullmatch(r"\d+(\.\d*)?", weight) and float(weight) > 0
        seen.add(path)

        with open(path) as f:
            theorems[path] = [json.loads(line) for line in f]
        weights.append(float(weight))
        logger.info(f"Loaded {len(theorems[path])} theorems from {path}.")
    
    ws = np.array(weights, dtype=np.float64)
    ws = ws / ws.sum()
    assert abs(ws.sum() - 1) < 1e-6 and min(ws) > 0, ws
    logger.info(f"Theorem source weights: {ws}")
    return theorems, ws


def load_repos(data: str) -> dict[str, LeanGitRepo]:
    repos = {}
    for x in data.split(","):
        if "," not in data and ":" not in data:
            path = x
        else:
            path = x.split(":")[0]

        metadata = json.load((Path(path).parent.parent / "metadata.json").open())
        repo = LeanGitRepo(metadata["from_repo"]["url"], metadata["from_repo"]["commit"])
        repos[path] = repo
    return repos


def prepare_for_leandojo(
        repos: dict[tuple[str, str], LeanGitRepo],
        thms: dict[str, list[dict[str, Any]]],
) -> dict[str, list[tuple[Theorem, Pos]]]:
    res = {}
    for k in thms:
        res[k] = [(Theorem(repos[k], t["file_path"], t["full_name"]), Pos(*t["start"])) for t in thms[k]]
    return res


def load_splits(data: str) -> tuple[dict[str, LeanGitRepo], dict[str, list[dict[str, Any]]], np.ndarray, dict[str, list[tuple[Theorem, Pos]]]]:
    repos = load_repos(data)
    thms, weights = load_tasks(data)
    splits = prepare_for_leandojo(repos, thms)
    return repos, thms, weights, splits


def names_map(thms: dict[str, list[dict[str, Any]]]) -> dict[tuple[str, str, str], list[str]]:
    names = defaultdict(list)
    for split in thms.values():
        for t in split:
            names[(t["url"], t["commit"], t["file_path"])].append(t["full_name"])
    return names


def buffer(args: ORLTrainerArgs):
    max_load = args.batch_size * args.seq_len * args.orl.local_buffer_size
    buffer = Buffer(
        puller_port=args.orl.zmq_puller_port,
        buffer_port=args.orl.zmq_buffer_port,
        max_load=max_load,
        min_views=args.orl.min_views,
        max_views=args.orl.max_views,
        max_size=args.orl.buffer_size,
        burn_in=args.orl.burn_in,
        dump_dir=args.dump_dir,
        by_priority=args.orl.by_priority,
        prefer_recent=args.orl.prefer_recent,
    )
    buffer.connect()
    buffer.serve()


def prover_entry(
    args: ORLTrainerArgs,
    world_size: int,
    worker_rank: int,
    thread_id: int,
    send_queue: queue.Queue,
    recv_queue: queue.Queue,
    metrics: Metrics,
):
    try:
        prover(args, world_size, worker_rank, thread_id, send_queue, recv_queue, metrics)
    except Exception:
        logger.exception(f"Prover thread {worker_rank:04}_{thread_id:02} threw exception, terminating!")
        os._exit(1)
    

def prover(
    args: ORLTrainerArgs,
    world_size: int,
    worker_rank: int,
    thread_id: int,
    send_queue: queue.Queue,
    recv_queue: queue.Queue,
    metrics: Metrics,
):
    name = f"{worker_rank:04}_{thread_id:02}"
    rank = args.orl.num_provers_per_worker * worker_rank + thread_id
    provers_dir = Path(args.dump_dir) / "provers"
    provers_dir.mkdir(exist_ok=True, parents=True)
    names_file = (provers_dir / "theorem_names.json")
    tmp_names_file = (provers_dir / "theorem_names.json.tmp")
    # sys.stdout = (provers_dir / f"{name}.out").open('a')
    # sys.stderr = (provers_dir / f"{name}.err").open('a')
    # initialize_logger()  # reset outputs

    logger.info(f"Prover {name} {rank=} started successfully.")
    comms = ProverComms(f"tcp://{args.orl.master_host}:{args.orl.zmq_puller_port}")
    comms.connect()
    logger.info("Connected ProverComms")

    if rank == 0:
        _, thms, weights, splits = load_splits(args.orl.eval.data)
        names = names_map(thms)
        with tmp_names_file.open("w") as f:
            json.dump(list(names.items()), f)
        logger.info(f"Wrote split theorem name map to {tmp_names_file}.")
        os.rename(tmp_names_file, names_file)
        logger.info(f"Moved split theorem name map to {names_file}.")
        
    else:
        splits, weights = None, None

        while not names_file.exists():
            time.sleep(1)

        with names_file.open() as f:
            names = {tuple(k): v for k, v in json.load(f)}

        logger.info(f"Loaded {sum(len(ns) for ns in names.values())} split theorem names from {names_file}.")

    # build prover and connect with queues
    tac_gen = LlamaTacticGenerator(args.orl.eval, send_queue, recv_queue, thread_id)
    prover = HTPSProver(tac_gen, args.orl.eval, name, metrics)
    prover.names_map = names
    logger.info("Built prover")

    sys.setrecursionlimit(100 * args.orl.eval.max_expansions)
    # in the worst case, the tree is a line, max_expansions can be increased <= 10x
    # by sampling the proof search parameters, there can be <= 10x alternating calls
    logger.info(f"Set recursion limit to {100 * args.orl.eval.max_expansions}.")
    
    if args.orl.explorative_queue:
        # will send sketches with tasks if available
        q = ResponsiveQueue(
            rank=rank,
            world_size=world_size,
            splits=splits,
            weights=weights,
            master_host=args.orl.master_host,
            port=args.orl.zmq_prover_port,
            dump_dir=args.dump_dir,
            sample_decay=args.orl.sample_decay,
            sketch_path=args.orl.eval.sketches,
            sketch_rate=args.orl.eval.sketch_rate,
        )
    else:
        # only uses sketches for sketch evaluation mode
        q = ZMQQueue(
            rank=rank,
            world_size=world_size,
            splits=splits,
            weights=weights,
            master_host=args.orl.master_host,
            port=args.orl.zmq_prover_port,
            infinite=args.orl.infinite,
            n_attempts=args.orl.eval.n_attempts,
            dump_dir=args.dump_dir,
            sketch_path=args.orl.eval.sketches if args.orl.eval.eval_sketch else None,
        )
    
    done = 0

    if rank == 0:
        threading.Thread(target=buffer, args=(args,)).start()
        # buffer(args)  # infinite loop

    tokenizer = build_tokenizer(args.tokenizer)

    receive_task = q.get_work()
    result = None
    while True:
        try:
            task = receive_task.send(result)
        except StopIteration:
            break

        start = timer()
        result = prover.search(*task)
        done += 1
        logger.debug(f"Proof search took {timer() - start:.1f}s.")

        start = timer()
        
        if result.status == Status.DISCARDED:
            logger.info(f"Got {result}, continuing.")
            continue

        assert isinstance(prover, HTPSProver)
        # doesn't retrieve anything if the search crashed
        tacs = [s.to_dict() for s in prover.get_tactic_samples()]
        crits = [s.to_dict() for s in prover.get_critic_samples()]
        logger.info(f"Got {result}, {len(tacs)} tactic samples, {len(crits)} critic samples.")

        # misses "TACTIC: " !
        # remove large portion of easy one-liners
        # if len(tacs) == 1 and tacs[0]["tactic"].strip() in [
        #         "ring", "ring_nf", "aesop", "norm_num", "linarith", "nlinarith", "omega"
        #     ] and random.random() > args.orl.keep_easy_ratio:
        #     tacs = []

        logger.debug(f"Analzyed search result in {timer() - start:.3f}s.")

        # send tactic samples
        start = timer()
        for t in tacs:
            assert "model_step" in t
            t["size"] = len(tokenizer.encode(t["text"], True, True))
            t["n_train"] = 0
            comms.send_data(t)
        logger.debug(f"Sent {len(tacs)} tactic samples in {timer() - start:.3f}s.")

        # send critic samples
        start = timer()
        for t in crits:
            assert "model_step" in t
            t["size"] = len(tokenizer.encode(t["text"], True, True))
            t["n_train"] = 0
            comms.send_data(t)
        logger.debug(f"Sent {len(crits)} critic samples in {timer() - start:.3f}s.")

    logger.info(f"Prover {name} {rank=} did {done} tasks, exiting.")

    # # touch `done` file
    with (provers_dir / f"{name}.done").open("w") as f:
        f.write(f"{done}\n")