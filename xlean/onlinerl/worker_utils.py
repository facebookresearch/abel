# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
import json
from logging import getLogger
import threading
import numpy as np
import os
from pathlib import Path
import signal
import sys
from time import perf_counter as timer
from typing import Dict, List
from xlean.interaction.lean import TheoremData
from xlean.metrics import MetricLogger
from xlean.prover.prover import SearchResult
from xlean.prover.hypertree import Status

from xlean.codegen.xlformers.src.eval.utils import pass_at_k
from xlean.utils import Metrics

logger = getLogger()


@dataclass
class RunInfo:
    provers: List[threading.Thread]
    is_master: bool
    dump_dir: str
    n_provers: int
    metrics: Metrics
    n_problems: dict[str, int] | None  # only master; splitname -> n_problems
    splitnames: dict[str, tuple[str, str]] | None  # only master; splitname -> (url, commit)


def check_status(info: RunInfo):
    # if any(not p.is_alive() for p in info.provers):
    #     logger.critical(f"A prover thread exited! Sleeping for 5s before shutdown.")
    #     logger.info(f"Prover status: {[p.is_alive() for p in info.provers]}")  # log update
    #     time.sleep(5)
    #     terminate_process_group()

    if timer() - info.last_log > 60:
        start = timer()
        # provers_dir = Path(info.dump_dir) / "provers"
        # n_done = len(list(provers_dir.glob("*.done")))
        # logger.info(f"{n_done} / {info.n_provers} prover threads are done.")
        # logger.info(f"Prover status: {[p.is_alive() for p in info.provers]}")
        info.last_log = timer()

        if info.is_master:
            log_proof_stats(info.dump_dir, info.metrics, info.n_problems, info.splitnames, info.log_step)
            info.log_step += 1

        # if n_done >= info.n_provers:
        #     if info.is_master:
        #         write_results(info.dump_dir)
        #         logger.info(f"Sending SIGTERM to dispatch task PID {info.dispatch_pid}")
        #         os.kill(info.dispatch_pid, signal.SIGTERM)
        #         logger.info(f"All provers done, leaving with SIGTERM.")
        #         terminate_process_group()
        #         # master exits with SIGTERM to terminate trainers too
        #     else:
        #         logger.info(f"All provers done, exiting.")
        #         sys.exit()
        # logger.debug(f"Status check and logging took {timer() - start:.3f}s")
        

def terminate_process_group():
    pgid = os.getpgrp()
    print(f"Terminating all processes in process group {pgid}")
    os.killpg(pgid, signal.SIGTERM)
    # TODO src.slurm signal handler ignores SIGTERM
    # which is currently installed in train.py but not in worker.py.
    # However, slurm will take down trainers after workers exit.


def read_all_results(dump_dir: str) -> List[SearchResult]:
    provers_dir = Path(dump_dir) / "provers"
    if not provers_dir.is_dir():
        logger.warning(f"{provers_dir} does not exist, no results")
        return []
    
    results: List[SearchResult] = []
    for file in provers_dir.glob('results_*.jsonl'):
        with file.open('r') as f:
            results += [SearchResult.from_dict(json.loads(line)) for line in f]

    return results


def pass_at_k_lower_bound(n: int, c: int, k: int) -> float:
    """
    Unbiased pass@k estimator from Codex (https://arxiv.org/abs/2107.03374).
    :param n: total number of samples
    :param c: number of correct samples
    :param k: k in pass@$k$

    If there are n < k attempts, use the 0/1 estimator with k := n
    (should be a lower bound).
    """
    k = min(n, k)
    if n - c < k:
        return 1.0
    return 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))


def div(a, b):
    return a / b if b != 0 else float("nan")


def split_stats(
        attempts: dict[TheoremData, int],
        proved: dict[TheoremData, int],
        recent: dict[TheoremData, int],
        splitnames: dict[str, tuple[str, str]],
        splitname: str | None,
        n_problems: dict[str, int],
):
    if not splitname:
        n_probs = sum(n_problems.values())
        prefix = ""
    else:
        n_probs = n_problems[splitname]
        prefix = f"{splitname}/"
        url, commit = splitnames[splitname]
        attempts = {k: v for k, v in attempts.items() if k.repo.url == url and k.repo.commit == commit}
        proved = {k: v for k, v in proved.items() if k.repo.url == url and k.repo.commit == commit}
        recent = {k: v for k, v in recent.items() if k.repo.url == url and k.repo.commit == commit}

    stats = {}

    # compute pass@k as if missing attempts were failed
    for k in [1, 10, 100]:
        stats[f"pass_at_{k}"] = div(sum(pass_at_k_lower_bound(attempts[thm], proved[thm], k) for thm in attempts), n_probs)
        stats[f"pass_at_{k}_seen"] = div(sum(pass_at_k_lower_bound(attempts[thm], proved[thm], k) for thm in attempts), len(attempts))
    stats["n_solved"] = sum(v > 0 for v in proved.values())
    stats["solved"] = div(stats["n_solved"], n_probs)
    stats["solved_seen"] = div(stats["n_solved"], len(attempts))
    stats["recent_pass_at_1"] = div(sum(recent.values()), n_probs)
    stats["recent_pass_at_1_seen"] = div(sum(recent.values()), len(attempts))
    stats["avg_attempts"] = div(sum(attempts.values()), n_probs)
    stats["min_attempts"] = min(attempts.values()) if len(attempts) == n_probs else 0
    stats["max_attempts"] = max(attempts.values()) if attempts else 0
    stats["seen"] = len(attempts)

    return {prefix + k: v for k, v in stats.items()}


def proof_stats(results: List[SearchResult], n_problems: dict[str, int], splitnames: dict[str, tuple[str, str]]) -> Dict[str, float]:
    # per problem counts
    attempts = defaultdict(int)
    proved = defaultdict(int)
    last = {}
    recent = {}

    for r in results:
        attempts[r.theorem] += 1
        if r.status == Status.PROVED:
            proved[r.theorem] += 1
        date = datetime.fromisoformat(r.created_at)
        if r.theorem not in last or last[r.theorem] < date:
            last[r.theorem] = date
            recent[r.theorem] = r.status == Status.PROVED

    stats = {}
    for splitname in [None] + list(splitnames):
        stats.update(**split_stats(attempts, proved, recent, splitnames, splitname, n_problems))

    return stats


def log_proof_stats(dump_dir: str, metrics: MetricLogger, n_problems: dict[str, int], splitnames: dict[str, tuple[str, str]], step: int):
    start = timer()
    results = read_all_results(dump_dir)
    d = proof_stats(results, n_problems, splitnames)
    metrics.log(d, step)
    logger.info(f"Current proof metrics took: {timer() - start:.2f}s.")


def write_results(
    dump_dir: str,
    searches_filename: str = "searches.jsonl",
    results_filename: str = "results.json",
):
    results = read_all_results(dump_dir)
    searches_file = Path(dump_dir) / searches_filename
    with searches_file.open('w') as f:
        f.write("\n".join(json.dumps(asdict(r)) for r in results) + "\n")

    logger.info(f"Wrote outcomes of {len(results)} proof searches to {searches_file}")

    # per problem counts
    attempts = defaultdict(int)
    proved = defaultdict(int)

    for r in results:
        attempts[r.theorem] += 1
        if r.status == Status.PROVED:
            proved[r.theorem] += 1

    pass_at = {}

    for k in [1, 10, 100]:
        if all(v >= k for v in attempts.values()):
            pass_at[k] = div(sum(pass_at_k(attempts[thm], proved[thm], k) for thm in attempts), len(attempts))
        else:
            pass_at[k] = float("nan")

    # compute stats
    n_discarded = sum(r.status == Status.DISCARDED for r in results)
    n_proved = sum(r.status == Status.PROVED for r in results)
    n_failed = sum(r.status == Status.FAILED for r in results)
    n_open = sum(r.status == Status.OPEN for r in results)

    scores = {
        "n_proved": n_proved,
        "n_failed": n_failed,
        "n_open": n_open,
        "n_discarded": n_discarded,
        "pass_at_one": div(n_proved, n_proved + n_failed + n_open),
        "n_problems": len(attempts),
        "n_solved": sum(v > 0 for v in proved.values()),
        "solved": div(sum(v > 0 for v in proved.values()), len(attempts)),
    }
    scores.update({f"pass_at_{k}": v for k, v in pass_at.items() })

    results_file = Path(dump_dir) / results_filename
    with results_file.open('w') as f:
        json.dump(scores, f, sort_keys=True, indent=4)
    logger.info(f"SCORES:\n{json.dumps(scores, sort_keys=True, indent=4)}")
    logger.info(f"Wrote scores to {results_file}")