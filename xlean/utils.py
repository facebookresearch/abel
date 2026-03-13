# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

import atexit
from collections import defaultdict
from contextlib import AbstractContextManager
from datetime import timedelta
import json
import logging
from logging import getLogger
import math
import os
from pathlib import Path
import threading
import sys
import time
from time import monotonic as timer
from typing import Dict, List

from xlean.codegen.xlformers.src.slurm import get_global_rank, get_is_slurm_job
# from lib.sandbox.server import ForkServer


logger = getLogger()


def write_jsonl(path: Path, ds: List[Dict]):
    with path.open("w") as f:
        f.write("\n".join(json.dumps(d) for d in ds) + "\n")


class logged_closing(AbstractContextManager):
    """
    Util to log when closing an object.
    It also log when an error is raised while closing
    Useful to debug jobs that hang when an error is raised
    """

    def __init__(self, thing, name: str):
        self.thing = thing
        self.name = name

    def __enter__(self):
        logger.info(f"Entering 'closing' context for {self.name}")
        return self.thing

    def __exit__(self, *exc_info):
        try:
            self.close()
        except Exception:
            logger.error(f"Caught error while closing {self.name}, aborting closing...")
            raise

    def close(self):
        logger.info(f"Closing {self.name} ...")
        if isinstance(self.thing, dict):
            for t in self.thing.values():
                t.close()
        else:
            self.thing.close()
        logger.info(f"Closed {self.name}")


# @dataclass
# class SlurmConf(Params):
#     is_slurm_job: bool = False
#     global_rank: int = -1
#     world_size: int = -1

#     @property
#     def is_master(self) -> bool:
#         return self.global_rank == 0


# @lru_cache()
# def get_is_dora_run() -> bool:
#     # Set in apps.codegen_dora.compat.py
#     return os.environ.get("DORA_FORCE_DISTRIB") is not None


# @lru_cache()
# def get_is_local_run() -> bool:
#     return os.environ.get("LOCAL_RUN") is not None


# @lru_cache()
# def get_is_slurm_job() -> bool:
#     return "SLURM_JOB_ID" in os.environ and not get_is_local_run()


# @lru_cache()
# def get_global_rank() -> int:
#     if get_is_dora_run():
#         return int(os.environ["RANK"])
#     elif get_is_local_run():
#         return int(os.environ.get("RANK", "0"))
#     elif get_is_slurm_job():
#         return int(os.environ["SLURM_PROCID"])
#     else:
#         return 0


# @lru_cache()
# def get_local_rank() -> int:
#     if get_is_dora_run():
#         return int(os.environ["LOCAL_RANK"])
#     elif get_is_local_run():
#         return int(os.environ["LOCAL_RANK"])
#     elif get_is_slurm_job():
#         return int(os.environ["SLURM_LOCALID"])
#     else:
#         return 0


# @lru_cache()
# def get_world_size() -> int:
#     if get_is_dora_run():
#         return int(os.environ["WORLD_SIZE"])
#     elif get_is_local_run():
#         return int(os.environ["WORLD_SIZE"])
#     elif get_is_slurm_job():
#         return int(os.environ["SLURM_NTASKS"])
#     else:
#         return 1


# @lru_cache()
# def get_master_port(job_id: int) -> int:
#     if get_is_dora_run():
#         return int(os.environ["MASTER_PORT"])
#     elif get_is_local_run():
#         return int(os.environ["MASTER_PORT"])
#     else:
#         MIN_MASTER_PORT, MAX_MASTER_PORT = (20000, 60000)
#         rng = random.Random(job_id)
#         return rng.randint(MIN_MASTER_PORT, MAX_MASTER_PORT)


# @lru_cache()
# def get_master_addr() -> str:
#     if get_is_dora_run():
#         return os.environ["MASTER_ADDR"]
#     elif get_is_local_run():
#         return os.environ["MASTER_ADDR"]
#     elif get_is_slurm_job():
#         hostnames = subprocess.check_output(
#             ["scontrol", "show", "hostnames", os.environ["SLURM_JOB_NODELIST"]]
#         )
#         return hostnames.split()[0].decode("utf-8")
#     else:
#         return "127.0.0.1"


# @lru_cache()
# def get_mp_master_addr(mp_size: int) -> Optional[str]:
#     """
#     Return the hostname of the node leading the model-parallel group,
#     that is, the node running the process for mp rank 0.  Return
#     ``None`` if the entire model parallel group is on the local host.
#     """
#     assert not get_is_dora_run(), "Dora runs are not supported"
#     if not get_is_slurm_job() or mp_size < 8:
#         return None
#     assert mp_size % 8 == 0, f"Invalid {mp_size=} not divisible by 8"
#     out = subprocess.check_output(
#         ["scontrol", "show", "hostnames", os.environ["SLURM_JOB_NODELIST"]]
#     )
#     hostnames = [h.decode("utf-8") for h in out.split()]
#     return hostnames[(mp_size // 8) * (get_global_rank() // mp_size)]


# def init_torch_distributed(timeout: int = 1800) -> SlurmConf:
#     """
#     Handle single and multi-GPU / multi-node / SLURM jobs.
#     Initialize the following variables:
#         - global_rank
#         - world_size
#     """
#     cfg = SlurmConf()
#     cfg.is_slurm_job = get_is_slurm_job()
#     cfg.global_rank = get_global_rank()
#     cfg.world_size = get_world_size()
#     local_rank = get_local_rank()

#     os.environ["RANK"] = str(get_global_rank())
#     os.environ["WORLD_SIZE"] = str(get_world_size())
#     os.environ["MASTER_ADDR"] = get_master_addr()
#     os.environ["MASTER_PORT"] = str(
#         get_master_port(job_id=int(os.environ.get("SLURM_JOB_ID", -1)))
#     )

#     if get_is_dora_run():
#         logger.info(f"Run launched with dora, local rank: {local_rank}")
#     elif get_is_local_run():
#         logger.info(f"Run launched with LOCAL_RUN flag, local rank: {local_rank}")
#     elif get_is_slurm_job():
#         logger.info(f"Run launched with slurm, local rank: {local_rank}")
#     else:
#         logger.info("Single GPU job")

#     # set GPU device
#     assert 0 <= local_rank < 8
#     torch.cuda.set_device(local_rank)

#     # http://pytorch.apachecn.org/en/0.3.0/distributed.html#environment-variable-initialization
#     # 'env://' will read these environment variables:
#     # MASTER_PORT - required; has to be a free port on machine with rank 0
#     # MASTER_ADDR - required (except for rank 0); address of rank 0 node
#     # WORLD_SIZE - required; can be set either here, or in a call to init function
#     # RANK - required; can be set either here, or in a call to init function
#     if not torch.distributed.is_initialized():
#         torch.distributed.init_process_group(
#             init_method="env://",
#             backend="nccl",
#             timeout=datetime.timedelta(seconds=timeout),
#         )

#     assert cfg.global_rank == torch.distributed.get_rank()
#     assert cfg.world_size == torch.distributed.get_world_size()

#     # sanity check
#     assert 0 <= cfg.global_rank < cfg.world_size

#     return cfg


# def setup_env():
#     assert (
#         os.environ.get("OMP_NUM_THREADS") == "1"
#     ), "xlformers expected to run with OMP_NUM_THREADS=1"

#     if "USE_RESILIENT" in os.environ:
#         raise NotImplementedError("Resilient support has been disabled")

#     # When using Triton, it attempts to locate prebuilt kernels in a cache
#     # located at ~/.triton/cache, but when that's backed by NFS this can fail
#     # with a "OSError: [Errno 116] Stale file handle" error. If we were to set
#     # it to a local directory it would belong to the first user who created it
#     # and it would fail for the job of any other successive user assigned to
#     # that machine. To avoid all this mess we use a temporary per-process cache.
#     triton_cache_dir = tempfile.mkdtemp()
#     atexit.register(shutil.rmtree, triton_cache_dir, ignore_errors=True)
#     logger.debug(f"Setting TRITON_CACHE_DIR to {triton_cache_dir}")
#     os.environ["TRITON_CACHE_DIR"] = triton_cache_dir

#     # Initialize code evaluation server
#     # _ = ForkServer.global_instance()


# def log_host():
#     # logging on stdout / stderr, helpful when debbuging some jobs
#     logger = getLogger()
#     logger.warning(f"Host: {socket.gethostname()}")
#     logger.warning(f"Job hosts: {os.environ.get('SLURM_JOB_NODELIST', '')}")
#     logger.warning(f"Slurm job id: {int(os.environ.get('SLURM_JOB_ID', -1))}")


def div(a, b):
    return a / b if b != 0 else float("nan")


class Metrics:
    def __init__(self):
        self.metric_sums = defaultdict(float)
        self._counts = defaultdict(int)
        self.lock = threading.Lock()
        self.last_reset = timer()

    def update(self, metrics: dict[str, float], counts: dict[str, int] = {}):
        # counts is read-only, so the default value is okay
        with self.lock:
            for name, m in metrics.items():
                self.metric_sums[name] += m
                self._counts[name] += counts.get(name, 1)

    def stats(self, reset: bool = True) -> Dict[str, float]:
        stats = {}
        with self.lock:
            for k in self.metric_sums:
                stats[k] = div(self.metric_sums[k], self._counts[k])

        if reset:
            self.reset()

        return stats

    def mean_stats(self, reset: bool = True) -> Dict[str, tuple[float, int]]:
        stats = {}
        with self.lock:
            for k in self.metric_sums:
                stats[k] = (self.metric_sums[k], self._counts[k])

        if reset:
            self.reset()

        return stats

    def reset(self):
        with self.lock:
            self.metric_sums = defaultdict(float)
            self._counts = defaultdict(int)
            self.last_reset = timer()


class LogFormatter(logging.Formatter):
    def __init__(self):
        self.start_time = time.time()
        self.rank = get_global_rank()
        self.show_rank = not get_is_slurm_job()  # srun has --label

    def format(self, record):
        path_tail = ".".join(record.pathname.split(os.sep)[-3:])[:-3]  # last <=3 components, no "".py"

        location = f"{path_tail}:{record.funcName}:{record.lineno}"
        subsecond, seconds = math.modf(record.created)
        curr_date = (
            time.strftime("%y-%m-%d %H:%M:%S", time.localtime(seconds))
            + f".{int(subsecond * 1_000_000):06d}"
        )
        delta = timedelta(seconds=round(record.created - self.start_time))
        if self.show_rank:
            prefix = f"{self.rank}: {record.levelname:<7} {curr_date} - {delta} - {location} - "
        else:
            prefix = f"{record.levelname:<7} {curr_date} - {delta} - {location} - "

        # logged content
        content = record.getMessage()
        indent = " " * len(prefix)
        content = content.replace("\n", "\n" + indent)

        # Exception handling as in the default formatter, albeit with indenting
        # according to our custom prefix
        if record.exc_info:
            # Cache the traceback text to avoid converting it multiple times
            # (it's constant anyway)
            if not record.exc_text:
                record.exc_text = self.formatException(record.exc_info)
        if record.exc_text:
            if content[-1:] != "\n":
                content = content + "\n" + indent
            content = content + indent.join(
                [l + "\n" for l in record.exc_text.splitlines()]
            )
            if content[-1:] == "\n":
                content = content[:-1]
        if record.stack_info:
            if content[-1:] != "\n":
                content = content + "\n" + indent
            stack_text = self.formatStack(record.stack_info)
            content = content + indent.join([l + "\n" for l in stack_text.splitlines()])
            if content[-1:] == "\n":
                content = content[:-1]

        return prefix + content


def initialize_logger() -> logging.Logger:
    # log everything
    logger = logging.getLogger()
    logger.setLevel(logging.NOTSET)

    # stdout: everything
    stdout_handler = logging.StreamHandler(sys.stdout)
    stdout_handler.setLevel(logging.NOTSET)
    stdout_handler.setFormatter(LogFormatter())

    # stderr: warnings / errors and above
    stderr_handler = logging.StreamHandler(sys.stderr)
    stderr_handler.setLevel(logging.WARNING)
    stderr_handler.setFormatter(LogFormatter())

    # set stream handlers
    logger.handlers.clear()  # TODO: remove once fixed in xformers
    # assert len(logger.handlers) == 0, logger.handlers
    logger.handlers.append(stdout_handler)
    logger.handlers.append(stderr_handler)

    # turn package loggers silent
    logging.getLogger("filelock").setLevel(logging.WARNING)

    return logger


if __name__ == "__main__":
    logger = initialize_logger()
    logger.debug("Test message")