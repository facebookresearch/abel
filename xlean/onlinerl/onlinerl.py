# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

import os
import pickle
from dataclasses import dataclass
from datetime import timedelta
from logging import getLogger
from typing import Iterable

try:  # try/catch for moodist to enable CI runs
    import moodist
except ImportError:
    moodist = None

import torch
import torch.distributed
from fairscale.nn.model_parallel.utils import ensure_divisibility

from xlean.codegen.xlformers.src.slurm import (
    get_global_rank,
    get_is_slurm_job,
    get_local_rank,
    get_master_addr,
    get_master_port,
    get_world_size,
)

logger = getLogger()


@dataclass
class Group:
    pg: torch.distributed.ProcessGroup
    ranks: list[int]
    size: int
    member: bool
    index: int | None

    def barrier(self):
        assert self.member
        self.pg.barrier().wait()

    def all_gather(self, output_tensors, input_tensor):
        self.pg.allgather([output_tensors], [input_tensor]).wait()

    def all_gather_into_tensor(self, output_tensor, input_tensor):
        self.pg._allgather_base(output_tensor, input_tensor).wait()

    def all_gather_object(self, obj):
        input_tensor: torch.Tensor = torch.frombuffer(
            pickle.dumps(obj), dtype=torch.uint8
        )
        all_sizes = torch.empty(self.size, dtype=torch.long)
        self.all_gather_into_tensor(all_sizes, torch.LongTensor([input_tensor.numel()]))
        max_size = all_sizes.max().item()
        new_input_tensor = torch.empty(max_size, dtype=input_tensor.dtype)
        new_input_tensor[: input_tensor.numel()].copy_(input_tensor)
        output_tensor = torch.empty((self.size, max_size), dtype=input_tensor.dtype)
        self.all_gather_into_tensor(output_tensor.flatten(), new_input_tensor)
        return list(
            pickle.loads(output_tensor[i, : all_sizes[i].item()].numpy().tobytes())
            for i in range(self.size)
        )

    def all_reduce(self, tensor):
        self.pg.allreduce([tensor]).wait()

    def gather(self, tensor, gather_list=None, dst=0):
        opts = torch.distributed.GatherOptions()
        opts.rootRank = dst
        self.pg.gather(
            [] if gather_list is None else [gather_list], [tensor], opts
        ).wait()

    def gather_object(self, obj, dst):
        input_tensor: torch.Tensor = torch.frombuffer(
            pickle.dumps(obj), dtype=torch.uint8
        )
        all_sizes = torch.empty(self.size, dtype=torch.long)
        self.all_gather_into_tensor(all_sizes, torch.LongTensor([input_tensor.numel()]))
        max_size = all_sizes.max().item()
        new_input_tensor = torch.empty(max_size, dtype=input_tensor.dtype)
        new_input_tensor[: input_tensor.numel()].copy_(input_tensor)
        if self.index == dst:
            output_tensor = torch.empty((self.size, max_size), dtype=input_tensor.dtype)
            self.gather(new_input_tensor, output_tensor.unbind(), dst=dst)
            return list(
                pickle.loads(output_tensor[i, : all_sizes[i].item()].numpy().tobytes())
                for i in range(self.size)
            )
        else:
            self.gather(new_input_tensor, dst=dst)

    def broadcast(self, tensor, src):
        opts = torch.distributed.BroadcastOptions()
        opts.rootTensor = 0
        opts.rootRank = src
        self.pg.broadcast([tensor], opts).wait()

    def broadcast_object(self, obj=None, src=0):
        if self.index == src:
            tensor: torch.Tensor = torch.frombuffer(
                pickle.dumps(obj), dtype=torch.uint8
            )
            self.broadcast(torch.LongTensor([tensor.numel()]), src)
            self.broadcast(tensor, src)
        else:
            size = torch.empty(1, dtype=torch.long)
            self.broadcast(size, src)
            tensor = torch.empty(size.item(), dtype=torch.uint8)
            self.broadcast(tensor, src)
        return pickle.loads(tensor.numpy().tobytes())


@dataclass
class Groups:
    all: Group
    dp: list[Group]
    mp: list[Group]


class OnlineRLContext:
    def __init__(self, timeout: int = 1800):
        self.timeout = timedelta(seconds=timeout)
        self.group_counter = 0
        self.all_group: Group = None

    def new_group(self, ranks: Iterable[int], backend=None, pg=None, no_pg=False):
        member = self.rank in ranks
        index = None
        ranks = list(sorted(ranks))
        if member:
            index = ranks.index(self.rank)
        prefix = "group-%d-%d-%s" % (self.group_counter, len(ranks), backend)
        if self.all_group is not None:
            all_params = self.all_group.all_gather_object((prefix, ranks))
            for n_prefix, n_ranks in all_params:
                assert n_prefix == prefix
                assert n_ranks == ranks
        else:
            logger.info("new_group: prefix %s, ranks %s", prefix, ranks)
        store = torch.distributed.PrefixStore(prefix, self.outer_store)
        self.group_counter += 1
        if pg is None and not no_pg and member:
            assert index is not None
            if backend == "moodist":
                pg = moodist.create_moodist_backend(
                    store, index, len(ranks), self.timeout
                )
            elif backend == "nccl":
                pg = torch.distributed.ProcessGroupNCCL(
                    store, index, len(ranks), self.timeout
                )
            elif backend == "gloo":
                pg = torch.distributed.ProcessGroupGloo(
                    store, index, len(ranks), self.timeout
                )
            else:
                raise RuntimeError("unknown backend %s" % backend)

        logger.debug(f"new group, ranks {ranks}")
        r = Group(pg, ranks, len(ranks), member, index)
        if backend == "nccl":
            # pytorch nccl has some strange behavior where barrier will allocate memory
            # on the wrong device if we don't tell it what device to use by doing... this.
            # no idea why pytorch doesn't just use the current device
            tensor = torch.zeros(3, device="cuda")
            r.all_reduce(tensor)
        return r

    def initialize(self, num_workers: int, model_parallel_size: int):
        workers_group_size = model_parallel_size

        outer_rank = get_global_rank()
        outer_size = get_world_size()

        self.rank = outer_rank
        self.world_size = outer_size

        logger.info("onlinerl: rank %d/%d" % (outer_rank, outer_size))

        assert not torch.distributed.is_initialized()
        # assert outer_size > num_workers
        assert outer_size >= num_workers
        if outer_size == num_workers:
            logger.warning(f"ORL used for an evaluation without trainers!")

        num_trainers = outer_size - num_workers
        assert num_workers > 0
        # assert num_trainers > 0
        assert num_trainers >= 0
        logger.info("onlinerl trainers: %d workers: %d" % (num_trainers, num_workers))
        ensure_divisibility(num_workers, workers_group_size)

        torch.cuda.set_device(get_local_rank())

        logger.info("onlinerl: Waiting for all ranks to connect ")

        self.outer_store = torch.distributed.TCPStore(
            get_master_addr(),
            get_master_port(job_id=int(os.environ.get("SLURM_JOB_ID", -1))) + 1,
            None,
            outer_rank == 0,
            self.timeout,
        )
        self.all_group = self.new_group(range(outer_size), "moodist")
        # self.all_group = self.new_group(range(outer_size), "gloo")
        self.all_group.barrier()

        logger.info("onlinerl: All ranks connected, doing init_process_group")

        is_worker = self.rank >= num_trainers
        if is_worker:
            worker_rank = self.rank - num_trainers
            inner_size = workers_group_size
            inner_rank = worker_rank % workers_group_size
            prefix = "w/%d" % (worker_rank // workers_group_size)
        else:
            worker_rank = None
            inner_size = num_trainers
            inner_rank = outer_rank
            prefix = "t/0"

        logger.info("onlinerl: rank %d store prefix is %s", self.rank, prefix)
        self.inner_store = torch.distributed.PrefixStore(prefix, self.outer_store)
        torch.distributed.init_process_group(
            store=self.inner_store,
            world_size=inner_size,
            rank=inner_rank,
            backend="nccl",
            timeout=self.timeout,
        )

        # XXX monkey-patch environment variables to reflect
        # - trainer-wide world size and rank for trainers
        # - MP world size and rank for workers
        if get_is_slurm_job():
            os.environ["_SLURM_ORIG_PROCID"] = os.environ["SLURM_PROCID"]
            os.environ["SLURM_NTASKS"] = str(inner_size)
            os.environ["SLURM_PROCID"] = str(inner_rank)
        else:
            os.environ["WORLD_SIZE"] = str(inner_size)
            os.environ["RANK"] = str(inner_rank)

        get_world_size.cache_clear()
        get_global_rank.cache_clear()

        assert get_world_size() == inner_size
        assert get_global_rank() == inner_rank
        assert torch.distributed.get_world_size() == inner_size
        assert torch.distributed.get_rank() == inner_rank

        self.num_workers = num_workers
        self.num_trainers = num_trainers
        self.is_worker = is_worker
        self.worker_rank = worker_rank
        self.workers_group_size = workers_group_size

        train_model_parallel_size = model_parallel_size
        workers_model_parallel_size = workers_group_size
        assert train_model_parallel_size == workers_model_parallel_size

        self.train_model_parallel_size = train_model_parallel_size
        self.workers_model_parallel_size = workers_model_parallel_size

        world_size = outer_size

        group_offset = 0

        def new_groups(group_size, model_parallel_size):
            nonlocal group_offset
            ranks = torch.LongTensor(range(group_size))
            ranks += group_offset
            group_offset += group_size
            this_group = self.new_group(ranks.tolist(), no_pg=True)

            ensure_divisibility(group_size, model_parallel_size)
            data_parallel_size = group_size // model_parallel_size

            ranks = ranks.view(data_parallel_size, model_parallel_size)

            data_parallel_groups = []
            model_parallel_groups = []
            for i in range(model_parallel_size):
                data_parallel_groups.append(
                    self.new_group(ranks[:, i].tolist(), no_pg=True)
                )
            for i in range(data_parallel_size):
                model_parallel_groups.append(
                    self.new_group(ranks[i, :].tolist(), no_pg=True)
                )
            return Groups(this_group, data_parallel_groups, model_parallel_groups)

        self.train_group = new_groups(num_trainers, train_model_parallel_size)
        self.worker_groups = list(
            new_groups(workers_group_size, workers_model_parallel_size)
            for _ in range(num_workers // workers_group_size)
        )

        self.all_workers_group = self.new_group(
            list(r for g in self.worker_groups for r in g.all.ranks), "moodist"
        )
        # self.all_workers_group = self.new_group(
        #     list(r for g in self.worker_groups for r in g.all.ranks), "gloo"
        # )

        torch.cuda.synchronize()
        self.all_group.barrier()
        if self.all_workers_group.member:
            self.all_workers_group.barrier()
        torch.cuda.synchronize()

        self.boot_id = get_boot_id()

        self.rank_nodes = []
        self.ranks_per_node: list[list[int]] = []

        output = self.all_group.all_gather_object(self.boot_id)
        node_ids: dict[str | None, int] = {}
        for nrank, name in zip(range(world_size), output):
            if name not in node_ids:
                node_ids[name] = len(self.ranks_per_node)
                self.ranks_per_node.append([])
            self.rank_nodes.append(node_ids[name])
            self.ranks_per_node[node_ids[name]].append(nrank)

        self.rank_localid: list[int | None] = [None] * world_size
        for v in self.ranks_per_node:
            for i, r in zip(range(len(v)), v):
                self.rank_localid[r] = i

        for nrank, node in zip(range(world_size), self.rank_nodes):
            assert self.rank_localid[nrank] is not None
            logger.debug(
                "Rank %d is on node %d with local id %d"
                % (nrank, node, self.rank_localid[nrank])  # type: ignore
            )

        # from .data_transfer import DataTransfer

        # self.data_transfer = DataTransfer(self)

        from .model_transfer import ModelTransfer

        self.model_transfer = ModelTransfer(self)


def get_boot_id() -> str:
    filename = "/proc/sys/kernel/random/boot_id"
    if os.path.exists(filename):
        with open(filename, "rb") as f:
            return f.read().strip().decode()
    import socket

    return socket.gethostname()