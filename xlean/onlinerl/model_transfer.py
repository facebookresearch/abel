# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

import concurrent
import time
from logging import getLogger
from timeit import default_timer as timer
from typing import Iterable, Optional

import moodist
from xlean.onlinerl.onlinerl import Group, OnlineRLContext
import torch
import torch.distributed
from fairscale.nn.model_parallel.utils import (
    divide_and_check_no_remainder,
    ensure_divisibility,
)


logger = getLogger()


class CpuCopy:
    def __init__(self, parameters: Iterable[torch.Tensor]):
        self.cpu_params = list(
            p.data.to(copy=True, device="cpu").pin_memory() for p in parameters
        )
        self.event = torch.cuda.Event()
        self.cpu_copy: list[torch.Tensor]

    def copy(self, parameters: Iterable[torch.Tensor]):
        parameters = list(parameters)
        assert len(parameters) == len(self.cpu_params)
        for dst, src in zip(self.cpu_params, parameters):
            assert dst.numel() == src.numel()
            dst.copy_(src, non_blocking=True)
        self.event.record()

    def wait(self):
        self.event.synchronize()


def poll_future(future):
    if future is None or not future.done():
        return
    return future.result()


class ModelTransfer:
    def __init__(self, orl: OnlineRLContext):
        self.cpu_copy = None
        self.extra_state = None
        self.incoming_extra_state = None
        self.outgoing_extra_state = None
        self.orl = orl
        self.gather_padded_sizes = None
        self.gather_dtypes = None
        self.loop_step = -1

        assert len(orl.train_group.dp) == orl.train_model_parallel_size
        assert orl.workers_model_parallel_size == orl.train_model_parallel_size

        self.stage1_groups: list[Group] = []
        self.stage1_gather_dst: list[int] = []
        self.stage2_groups: list[Group] = []
        self.stage2_broadcast_src: list[int] = []

        self.stage2_model_parallel_sync_group: Optional[Group] = None
        for wg in orl.worker_groups:
            for mpg in wg.mp:
                group = orl.new_group(mpg.ranks, backend="moodist")
                if not mpg.member:
                    continue
                assert self.stage2_model_parallel_sync_group is None
                self.stage2_model_parallel_sync_group = group

        for group in orl.worker_groups:
            for i in range(len(group.mp)):
                logger.debug("worker group, mp %d ranks %s", i, str(group.mp[i].ranks))
            for i in range(len(group.dp)):
                logger.debug("worker group, dp %d ranks %s", i, str(group.dp[i].ranks))
            assert group.mp[0].size == orl.workers_group_size
            assert len(group.dp) == orl.train_model_parallel_size

        def split(a, b) -> list[int]:
            amax = a * b
            if b > 1:
                amax += a * b // (b - 1) - 1
            index = 0
            indices: list[int] = []
            while len(indices) < b:
                indices.append(index // b)
                index += (amax - index) // (b - len(indices) + 1)
            return indices

        train_mp_size = len(orl.train_group.dp)
        worker_groups = len(orl.worker_groups)

        worker_group_indices = split(worker_groups, train_mp_size)

        for dp_group, dp_index, worker_group_index in zip(
            orl.train_group.dp, range(train_mp_size), worker_group_indices
        ):
            stage1_ranks = list(dp_group.ranks)
            worker_group = orl.worker_groups[worker_group_index].dp[dp_index]
            assert len(worker_group.ranks) == 1
            gather_dst_rank = worker_group.ranks[0]
            stage1_ranks.append(gather_dst_rank)
            stage2_ranks = []
            for group in orl.worker_groups:
                stage2_ranks.extend(group.dp[dp_index].ranks)
            assert gather_dst_rank in stage2_ranks

            assert stage1_ranks == sorted(stage1_ranks)
            assert stage2_ranks == sorted(stage2_ranks)

            logger.debug("stage1_ranks for dp_index %d is: %s", dp_index, stage1_ranks)
            logger.debug("stage2_ranks for dp_index %d is: %s", dp_index, stage2_ranks)

            self.stage1_groups.append(orl.new_group(stage1_ranks, backend="moodist"))
            self.stage1_gather_dst.append(stage1_ranks.index(gather_dst_rank))
            self.stage2_groups.append(orl.new_group(stage2_ranks, backend="moodist"))
            self.stage2_broadcast_src.append(stage2_ranks.index(gather_dst_rank))

        stage1_all_ranks = list()
        for group in self.stage1_groups:
            stage1_all_ranks += group.ranks
        self.stage1_all_group = orl.new_group(stage1_all_ranks, backend="moodist")

        self.is_in_stage1 = False
        for g in self.stage1_groups:
            assert not (self.is_in_stage1 and g.member)
            self.is_in_stage1 |= g.member
        self.stage2_ready = False
        self.stage2_busy_broadcasting = False
        self.stage1_broadcast_future = None
        self.stage1_gather_future = None

        self.single_thread_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)

        if not orl.is_worker:
            assert self.is_in_stage1
        else:
            found = False
            for g in self.stage2_groups:
                assert not (found and g.member)
                found |= g.member
            assert found

    def worker_init(self, model):
        self.cpu_copy = CpuCopy(model.parameters())

    def stage1(self, model, outgoing_extra_state=None):
        orl = self.orl

        if not self.is_in_stage1:
            assert orl.is_worker
            for stage2_group, src in zip(self.stage2_groups, self.stage2_broadcast_src):
                if stage2_group.member:
                    break

            # we are not allowed to modify cpu_params if stage2_ready is set
            if self.stage2_ready:
                return False

            stage2_group.barrier()

            start = time.monotonic()

            assert not self.stage2_ready
            for cpu_tensor in self.cpu_copy.cpu_params:
                stage2_group.broadcast(cpu_tensor, src=src)
            self.incoming_extra_state = stage2_group.broadcast_object(src=src)

            logger.debug(
                "Rank %d recvd (broadcast) params in %fs",
                orl.rank,
                time.monotonic() - start,
            )

            # logger.debug(
            #     "Rank %d recv cpu copy sum: %f"
            #     % (orl.rank, sum(t.float().sum() for t in self.cpu_copy.cpu_params))
            # )

            self.stage2_ready = True
            return True

        train_dp_size = divide_and_check_no_remainder(
            len(orl.train_group.all.ranks), orl.train_model_parallel_size
        )
        assert train_dp_size == orl.train_group.dp[0].size

        # if model is not None:
        #     logger.debug(
        #         "Rank %d parameter sum: %f"
        #         % (orl.rank, sum(t.float().sum() for t in model.parameters()))
        #     )

        if self.cpu_copy is None:
            self.cpu_copy = CpuCopy(model.parameters())

        if not orl.is_worker:
            # only trainers do any cuda-stuff in this function
            torch.cuda.current_stream().synchronize()
        self.stage1_all_group.barrier()

        # poll the futures just to forward exceptions
        poll_future(self.stage1_broadcast_future)
        poll_future(self.stage1_gather_future)

        # We cannot send new parameters if any worker has stage2_ready, since this means
        # they have not yet distributed the previous parameters to all other workers.
        # The reason for this is that we may update parameters while they are being sent,
        # or workers may end up with different data parallel groups having different model versions.
        # There are other ways around this, but this is the easiest.
        n_busy = torch.Tensor(
            [1 if self.stage2_ready or self.stage2_busy_broadcasting else 0]
        )
        # logger.debug("Rank %d: stage1 local busy is %s", orl.rank, str(n_busy))
        self.stage1_all_group.all_reduce(n_busy)
        # logger.debug("Rank %d stage1: n_busy %g", orl.rank, n_busy)
        assert int(n_busy) == n_busy
        if n_busy != 0:
            if orl.rank == 0:
                logger.info(f"ORL skip stage1 because {n_busy=}")
            return False

        assert not self.stage2_ready and not self.stage2_busy_broadcasting

        for group, dst_index in zip(self.stage1_groups, self.stage1_gather_dst):
            if group.member:
                break
        # assert isinstance(group, Group)
        assert isinstance(dst_index, int)
        dst_rank = group.ranks[dst_index]

        if self.stage1_gather_future is not None:
            self.stage1_gather_future.result()

        if self.gather_dtypes is None:
            param_info = []
            for p in self.cpu_copy.cpu_params:
                p: torch.nn.Parameter
                param_info.append((p.shape, p.dtype))
                assert p.is_contiguous()

            all_param_info = group.all_gather_object(param_info)

            if not orl.is_worker:
                assert group.index != dst_index
                assert all(
                    a == b
                    for i, a, b in zip(range(group.size), param_info, all_param_info[0])
                    if i != dst_index
                )
            else:
                assert group.index == dst_index
                assert all(
                    a[0] >= b[0]
                    for i, a, b in zip(range(group.size), param_info, all_param_info[0])
                    if i != dst_index
                )

            for i, rank in zip(all_param_info, group.ranks):
                if rank == dst_rank:
                    self.gather_dtypes = list(j[1] for j in i)
            assert self.gather_dtypes is not None
            # logger.debug(f"gather_dtypes is {self.gather_dtypes}")

            self.cpu_copy.cpu_params = list(
                p.to(dtype).pin_memory()
                for p, dtype in zip(self.cpu_copy.cpu_params, self.gather_dtypes)
            )

        if not orl.is_worker:
            start = time.monotonic()

            assert orl.rank != dst_rank
            self.cpu_copy.copy(model.parameters())
            self.outgoing_extra_state = outgoing_extra_state

            # do the gather in its own little thread, so training can resume
            def f():
                start = time.monotonic()
                self.cpu_copy.wait()
                for cpu_tensor, dtype in zip(
                    self.cpu_copy.cpu_params, self.gather_dtypes
                ):
                    assert cpu_tensor.dtype == dtype
                    group.gather(cpu_tensor, dst=dst_index)
                group.gather_object(self.outgoing_extra_state, dst=dst_index)
                logger.debug(
                    "Rank %d sent parameters in %fs", orl.rank, time.monotonic() - start
                )

            self.stage1_gather_future = self.single_thread_pool.submit(f)
            logger.debug(
                "Rank %d copied parameters in %fs", orl.rank, time.monotonic() - start
            )

            # start = time.monotonic()
            # logger.debug(
            #     "Rank %d post-sync cpu copy sum: %f"
            #     % (orl.rank, sum(t.float().sum() for t in self.cpu_copy.cpu_params))
            # )

            # logger.debug("Rank %d calc in %fs" % (orl.rank, time.monotonic() - start))

            # logger.debug(
            #     "Rank %d post-sync parameter sum: %f"
            #     % (orl.rank, sum(t.float().sum() for t in model.parameters()))
            # )
        else:
            start = time.monotonic()

            assert orl.rank == dst_rank

            if self.gather_padded_sizes is None:
                self.gather_padded_sizes = []
                self.gather_padded_tensors = []
                self.gather_padded_chunks = []
                for cpu_tensor in self.cpu_copy.cpu_params:
                    tensor = cpu_tensor.flatten()
                    chunks = tensor.chunk(train_dp_size)
                    numel = chunks[0].numel() * group.size
                    padded_tensor = cpu_tensor.new_zeros(numel)
                    chunks = list(padded_tensor.chunk(group.size))
                    assert len(chunks) == group.size
                    ensure_divisibility(numel, len(chunks))
                    self.gather_padded_sizes.append(numel)
                    self.gather_padded_tensors.append(padded_tensor)
                    self.gather_padded_chunks.append(chunks)

            assert not self.stage2_ready
            for numel, cpu_tensor, padded_tensor, chunks in zip(
                self.gather_padded_sizes,
                self.cpu_copy.cpu_params,
                self.gather_padded_tensors,
                self.gather_padded_chunks,
            ):
                group.gather(chunks[group.index], gather_list=chunks, dst=dst_index)
                cpu_tensor.copy_(padded_tensor[: cpu_tensor.numel()])
            object_list = group.gather_object(None, dst=dst_index)
            self.incoming_extra_state = object_list[0]
            # we could do some sanity checking here, to check that all extra_state objects are equal
            #   (except the last one, which will be None)

            logger.debug(
                "Rank %d stage1 received parameters in %fs",
                orl.rank,
                time.monotonic() - start,
            )

            # start = time.monotonic()
            # logger.debug(
            #     "Rank %d post-sync cpu copy sum: %f"
            #     % (orl.rank, sum(t.float().sum() for t in self.cpu_copy.cpu_params))
            # )

            # logger.debug("Rank %d calc in %fs" % (orl.rank, time.monotonic() - start))

            for stage2_group in self.stage2_groups:
                if stage2_group.member:
                    break

            assert not self.stage2_busy_broadcasting
            self.stage2_ready = True
            self.stage2_busy_broadcasting = True

            if self.stage1_broadcast_future is not None:
                self.stage1_broadcast_future.result()

            # we do this in its own little thread, as the barrier and broadcast
            # can be delayed quite a bit if some workers have not yet finished
            # their previous model update
            def f():
                start = time.monotonic()
                stage2_group.barrier()
                for cpu_tensor in self.cpu_copy.cpu_params:
                    stage2_group.broadcast(cpu_tensor, src=stage2_group.index)
                stage2_group.broadcast_object(
                    self.incoming_extra_state, src=stage2_group.index
                )
                logger.debug(
                    "Rank %d broadcasted params in %fs",
                    orl.rank,
                    time.monotonic() - start,
                )
                self.stage2_busy_broadcasting = False

            self.stage1_broadcast_future = self.single_thread_pool.submit(f)

        return True

    def stage2(self, model: torch.nn.Module):
        orl = self.orl
        assert orl.is_worker
        assert self.stage2_model_parallel_sync_group is not None

        self.stage2_model_parallel_sync_group.barrier()

        n_ready = torch.Tensor([1 if self.stage2_ready else 0])
        # logger.debug("Rank %d: stage2 local ready is %s", orl.rank, str(n_ready))
        self.stage2_model_parallel_sync_group.all_reduce(n_ready)
        # logger.debug(
        #     "Rank %d: stage2 ready %d/%d",
        #     orl.rank,
        #     n_ready,
        #     self.stage2_model_parallel_sync_group.size,
        # )
        if n_ready != self.stage2_model_parallel_sync_group.size:
            return False

        assert self.stage2_ready
        assert self.cpu_copy is not None
        for cpu_tensor, parameter in zip(self.cpu_copy.cpu_params, model.parameters()):
            parameter.detach().copy_(cpu_tensor, non_blocking=True)
        self.extra_state = self.incoming_extra_state
        if "step" in self.extra_state:
            self.loop_step = self.extra_state["step"]

        torch.cuda.current_stream().synchronize()

        # logger.debug("copy done?")

        # logger.debug(
        #     "Rank %d post-sync parameter sum: %f"
        #     % (orl.rank, sum(t.float().sum() for t in model.parameters()))
        # )

        self.stage2_ready = False
        return True

    def wait_for_initial_model(self, model: torch.nn.Module, timeout: int = 1200):
        start = timer()
        last_log = start
        while not self.stage2(model):
            if timer() - last_log > 10.0:
                logger.info(f"Waiting for initial model for {timer() - start:.0f}s")
                last_log = timer()
            if timer() - start > timeout:
                raise RuntimeError("Timeout waiting for initial model")
            time.sleep(1)