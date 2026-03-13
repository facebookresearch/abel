# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

import random
import time
from logging import getLogger

import torch
import torch.distributed

from src.onlinerl import Group, OnlineRLContext

logger = getLogger()


class DataTransfer:
    def __init__(self, orl: OnlineRLContext):
        self.data_format: dict | None = None
        self.rank_shuffle_random = random.Random(42)
        self.local_random = random.Random(4242)
        self.distributed_tag = 4200
        self.received_data_cached: dict[str, torch.Tensor] | None = None
        self.orl = orl
        self.first_op = True

        self.local_random.seed("%s_%d" % (self.orl.boot_id, orl.rank))

        self.all_group = orl.new_group(range(orl.world_size), backend="gloo")
        self.gloo_group = orl.new_group(range(orl.world_size), backend="gloo")

    def send_recv_data(
        self,
        local_data: list[dict] | None = None,
        wants_data=False,
        exclude_keys: set[str] | None = None,
    ):
        orl = self.orl
        group = self.all_group
        rank = group.index
        world_size = group.size

        assert world_size == orl.world_size
        assert rank == orl.rank

        # This function is executed in a thread in parallel to the model forwards etc,
        # thus it needs to be very careful to not create NCCL deadlocks.
        # We use Gloo for light-weight group synchronization,
        # and use NCCL only for peer-to-peer transfers between pairs of peers that
        # have no other NCCL communication between that pair going on in other threads.

        # some processes may be stuck waiting here for several seconds,
        # so we want this barrier to be as light-weight as possible.
        self.gloo_group.barrier()

        if self.first_op:
            local_data = None

        local_data_size = 0 if local_data is None else len(local_data)
        ready = local_data_size > 0

        if wants_data:
            assert not ready
            if self.received_data_cached is not None:
                wants_data = False

        n_ready = torch.Tensor([1 if ready or self.first_op else 0])
        self.gloo_group.all_reduce(n_ready)
        if n_ready == 0:
            # logger.debug("No data yet!")
            time.sleep(0.25)
            return False, None

        if self.data_format is None:
            if ready:
                assert local_data is not None
                data = local_data[0]
                if exclude_keys:
                    data = {k: v for k, v in data.items() if k not in exclude_keys}
                self.data_format = {
                    "keys": tuple(data.keys()),
                    "shapes": tuple(tuple(t.shape) for t in data.values()),
                    "dtypes": tuple(t.dtype for t in data.values()),
                }
            output = self.gloo_group.all_gather_object(self.data_format)
            for d in output:
                if d is not None:
                    if self.data_format is None:
                        self.data_format = d
                    assert self.data_format["keys"] == d["keys"]
                    assert self.data_format["shapes"] == d["shapes"]
                    assert self.data_format["dtypes"] == d["dtypes"]
            if not self.first_op:
                assert isinstance(self.data_format, dict)

                logger.debug("data_format is %s", self.data_format)

        all_data_sizes_t = torch.zeros((world_size,))
        all_data_sizes_t[rank] = -1 if wants_data else local_data_size
        self.gloo_group.all_gather(
            list(all_data_sizes_t.chunk(world_size)),
            all_data_sizes_t[rank].unsqueeze(-1),
        )
        all_data_sizes = all_data_sizes_t.tolist()

        logger.debug("Rank %d, pre-algo all_data_sizes is %s", orl.rank, all_data_sizes)

        received_data = None
        data_format = self.data_format

        start = time.monotonic()

        # algorithm for finding which ranks send data to which ranks
        # this needs to be deterministic across all ranks
        all_ranks = list(range(world_size))
        self.rank_shuffle_random.shuffle(all_ranks)
        offsets = list(range(1, min(world_size, 64)))
        offsets2 = list(offsets)
        offsets[1::2] = offsets2[: len(offsets2) // 2]
        offsets[::2] = reversed(offsets2[len(offsets2) // 2 :])
        if world_size > 64:
            offsets2 = list(range(64, world_size))
            self.rank_shuffle_random.shuffle(offsets2)
            offsets = offsets + offsets2
        assert sorted(offsets) == list(range(1, world_size))

        num_ops = 0

        def recv(tensor: torch.Tensor, src: int, group: Group, tag: int):
            return group.pg.recv([tensor], src, tag).wait()

        def send(tensor: torch.Tensor, dst: int, group: Group, tag: int):
            return group.pg.send([tensor], dst, tag).wait()

        if self.first_op:
            self.first_op = False
            logger.debug("Rank %d doing first op!", orl.rank)
            for dst in all_ranks:
                for src in all_ranks:
                    if dst == src:
                        continue
                    if dst == rank:
                        dummy = torch.zeros(4, device="cpu")
                        num_ops += 1
                        recv(
                            dummy,
                            src,
                            group,
                            self.distributed_tag,
                        )
                    elif src == rank:
                        dummy = torch.zeros(4, device="cpu")
                        num_ops += 1
                        send(
                            dummy,
                            dst,
                            group,
                            self.distributed_tag,
                        )
                    self.distributed_tag += 1

        cost = [0] * world_size
        for dst_rank in all_ranks:
            if all_data_sizes[dst_rank] == -1:
                best_score = None
                best_src_rank = None
                same_node_ranks = orl.ranks_per_node[orl.rank_nodes[dst_rank]]
                for src_rank in same_node_ranks:
                    if all_data_sizes[src_rank] > 0:
                        score = cost[src_rank]
                        if best_src_rank is None or score < best_score:
                            best_src_rank = src_rank
                            best_score = score
                if best_src_rank is None:
                    for i, offset in zip(range(world_size), offsets):
                        src_rank = (dst_rank + offset) % world_size
                        if all_data_sizes[src_rank] > 0:
                            score = cost[src_rank]
                            if orl.rank_nodes[src_rank] != orl.rank_nodes[dst_rank]:
                                # prefer transferring between close ranks
                                score += 32 + i
                                # infiniband topology is often such that gpu/nic N on one node
                                # is directly/better connected to gpu/nic N on another node
                                if (
                                    orl.rank_localid[src_rank]
                                    == orl.rank_localid[dst_rank]
                                ):
                                    score -= 8
                            if best_src_rank is None or score < best_score:  # type: ignore
                                best_src_rank = src_rank
                                best_score = score
                                if score == 0:
                                    break
                        if best_src_rank is not None and i >= max(128, score):
                            break
                if best_src_rank is not None:
                    src_rank = best_src_rank
                    assert src_rank != dst_rank
                    cost[src_rank] += 8
                    # logger.debug("send data from %d -> %d" % (src_rank, dst_rank))
                    all_data_sizes[src_rank] -= 1
                    all_data_sizes[dst_rank] = 0
                    assert data_format is not None
                    if src_rank == rank:
                        assert local_data is not None
                        assert len(local_data) > 0
                        assert not wants_data
                        data = local_data.pop(-1)
                        if exclude_keys:
                            data = {
                                k: v for k, v in data.items() if k not in exclude_keys
                            }
                        # logger.debug("data keys is %s" % str(data.keys()))
                        # logger.debug("df keys is %s" % str(data_format["keys"]))
                        assert tuple(data.keys()) == data_format["keys"]
                        for key, shape, dtype in zip(
                            data_format["keys"],
                            data_format["shapes"],
                            data_format["dtypes"],
                        ):
                            # logger.debug(
                            #     "isend to %d with tag %d (key %s shape %s dtype %s)"
                            #     % (dst_rank, self.distributed_tag, key, shape, dtype),
                            # )
                            t: torch.Tensor = data[key]
                            assert t.shape == shape
                            assert t.dtype == dtype
                            num_ops += 1
                            send(
                                t.cpu(),
                                dst_rank,
                                group,
                                self.distributed_tag,
                            )
                            self.distributed_tag += 1
                        pass
                    elif dst_rank == rank:
                        assert wants_data
                        assert received_data is None
                        received_data = {}
                        for key, shape, dtype in zip(
                            data_format["keys"],
                            data_format["shapes"],
                            data_format["dtypes"],
                        ):
                            t = torch.empty(shape, dtype=dtype, device="cpu")
                            received_data[key] = t
                            # logger.debug(
                            #     "irecv from %d with tag %d (key %s shape %s dtype %s)"
                            #     % (src_rank, self.distributed_tag, key, shape, dtype),
                            # )
                            num_ops += 1
                            recv(
                                t,
                                src_rank,
                                group,
                                self.distributed_tag,
                            )
                            self.distributed_tag += 1
                    else:
                        self.distributed_tag += len(data_format["keys"])
                    self.distributed_tag += 100
        logger.debug(
            "Rank %d, send_recv algo took %fs, with %d ops",
            orl.rank,
            time.monotonic() - start,
            num_ops,
        )

        for dst_rank in all_ranks:
            if all_data_sizes[dst_rank] == -1:
                if received_data is not None:
                    assert self.received_data_cached is None
                    self.received_data_cached = received_data
                    logger.debug("Rank %d, caching received data for later!", orl.rank)
                return num_ops > 0, None

        if self.received_data_cached is not None:
            logger.debug("Rank %d, returning cached data!", orl.rank)
            assert received_data is None
            received_data = self.received_data_cached
            self.received_data_cached = None

        if received_data is not None:
            received_data = {k: v.cuda() for k, v in received_data.items()}

        return True, received_data