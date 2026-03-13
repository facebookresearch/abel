# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

import os
from queue import Empty, Full
import time
from typing import Any, Dict, Generator, Iterator, List, Optional, Tuple
from logging import getLogger
import multiprocessing as mp
import numpy as np
from time import perf_counter as timer

from xlean.codegen.xlformers.src.data.iterator.base import Batch, DataIterator, ORLBatch
from xlean.codegen.xlformers.src.data.iterator.jsonl import JSONLIterator, encode_parts, unfold_and_rearrange
from xlean.codegen.xlformers.src.data.iterator.multi_jsonl import _get_data_assignment
from xlean.codegen.xlformers.src.data.tokenizer import Tokenizer
from xlean.onlinerl.args import ORLTrainerArgs
from xlean.onlinerl.distr import BufferClient


logger = getLogger()


# Use two processes as in MultiJSONLIterator:
# - receiver process that receives data, tokenizes, makes batches
# and puts them into a batch queue,
# - main process that simply needs to yield from the queue.

# Premise: we want networking buffers (OS TCP and zmq) to be small
# and have most of the buffering in the replay buffer process
# that has a custom sampling / evection policy.

# TODO: mp > 1 support (right now each process gets their own data)

# NOTE: there's two loops the data iterator process can be stuck in:
# receive() when it's waiting for data, and _multiprocess_iterator()
# when it's waiting for space in the batch queue i.e. for batches to
# be retrieved. In each of them, we periodically send out status updates
# to prevent a zombie status update from messing with the buffer's beliefs.


class ZMQDataIterator(DataIterator):
    def __init__(self, args: ORLTrainerArgs, tokenizer: Tokenizer) -> None:
        self.args = args
        self.tokenizer = tokenizer
        self.data = self.args.data
        self.world_rank = args.ddp_rank
        self.world_size = args.ddp_size

        if self.data:
            self.data_assignment = _get_data_assignment(
                data=self.data,
                world_rank=self.world_rank,
                world_size=self.world_size,
                ignore_extra=False,
            )
            logger.info(
                f"Starting iteration on {str(self.data_assignment)} "
                f"({self.world_rank}/{self.world_size}) ..."
            )
            # .jsonl iterators
            self.jsonl_iterators = [
                JSONLIterator(x.path, x.size, x.rank, True)
                for x in self.data_assignment
            ]
            # data source weights
            self.weights = np.array(
                [x.weight for x in self.data_assignment], dtype=np.float64
            )
            self.weights = self.weights / self.weights.sum()
            assert (
                abs(self.weights.sum() - 1) < 1e-6 and min(self.weights) > 0
            ), self.weights
            logger.info(f"Data source weights: {self.weights}")
        else:
            self.weights = None

        # multiprocessing:
        # initalized at the beginninf of __iter__ to allow
        # for set_position to be called between __init__
        # and __iter__
        self.batch_queue: mp.Queue | None = None
        self.mp_position: List[int] | None = None
        self.process: mp.Process | None = None
        self.stop: mp.synchronize.Event | None = None

    def _init_multi_process(self) -> None:
        logger.info("Initializing multi process ...")
        assert self.process is None
        ctx = mp.get_context("fork")
        self.stop = ctx.Event()
        self.batch_queue = ctx.Queue(maxsize=self.args.orl.local_buffer_size)
        self.process = ctx.Process(
            name="zmq_iterator",
            target=self._multiprocess_iterator,
        )
        assert self.process is not None
        self.process.start()
        logger.info(f"Started data process {self.process.pid} (self: {os.getpid()})")

    def __iter__(self) -> Iterator[Batch]:
        self._init_multi_process()
        return self.multiprocess_iterator_loop()

    def multiprocess_iterator_loop(self) -> Iterator[Batch]:
        assert self.batch_queue is not None and self.stop is not None
        try:
            while not self.stop.is_set():
                try:
                    batch, self.mp_position = self.batch_queue.get(timeout=1)
                    # logger.debug(f"yielding batch, qsize={self.batch_queue.qsize()}")
                    yield batch
                except Empty:
                    pass
        finally:
            self.stop.set()

    def set_position(self, position: Optional[List[int]]):
        assert self.process is None  # if multiprocessing, position must be set before
        if position is None:
            return
        logger.warning(
            f"Setting JSONL position on {self.data_assignment} "
            f"({self.world_rank}/{self.world_size}): {position}"
        )
        assert type(position) is list
        assert len(position) == len(self.jsonl_iterators)
        for x, pos in zip(self.jsonl_iterators, position):
            x.set_position(pos)  # `pos` can be int or None

    def _get_position(self) -> Optional[List[int]]:
        pos = [x.get_position() for x in self.jsonl_iterators]
        if all(p is None for p in pos):
            return None
        else:
            assert all(p is None or type(p) is int for p in pos), pos
            return pos  # type: ignore

    def get_position(self) -> Optional[List[int]]:
        return self.mp_position

    def _multiprocess_iterator(self) -> None:
        # get batches and try to put them into the queue every second
        self.n_tokens = 0
        self.last_send = None
        self.comms = BufferClient(self.args.orl.master_host, self.args.orl.zmq_buffer_port)
        self.comms.connect()
        logger.info(f"ZMQDataIterator connected")
        iterator = self.batch_iterator()
        assert self.batch_queue is not None and self.stop is not None
        try:
            batch: Optional[Batch] = None
            while not self.stop.is_set():
                self.send_status_if_elapsed()
                batch = next(iterator) if batch is None else batch
                try:
                    self.batch_queue.put((batch, self._get_position()), timeout=1)
                    batch = None
                except Full:
                    pass
        finally:
            self.stop.set()

    def encode_sample(self, sample: Dict[str, Any]) -> Tuple[List[int], List[int]]:
        if "parts" in sample:  # tactic sample
            toks, p_mask = encode_parts(self.tokenizer, sample["parts"])
        else:  # critic sample
            toks = self.tokenizer.encode(sample["text"], bos=True, eos=True)
            p_mask = [-1] * len(toks)
        return toks, p_mask

    def encode_orl(self, sample: Dict[str, Any]) -> Tuple[List[int], List[bool], List[float], List[bool]]:
        """
        Encode a tactic or critic sample into `x`, `mask`, `value` and `value_mask`.
        `x`: tokens.
        `mask[i]` says whether the next token at `x[i]`, i.e. `x[i+1]` needs to be predicted CLM-style.
        `value[i]`: value prediction target (in [0, 1]) at position i.
        `value_mask[i]`: whether to predict the value present at x[i+1] as a float.
        """
        # toks = self.tokenizer.encode(sample["text"], bos=True, eos=True)
        # toks, p_mask = encode_parts(self.tokenizer, sample["parts"])
        toks, p_mask = self.encode_sample(sample)
        value = [-1.0] * len(toks)
        value_mask = [False] * len(toks)
        if "value" in sample:
            # critic sample
            # samples end in "PROVABLE: ", value would be where EOS is
            assert len(toks) >= 2
            mask = [False] * len(toks)
            # index -1 is EOS and where the value would be otherwise
            # so index -2 is where the value needs to be predicted
            value_mask[-2] = True
            value[-2] = sample["value"]
        else:
            mask = [True] * len(toks)
            # `tactic` is the second-last part:
            tactic_part_id = max(p_mask) - 1
            # first index of tactic part:
            tactic_index = p_mask.index(tactic_part_id)
            # critic is two positions earlier (there is also \n):
            critic_index = tactic_index - 2
            # logger.debug(toks[critic_index])
            # critic needs to be predicted one token earlier
            mask[critic_index - 1] = False

        return toks, p_mask, mask, value, value_mask
        
    def batch_iterator(self) -> Iterator[Batch]:
        rng = np.random.RandomState((self.world_rank, self.world_size))
        seq_len = self.args.seq_len
        batch_size = self.args.batch_size
        n_future_tokens = self.args.model.n_future_tokens
        buffer_size = 1  # TODO ??
        n_buffer_toks = (n_future_tokens + buffer_size * seq_len) * batch_size
        tokens: List[int] = []
        part_mask: List[int] = []
        masks: List[bool] = []
        values: List[float] = []
        value_masks: List[bool] = []
        part_names = None
        receiver = self.receive()
        # for sample in self.receive():
        while True:
            if self.weights is not None and rng.random() < self.args.rehearsal:
                src_id = rng.choice(len(self.weights), p=self.weights)
                sample = next(self.jsonl_iterators[src_id])
                # logger.debug(f"Pretraining sample {sample}")
            else:
                sample = next(receiver)

            if not part_names and "parts" in sample:
                part_names = list(sample["parts"])
            assert len(tokens) < n_buffer_toks
            # toks = self.tokenizer.encode(sample["text"], bos=True, eos=True)
            toks, p_mask, mask, value, value_mask = self.encode_orl(sample)
            # logger.debug(f"{len(toks)=} {sample['size']=}")
            tokens.extend(toks)
            part_mask.extend(p_mask)
            masks.extend(mask)
            values.extend(value)
            value_masks.extend(value_mask)
            assert len(tokens) == len(masks) == len(values) == len(value_masks)
            self.n_tokens = len(tokens)
            # logger.debug(f"{os.getpid()}: got tokens, new total: {self.n_tokens}")
            while len(tokens) >= n_buffer_toks:
                x = np.array(tokens[:n_buffer_toks]).reshape(batch_size, -1)
                x_parts = np.array(part_mask[:n_buffer_toks]).reshape(batch_size, -1)
                m = np.array(masks[:n_buffer_toks]).reshape(batch_size, -1)
                v = np.array(values[:n_buffer_toks]).reshape(batch_size, -1)
                vm = np.array(value_masks[:n_buffer_toks]).reshape(batch_size, -1)
                tokens = tokens[n_buffer_toks:]
                part_mask = part_mask[n_buffer_toks:]
                masks = masks[n_buffer_toks:]
                values = values[n_buffer_toks:]
                value_masks = value_masks[n_buffer_toks:]
                
                self.n_tokens = len(tokens)
                assert x.shape[1] == n_future_tokens + buffer_size * seq_len
                assert x.shape[1] // seq_len == buffer_size
                assert x.shape == x_parts.shape == m.shape == v.shape == vm.shape
                for i in range(x.shape[1] // seq_len):
                    a, b = i * seq_len, (i + 1) * seq_len
                    y = x[:, a + 1 : b + n_future_tokens]
                    y = unfold_and_rearrange(
                        y, n_future_tokens
                    )  # (bs, seq_len, n_future_tokens)
                    ym = m[:, a:b]
                    ym = unfold_and_rearrange(ym, n_future_tokens)  # (bs, seq_len, n_future_tokens)
                    # logger.debug(f"made batch, qsize={self.batch_queue.qsize()}")
                    yield ORLBatch(
                        x=x[:, a:b],
                        part_names=[part_names] * len(x),
                        part_mask=x_parts[:, a:b],
                        y=y,
                        mask=ym,
                        value=v[:, a:b],
                        value_mask=vm[:, a:b],
                    )

    @property
    def load(self) -> int:
        # logger.debug(f"{self.batch_queue.qsize()=} {self.args.batch_size=} {self.args.seq_len=} {self.n_tokens=}")
        return self.batch_queue.qsize() * self.args.batch_size * self.args.seq_len + self.n_tokens  # TODO

    def send_status(self) -> int:
        load = self.load
        self.comms.send_status(load)
        self.last_send = timer()
        return load

    def send_status_if_elapsed(self, interval: float = 60.0) -> int | None:
        if (not self.last_send) or (timer() - self.last_send > interval):
            return self.send_status()

    def receive(self) -> Generator[Dict[str, Any], None, None]:
        # In an infinite loop, receive data and send out status updates.
        # Eagerly tokenize and batch the data at the `yield` receiver.

        last_load = None
        while True:
            sent_status = False

            # If the batch queue is full, it will block at queue.put
            # so we can eagerly get all data here.
            msg = self.comms.maybe_recv()
            if msg:
                yield msg

            if self.load != last_load:
                last_load = self.send_status()  # (load may have changed again)
                sent_status = True

            if not msg and not sent_status:
                # nothing happened, do not busy loop
                last_load = self.send_status_if_elapsed() or last_load
                time.sleep(0.1)  # TODO
                # logger.debug(f"Nothing happened -- current {load=} {last_load=}")

    def close(self):
        if self.process is not None:
            print(f"Attempting to close process nicely (I'm process {os.getpid()})")
            if self.stop is not None:
                self.stop.set()
            p = self.process
            p.join(timeout=5)
            if p.exitcode is None:
                print(f"Killing data process {p.pid} ...")
                p.kill()
            else:
                print(f"Data process {p.pid} exited with code {p.exitcode}")