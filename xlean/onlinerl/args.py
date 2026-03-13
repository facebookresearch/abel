# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

from dataclasses import dataclass, field
from logging import getLogger

from xlean.codegen.xlformers.src.args import TrainerArgs
from xlean.codegen.xlformers.src.params import Params
from xlean.fastgen.bulk.args import WorkerArgs
from xlean.prover.args import EvalArgs
from xlean.fastgen.bulk.comms import parse_listen_addr


logger = getLogger()


@dataclass
class OnlineRLArgs(Params):
    # Set num_trainers=0, inifinite=False, eval.n_attempts=k for pass@k eval.
    # Otherwise ORL training.

    eval: EvalArgs = field(default_factory=EvalArgs)
    bulk: WorkerArgs = field(default_factory=WorkerArgs)
    num_trainers: int = 1
    num_provers_per_worker: int = 10
    explorative_queue: bool = False  # favor unproved theorems
    sample_decay: float = 1.0
    infinite: bool = True  # loop over theorems indefinitely; otheriwse eval.n_attempts
    zmq_prover_port: int = 5598
    zmq_buffer_port: int = 5597
    zmq_puller_port: int = 5596
    local_buffer_size: int = 10  # batches
    min_views: int = 1
    max_views: int = 1
    buffer_size: int | None = None
    burn_in: int = 5000  # samples to skip at the beginning
    prefer_recent: bool = True
    by_priority: bool = True
    keep_easy_ratio: float = 1.0  # rate with which to keep trivial proofs
    provable_id: int = -1
    unprovable_id: int = -1
    model_update_freq: int = 100
    master_host: str = ""  # for task queue and buffer, should be set in code after startup

    def __post_init__(self):
        assert self.eval.bulkgen_port == parse_listen_addr(self.bulk.dispatch_addr)
        if self.eval.max_seq != self.bulk.gen.max_seq:
            logger.warning(f"Setting eval.max_seq := {self.bulk.gen.max_seq} to match bulk.gen.max_seq.")
            self.eval.max_seq = self.bulk.gen.max_seq


@dataclass
class ORLTrainerArgs(TrainerArgs):
    orl: OnlineRLArgs = field(default_factory=OnlineRLArgs)
    rehearsal: float = 0.0

    def __post_init__(self):
        self.orl.bulk.dump_dir = self.dump_dir
        self.orl.eval.dump_dir = self.dump_dir
        assert 0.0 <= self.rehearsal <= 1.0
        if self.rehearsal > 0 and not self.data:
            logger.warning(f"Rehearsal rate is set to positive value but no data provided! Ignoring rehearsal.")

        super().__post_init__()