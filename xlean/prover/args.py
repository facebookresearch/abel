# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

import os
from dataclasses import dataclass
from xlean.codegen.xlformers.src.params import Params


@dataclass(frozen=True)
class SearchParams:
    num_sampled_tactics: int
    temperature: float
    max_expansions: int
    gamma: float
    cpuct: float


@dataclass
class EvalArgs(Params):
    data: str = ""  # format: "path1/file.jsonl:weight,path2/file.jsonl:weight"
    dump_dir: str = ""
    fixed_path: str | None = (
        None  # for evals using a single repo, do not copy but use this path directly
    )
    sample_params: bool = True
    sample_budget: bool = True
    max_temperature: float = 2.0
    num_sampled_tactics: int = 64
    temperature: float = 1.0
    add_default_tactics: bool = False
    max_seq: int = 4096  # max context length for the checkpoint
    verbose: bool = False  # set logging level to DEBUG
    timeout: int | None = 600  # default LeanDojo proof search timeout
    tactic_timeout: int | None = None  # hard timeout for single tactic execution
    max_expansions: int | None = (
        None  # stop proof searches based on expansions, not time
    )
    deepening: bool = False  # iterative deepening
    n_attempts: int = 1  # attempts per proof, ignored if orl.infinite is set
    n_cpus: int = 1
    bulkgen_host: str = ""
    bulkgen_port : int = 5599
    use_bulk_gen: bool = True  # use local BulkGen tactic generator
    use_multisample: bool = True
    generator_retries: int = 5  # maximum number of retry attempts for generation API
    tokenizer: str = ""

    # to filter theorems
    file_path: str | None = None
    full_name: str | None = None
    name_filter: str | None = None
    num_theorems: int | None = None

    # to evaluate fixed tactics
    tactic: str | None = None
    module: str | None = None
    # enter tactics interactively
    interactive: bool = False

    # MCTS
    use_mcts: bool = False
    cpuct = 1.0  # exploration factor in PUCT
    gamma = 1.0  # depth penalty
    use_htps_value: bool = True  # for critic samples

    # sketches
    sketches: str = ""  # .jsonl path
    eval_sketch: bool = False  # set to turn off proof search after sketch replay
    sketch_rate: float = 1.0  # proportion of proofs to seed with sketch
    train_sketch: bool = False  # retrain policy on sketch tactics too


    def __post_init__(self):
        assert (
            int(self.use_bulk_gen)
            + int(self.tactic is not None)
            + int(self.interactive)
            == 1
        ), "at most one kind of tactic generator"

        # if not os.path.exists(self.dump_dir):
        #     os.makedirs(self.dump_dir, exist_ok=True)
        # assert os.path.isdir(self.dump_dir)

        if self.fixed_path is not None:
            assert os.path.exists(self.fixed_path)

        if self.timeout == 0:
            self.timeout = None
        if self.tactic_timeout == 0:
            self.tactic_timeout = None
        if self.max_expansions == 0:
            self.max_expansions = None

        assert self.timeout or self.max_expansions, "need to specify stopping criterion"

    @property
    def search_params(self) -> SearchParams:
        return SearchParams(
            num_sampled_tactics=self.num_sampled_tactics,
            temperature=self.temperature,
            max_expansions=self.max_expansions,
            gamma=self.gamma,
            cpuct=self.cpuct,
        )