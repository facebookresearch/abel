# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

from logging import getLogger

from xlean.prover.model import FixedTacticGenerator, TacticGenerator
from xlean.prover.llama import LlamaTacticGenerator
from xlean.prover.mock import InteractiveTacticGenerator
from xlean.prover.args import EvalArgs
from xlean.prover.prover import Prover
from xlean.prover.htps import HTPSProver

logger = getLogger()


def build_tac_gen(args: EvalArgs) -> TacticGenerator:
    if args.use_bulk_gen:
        return LlamaTacticGenerator(args)
    elif args.interactive:
        return InteractiveTacticGenerator()
    else:
        return FixedTacticGenerator(args.tactic, args.module)


def build_prover(args: EvalArgs, rank: int) -> Prover:
    tac_gen = build_tac_gen(args)
    return HTPSProver(tac_gen, args, rank)