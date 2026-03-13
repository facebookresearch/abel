# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

"""Lightning module for the tactic generator."""

from dataclasses import dataclass
from logging import getLogger
from abc import ABC, abstractmethod

from xlean.interaction.lean import LeanGitRepo, Theorem, Pos

logger = getLogger()


@dataclass(frozen=True)
class TacticSample:
    tactic: str
    logprob: float
    model_step: int
    source: str = ""


@dataclass
class TacticSamples:
    tactics: list[TacticSample]
    critic: float = 1.0


class TacticGenerator(ABC):
    """A tactic generator takes a state and generates multiple tactic candidates."""

    thread_id: int = 0

    @property
    def additional_imports(self) -> list[str]:
        return []

    @abstractmethod
    def generate(
        self,
        theorem: Theorem,
        repo: LeanGitRepo,
        state: str,
        theorem_pos: Pos,
        num_samples: int,
    ) -> TacticSamples:
        raise NotImplementedError


class FixedTacticGenerator(TacticGenerator):
    def __init__(self, tactic, module) -> None:
        self.tactic = tactic
        self.module = module

    @property
    def additional_imports(self) -> list[str]:
        return [self.module] if self.module is not None else []

    def generate(
        self,
        theorem: Theorem,
        repo: LeanGitRepo,
        state: str,
        theorem_pos: Pos,
        num_samples: int,
    ) -> TacticSamples:
        return TacticSamples([(f"{{ {self.tactic} }}", 1.0)])