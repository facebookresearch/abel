# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

import logging
from pathlib import Path
from xlean.interaction.lean import LeanGitRepo, Pos, Theorem
from xlean.prover.args import EvalArgs
from xlean.prover.model import TacticSample, TacticSamples, TacticGenerator
from xlean.prover.llama import PROMPT
from xlean.prover.prover import Prover, SearchResult
import xlean.prover.hypertree as ht


class InteractiveTacticGenerator(TacticGenerator):
    def generate(
        self,
        theorem: Theorem,
        repo: LeanGitRepo,
        state: str,
        theorem_pos: Pos,
        num_samples: int,
    ) -> TacticSamples:
        prompt = PROMPT.format(
            full_name=theorem.full_name,
            file_path=theorem.file_path,
            statement="",
            state_before=state,
        )
        response = input(prompt)
        return TacticSamples([(response, 1.0)])


class InteractiveProver(Prover):

    def __init__(self, tac_gen: TacticGenerator, args: EvalArgs) -> None:
        super().__init__(tac_gen, args)
        self.logger = logging.getLogger()

    def open_search(self, thm: Theorem, pos: Pos) -> SearchResult | None:
        result = super().open_search(thm, pos)
        self.goals: dict[int, ht.ClusterNode] = {}
        assert isinstance(self.root, ht.InternalNode)
        # access ClusterNodes by gid of their first goal
        for c in self.root.clusters:  # should be only one
            self.goals[c.goals[0].gid] = c
        return result

    def _search(self) -> None:
        """
        Proof search loop for HTPS.
        """
        while True:
            self.step()

            if self.root.is_proved:
                self.logger.info(f"{self.theorem.full_name}: Found a proof!")
                break

    def step(self):
        goal = None
        while goal is None:
            try:
                gid = int(input("gid: "))
                goal = self.goals[gid]
            except (ValueError, KeyError):
                pass

        assert isinstance(goal, ht.ClusterNode)
        print(goal.goals[0].tacticState)
        tac = input("tactic: ")
        tactic = TacticSample(tac, 0, 0, "")
        edge = self._run_tactic(goal, tactic)[0]
        if isinstance(edge.dst, ht.InternalNode):
            for c in edge.dst.clusters:
                self.goals[c.goals[0].gid] = c
                print(c)
        else:
            print("error")

        all_edges = goal.out_edges + [edge]
        goal.set_out_edges(all_edges, extend=True)