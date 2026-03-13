# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

"""Proof search using tree search.
"""

from abc import abstractmethod
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import cache
import json
import logging
import math
from pathlib import Path
import random
import time
from logging import Logger, getLogger
from typing import Any, Dict, List, Tuple

from xlean.prover.args import EvalArgs, SearchParams
from xlean.interaction.env import (
    Env,
    DojoInitError,
    DojoCrashError,
    DojoHardTimeoutError,
)
from xlean.interaction.lean import TheoremData, Theorem, Pos
import xlean.prover.hypertree as ht
from xlean.prover.model import TacticGenerator, TacticSample, TacticSamples
from xlean.sketch.sketch import render_tree, tree_size
from xlean.utils import LogFormatter, Metrics

logger = getLogger()


@dataclass
class Sketch:
    theorem: TheoremData
    tree: list
    sample_ids: list[int] | None = None

    def render(self) -> str:
        return render_tree(self.tree)


@dataclass(frozen=True)
class SearchResult:
    """The result of attempting to prove a theorem."""

    theorem: TheoremData
    status: ht.Status
    proof: list | None

    # Some statistics during proof search.
    actor_time: float | None = None
    environment_time: float | None = None
    total_time: float | None = None
    num_total_nodes: int | None = None
    num_searched_nodes: int | None = None
    created_at: str | None = None
    search: SearchParams | None = None
    sketch: Sketch | None = None
    sketch_metrics: dict[str, float] = field(default_factory=dict)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "SearchResult":
        d["theorem"] = TheoremData.from_dict(d["theorem"])
        if d.get("sketch") is not None:
            d["sketch"] = Sketch(**d["sketch"])
        if "search" in d:
            d["search"] = SearchParams(**d["search"])
        return SearchResult(**d)

    @staticmethod
    def make(*args, **kwargs) -> "SearchResult":
        kwargs["created_at"] = datetime.now(timezone.utc).isoformat()
        return SearchResult(*args, **kwargs)

    def __hash__(self):
        return hash((
            self.theorem,
            self.status,
            self.actor_time,
            self.environment_time,
            self.total_time,
            self.num_total_nodes,
            self.num_searched_nodes,
            self.created_at,
        ))


class Prover:
    """A prover that uses tree search to find proofs using a tactic generator."""

    logger: Logger | None = None

    def __init__(
        self,
        tac_gen: TacticGenerator,
        args: EvalArgs,
    ) -> None:
        self.tac_gen = tac_gen
        self.args = args
        self.debug = args.verbose

        self.num_expansions = 0
        self.actor_time = 0.0
        self.environment_time = 0.0
        self.total_time: float | None = None
        self.names_map: dict[tuple[str, str, str], list[str]] = {}  # (url, commit, file_path) -> list[full_name]

        # keep one open Env per repository
        self.envs: Dict[str, Env] = {}
        # currently active Env
        self.env: Env | None = None

        self.search_crashed = False

        self.metrics: Metrics | None = None
        self.log_step = 0

        self.params = args.search_params

    def _init_logger(self, dump_dir: Path, name: str):
        logger = logging.getLogger(name)
        logger.handlers.clear()
        logger.propagate = False
        logger.setLevel(logging.DEBUG)
        fh_out = logging.FileHandler(dump_dir / f"{name}.out")
        fh_out.setLevel(logging.NOTSET)
        fh_out.setFormatter(LogFormatter())
        logger.addHandler(fh_out)
        fh_err = logging.FileHandler(dump_dir / f"{name}.err")
        fh_err.setLevel(logging.WARNING)
        fh_err.setFormatter(LogFormatter())
        logger.addHandler(fh_err)
        return logger

    def open_search(
        self,
        thm: Theorem,
        pos: Pos,
        sketch: Sketch | None = None,
    ) -> SearchResult | None:
        self.logger.info(f"Proving {thm}")

        repo = thm.repo
        self.repo = repo
        self.theorem = thm
        self.position = pos
        self.actor_time = 0.0
        self.environment_time = 0.0
        self.num_expansions = 0
        self.root = None
        self.search_crashed = False
        self.sketch = sketch
        self.sketch_metrics = {}

        if repo.name not in self.envs:
            self.logger.info(f"Creating new Env for {repo.name} ...")
            env_timeout = self.args.timeout + 60 if self.args.timeout else None
            # self.logger.info(f"Fixed path: {self.args.fixed_path}")
            self.envs[repo.name] = Env(
                repo,
                env_timeout=env_timeout,
                tactic_timeout=self.args.tactic_timeout,
                dump_dir=Path(self.args.dump_dir),
                use_tree_repl=True,
                fixed_path=self.args.fixed_path,
                logger=self.logger,
            )
            self.logger.info(f"Finished creating Env for {repo.name}.")

        self.env = self.envs[repo.name]

        # iterative deepening:
        if self.args.deepening:
            created = datetime.fromtimestamp(Path(self.args.dump_dir).stat().st_ctime)
            hours = (datetime.now() - created).total_seconds() / 3600
            max_expansions = int(self.args.max_expansions * 2 ** min(hours - 4, 0))
            self.logger.info(f"Iterative deepening: {max_expansions=}")
        else:
            max_expansions = self.args.max_expansions

        # sample search hyperparameters:
        if self.args.sample_params:
            if self.args.sample_budget:
                # range 10x centered around base value
                max_expansions = math.exp(random.uniform(-math.log(10)/2, math.log(10)/2)) * max_expansions

            self.params = SearchParams(
                num_sampled_tactics=self.args.num_sampled_tactics,  # 64 is better than random.choice([8, 16, 32, 64]),
                temperature=random.uniform(0.8, self.args.max_temperature),
                max_expansions=max_expansions,
                gamma=random.choice([0.8, 0.9, 0.95, 1.0]),
                # range 10000x centered around base value
                cpuct=math.exp(random.uniform(-math.log(100), math.log(100))) * self.args.cpuct,
            )
            self.logger.info(f"Sampled search parameters: {self.params}")

        try:
            init_state = self.env.open_proof(
                thm, additional_imports=self.tac_gen.additional_imports
            )
        except (DojoInitError, DojoHardTimeoutError) as ex:
            self.search_crashed = True
            self.logger.warning(
                f'{thm.full_name}: caught {type(ex)}: "{ex}" during open_proof. Discarding.'
            )
            assert isinstance(self.env, Env)
            self.env.close_file()  # clean up the process
            return SearchResult.make(self.theorem.to_theorem_data(), ht.Status.DISCARDED, proof=None, search=self.params)

        self.root = ht.Node.from_response(init_state)
        self.nodes: Dict[ht.Response, ht.Node] = {init_state: self.root}

        if sketch:
            self.replay_tree(sketch)
            if self.args.eval_sketch:
                return self.finish_search()

        return None

    # def replay(self, tactics: list[str]):
    #     stack = [0]
    #     goals = {}
    #     for c in self.root.clusters:  # should be only one
    #         goals[c.goals[0].gid] = c

    #     for tac in tactics:
    #         gid = stack.pop()
    #         node = goals[gid]
    #         assert isinstance(node, ht.ClusterNode)
    #         print("=" * 100)
    #         print(node.goals[0].tacticState)
    #         print(tac)
    #         if tac == "sorry":
    #             continue

    #         tactic = TacticSample(tac, 0.0, 0, "replay")
    #         edge = self._run_tactic(node, tactic)[0]
    #         if isinstance(edge.dst, ht.InternalNode):
    #             # unlike `sorry`, `?sorry` creates a new goal that we have to skip in the stack
    #             for c in edge.dst.clusters[::-1]:
    #                 if not c.goals[0].tacticState.startswith("case sorry_"):
    #                     goals[c.goals[0].gid] = c
    #                     stack.append(c.goals[0].gid)
    #                     for g in c.goals:
    #                         print(g.tacticState)
    #         elif isinstance(edge.dst, ht.ErrorNode):
    #             print("error")
    #             # will be treated like `sorry`

    def _replay_tree(self, tree: list) -> int:
        stack: list[int] = [0]
        goals: dict[int, ht.ClusterNode] = {}
        assert isinstance(self.root, ht.InternalNode)
        for c in self.root.clusters:  # should be only one
            goals[c.goals[0].gid] = c

        errors = 0

        def replay_tac(tacnode: list, stack: list):
            nonlocal goals
            nonlocal errors

            tac, children = tacnode[0], tacnode[1:]

            gid = stack.pop()
            node = goals[gid]
            assert isinstance(node, ht.ClusterNode)

            tactic = TacticSample(tac, 0.0, 0, "replay")
            edge = self._run_tactic(node, tactic)[0]
            if isinstance(edge.dst, ht.InternalNode):
                node.set_out_edges(node.out_edges + [edge], extend=True)
                # unlike `sorry`, `?sorry` creates a new goal that we have to skip in the stack
                for c in edge.dst.clusters[::-1]:
                    if not c.goals[0].tacticState.startswith("case sorry_"):
                        goals[c.goals[0].gid] = c
                        stack.append(c.goals[0].gid)

                # If the tactic was successful

                # If the tactic was successful and has children, it means the children tactics are indented
                # and we focus on the top goal only.
                # If the children tactics don't solve it, add `sorry`s before ending the focus,
                # i.e. ignore the remaining goals in the focus stack.
                if children:
                    focus_stack = [stack.pop()]
                    for c in children:
                        replay_tac(c, focus_stack)
            elif isinstance(edge.dst, ht.ErrorNode):
                self.logger.info(f"Sketch tactic failed: {tac}: {edge.dst.inner}")
                if not self.first_sketch_error:
                    self.first_sketch_error = edge.dst.inner.error
                # put the goal back on the stack, i.e. try whether
                # the next tactics will make progress on it
                stack.append(gid)
                errors += 1

            return stack

        for tacnode in tree:
            replay_tac(tacnode, stack)

        return errors

    def replay_tree(self, sketch: Sketch):
        self.logger.info(f"Replaying sketch:\n{sketch.render()}")

        failed = False
        errors = 0
        self.first_sketch_error = None
        try:
            errors = self._replay_tree(sketch.tree)
        except IndexError:
            self.logger.info("Sketch failed early, keeping initial segment.")
            failed = True
        except Exception:
            self.logger.exception(f"Unexpected sketch execution failure.")
            failed = True

        sorry_count = 0
        success_count = 0
        for node in self.nodes.values():
            if isinstance(node, ht.InternalNode):
                for c in node.clusters:
                    if not c.is_explored:
                        sorry_count += 1
                    else:
                        success_count += 1

        metrics = {
            "size": tree_size(sketch.tree),
            "success": success_count,
            "error": errors,
            "open": sorry_count,
            "failed": int(failed),
            "fewshot": sketch.sample_ids,
            "first_error": self.first_sketch_error,
        }
        self.logger.info(f"Sketch replay metrics: {metrics}")
        self.sketch_metrics = metrics

    def search(
        self,
        thm: Theorem,
        pos: Pos,
        sketch: Sketch,
    ) -> SearchResult:
        maybe_error = self.open_search(thm, pos, sketch)
        if maybe_error:
            return maybe_error

        time_start = time.perf_counter()
        try:
            self._search()
        except DojoCrashError as ex:
            self.search_crashed = True
            self.logger.warning(f"{thm.full_name}: Env {self.repo.name} crashed with {ex}")
        except DojoHardTimeoutError:
            if self.root.status == ht.Status.PROVED:
                self.logger.info(f"{thm.full_name}: Found a proof but timed out.")
            self.root.status = ht.Status.OPEN
            self.logger.info(
                f"{thm.full_name}: Search timed out "
                f"(timeout={self.args.timeout}, tactic_timeout={self.args.tactic_timeout}, "
                f"total_elapsed={time.perf_counter() - time_start:.2f})."
            )

        self.total_time = time.perf_counter() - time_start

        return self.finish_search()

    @cache
    def forbidden_names(self, url: str, commit: str, file_path: str) -> set[str]:
        return {full_name.split(".")[-1] for full_name in self.names_map[(url, commit, file_path)]}

    def bad_assumptions(self, proof: list) -> bool:
        # check if a finished proof uses assumptions that are
        # sorried (and potentially wrong) theorems from the same split

        def bad_tactic(tac: str) -> bool:
            return any(nm in tac for nm in self.forbidden_names(self.repo.url, self.repo.commit, str(self.theorem.file_path)))

        def bad_proof(p) -> bool:
            return bad_tactic(p[0]) or any(bad_proof(c) for c in p[1:])

        return bad_proof(proof[0])

    def finish_search(self) -> SearchResult:
        assert isinstance(self.env, Env)
        self.env.close_file()

        if self.root.status == ht.Status.PROVED:
            proof = self.root.extract_proof()
            if self.bad_assumptions(proof):
                self.logger.warning(
                    f"Proof for {self.theorem.full_name} uses an assumption from the current eval split, which we do not trust. "
                    f"Discarding proof:\n{proof}"
                )
                return SearchResult.make(
                    self.theorem.to_theorem_data(),
                    ht.Status.DISCARDED,
                    proof=None,
                    search=self.params,
                    sketch=self.sketch,
                    sketch_metrics=self.sketch_metrics,
                )
        else:
            proof = None

        result = SearchResult.make(
            theorem=self.theorem.to_theorem_data(),
            status=self.root.status,
            proof=proof,
            actor_time=self.actor_time,
            environment_time=self.environment_time,
            total_time=self.total_time,
            num_total_nodes=len(self.nodes),
            num_searched_nodes=self.num_expansions,
            search=self.params,
            sketch=self.sketch,
            sketch_metrics=self.sketch_metrics,
        )
        self.logger.info(f"{self.theorem.full_name}: {result}")
        return result

    @property
    def theorem_data(self) -> TheoremData:
        return self.theorem.to_theorem_data(self.position)

    @abstractmethod
    def _search(self) -> None:
        """
        Proof search loop to be implemented by each Prover subclass.
        Should return when a proof is found or the search failed.
        Errors raised in the Env are handled in search().
        """
        pass

    def _generate_tactics(self, tactic_state: str) -> TacticSamples:
        t0 = time.perf_counter()
        suggestions = self.tac_gen.generate(
            theorem=self.theorem,
            repo=self.repo,
            state=tactic_state,
            theorem_pos=self.position,
            num_samples=self.params.num_sampled_tactics,
        )
        self.actor_time += time.perf_counter() - t0
        return suggestions

    def _run_tactic(
        self, node: ht.ClusterNode, tac: TacticSample,
    ) -> Tuple[ht.Edge, bool, bool]:
        """Returns: edge to next node, whether the goal is proved, whether the node is new."""
        assert self.env is not None
        t0 = time.perf_counter()
        inp = node.goals[0]
        response = self.env.run_tac(inp, tac.tactic, tac.source)
        elapsed = time.perf_counter() - t0
        self.environment_time += elapsed

        # TODO: Following LeanDojo, we merge states based on their
        # pretty printing, for HTPS at the InternalNode level.
        # The best thing to do would be to do it at the ClusterNode level
        # (or not at all?!), but we leave that tbd.

        # TODO: correct node merging as in InternLM prover

        is_new = response not in self.nodes
        if not is_new:
            result_node = self.nodes[response]
        else:
            result_node = ht.Node.from_response(response)
            self.nodes[response] = result_node

        edge = ht.Edge(tactic=tac.tactic, logprob=tac.logprob, model_step=tac.model_step, src=node, dst=result_node, source=tac.source)
        if isinstance(result_node, ht.InternalNode):
            result_node.in_edges.append(edge)

        return edge, self.env.is_successful, is_new

    def _expand(self, node: ht.ClusterNode) -> Tuple[List[ht.Edge], float]:
        """
        Expand a node.

        Queries the model for suggested tactics, and tries each tactic in the environment.
        Execution results and states are returned as Edges that can be inserted in the tree.
        """
        self.logger.debug(
            f"{self.theorem.full_name}: Expanding {node} (expansion {self.num_expansions + 1})"
        )

        assert isinstance(node, ht.ClusterNode)
        inp = node.state

        tactic_results = self._generate_tactics(inp)
        suggestions = tactic_results.tactics
        critic = tactic_results.critic
        self.num_expansions += 1

        # deduplicate based on the tactic, taking the most recent model_step
        suggestions_dedup = {t.tactic: max([s for s in suggestions if s.tactic == t.tactic], key=lambda s: s.model_step) for t in suggestions}.values()
        # suggestions_dedup = list({tac: lp for tac, lp in suggestions}.items())
        # sort tactics by descending logprob
        suggestions_dedup = sorted(suggestions_dedup, key=lambda s: s.logprob, reverse=True)
        self.logger.info(
            f"{self.theorem.full_name}: Deduplication: {len(suggestions_dedup)} / {len(suggestions)} unique tactics"
        )

        # edges: List[st.Edge] = []
        # for s in suggestions_dedup:
        #     edge, proved, _ = self._run_tactic(node, s)
        #     edges.append(edge)
        #     if proved:
        #         break

        # Try all tactics in order of descending logprob, and collect the results.
        edges_dict: dict[TacticSample, ht.Edge] = {}
        for s in suggestions_dedup:
            edge, proved, _ = self._run_tactic(node, s)
            edges_dict[s] = edge
            if proved:
                break
        edges = list(edges_dict.values())

        exec_stats = Counter(result.dst.status.value for result in edges)
        self.logger.debug(f"{self.theorem.full_name}: tactic execution: {exec_stats}")
        if self.metrics:
            stats = {}
            counts = {}
            for src in [None] + list({t.source for t in suggestions}):
                if src is None:
                    ts = suggestions
                else:
                    ts = [t for t in suggestions if t.source == src]

                ts_executed = [t for t in edges_dict if t in ts]
                ts_proved = [t for t in ts_executed if edges_dict[t].dst.status == ht.Status.PROVED]
                ts_open = [t for t in ts_executed if edges_dict[t].dst.status == ht.Status.OPEN]
                ts_failed = [t for t in ts_executed if edges_dict[t].dst.status == ht.Status.FAILED]

                d = {
                    "total": len(ts),
                    "unique": len(set(t.tactic for t in ts)),
                    "executed": len(ts_executed),
                    "proved": sum(edges_dict[t].dst.status == ht.Status.PROVED for t in ts_executed),
                    "open": sum(edges_dict[t].dst.status == ht.Status.OPEN for t in ts_executed),
                    "failed": sum(edges_dict[t].dst.status == ht.Status.FAILED for t in ts_executed),
                    "n_chars": sum(len(t.tactic) for t in ts),
                    "n_chars_executed": sum(len(t.tactic) for t in ts_executed),
                    "n_chars_proved": sum(len(t.tactic) for t in ts_proved),
                    "n_chars_open": sum(len(t.tactic) for t in ts_open),
                    "n_chars_failed": sum(len(t.tactic) for t in ts_failed),
                }
                dc = {
                    "n_chars": len(ts),
                    "n_chars_executed": len(ts_executed),
                    "n_chars_proved": len(ts_proved),
                    "n_chars_open": len(ts_open),
                    "n_chars_failed": len(ts_failed),

                }
                if src is None:
                    stats.update(**d)
                    counts.update(**dc)
                    stats["critic"] = critic
                else:
                    stats.update(**{f"{k}/{src}": v for k, v in d.items()})
                    counts.update(**{f"{k}/{src}": v for k, v in dc.items()})

            self.metrics.update(stats, counts=counts)

        return edges, critic

    def close(self) -> None:
        for name, env in self.envs.items():
            self.logger.info(f"Closing Env for {name} ...")
            env.close()