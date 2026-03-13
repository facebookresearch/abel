# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

from dataclasses import asdict
import json
import math
from pathlib import Path
import random
from typing import Dict, Generator, List, Set, Tuple
import numpy as np
from time import perf_counter as timer

from xlean.metrics import MetricLogger
from xlean.prover.prover import SearchResult
from xlean.interaction.lean import Pos, Theorem
from xlean.interaction.env import LeanError
from xlean.prover.model import TacticGenerator
from xlean.prover.args import EvalArgs
import xlean.prover.hypertree as ht
from xlean.prover.prover import Prover
from xlean.prover.trainer import CriticSample, TacticSample
from xlean.utils import Metrics, write_jsonl


class HTPSProver(Prover):
    def __init__(
        self,
        tac_gen: TacticGenerator,
        args: EvalArgs,
        name: str,
        metrics: Metrics,
    ) -> None:
        super().__init__(tac_gen, args)
        self.name = name

        self.dump_dir = Path(args.dump_dir) / "provers"
        self.dump_dir.mkdir(parents=True, exist_ok=True)
        self.metrics = metrics
        self.logger = self._init_logger(self.dump_dir, self.name)
        self.tac_gen.logger = self.logger

    def _search(self) -> None:
        """
        Proof search loop for HTPS.
        """
        simulation = 0
        while (self.params.max_expansions is None) or (
            self.num_expansions < self.params.max_expansions
        ):
            self.logger.debug(f"Starting HTPS simulation {simulation}")
            simulation += 1

            self.seen = set()  # used nodes in this step
            assert isinstance(self.root, ht.InternalNode)
            self.step()

            # if self.root.is_failed:
            #     self.logger.info(f"{self.theorem.full_name}: Failed early!")
            #     break
            # This will re-expand the root until an open child has been found.

            if self.root.is_proved:
                self.logger.info(f"{self.theorem.full_name}: Found a proof!")
                break

        # dump here so that we don't dump in case of an error
        # for debugging -- careful this can be TBs in big runs
        # self.dump()

    def select(
        self, clusters: Set[ht.ClusterNode], edge: Dict[ht.ClusterNode, ht.Edge]
    ) -> Tuple[Set[ht.ClusterNode], Dict[ht.ClusterNode, ht.Edge]]:
        # clusters: currently selected lowest level,
        # edge: selected edges by origin
        self.logger.debug(f"current clusters: {clusters}")

        new_clusters: Set[ht.ClusterNode] = set()
        for c in clusters:
            self.seen.add(c)
            if c.is_explored:
                e: ht.Edge | None = self.select_edge(c)
                self.logger.debug(f"{c}: selected edge: {e.tactic if e else e}")
                if e is None:  # proved or no valid edge to expand, treat like leaf
                    new_clusters.add(c)
                else:
                    assert isinstance(e.dst, ht.InternalNode)
                    edge[c] = e
                    new_clusters |= set(e.dst.clusters)
            else:  # leaf
                new_clusters.add(c)

        if new_clusters == clusters:
            return new_clusters, edge
        else:
            return self.select(new_clusters, edge)

    def select_edge(self, cluster: ht.ClusterNode) -> ht.Edge | None:
        if cluster.is_proved:
            return None

        valid_edges = [
            e
            for e in cluster.out_edges
            if e.dst.is_open and e.dst not in self.seen
        ]
        if not valid_edges:
            self.logger.debug("No options - expanding current node again.")
            return None

        pucts = np.array([e.puct(self.params.cpuct) for e in valid_edges])
        return valid_edges[np.argmax(pucts)]

    def step(self):
        """
        Traverse the tree until a solving leaf set is found. Expand the leaves
        and propagate their values up the tree.
        """
        # If no valid edges are found (all failed or lead back to nodes already seen
        # in the current traversal path), expand the current node again, adding edges.
        # In this case, the critic value need not be recomputed.

        # select
        assert isinstance(self.root, ht.InternalNode)
        clusters, edge = self.select(set(self.root.clusters), edge={})

        # expand
        for c in clusters:
            if not c.is_proved:
                self.expand(c, extend=c.is_explored)

        # backpropagate critics

        # stack-optimized version of the following
        # cached-recusive code:

        # @cache
        # def value(cluster: ht.ClusterNode) -> float:
        #     if cluster.is_proved:
        #         return 1.0
        #     elif cluster in clusters:
        #         return cluster.critic
        #     else:
        #         e = edge[cluster]
        #         assert isinstance(e.dst, ht.InternalNode)
        #         return math.prod(value(c) for c in e.dst.clusters)

        value = {c: c.critic for c in clusters}
        for e in reversed(edge.values()):
            c = e.src
            if c.is_proved:
                value[c] = 1.0
            elif c in value:
                pass
            else:
                assert isinstance(e.dst, ht.InternalNode)
                assert all(cd in value for cd in e.dst.clusters)
                value[c] = self.params.gamma * math.prod(value[cd] for cd in e.dst.clusters)

        for c in edge.keys():
            edge[c].W += value[c]
            edge[c].N += 1

    def filter_repeated_tactics(self, edges: List[ht.Edge]) -> List[ht.Edge]:
        start = timer()
        for tactic in ["norm_num", "ring", "ring_nf"]:
            result = []
            for e in edges:
                # self.logger.debug(f"{e=}, {len(edges)=}, {len(result)=}")
                if e.tactic == tactic and isinstance(e.dst, ht.InternalNode):
                    new = "\n".join(g.tacticState for c in e.dst.clusters for g in c.goals)
                    old = "\n".join(g.tacticState for c in e.src.parent.clusters for g in c.goals)
                    # self.logger.debug(f"{old=} {new=}")
                    if old == new and len(e.src.parent.in_edges) == 1 and e.src.parent.in_edges[0].tactic == tactic:
                        # norm_num has been called twice in a row and did not change the proof state,
                        # so filter out this edge
                        continue
                result.append(e)
            edges = result
        self.logger.debug(f"Filtered repeated tactics in {timer() - start:.2f}s")
        if timer() - start > 10:
            self.logger.critical("performance issue")
        return result

    def expand(self, cluster: ht.ClusterNode, extend: bool = False):
        """
        If `extend` is set, add edges to an already explored node.
        """
        assert extend or not cluster.is_explored
        raw_edges, critic = self._expand(cluster)
        edges = self.filter_repeated_tactics(raw_edges)
        if len(edges) != len(raw_edges):
            self.logger.info(f"Filtered iterated tactics: {len(edges)} / {len(raw_edges)} edges remaining.")
            if not edges:
                edges = raw_edges[:1]
                edges[0].dst = ht.ErrorNode(inner=LeanError("iterated tactics filtered out"))

        self.logger.info(f"Critic: {critic:.3f}")
        if not extend:
            # now finally update the correct V value
            cluster.critic = critic
            assert cluster.N == 0, cluster

        # add the edges to the tree, this will update Proved/Failed status
        # and compute logpriors (logprobs conditioned on taking some of the listed actions)
        all_edges = (cluster.out_edges if extend else []) + edges
        cluster.set_out_edges(all_edges, extend=extend)

    # @property
    # def all_nodes(self) -> Generator[ht.Node, None, None]:
    #     seen = set()
    #     assert isinstance(self.root, ht.InternalNode)
    #     queue: List[ht.InternalNode] = [self.root]
    #     while queue:
    #         current = queue.pop()
    #         seen.add(id(current))
    #         yield current
    #         for c in current.clusters:
    #             for e in c.out_edges:
    #                 if isinstance(e.dst, ht.InternalNode) and id(e.dst) not in seen:
    #                     queue.append(e.dst)

    def get_all_clusters(self) -> Generator[ht.ClusterNode, None, None]:
        total = 0
        for node in self.nodes.values():
            if isinstance(node, ht.InternalNode):
                for cluster in node.clusters:
                    yield cluster
                    total += 1
        self.logger.debug(f"Iterated search tree with {total} ClusterNodes.")

    def get_tactic_samples(self) -> Generator[TacticSample, None, None]:
        if self.search_crashed:
            return

        for cluster in self.get_all_clusters():
            if cluster.is_proved:
                for edge in cluster.out_edges:
                    if edge.dst.is_proved:
                        if (not self.args.train_sketch) and edge.source == "replay":
                            continue
                        yield TacticSample.from_edge(edge, self.theorem_data)

    @property
    def tactic_samples(self) -> List[TacticSample]:
        return list(self.get_tactic_samples())

    def get_critic_samples(self) -> Generator[CriticSample, None, None]:
        if self.search_crashed:
            return

        for cluster in self.get_all_clusters():
            # TODO: visit count threshold
            if cluster.is_explored and (cluster is not self.root.clusters[0]):
                yield CriticSample.from_cluster_node(cluster, self.theorem_data, self.args.use_htps_value, self.params.cpuct)

    @property
    def critic_samples(self) -> List[CriticSample]:
        return list(self.get_critic_samples())

    def dump(self):
        # TODO: add attempt number?
        begin = timer()
        attempt_id = random.randint(0, 2**32 - 1)
        hash = f"{self.theorem.uhash}_{attempt_id:08x}" 
        dump_dir = Path(self.args.dump_dir) / "proof_samples" / hash
        dump_dir.mkdir(parents=True)
        critics = dump_dir / "critic.jsonl"
        tactics = dump_dir / "tactic.jsonl"
        cs = [s.to_dict() for s in self.get_critic_samples()]
        self.logger.info(f"Got {len(cs)} critic samples {timer() - begin:.1f}s.")
        start = timer()
        ts = [s.to_dict() for s in self.get_tactic_samples()]
        self.logger.info(f"Got {len(ts)} tactic samples in {timer() - start:.1f}s.")
        start = timer()
        write_jsonl(critics, cs)
        write_jsonl(tactics, ts)
        self.logger.info(f"Wrote samples to {critics} and {tactics} in {timer() - start:.1f}s.")
        if timer() - begin > 60:
            self.logger.critical("performance issue")

    def search(self, *args) -> SearchResult:
        result = super().search(*args)
        fn = self.dump_dir / f"results_{self.name}.jsonl"
        with fn.open("a") as f:
            f.write(json.dumps(asdict(result)) + "\n")
        return result