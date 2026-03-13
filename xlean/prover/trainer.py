# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

from dataclasses import asdict, dataclass
from typing import Dict, List
from xlean.interaction.lean import TheoremData
from xlean.interaction.env import LeanError, MVarCluster
from xlean.prover.hypertree import ClusterNode, Edge, InternalNode, ErrorNode, Status


TEMPLATE = """NAME: {full_name}
FILE: {file_path}
STATEMENT: {statement}
STATE: {state_before}
PROVABLE: {provable}
TACTIC: {tactic}
RESULT: {state_after}"""


CRITIC_TEMPLATE = """NAME: {full_name}
FILE: {file_path}
STATEMENT: {statement}
STATE: {state_before}
PROVABLE: """


@dataclass
class Cluster:
    goals: MVarCluster
    status: Status = Status.OPEN
    critic: float = 1.0  # original critic

    @staticmethod
    def from_cluster_node(cluster: ClusterNode) -> "Cluster":
        return Cluster(
            goals=cluster.goals,
            status=cluster.status,
            critic=cluster.critic,
        )

    def __str__(self) -> str:
        return "\n\n".join(g.tacticState for g in self.goals)


@dataclass
class CriticSample:
    theorem: TheoremData
    cluster: Cluster
    value: float  # value from MCTS
    model_step: int  # model step of discovery

    def __post_init__(self):
        assert isinstance(self.theorem, TheoremData), type(self.theorem)

    @staticmethod
    def from_cluster_node(cluster: ClusterNode, theorem: TheoremData, use_htps_value: bool = True, cpuct: float = 1.0) -> "CriticSample":
        assert cluster.parent.in_edges, f"unattached to tree or root: {cluster}"
        return CriticSample(
            theorem=theorem,
            cluster=Cluster.from_cluster_node(cluster),
            value=cluster.htps_value(cpuct) if use_htps_value else cluster.average_value,
            # use step of oldest edge as proxy for data staleness:
            model_step=min(e.model_step for e in cluster.parent.in_edges),
        )

    @property
    def text(self) -> str:
        return CRITIC_TEMPLATE.format(
            full_name=self.theorem.full_name,
            file_path=self.theorem.file_path,
            statement=self.theorem.statement,
            state_before=str(self.cluster),
        )

    def to_dict(self) -> Dict[str, str]:
        return {
            "theorem": asdict(self.theorem),
            "cluster": asdict(self.cluster),
            "value": self.value,
            "model_step": self.model_step,
            "text": self.text,
        }


@dataclass
class TacticSample:
    theorem: TheoremData
    tactic: str
    logprob: float
    model_step: int
    src: Cluster
    dst: ErrorNode | List[Cluster]
    logprior: float = 0.0  # MCTS: logprobs renormalized so that siblings sum to probability 1 (apply temp?)
    gid: int = 0  # which goal in the cluster the tactic was applied to
    provable: bool = True  # set to False if training on non-proof samples too
    source: str = ""

    # MCTS:
    N: int = 0  # edge visit count
    W: float = 0.0  # cumulative edge V

    def __post_init__(self):
        assert isinstance(self.theorem, TheoremData), type(self.theorem)

    @staticmethod
    def from_edge(edge: Edge, theorem: TheoremData) -> "TacticSample":
        if isinstance(edge.dst, InternalNode):
            dst = [Cluster.from_cluster_node(c) for c in edge.dst.clusters]
        else:
            assert isinstance(edge.dst, ErrorNode)
            dst = edge.dst
        
        return TacticSample(
            theorem=theorem,
            tactic=edge.tactic,
            logprob=edge.logprob,
            model_step=edge.model_step,
            src=Cluster.from_cluster_node(edge.src),
            dst=dst,
            logprior=edge.logprior,
            gid=edge.gid,
            N=edge.N,
            W=edge.W,
            source=edge.source,
        )

    @property
    def _error_msg(self) -> str | None:
        if isinstance(self.dst, ErrorNode):
            return getattr(self.dst.inner, "error", "")

    @property
    def _dst_string(self) -> str:
        if isinstance(self.dst, ErrorNode):
            return f"Error: {self._error_msg}"
        else:
            return "\n\n".join(str(c) for c in self.dst)

    @property
    def text(self) -> str:
        return TEMPLATE.format(
            full_name=self.theorem.full_name,
            file_path=self.theorem.file_path,
            statement=self.theorem.statement,
            state_before=str(self.src),
            provable=self.provable_str,
            tactic=self.tactic,
            state_after=self._dst_string,
        )

    @property
    def provable_str(self) -> str:
        return "1" if self.provable else "0"

    @property
    def parts(self) -> Dict[str, str]:
        return {
            "name": f"NAME: {self.theorem.full_name}\n",
            "file": f"FILE: {self.theorem.file_path}\n",
            "statement": f"STATEMENT: {self.theorem.statement}\n",
            "state": f"STATE: {str(self.src)}\n",
            "provable": f"PROVABLE: {self.provable_str}\n",
            "tactic": f"TACTIC: {self.tactic}\n",
            "result": f"RESULT: {self._dst_string}\n",
        }

    def to_dict(self) -> Dict[str, str]:
        return {
            "theorem": asdict(self.theorem),
            "tactic": self.tactic,
            "logprob": self.logprob,
            "model_step": self.model_step,
            "src": asdict(self.src),
            "dst": self._error_msg if isinstance(self.dst, ErrorNode) else [asdict(c) for c in self.dst],
            "logprior": self.logprior,
            "gid": self.gid,
            "N": self.N,
            "W": self.W,
            "text": self.text,
            "parts": self.parts,
            "source": self.source,
        }

    @staticmethod
    def from_dict(d: Dict[str, str]) -> "TacticSample":
        """
        Note: this is not fully inverse to `to_dict` because it messes up the error type.
        """

        if isinstance(d["dst"], str):
            dst = ErrorNode(inner=LeanError(d["dst"]))
        else:
            assert isinstance(d["dst"], list)
            dst = [Cluster(**dd) for dd in d["dst"]]

        return TacticSample(
            theorem=TheoremData(**d["theorem"]),
            tactic=d["tactic"],
            logprob=d["logprob"],
            model_step=d["model_step"],
            src=Cluster(**d["src"]),
            dst=dst,
            logprior=d["logprior"],
            gid=d["gid"],
            N=d["N"],
            W=d["W"],
        )


# example:
"""
NAME: SimpleGraph.dart_card_eq_twice_card_edges
FILE: Mathlib/Combinatorics/SimpleGraph/DegreeSum.lean
STATEMENT: theorem dart_card_eq_twice_card_edges : Fintype.card G.Dart = 2 * G.edgeFinset.card
STATE: V : Type u
G : SimpleGraph V
inst✝² : Fintype V
inst✝¹ : DecidableRel G.Adj
inst✝ : Fintype (Sym2 V)
⊢ ∑ a in edgeFinset G, (filter (fun x => Dart.edge x = a) univ).card = 2 * (edgeFinset G).card
TACTIC: rw [← mul_comm, sum_const_nat]
RESULT: V : Type u
G : SimpleGraph V
inst✝² : Fintype V
inst✝¹ : DecidableRel G.Adj
inst✝ : Fintype (Sym2 V)
⊢ ∀ x ∈ edgeFinset G, (filter (fun x_1 => Dart.edge x_1 = x) univ).card = 2
"""