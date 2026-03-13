# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

"""
Proof "hypertree" datastructure for HTPS-style proof search (https://arxiv.org/abs/2205.11491).

We use Aesop (https://dl.acm.org/doi/abs/10.1145/3573105.3575671,
https://github.com/leanprover-community/aesop) for doing the hard work of goal
management and tactic execution and expose some of its internals in TreeRepl.lean.

The important details to understand are as follows.

1. Metavariable-connectedness

Goals that share a metavariable cannot be treated independently. Example:
```
⊢ 0 < 2
apply lt_trans
⊢ 0 < ?b
⊢ ?b < 2
```
Here, `?b` is a metavariable connecting the two subgoals. (We cannot solve the first one
with `?b := 3` without making the second unsolvable.)

Subgoals of a tactic should therefore be split into metavariable-connected components,
called MVarClusters.

Note that Lean also treats `?b` as a goal `⊢ Nat` but Aesop distinguishes
"proper subgoals" (`⊢ 0 < ?b` and `⊢ ?b < 2`) from "proper metavariables" (`⊢ Nat`)
and hides the latter.

2. Three-layered AND-OR-trees

Aesop's proof trees therefore have 3 types of layers:
- tactics ("rapps") applied to goals
- mvarclusters resulting from tactic applications
- subgoals within mvarclusters

The logic of provedness is:
- OR at tactic level (any tactic needs to succeed to prove a goal)
- OR at the subgoal level (see below)
- AND at the mvarcluster level (all proof subgoal clusters need to be solved)

Regarding the OR at the subgoal level:
If a tactic assigns (or drops) metavariables on a cluster subgoal,
its sibling subgoals will be copied under it as additional goals
with the corresponding metavariable assignments.

In the example above:
```
0: ⊢ 0 < 2
0: apply lt_trans
1: ⊢ 0 < ?b
2: ⊢ ?b < 2
1: exact Nat.one_pos
3: ⊢ 1 < 2
```
Goals 1 and 2 form an mvarcluster. The tactic applied to goal 1
solves goal 1 and assigns the metavariable `?b := 1`.
Goal 3 is the result of assigning the same value in goal 2. It
appears as a child of goal 1 in the proof hypertree.

3. The proof MDP

To turn the proof hypertree datastructure into a reinforcement learning
environment for proving, we make the following choice:

Actions consist of the coice of an mvarcluster and a tactic
which will be applied to its first subgoal.

An HTPS-style prover uses MCTS/PUCT/AlphaZero as the mvarcluster selection
policy and a language model as tactic policy.

TODO / open questions:
a) Tactics like `all_goals <tac>` or `rotate_left` are, unfortunately, not
natively supported by Aesop. We could implement them at the Python-level:
- `rotate` would select the goal within the cluster to apply the tactic to
- `all_goals` would apply the tactic multiple times.
But it would be hard to match the exact behavior of Lean.

b) We need to extract training data from mathlib to match the MDP formulation
described here. (LeanDojo uses states that are concatenations of all visible
goals at the current cursor position.)
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Iterable, List, Union
from logging import getLogger
import numpy as np
from scipy.special import logsumexp

from xlean.interaction.env import (
    pp_cluster,
    LeanError,
    MVarCluster,
    ProofGivenUp,
    Response,
    TacticResult,
)


logger = getLogger()


class Status(str, Enum):
    """Status of a node or a proof search."""

    PROVED = "Proved"  # This node (or search) has at least one known proof.
    FAILED = "Failed"  # This node (or search) has exhausted its options and cannot be proved within the current run.
    OPEN = "Open"  # This node (or search) has not been proven or given up on yet.
    DISCARDED = "Discarded"  # This search could not be conducted.


class Node(ABC):
    @property
    @abstractmethod
    def status(self) -> Status:
        raise NotImplementedError

    @property
    def is_proved(self) -> bool:
        return self.status == Status.PROVED

    @property
    def is_open(self) -> bool:
        return self.status == Status.OPEN

    @property
    def is_failed(self) -> bool:
        return self.status == Status.FAILED

    @status.setter
    def status(self, value: Status) -> None:
        raise NotImplementedError

    # TODO: make ErrorNode a subclass instead of taking it from search_tree
    @staticmethod
    def from_response(response: TacticResult) -> Union["Node", "ErrorNode"]:
        if type(response) in (
            LeanError,
            TimeoutError,
            ProofGivenUp,
        ):
            return ErrorNode(response)
        elif isinstance(response, Response):
            # .parent patched up below
            node = InternalNode([ClusterNode(c, parent=None) for c in response.clusters])  # type: ignore
            for c in node.clusters:
                c.parent = node
            return node
        else:
            raise ValueError(response)

    @abstractmethod
    def extract_proof(self) -> list:
        pass


@dataclass
class ErrorNode(Node):
    inner: Union[LeanError, TimeoutError, ProofGivenUp]
    status = Status.FAILED

    def extract_proof(self) -> List:
        raise ValueError("Attempted to extract proof from ErrorNode")


@dataclass
class ClusterNode:
    goals: MVarCluster
    parent: "InternalNode" = field(repr=False)
    _out_edges: List["Edge"] = field(default_factory=list, repr=False)
    _status: Status = Status.OPEN
    critic: float = 1.0

    def __str__(self) -> str:
        return f"ClusterNode({pp_cluster(self.goals)}, status={self._status.value})"

    def __post_init__(self):
        if not self.goals:
            self._status = Status.PROVED

    @property
    def N(self) -> int:
        return sum(e.N for e in self.out_edges)

    @property
    def out_edges(self) -> List["Edge"]:
        return self._out_edges

    @property
    def is_explored(self) -> bool:
        return len(self.out_edges) > 0

    @property
    def status(self) -> Status:
        return self._status

    @property
    def is_proved(self) -> bool:
        return self.status == Status.PROVED

    @property
    def is_open(self) -> bool:
        return self.status == Status.OPEN

    @property
    def is_failed(self) -> bool:
        return self.status == Status.FAILED

    @property
    def state(self) -> str:
        """Textual representation by concatenating the goals."""
        return "\n\n".join(goal.tacticState for goal in self.goals)

    def _recompute_status(self) -> None:
        """
        Recursively update the status of the current node and its ancestors.
        """
        assert self.is_explored

        # If this node is proved, nothing can change that.
        if self.is_proved:
            return

        previous = self._status

        # If any child is proved, this node is proved, and so are parents recursively.
        if any(edge.dst.status == Status.PROVED for edge in self.out_edges):
            self._status = Status.PROVED

        # If all children failed, this node is failed.
        # If a node is extended (more edges are added), this can turn failed into open
        # nodes again, which can reopen some parents too.
        elif all(edge.dst.status == Status.FAILED for edge in self.out_edges):
            self._status = Status.FAILED

        # Otherwise, the node is not proved and has at least one open child.
        else:
            self._status = Status.OPEN

        # If the status changed, parents may need to recompute.
        if self._status != previous:
            self.parent._recompute_status()

    def set_out_edges(self, out_edges: Iterable["Edge"], extend: bool = False) -> None:
        if self.is_explored and not extend:
            raise RuntimeError("Node is already explored.")

        self._out_edges = list(out_edges)
        self._recompute_status()
        self._compute_logpriors()

    def _compute_logpriors(self) -> None:
        """
        Logpriors are model logprobs normalized to sum to 0 (probability 1).
        """
        valid_edges = [e for e in self._out_edges if e.dst.status == Status.OPEN]
        if valid_edges:
            logprobs = np.array([e.logprob for e in valid_edges])
            logpriors = logprobs - logsumexp(logprobs)
            for e, lp in zip(valid_edges, logpriors):
                e.logprior = lp

    def __hash__(self):
        return hash(tuple(hash((g.gid, g.tacticState)) for g in self.goals))

    def extract_proof(self) -> list:
        proved_edges = [e for e in self.out_edges if e.dst.status == Status.PROVED]
        assert proved_edges
        edge = proved_edges[0]  # select any
        return [edge.tactic] + edge.dst.extract_proof()
        # tactic = level * "  " + edge.tactic + "\n"
        # return tactic + edge.dst.extract_proof(level)

    @property
    def optimistic_value(self) -> float:
        if self.is_proved:
            return 1.0
        elif self.is_failed:
            return 0.0
        elif not self.is_explored:
            # unexplored node: no reason to train on this but get dummy value
            return self.critic
        else:
            valid_edges = [e for e in self.out_edges if isinstance(e.dst, InternalNode)]
            return max(e.V for e in valid_edges)

    @property
    def average_value(self) -> float:
        if self.is_proved:
            return 1.0
        elif self.is_failed:
            return 0.0
        elif not self.is_explored:
            # unexplored node: no reason to train on this but get dummy value
            return self.critic
        else:
            # this is 0.0 for edges that lead to ErrorNodes
            return np.mean([e.V for e in self.out_edges])

    def htps_value(self, cpuct: float) -> float:
        if self.is_proved:
            return 1.0
        elif self.is_failed:
            return 0.0
        elif not self.is_explored:
            # unexplored node: no reason to train on this but get dummy value
            return self.critic
        else:
            # select PUCT edge
            valid_edges = [
                e
                for e in self.out_edges
                if not e.dst.is_failed
            ]
            if not valid_edges:
                raise RuntimeError("node should be marked as failed!")

            pucts = np.array([e.puct(cpuct) for e in valid_edges])
            return valid_edges[np.argmax(pucts)].V


@dataclass
class InternalNode(Node):
    clusters: List[ClusterNode]
    in_edges: List["Edge"] = field(default_factory=list, repr=False)
    _status: Status = Status.OPEN

    def __post_init__(self):
        self._recompute_status()

    @property
    def value(self) -> float:
        # in particular, solved nodes (clusters=[]) have value 1.0
        return math.prod(c.critic for c in self.clusters)

    @property
    def status(self) -> Status:
        return self._status

    @status.setter
    def status(self, s: Status) -> None:
        self._status = s

    def _recompute_status(self) -> None:
        # If this node is proved, nothing can change that.
        if self.is_proved:
            return

        previous = self._status
        if all(c.status == Status.PROVED for c in self.clusters):
            self._status = Status.PROVED
            # covers the case of no subgoals (= branch solved)
        elif any(c.status == Status.FAILED for c in self.clusters):
            self._status = Status.FAILED
        else:
            self._status = Status.OPEN

        if self._status != previous:
            for edge in self.in_edges:
                edge.src._recompute_status()

    def __hash__(self):
        return hash(tuple(hash(c) for c in self.clusters))

    def extract_proof(self) -> list:
        assert all(c.status == Status.PROVED for c in self.clusters)
        return [c.extract_proof() for c in self.clusters]


@dataclass
class Edge:
    """An edge in the search tree, representing a tactic."""

    tactic: str
    logprob: float
    model_step: int
    src: ClusterNode
    dst: Node
    logprior: float = 0.0  # MCTS: logprobs renormalized so that siblings sum to probability 1 (apply temp?)
    gid: int = 0  # which goal in the cluster the tactic was applied to
    source: str = ""

    # MCTS:
    N: int = 0  # edge visit count
    W: float = 0.0  # cumulative edge V

    @property
    def V(self) -> float:
        if isinstance(self.dst, ErrorNode):
            return 0.0

        # TODO: N=0 edge case
        if self.N == 0:
            # return 0.5
            return self.src.critic
        return self.W / self.N

    def puct(self, cpuct: float) -> float:
        return self.V + cpuct * math.exp(self.logprior) * math.sqrt(self.src.N) / (
            1 + self.N
        )