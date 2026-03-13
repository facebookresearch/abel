# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

from dataclasses import dataclass
import queue
import re
import traceback
from typing import List, TypeVar
import numpy as np
from logging import Logger, getLogger

from xlean.interaction.lean import LeanGitRepo, Pos, Theorem
from xlean.prover.args import EvalArgs
from xlean.codegen.xlformers.src.data.tokenizer import TiktokenTokenizer, Tokenizer
from xlean.fastgen import api
from xlean.prover.model import TacticGenerator


# Note: keep this in sync with TEMPLATE
PROMPT = """NAME: {full_name}
FILE: {file_path}
STATEMENT: {statement}
STATE: {state_before}
PROVABLE: """  # because provable is 0 or 1, the space doesn't glue in the Llama3 tokenzier


MAX_GEN_LEN = 200


@dataclass(frozen=True)
class TacticSample:
    tactic: str
    logprob: float
    model_step: int
    source: str = ""


@dataclass
class TacticSamples:
    tactics: List[TacticSample]
    critic: float = 1.0


def modify_rw(s: str) -> str:
    # a comma followed by any characters except the closing bracket, inside square brackets
    pattern = r'(\[.*?),[^]]*\]'
    # replace the matched pattern with the first captured group followed by the closing bracket
    new = re.sub(pattern, r'\1]', s)
    # try to close brackets in case 
    if "[" in new and not "]" in new:
        new += " ]"
    return new


def modify_simp_only(s: str) -> str:
    return s.replace("simp only", "simp")


def deduplicate_simp_lemmas(tactic: str) -> str | None:
    match = re.search(r"\[(.*?)\]", tactic)
    if match is None:
        return None
    hyp_str = match.group(1)
    hyps = hyp_str.split(",")
    dedup = {hyp.strip(): 0 for hyp in hyps}  # dict keeps insertion order
    dedup_str = ", ".join(dedup)
    return tactic.replace(hyp_str, dedup_str)


def add_modified_rws(ts: List[TacticSample]) -> List[TacticSample]:
    new = []
    for t in ts:
        if t.tactic.startswith("rw"):
            new.append(TacticSample(modify_rw(t.tactic), t.logprob, t.model_step, source="modify_rw"))
    return ts + new


def add_modified_simps(ts: List[TacticSample]) -> List[TacticSample]:
    new = []
    for t in ts:
        if t.tactic.startswith("simp only"):
            deduped = modify_simp_only(t.tactic)
            if ''.join(deduped.split()) != ''.join(t.tactic.split()):
                # new tactic does not agree with old tactic modulo whitespace
                new.append(TacticSample(deduped, t.logprob, t.model_step, source="modify_simp_only"))
    return ts + new


def add_deduplicated_simps(ts: List[TacticSample]) -> List[TacticSample]:
    new = []
    for t in ts:
        if t.tactic.startswith("simp"):
            dedup = deduplicate_simp_lemmas(t.tactic)
            if dedup:
                new.append(TacticSample(dedup, t.logprob * 0.9, t.model_step, source="dedup_simp"))
    return ts + new


def add_default_tacs(ts: List[TacticSample]) -> List[TacticSample]:
    tacs = ["aesop", "simp", "simp_all", "simp [*]", "simp [*] at *", "linarith", "nlinarith", "ring", "norm_num"]
    step = max(t.model_step for t in ts) if ts else 0
    logprob = min(t.logprob for t in ts) if ts else 0
    return ts + [TacticSample(tac, logprob, step, source="default_tac") for tac in tacs]


T = TypeVar("T")


def make_packet(tokenizer: Tokenizer, thread_id: int, text: str, temperature: float, n_samples: int, max_prompt: int) -> api.Packet:
    tokens = tokenizer.encode(text, True, False)
    if max_prompt is not None:
        if len(tokens) > max_prompt:
            tokens = tokens[-max_prompt:]

    return api.Packet(
        thread_id=thread_id,
        tokens=tokens,
        temperature=temperature,
        n_samples=n_samples,
    )


class LlamaTacticGenerator(TacticGenerator):

    def __init__(
        self,
        args: EvalArgs,
        send_queue: queue.Queue,
        recv_queue: queue.Queue,
        thread_id: int = 0,
        logger: Logger | None = None,
    ):
        super().__init__()
        self.args = args
        self.tokenizer = Tokenizer.from_path(args.tokenizer)
        self.running_id = 0
        self.send_queue = send_queue
        self.recv_queue = recv_queue
        self.thread_id = thread_id
        self.logger = logger or getLogger()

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
            statement=theorem.get_statement(theorem_pos),
            state_before=state,
            value="1",
        )
        # self.logger.debug(prompt)

        if self.args.use_multisample:
            repeat = 1
        else:
            repeat, num_samples = num_samples, 1


        for _ in range(repeat):
            pkt = make_packet(
                tokenizer=self.tokenizer,
                thread_id=f"{self.thread_id}_{self.running_id}",
                text=prompt,
                temperature=self.args.temperature,
                n_samples=num_samples,
                max_prompt=self.args.max_seq - MAX_GEN_LEN,
            )
            self.running_id += 1
            self.send_queue.put(pkt)

        # block until all generations are ready
        packets = [self.recv_queue.get() for _ in range(num_samples)]

        tactics = [self.postprocess(p) for p in packets]
        # TODO: these are some hotfixes for rw/simp; we should have better training data!
        tactics = add_modified_rws(tactics)
        tactics = add_modified_simps(tactics)
        tactics = add_deduplicated_simps(tactics)
        if self.args.add_default_tactics:
            tactics = add_default_tacs(tactics)
        critics = np.array([p.critic for p in packets])
        critic = critics.mean()

        # for tactic, logprob in tactics:
        #     self.logger.info(f"{tactic} [logprob={logprob:.2f}]")

        return TacticSamples(tactics=tactics, critic=critic)

    def postprocess(self, p: api.Packet) -> TacticSample:
        try:
            assert isinstance(self.tokenizer, TiktokenTokenizer)
            # NOTE: this is code is somewhat brittle and tokenizer-specific
            cut_before = p.text.split("TACTIC:")[0]  # space may glue to tactic so keep it
            toks_cut_before = self.tokenizer.encode(cut_before + "TACTIC:", bos=False, eos=False)
            assert p.tokens[:len(toks_cut_before)] == toks_cut_before
            # cut <|effect|> and trailing \n
            logprobs = p.logprobs[len(toks_cut_before):-2]
            tactic = self.tokenizer.decode(p.tokens[len(toks_cut_before):-2])
            # self.logger.debug(f"Getting logprobs for the substring {repr(tactic)}")
            # self.logger.debug(f"Raw tactic: {p.text} cut to {tactic.strip()}")
            # TODO this sometimes removes a trailing "]" ??

            return TacticSample(
                tactic=tactic.strip(),
                logprob=sum(logprobs),
                model_step=p.model_step,   
                source="llm",                     
            )
        except Exception:
            self.logger.warning(f"Could not postprocess sample {p.text}, error: {traceback.format_exc()}")
            return TacticSample(
                tactic=p.text,
                logprob=sum(p.logprobs),
                model_step=p.model_step,
                source="llm_raw",
            )