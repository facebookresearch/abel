# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

import json
import logging
import os
from queue import Queue
import random
import threading
import tracemalloc
from concurrent.futures import as_completed, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import psutil

from xlean.codegen.xlformers.fastgen.generate import GenArgs
from xlean.codegen.xlformers.src.data.tokenizer import (
    build_tokenizer,
    InstructTiktoken,
    Tokenizer,
    TokenizerArgs,
)
from xlean.codegen.xlformers.src.params.params import cfg_from_cli, Params
from xlean.codegen.xlformers.src.slurm import get_global_rank
from xlean.codegen.xlformers.src.utils import log_host, setup_env
from xlean.interaction.full import FullProofEnv
from xlean.interaction.lean import Pos, RepoData, TheoremData
from xlean.sketch.inference import Dialog
from xlean.sketch.sketch import extract_first_code, extract_proof, make_fewshot_prompt
from xlean.utils import initialize_logger
from xlean.config import paths, get_data_path

logger = logging.getLogger()


FEEDBACK_MESSAGE = """Thanks! I've run your code but got the following error message:

{feedback}

Could you please help me understand what went wrong and try to fix it?
Remember that Lean4 is different from Lean3, so maybe there was a change in spelling or in the API.

Please provide a new version of the proof sketch, similarly in triple backticks and preceded by the theorem statement.
Please do not change the lines before the line with the error message unless this is necessary to fix that error.
"""


@dataclass
class IterativeArgs(Params):
    data: str = get_data_path("hackathon", "scale_autof.jsonl")
    repo_dir: str = ""
    n_turns: int = 20
    inference: str = "bulk"  # "bulk","fastgen", "pla   tform" or "gpt"
    bulk_addr: str = ""
    checkpoint_dir: str = ""  # fastgen
    n_attempts: int = 1
    n_threads: int = 1
    dump_dir: str = ""  # stool compatibility
    gen: GenArgs = field(default_factory=GenArgs)

    def __post_init__(self) -> None:
        assert self.inference in ["bulk", "fastgen", "platform", "gpt"]
        if self.inference == "bulk":
            assert self.bulk_addr
        if self.inference == "fastgen":
            assert self.checkpoint_dir


# tracemalloc.start()
def display_memory_usage():
    current, peak = tracemalloc.get_traced_memory()
    print(f"Current memory usage: {current / (1024 ** 2):.2f} MiB")
    print(f"Peak memory usage: {peak / (1024 ** 2):.2f} MiB")


def display_thread_info():
    threads = threading.enumerate()
    print(f"Number of threads: {len(threads)}")
    for thread in threads:
        print(f"Thread Name: {thread.name}, Thread ID: {thread.ident}")


def display_process_memory_info():
    process = psutil.Process(os.getpid())
    memory_info = process.memory_info()
    print(f"RSS: {memory_info.rss / (1024 ** 2):.2f} MiB")
    print(f"VMS: {memory_info.vms / (1024 ** 2):.2f} MiB")


def get_python_subprocesses_memory():
    current_process = psutil.Process()
    child_processes = current_process.children(recursive=True)
    count = len(child_processes)
    total_memory = 0
    for proc in child_processes:
        try:
            total_memory += proc.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    print(f"Number of subprocesses: {count}")
    print(f"Total memory usage: {total_memory / (1024 ** 3):.2f} GiB")


def multiturn(
    d: dict[str, Any],
    args: IterativeArgs,
    send_queue: Queue | None = None,
    recv_queue: Queue | None = None,
    thread_id: int = 0,
) -> dict[str, Any]:
    if args.inference == "gpt":
        tokenizer = None
        addr = "gpt-4o"
    else:
        tok_args = TokenizerArgs(
            tokenizer_cls="InstructTiktoken",
            pat_str=Tokenizer.DEFAULT_TIKTOKEN_PATTERN,
            num_reserved_special_tokens=256,
            special_tokens=InstructTiktoken.V6_FIM_SPECIAL_TOKENS,
            # directory="/home/fgloeckle/tokenizers",
            directory=paths.tokenizer_dir,
            model="cl_toplang_128k.tiktoken",
        )
        tokenizer = build_tokenizer(tok_args)
        addr = args.bulk_addr

    prompt, sample_ids = make_fewshot_prompt(args.repo_dir, d)
    dialog = Dialog.make(
        type=args.inference,
        addr=addr,
        tokenizer=tokenizer,
        send_queue=send_queue,
        recv_queue=recv_queue,
        prompt=prompt,
        thread_id=thread_id,
        max_seq=args.gen.max_seq,
    )

    thm = TheoremData(
        repo=RepoData(d.get("url", None), d.get("commit", None)),
        file_path=d["file_path"],
        full_name=d["full_name"],
    )
    pos = Pos(*d["start"])
    env = FullProofEnv(args.repo_dir)

    proved = False
    proof = None
    remaining_goals = None
    i = -1
    for i in range(args.n_turns):
        logger.info(f"{thm.file_path}/{thm.full_name}: turn {i}")
        answer = dialog.assistant(
            temperature=args.gen.temperature, top_p=args.gen.top_p, max_gen=args.gen.max_gen
        )

        try:
            code = extract_first_code(answer)
            proof = extract_proof(code)
            assert proof is not None
            proof = proof.strip()
        except (AssertionError, TypeError):
            # proof extraction failed
            break

        # logger.info(proof)
        proved, feedback = env.run_proof(thm.file_path, pos, proof)
        if proved:
            remaining_goals = feedback
            break

        msg = FEEDBACK_MESSAGE.format(feedback=feedback)
        dialog.add_user(msg)

    if proved:
        logger.info(f"SKETCHED {thm.file_path}/{thm.full_name} after {i+1} attempts")
        logger.info(proof)

    env.close()
    return {
        "theorem": asdict(thm),
        "success": proved,
        "n_turns": i + 1,
        "sample_ids": sample_ids,
        "remaining_goals": remaining_goals,
        "final": proof,
        "dialog": dialog.to_list(),
        "raw": d,
    }


def main(args: IterativeArgs):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["TIKTOKEN_CACHE_DIR"] = ""

    initialize_logger()
    logger.setLevel(logging.INFO)
    setup_env(init_forkserver=False)
    log_host()

    with open(args.data) as f:
        ds = [json.loads(line) for line in f]

    def process(d: dict):
        return multiturn(d, args)

    rank = get_global_rank()
    outdir = Path(args.dump_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    outfile = outdir / f"{rank:04}.jsonl"
    logger.info(f"Writing to {outfile}")
    with outfile.open("a") as f:
        with ThreadPoolExecutor(max_workers=args.n_threads) as executor:
            tasks = [d for _ in range(args.n_attempts) for d in ds]
            random.shuffle(tasks)
            futures = [executor.submit(process, t) for t in tasks]
            logger.info(f"Scheduled {len(futures)} futures.")
            for future in as_completed(futures):
                display_memory_usage()
                display_thread_info()
                display_process_memory_info()
                get_python_subprocesses_memory()
                try:
                    res = future.result()
                    f.write(json.dumps(res) + "\n")
                    f.flush()
                    del res["dialog"]
                    logger.info(res)
                except:
                    logger.exception("Error on async autoformalization loop")


if __name__ == "__main__":
    # python stool.py run sketching_proofnet_5turn xlean.sketch.iterative --module --sweep sweeps/sketching.yaml --nodes 1 --mem 1600 --qos lowest
    args = cfg_from_cli(schema=IterativeArgs)
    main(args)