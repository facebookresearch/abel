# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

import datetime
import json
import logging
import os
from dataclasses import asdict
from pathlib import Path
from queue import Queue

import fire

from xlean.codegen.xlformers.src.data.tokenizer import (
    build_tokenizer,
    InstructTiktoken,
    Tokenizer,
    TokenizerArgs,
)
from xlean.codegen.xlformers.src.utils import log_host, setup_env
from xlean.sketch.gpt import Completion, OpenAIGen, OpenAIGenArgs
from xlean.sketch.sketch import make_fewshot_prompt, postprocess, render_tree
from xlean.utils import initialize_logger
from xlean.config import paths, get_tokenizer_path, get_data_path, get_output_path

logger = logging.getLogger()


def main(n_sketches: int = 1, n_concurrent: int = 10):
    os.environ["OMP_NUM_THREADS"] = "1"

    initialize_logger()
    logger.setLevel(logging.INFO)
    setup_env(init_forkserver=False)
    log_host()

    tok_args = TokenizerArgs(
        tokenizer_cls="InstructTiktoken",
        pat_str=Tokenizer.DEFAULT_TIKTOKEN_PATTERN,
        num_reserved_special_tokens=256,
        special_tokens=InstructTiktoken.V6_FIM_SPECIAL_TOKENS,
        directory=paths.tokenizer_dir,
        model="cl_toplang_128k.tiktoken",
    )

    tokenizer = build_tokenizer(tok_args)
    gen = OpenAIGen(
        tokenizer=tokenizer,
        args=OpenAIGenArgs(
            use_sampling=True,
            temperature=0.8,
            top_p=0.95,
            max_gen=4096,
            max_concurrent_requests=n_concurrent,
        ),
    )

    with open(get_data_path("proofnet", "proofnet", "val.jsonl")) as f:
        ds = [json.loads(line) for line in f]

    q = Queue()
    thread_id = 0
    for d in ds:
        for _ in range(n_sketches):
            prompt, sample_ids = make_fewshot_prompt(d)  # TODO repo_dir
            q.put(
                Completion(
                    thread_id=thread_id,
                    prompt=prompt,
                    prompt_data=(d, sample_ids),
                )
            )
            thread_id += 1
    q.put(None)

    date_str = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    outdir = Path(get_output_path(f"sketches-{date_str}"))
    outdir.mkdir(exist_ok=True, parents=True)
    done = 0
    for req in gen.generate(q):
        done += 1
        logger.info(f"Done: {done}/{len(ds) * n_sketches}")
        ex, sample_ids = req.prompt_data
        d = asdict(req)
        del d["prompt_data"]
        d.update(ex)
        d["sample_ids"] = sample_ids
        thread_id = d.pop("thread_id")
        try:
            d["tree"] = postprocess(req.response, extract=True)
            d["sketch"] = render_tree(d["tree"])
            with open(outdir / f"{thread_id}.json", "w") as f:
                f.write(json.dumps(d) + "\n")
        except Exception as e:
            logger.error(f"Failed to process {thread_id}: {e}")


if __name__ == "__main__":
    fire.Fire(main)