# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

from collections import defaultdict
import contextlib
import json
import os
from pathlib import Path
import queue
import threading
import time
from logging import getLogger
from time import monotonic as timer
import torch
from fairscale.nn.data_parallel import FullyShardedDataParallel
import fairscale.nn.model_parallel.initialize as fs_init

from xlean.fastgen.utils.loading import CheckpointLoader
from xlean.utils import Metrics, div
from xlean.onlinerl.worker_utils import RunInfo, read_all_results, proof_stats
from xlean.fastgen.utils import mp
from xlean.metrics import MetricLogger
from xlean.onlinerl.prover import prover_entry, load_tasks
from xlean.fastgen.fast.generate import FastGen
from xlean.fastgen.api import Packet
from xlean.codegen.xlformers.src.data.tokenizer import Tokenizer
from xlean.codegen.xlformers.src.model.transformer import Transformer
from xlean.onlinerl.onlinerl import OnlineRLContext
from xlean.onlinerl.args import ORLTrainerArgs


logger = getLogger()


def model_stage1_thread_entry(orl: OnlineRLContext):
    try:
        while True:
            # logger.debug("Rank %d worker model stage1!", orl.rank)
            orl.model_transfer.stage1(None)
            time.sleep(1)
    except:
        logger.exception("ORL worker model thread exception!")
        os._exit(1)


def work(
    orl: OnlineRLContext,
    model: Transformer,
    args: ORLTrainerArgs,
    fastgen: FastGen,
    recv_queue: queue.Queue[Packet | None],
    send_queues: list[queue.Queue[Packet]],
    run_info: RunInfo,
):
    rank = torch.distributed.get_rank()
    assert fs_init.get_model_parallel_world_size() == 1

    logger.debug(f"Worker rank {rank} started.")

    # fastgen_queue populated by provers

    # Main loop operating the fastgen queue
    for pkt in fastgen.generate(recv_queue):
        # logger.debug(f"Received generation for request {pkt.thread_id}")
        pkt.text = fastgen.tokenizer.decode(pkt.tokens)
        pkt.model_step = orl.model_transfer.loop_step
        thread_id = int(pkt.thread_id.split("_")[0])
        assert 0 <= thread_id < args.orl.num_provers_per_worker
        send_queues[thread_id].put(pkt)

        run_info.metrics.update({"n_seqs": 1, "n_toks": len(pkt.tokens)})

        # Apply pending model updates
        if args.orl.num_trainers > 0:
            start = timer()
            orl.model_transfer.stage2(model)
            duration = timer() - start
            if duration > 0.1:
                logger.debug(f"stage2 took {duration:.3f}s")

        run_info.metrics.update({"generation_queue": recv_queue.qsize()})

        # delta = timer() - last_log_time
        # if orl.worker_rank == 0 and delta > 120:
        #     stats = run_info.metrics.stats()
        #     stats["queue_size"] = recv_queue.qsize()
        #     run_info.logger.log(stats, step=run_info.log_step)
        #     run_info.log_step += 1
        #     last_log_time = timer()

        # check_status(run_info)

    raise RuntimeError("ORL shouldn't terminate!")


def metrics_thread_entry(orl: OnlineRLContext, info: RunInfo):
    try:
        if info.is_master:
            mlogger = MetricLogger(Path(info.dump_dir), "orl", log_jsonl=True, log_tb=False)

        logger.info(f"Metrics thread entry! Dumping to {info.dump_dir}")

        metrics_interval = 60
        log_step = 0
        drift_prevention = timer()

        while True:
            while time.monotonic() < drift_prevention + metrics_interval:
                time.sleep(0.5)
            drift_prevention = max(
                drift_prevention + metrics_interval, time.monotonic() + 1
            )

            last = info.metrics.last_reset
            stats = info.metrics.mean_stats()
            delta = info.metrics.last_reset - last

            if info.is_master:
                logger.debug("Metrics thread gather!")
                all_metrics = orl.all_workers_group.gather_object(stats, dst=0)
                counts = defaultdict(int)
                sums = defaultdict(float)
                for m in all_metrics:
                    for k, (sm, cnt) in m.items():
                        counts[k] += cnt
                        sums[k] += sm
                avgs = {}
                for k in counts:
                    if k.startswith("n_"):
                        avgs[k] = sums[k]
                        avgs[f"{k}/per_sec"] = sums[k] / delta
                        avgs[f"{k}/avg"] = div(sums[k], counts[k])
                    else:
                        avgs[k] = div(sums[k], counts[k])

                start = timer()
                results = read_all_results(info.dump_dir)
                d = proof_stats(results, info.n_problems, info.splitnames)
                avgs.update(**d)
                logger.info(f"Current proof metrics (took: {timer() - start:.2f}s): {d})")

                mlogger.log(avgs, log_step)
                logger.info(f"Metrics: {avgs}")
                log_step += 1
            else:
                orl.all_workers_group.gather_object(stats, dst=0)

    except:
        logger.exception("ORL worker metrics thread exception!")
        os._exit(1)


def entry(
    orl: OnlineRLContext,
    model: Transformer,
    tokenizer: Tokenizer,
    args: ORLTrainerArgs,
):
    rank = torch.distributed.get_rank()
    model_parallel_rank = fs_init.get_model_parallel_rank()
    model_parallel_world_size = fs_init.get_model_parallel_world_size()
    data_parallel_rank = fs_init.get_data_parallel_rank()
    data_parallel_world_size = fs_init.get_data_parallel_world_size()

    logger.info("Rank: %d/%d", rank, torch.distributed.get_world_size())
    logger.info(
        "Model parallel rank: %d/%d", model_parallel_rank, model_parallel_world_size
    )
    logger.info(
        "Data parallel rank: %d/%d", data_parallel_rank, data_parallel_world_size
    )

    assert data_parallel_world_size == 1

    # the model is in fp32 because of mixed precision training, but we want it in fp16/bf16
    # we call some internal fsdp methods here, as fsdp doesn't have a public api to do this
    for module in model.modules():
        if isinstance(module, FullyShardedDataParallel):
            module._lazy_init()
            module._rebuild_full_params()
            if module.module.is_flattened:
                module.module.unflatten_params(
                    flat_params=[
                        p.data for p in module.params[: module._num_flatten_params]
                    ]
                ).__enter__()
    torch.cuda.synchronize()

    gen_args = args.orl.bulk.gen
    dev = torch.device(f"cuda:{torch.cuda.current_device()}")

    mp.initialize(
        model_parallel_world_size,
        model_parallel_rank,
        fs_init.get_model_parallel_group(),
    )

    with contextlib.ExitStack() as exit_stack:
        fastgen = FastGen(gen_args, model, tokenizer, model.compute_dtype, dev)
        exit_stack.enter_context(torch.cuda.stream(torch.cuda.Stream()))

        orl.model_transfer.worker_init(model)

        if args.orl.num_trainers > 0:
            orl.model_transfer.worker_init(model)

            model_stage1_thread = threading.Thread(
                target=model_stage1_thread_entry,
                args=(orl,),
            )
            model_stage1_thread.start()

            orl.model_transfer.wait_for_initial_model(model)
            logger.debug("Got initial model")

        elif args.finetuning_dir:
            if orl.rank == 0:
                with open(Path(args.dump_dir) / "params.json", "w") as f:
                    json.dump(args.to_dict(), f, sort_keys=True, indent=4)

            loader = CheckpointLoader(
                ckpt_dir=args.finetuning_dir,  # still use same field
                tokenizer_path=args.tokenizer.path,
            )
            loader.load(model)
            logger.info(f"Loaded evaluation model from {args.finetuning_dir}")
        else:
            logger.warning(
                "No checkpoint specified - this should only be done for debugging "
                "or proof sketch evaluation."
            )

        is_master = orl.worker_rank == 0
        if is_master:
            splits = load_tasks(args.orl.eval.data)[0]
            urls_commits = {k: (thms[0]["url"], thms[0]["commit"]) for k, thms in splits.items()}

            # use convenient short names for logging
            splitnames = {}
            n_problems = {}
            for k, url_commit in urls_commits.items():
                p = Path(k)
                nm = p.name[:-6] if p.name.endswith(".jsonl") else p.name
                splitname = f"{p.parent.name}/{nm}"
                assert splitname not in splitnames, f"short name not unique for {k}"
                splitnames[splitname] = url_commit
                n_problems[splitname] = len(splits[k])
            logger.info(f"Proof tasks: {n_problems}")
            logger.info(f"Short names: {splitnames}")
        else:
            n_problems = None
            splitnames = None

        fastgen_queue = queue.Queue[Packet | None]()
        prover_queues: list[queue.Queue[Packet]] = []
        prover_threads: list[threading.Thread] = []
        prover_world_size = orl.num_workers * args.orl.num_provers_per_worker

        metrics = Metrics()

        for thread_id in range(args.orl.num_provers_per_worker):
            q = queue.Queue()
            prover_queues.append(q)
            prover_thread = threading.Thread(
                target=prover_entry,
                args=(args, prover_world_size, orl.worker_rank, thread_id, fastgen_queue, q, metrics)
            )
            prover_threads.append(prover_thread)
            prover_thread.start()

        n_provers = orl.num_workers * args.orl.num_provers_per_worker - 1  # prover 0 is no prover
        run_info = RunInfo(prover_threads, is_master, args.dump_dir, n_provers, metrics, n_problems, splitnames)

        threading.Thread(target=metrics_thread_entry, args=(orl, run_info)).start()

        work(
            orl=orl,
            model=model,
            args=args,
            fastgen=fastgen,
            recv_queue=fastgen_queue,
            send_queues=prover_queues,
            run_info=run_info,
        )