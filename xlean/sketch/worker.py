# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

from dataclasses import asdict
import json
import os
from pathlib import Path
import queue
import random
import threading
from time import monotonic as timer
from logging import getLogger
from launch import initialize_excepthook
import torch
import fairscale.nn.model_parallel.initialize as fs_init


from xlean.codegen.xlformers.fastgen.bulk.worker import BarrierCheckpointLoader
from xlean.codegen.xlformers.src.onlinerl.worker import sync_rng
from xlean.codegen.xlformers.src.params.params import cfg_from_cli
from xlean.codegen.xlformers.src.slurm import get_global_rank, get_local_rank
from xlean.codegen.xlformers.src.utils import setup_env
from xlean.metrics import MetricLogger
from xlean.sketch.iterative import IterativeArgs, multiturn
from xlean.utils import Metrics, div, initialize_logger

# Note: there's xlean.fastgen with multisample support used for tactic generation
# and xlean.codegen.xlformers.fastgen / xlean.codegen.xlformers.lib.fastgen
# with paged attention support. We need the latter here.
from xlean.codegen.xlformers.fastgen.generate import FastGen
from xlean.codegen.xlformers.fastgen.forward import mp
from xlean.codegen.xlformers.lib.fastgen.api import Packet


logger = getLogger()


def work(
    args: IterativeArgs,
    fastgen: FastGen,
    recv_queue: queue.Queue[Packet | None],
    send_queues: list[queue.Queue[Packet]],
    metrics: Metrics,
):
    rank = torch.distributed.get_rank()
    mp_rank = fs_init.get_model_parallel_rank()

    logger.debug(f"Worker rank {rank} started.")

    # recv_queue populated by searchers on mp_rank 0
    # fastgen_queue for each mp_rank separately with the same contents
    # add_to_fastgen_queue copies from recv_queue to fastgen_queues with torch.distributed
    fastgen_queue: queue.Queue[Packet | None] = queue.Queue()

    def add_to_fastgen_queue(block: bool = False):
        if mp_rank == 0:
            try:
                pkt = recv_queue.get(block=block)
            except queue.Empty:
                pkt = None
        else:
            pkt = None

        pkt_list = [pkt]
        torch.distributed.broadcast_object_list(
            pkt_list,
            src=fs_init.get_model_parallel_src_rank(),
            group=fs_init.get_model_parallel_group(),
        )
        pkt = pkt_list[0]

        if pkt is not None:
            fastgen_queue.put(pkt)

    # populate initial fastgen queue
    add_to_fastgen_queue(block=True)
    for _ in range(fastgen.max_batch - 1):
        add_to_fastgen_queue(block=False)

    # Main loop operating the fastgen queue
    for pkt in fastgen.generate(fastgen_queue):
        if mp_rank == 0:
            pkt.text = fastgen.tokenizer.decode(pkt.tokens)
            thread_id = int(pkt.thread_id.split("_")[0])
            assert 0 <= thread_id < args.n_threads
            send_queues[thread_id].put(pkt)

            metrics.update(
                {
                    "n_seqs": 1,
                    "n_toks": len(pkt.tokens),
                    "generation_queue": recv_queue.qsize(),
                }
            )

            if timer() - metrics.last_reset > 30.0:
                last = metrics.last_reset
                stats = metrics.mean_stats()
                delta = metrics.last_reset - last
                d = {}
                for k, (sm, cnt) in stats.items():
                    if k.startswith("n_"):
                        d[k] = sm
                        d[f"{k}/per_sec"] = sm / delta
                        d[f"{k}/avg"] = div(sm, cnt)
                    else:
                        d[k] = div(sm, cnt)
                logger.info(f"Fastgen metrics: {d}")

        # add new packet if available
        add_to_fastgen_queue(block=fastgen_queue.qsize() == 0)


def client(args: IterativeArgs, send_queue: queue.Queue, recv_queue: queue.Queue, thread_id: int):
    with open(args.data) as f:
        ds = [json.loads(line) for line in f]

    replica = get_global_rank() // fs_init.get_model_parallel_world_size()
    outdir = Path(args.dump_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    outfile = outdir / f"{replica:03}_{thread_id:03}.jsonl"
    logger.info(f"Writing to {outfile}")
    with outfile.open("a") as f:
        while True:
            random.shuffle(ds)
            for d in ds:
                res = multiturn(d, args, send_queue, recv_queue, thread_id)
                f.write(json.dumps(res) + "\n")
                f.flush()
                del res["dialog"]
                logger.info(res)


def init_mp(mp_size: int):
    # initialize for model-parallel comms only
    mp_rank = get_global_rank() % mp_size
    os.environ["RANK"] = str(mp_rank)
    os.environ["WORLD_SIZE"] = str(mp_size)
    assert mp_size <= 8
    # the mp group fits on a single node
    local_replica = get_local_rank() // mp_size
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(26982 + local_replica)
    torch.cuda.set_device(get_local_rank())
    torch.distributed.init_process_group(
        init_method="env://",
        backend="nccl",
    )
    fs_init.initialize_model_parallel(mp_size)
    mp.initialize(
        mp_size=mp_size,
        mp_rank=fs_init.get_model_parallel_rank(),
        mp_group=fs_init.get_model_parallel_group(),
    )
    logger.debug(f"{mp.get_rank()=} {mp.get_world_size()=}")


def main(args: IterativeArgs):
    initialize_excepthook()
    setup_env(init_forkserver=False)
    initialize_logger()

    loader = BarrierCheckpointLoader(ckpt_dir=args.checkpoint_dir)
    mp_size = loader.get_mp_size()
    init_mp(mp_size)
    
    torch.manual_seed(0)
    sync_rng()

    device = torch.device(f"cuda:{torch.cuda.current_device()}")
    fastgen = FastGen.build(
        loader=loader,
        gen_args=args.gen,
        device=device,
    )

    if mp.get_rank() == 0:
        logger.info(json.dumps(asdict(args), indent=4, sort_keys=True))
        recv_queue = queue.Queue[Packet | None]()
        client_queues: list[queue.Queue[Packet]] = []
        client_threads: list[threading.Thread] = []

        metrics = Metrics()

        for thread_id in range(args.n_threads):
            q = queue.Queue()
            client_queues.append(q)
            client_thread = threading.Thread(
                target=client,
                args=(args, recv_queue, q, thread_id),
            )
            client_threads.append(client_thread)
            client_thread.start()

    else:
        recv_queue = None
        client_queues = None
        metrics = None

    work(
        args=args,
        fastgen=fastgen,
        recv_queue=recv_queue,
        send_queues=client_queues,
        metrics=metrics,
    )


if __name__ == "__main__":
    args = cfg_from_cli(schema=IterativeArgs)
    main(args)