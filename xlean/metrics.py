# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

import threading
from typing import Optional, Dict, Any, TextIO
from datetime import datetime, timezone
from logging import getLogger
from pathlib import Path
import json
import wandb
import torch
from torch.utils.tensorboard import SummaryWriter


logger = getLogger()


def _sanitize(value):
    if isinstance(value, torch.Tensor):
        return value.detach().item()
    return value


class MetricLogger:
    def __init__(
        self,
        outdir: Path,
        tag: Optional[str] = None,
        log_jsonl: bool = False,  # log in .jsonl
        log_tb: bool = False,  # log in tensorboard
        log_wandb: bool = False,  # log in wandb
    ):
        self.outdir = outdir
        self.tag = tag
        self.log_jsonl = log_jsonl
        self.log_tb = log_tb
        self.tb_writer: Optional[SummaryWriter] = None
        self.jsonl_writer: Optional[TextIO] = None
        self.log_wandb = log_wandb
        self.lock = threading.Lock()

        # inactive logger
        if not log_jsonl:
            assert not log_tb
            return

        # tensorboard directory
        if log_tb:
            tb_dir = outdir / "tb"
            tb_dir.mkdir(exist_ok=True)
            # max_queue = 10 was causing regular flush that were slowing down logging
            # up to 0.2s
            self.tb_writer = SummaryWriter(log_dir=str(tb_dir), max_queue=1000)

        fname = f"metrics.{tag}.jsonl" if tag else "metrics.jsonl"
        fpath = outdir / fname

        self.jsonl_writer = open(fpath, "a")

    def log(self, metrics: Dict[str, Any], step: int, sanitize: bool = False):
        with self.lock:

            # logger is disable -- nothing to do
            if not self.log_jsonl:
                return

            # check / sanitize inputs
            assert all(type(k) is str for k in metrics.keys())
            if sanitize:
                metrics = {k: _sanitize(v) for k, v in metrics.items()}

            # log in tensorboard

            for k, v in metrics.items():
                assert not isinstance(v, dict), f"{k} {v}"
                k = k if self.tag is None else f"{self.tag}/{k}"
                if self.tb_writer is not None:
                    self.tb_writer.add_scalar(tag=k, scalar_value=v, global_step=step)
                if self.log_wandb:
                    wandb.log(data={k: v}, step=step)

            # log in .jsonl
            created_at = datetime.now(timezone.utc).isoformat()
            json_metrics = dict(global_step=step, created_at=created_at)
            json_metrics.update(metrics)
            print(json.dumps(json_metrics), file=self.jsonl_writer, flush=True)

    def close(self):
        with self.lock:
            if self.tb_writer is not None:
                self.tb_writer.close()
                self.tb_writer = None
            if self.jsonl_writer is not None:
                self.jsonl_writer.close()
                self.jsonl_writer = None

            if self.log_wandb:
                wandb.finish()


def build_mlogger(
    outdir: str, tag: str, enable: bool, enable_wandb: bool
) -> MetricLogger:
    return MetricLogger(
        outdir=Path(outdir),
        tag=tag,
        log_jsonl=enable,
        log_tb=enable,
        log_wandb=enable and enable_wandb,
    )