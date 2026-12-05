# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

import gc
import math
from logging import getLogger
from pathlib import Path
from timeit import default_timer as timer
from typing import Any
import fairscale.nn.model_parallel.initialize as fs_init
import numpy as np
import torch
from torch.nn import functional as F

from xlean.codegen.xlformers.src.data.iterator.base import ORLBatch
from xlean.codegen.xlformers.src.checkpointing import load_shard
from xlean.codegen.xlformers.src.eval.runner import run_all_evals
from xlean.codegen.xlformers.src.finetuning import load_pretrained_weights
from xlean.codegen.xlformers.src.gpu_check.gpu_check import check_gpus
from xlean.codegen.xlformers.src.grad_clipping import clip_grad_norm_
from xlean.codegen.xlformers.src.heartbeat import Heartbeat
from xlean.codegen.xlformers.src.logger import initialize_logger, set_root_log_level
from xlean.codegen.xlformers.src.model.loss_parallel import vocab_parallel_cross_entropy
from xlean.codegen.xlformers.src.optim import rescale_grads
from xlean.codegen.xlformers.src.profiling import should_trigger
from xlean.codegen.xlformers.src.slurm import maybe_slurm_requeuehold
from xlean.codegen.xlformers.src.storage_utils import Storage, storage, try_local_storage
from xlean.codegen.xlformers.src.training import (
    TrainingContext,
    initialize_info,
    initialize_run,
    make_training_context,
)
from xlean.codegen.xlformers.src.utils import (
    add_dead_experts_stats,
    agg_gpu_infos,
    aggregate_norms,
    collect_spm_router_stats,
    compute_grad_stats,
    compute_optim_updates_stats,
    dist_list_max,
    dist_list_mean,
    dist_max,
    dist_mean,
    prepare_optim_updates_logging,
    update_part_tracker,
)

from xlean.onlinerl.args import ORLTrainerArgs
from xlean.onlinerl.onlinerl import OnlineRLContext


logger = getLogger()


def start_trainer(args: ORLTrainerArgs, orl: OnlineRLContext):
    t_start = timer()
    
    assert args.slurm.global_rank == torch.distributed.get_rank()
    assert args.slurm.world_size == torch.distributed.get_world_size()

    initialize_run(args)  # signal handler etc.
    initialize_info(
        args,
        write_config=args.slurm.global_rank == 0,
        write_log=args.slurm.global_rank == 0,
    )

    # seed
    if args.torch_seed >= 0:
        logger.warning(f"Initializing torch seed to {args.torch_seed}")
        torch.manual_seed(args.torch_seed)

    heartbeat = Heartbeat() if args.heartbeat else None
    with make_training_context(args, heartbeat) as ctx:
        # reload model if available
        if ctx.latest_model_path is not None:
            reloaded_model = load_shard(ctx.latest_model_path)
            ctx.set_model_state(reloaded_model)
            del reloaded_model

        # reload optimizer if available
        if ctx.latest_optim_path is not None:
            logger.info(
                f"Reloading optimizer checkpoint from {ctx.latest_optim_path} ..."
            )
            reloaded_optim = load_shard(ctx.latest_optim_path)
            ctx.set_optim_state(reloaded_optim, ctx.state)
            del reloaded_optim

        # reload for finetuning
        if ctx.latest_model_path is None and args.finetuning_dir != "":
            load_pretrained_weights(
                args=args,
                model=ctx.model,
                data_iterator=ctx.data_iterator,
                optimizer=ctx.optimizer,
                ckpt_dir=Path(args.finetuning_dir),
            )

        # check gpu nodes
        if args.gpu_check_level >= 0:
            agg_metrics = check_gpus(
                log_dir=Path(args.dump_dir) / "gpu_checks",
                global_rank=args.slurm.global_rank,
                check_level=args.gpu_check_level,
                step=ctx.state.step,
            )
            ctx.mloggers["gpu_checks"].log(agg_metrics, step=ctx.state.step)

        # start profiler
        ctx.profiler.start()

        # training starts
        ctx.timings.log("starting", timer() - t_start)
        logger.info("Training starts ...")

        training_loop(ctx, orl)


def send_model(orl: OnlineRLContext, model: Any, step: int):
    start = timer()
    sent = False
    while not sent:  # busy loop
        sent = orl.model_transfer.stage1(
            model,
            outgoing_extra_state={
                "step": step,
            },
        )
    logger.debug(f"Model transferred from Trainer in step {step} (took: {timer() - start:.3f}s).")
    

def training_loop(ctx: TrainingContext, orl: OnlineRLContext) -> None:
    args: ORLTrainerArgs = ctx.args  # type: ignore
    model = ctx.model
    state = ctx.state
    deadlock_detector = ctx.deadlock_detector

    # send out initial model
    send_model(orl, model, state.step)

    # logger.info("Building data iterator ...")
    assert ctx.data_iterator is not None
    # ctx.data_iterator = ZMQDataIterator(args, ctx.tokenizer)

    batch_iterator = iter(ctx.data_iterator)

    batch_timer, last_nw = timer(), 0
    losses: list[float] = []  # (timestep)
    accs: list[float] = []  # (timestep)
    clm_losses: list[float] = []  # (timestep)
    critic_losses: list[float] = []  # (timestep)
    all_losses: list[list[float]] = []  # (timestep, fut)
    batch_times: list[float] = []
    log_batch = True
    g_norm = 0.0
    while state.step < args.steps or args.unlimited_steps:
        if last_nw == 0:
            batch_timer = timer()

        deadlock_detector.resume()
        deadlock_detector.update("batch")

        if (state.step + 1) % args.gc_collect_freq == 0:
            gc.collect()

        state.step += 1
        ctx.profiler.step()  # indicate the profiler that the next step has started

        with ctx.step("data_loading"):
            t1 = timer()
            if log_batch:
                logger.info(f"Fetching batch (step {state.step}) ...")
            batch: ORLBatch = next(batch_iterator)
            if log_batch:
                logger.info(f"Fetched batch (step {state.step}).")
                log_batch = args.log_all_steps
            batch_times.append(timer() - t1)

        # clear memory stats for recording peak memory allocated or reserved
        # during fwd/bwd and opt step
        torch.cuda.reset_peak_memory_stats()

        with ctx.step("forward_backward"):
            # ORL with slow data generation:
            # wait for all trainer GPUs to have received their batch
            torch.distributed.barrier()

            assert isinstance(batch, ORLBatch)
            assert batch.mask is not None

            x = torch.from_numpy(batch.x).cuda()
            y = torch.from_numpy(batch.y).cuda()
            mask = torch.from_numpy(batch.mask).cuda()
            value = torch.from_numpy(batch.value).cuda()
            value_mask = torch.from_numpy(batch.value_mask).cuda()

            last_nw += x.nelement()

            if not args.increase_seq == "":
                B, N = x.shape
                blops = [int(ins) for ins in args.increase_seq.split(",")]
                ins = 0
                while ins < len(blops) and state.step > blops[ins]:
                    ins += 1
                B_c = int(B * (2 ** (len(blops) - ins)))
                N_c = int(N // (2 ** (len(blops) - ins)))
                x = x.reshape((B_c, N_c))
                y = y.reshape((B_c, N_c))

            pred, _ = model(
                x, step_idx=state.step, return_all_heads=True
            )  # (bs, sl, fut, vs)
            greedy = pred[:, :, 0, :].argmax(-1)  # (bs, sl), next-token head only
            tok_acc = (greedy == y[:, :, 0]).float().mean().item()

            # CLM loss:
            if args.model.loss_parallel:
                tok_loss = state.scale * vocab_parallel_cross_entropy(
                    partial_logits=pred.flatten(1, 2), target=y.flatten(1, 2)
                ).flatten(0, 1)
            else:
                tok_loss = state.scale * F.cross_entropy(
                    pred.flatten(0, 2), y.flatten(0, 2), reduction="none"
                )

            tok_loss = tok_loss.view_as(y)  # (bs, sl, fut)

            tok_loss = tok_loss * mask
            clm_loss = tok_loss.sum() / (mask.sum() + 1e-6)
            fut_losses = tok_loss.flatten(0, 1).sum(0) / (
                mask.sum() + 1e-6
            )  # (fut,)

            # critic loss:
            ids = [args.orl.unprovable_id, args.orl.provable_id]
            critic_logits = pred[:, :, 0, ids]  # (bs, sl, 2)
            log_critic = F.log_softmax(critic_logits, dim=-1) # (bs, sl, 2)
            # assert critic.shape == value.shape
            # L2 loss:
            # value_loss = state.scale * value_mask * (critic - value) ** 2

            # binary cross entropy loss:
            v = value[value_mask]  # (len,)
            target = torch.stack((1 - v, v), dim=1)  # (len, 2)
            lc = log_critic[value_mask, :]  # (len, 2)
            
            value_loss = -state.scale * torch.sum(target * lc, dim=1)  # (len,)
            critic_loss = value_loss.sum() / (value_mask.sum() + 1e-6)

            # loss:
            loss = clm_loss + critic_loss

            if args.log_all_steps:
                logger.info(f"FWD OK (step {state.step})")

            if args.gradient_accumulation_steps > 1:
                loss /= args.gradient_accumulation_steps
            loss.backward()
            if args.gradient_accumulation_steps > 1:
                loss *= args.gradient_accumulation_steps

            if args.log_all_steps:
                logger.info(f"BWD OK (step {state.step})")

            # we sync at the end of backward to properly measure times
            # compute_grad_stats or loss_tracking blocking anyway
            torch.cuda.synchronize()

        with ctx.step("stats"):
            if ctx.loss_tracker is not None:
                update_part_tracker(
                    ctx.loss_tracker,
                    batch.part_names,
                    batch.part_mask,
                    pred[:, :, 0, :],  # (bs, sl, vs)
                    y[:, :, 0],  # (bs, sl)
                    tok_loss[:, :, 0] / state.scale,  # (bs, sl)
                )

            copies = prepare_optim_updates_logging(model) if args.log_updates else {}
            g_mean, g_max = compute_grad_stats(model)
            norms = aggregate_norms(model.logs, scale=state.scale)

            spm_router_stats: dict[str, float] | None = None
            if args.model.spm_model and args.model.log_spm_router:
                spm_router_stats = collect_spm_router_stats(model)

        if (state.step + 1) % args.gradient_accumulation_steps == 0:
            with ctx.step("gradient_clipping"):
                clip_max_norm = args.optim.clip * state.scale
                mp_pg = (
                    fs_init.get_model_parallel_group()
                    if args.model_parallel_size > 1
                    else None
                )
                g_norm = clip_grad_norm_(
                    fsdp_module=model,
                    max_norm=clip_max_norm,
                    model_parallel_process_group=mp_pg,
                ).item()  # type: ignore

                if g_norm > clip_max_norm:
                    state.clip_cumulative += 1

            with ctx.step("optimizer_step"):
                rescale_grads(model, scale=state.scale)
                ctx.optimizer.step()
                ctx.scheduler.step()
                ctx.optimizer.zero_grad()
                state.optim_step += 1

                if args.log_all_steps:
                    logger.info(f"OPTIM OK (step {state.step})")

                # we sync at the end of optimization to properly measure
                # times; next step is an item() anyway
                torch.cuda.synchronize()

        with ctx.step("log_memory"):
            curr_losses = (fut_losses / state.scale).tolist()
            all_losses.append(curr_losses)
            curr_loss = loss.item() / state.scale
            curr_clm_loss = clm_loss.item() / state.scale
            curr_critic_loss = critic_loss.item() / state.scale
            losses.append(curr_loss)
            accs.append(tok_acc)
            clm_losses.append(curr_clm_loss)
            critic_losses.append(curr_critic_loss)
            # curr_loss = loss.item() * args.gradient_accumulation_steps / state.scale
            curr_lr = float(ctx.optimizer.param_groups[0]["lr"])
            if (state.step + 1) % args.gradient_accumulation_steps == 0:
                update_mean, update_max = compute_optim_updates_stats(
                    model, copies, lr=curr_lr
                )
                assert math.isfinite(curr_loss), f"loss is not finite:{curr_loss}"
                assert math.isfinite(g_mean), f"g_mean is not finite:{g_mean}"
                assert not any(
                    torch.isnan(p).any() for p in copies.values()
                ), "nan parameter after last update"
                assert not any(
                    torch.isinf(p).any() for p in copies.values()
                ), "inf parameter after last update"
            else:
                update_mean, update_max = 0.0, 0.0

            n_tokens = args.ddp_size * state.step * args.batch_size * args.seq_len

            future_losses_AVG = {
                f"future_loss_AVG/{i}": v
                for i, v in enumerate(dist_list_mean(curr_losses))
            }
            future_losses_MAX = {
                f"future_loss_MAX/{i}": v
                for i, v in enumerate(dist_list_max(curr_losses))
            }

            optim_metrics = {
                "step": state.step,
                "lr": curr_lr,
                "loss_AVG": dist_mean(curr_loss),
                "loss_MAX": dist_max(curr_loss),
                "clm_loss_AVG": dist_mean(curr_clm_loss),
                "clm_loss_MAX": dist_max(curr_clm_loss),
                "critic_loss_AVG": dist_mean(curr_critic_loss),
                "critic_loss_MAX": dist_max(curr_critic_loss),
                "g_mean": g_mean / state.scale,
                "g_max": g_max / state.scale,
                "g_norm": g_norm / state.scale,
                "scale": state.scale,
                "clip_cumulative": state.clip_cumulative,
                "n_tokens": n_tokens,
                "scale_updates": state.scale_updates,
                "update_mean": update_mean,
                "update_max": update_max,
            }
            optim_metrics.update(future_losses_AVG)
            optim_metrics.update(future_losses_MAX)
            ctx.mloggers["optim"].log(optim_metrics, state.step)
            ctx.mloggers["norms"].log(norms, state.step)
            if ctx.loss_tracker is not None:
                ctx.mloggers["loss"].log(ctx.loss_tracker.stats(reset=True, sync=False), state.step)

        # update scale / status
        if args.loss_rescaling:
            if g_max > 500:
                state.scale /= 2
                state.scale_updates += 1
            elif g_mean < 0.05 and state.scale < 4096:
                state.scale *= 2
                state.scale_updates += 1
        else:
            assert state.scale == 1.0

        do_log = state.step % args.log_freq == 0
        do_dump = state.step % args.dump_freq == 0 or (
            state.step == args.steps and not args.no_final_ckpt
        )
        do_eval = state.step % args.eval_freq == 0 or (
            state.step == args.steps and not args.no_final_ckpt
        )
        do_gpu_check = do_eval and args.periodic_gpu_check and args.gpu_check_level >= 0
        do_model_transfer = state.step % args.orl.model_update_freq == 0

        with ctx.step("log_disk"):
            if do_log:
                delta = timer() - batch_timer

                if ctx.gpu_mon is None:
                    gpu_info = {}
                else:
                    gpu_info = ctx.gpu_mon.get_stats()
                avg_loss, max_loss = np.mean(losses).item(), max(losses)
                avg_acc = np.mean(accs)
                avg_clm_loss, max_clm_loss = np.mean(clm_losses).item(), max(clm_losses)
                avg_critic_loss, max_critic_loss = np.mean(critic_losses).item(), max(critic_losses)
                avg_fut_losses = np.array(all_losses).mean(axis=0).tolist()
                max_fut_losses = np.array(all_losses).max(axis=0).tolist()
                cum_bt = sum(batch_times)
                bt_prop = 100 * sum(batch_times) / delta
                wps = last_nw / (delta * args.model_parallel_size)
                # tflops/sec is approximately 6 * wps * nparams
                tflops_per_sec = ctx.model_tflops / delta / 1e12

                # agg across gpus
                avg_loss_AVG, max_loss_MAX = dist_mean(avg_loss), dist_max(max_loss)
                avg_clm_loss_AVG, max_clm_loss_MAX = dist_mean(avg_clm_loss), dist_max(max_clm_loss)
                avg_critic_loss_AVG, max_critic_loss_MAX = dist_mean(avg_critic_loss), dist_max(max_critic_loss)
                avg_fut_losses_AVG = dist_list_mean(avg_fut_losses)
                max_fut_losses_MAX = dist_list_max(max_fut_losses)
                cum_bt_MAX, bt_prop_MAX = dist_max(cum_bt), dist_max(bt_prop)
                avg_acc_AVG = dist_mean(avg_acc)

                log_str = (
                    f"step: {state.step:6d} ({100 * state.step / args.steps:.1f}%), "
                    f"lr: {curr_lr:.2e},"
                    f"loss: {avg_loss:.3f}, "
                    f"acc: {avg_acc:.3f}, "
                )

                if gpu_info:
                    agg_gpu_info = agg_gpu_infos(gpu_info)
                    log_str += (
                        f"gpu usage: {gpu_info['gpu_usage']:5.1f}%, "
                        f"gpu mem: {gpu_info['used_memory_gb']:.1f}GB, "
                        f"gpu pow: {gpu_info['power']:5.1f}W, "
                        f"gpu temp: {gpu_info['temperature']:.1f}C, "
                        f"num_alloc_retries: {gpu_info['num_alloc_retries']}, "
                    )
                else:
                    agg_gpu_info = {}

                avg_fut_losses_AVG_str = ", ".join(
                    f"{x:.3f}" for x in avg_fut_losses_AVG
                )
                avg_fut_losses_AVG_str = (
                    f"AVG future losses: [{avg_fut_losses_AVG_str}] "
                )
                max_fut_losses_MAX_str = ", ".join(
                    f"{x:.3f}" for x in max_fut_losses_MAX
                )
                max_fut_losses_MAX_str = (
                    f"MAX future losses: [{max_fut_losses_MAX_str}] "
                )
                log_str += (
                    f"t: {delta:.2f}s, wps: {wps:.1f}, scale: {state.scale}, "
                    f"estimated tflops/sec: {tflops_per_sec:.2f}, "
                    f"batch: {cum_bt:.2f}s ({bt_prop:.2f}%), "
                    f" || "
                    f"AVG loss: {avg_loss_AVG:.3f}, "
                    f"MAX loss: {max_loss_MAX:.3f}, "
                    f"AVG acc: {avg_acc_AVG:.3f}, "
                    f"AVG clm_loss: {avg_clm_loss_AVG:.3f}, "
                    f"MAX clm_loss: {max_clm_loss_MAX:.3f}, "
                    f"AVG critic_loss: {avg_critic_loss_AVG:.3f}, "
                    f"MAX critic_loss: {max_critic_loss_MAX:.3f}, "
                    + avg_fut_losses_AVG_str
                    + max_fut_losses_MAX_str
                    + f"MAX batch: {cum_bt_MAX:.2f}s ({bt_prop_MAX:.2f}%), "
                )
                if agg_gpu_info:
                    log_str += f"num_alloc_retries: {gpu_info['num_alloc_retries']}, "
                    log_str += f"MAX num_alloc_retries: {agg_gpu_info['gpus/num_alloc_retries_MAX']}"
                logger.info(log_str)

                avg_future_losses_AVG = {
                    f"future_loss_AVG/{i}": v
                    for i, v in enumerate(dist_list_mean(curr_losses))
                }
                max_future_losses_MAX = {
                    f"future_loss_MAX/{i}": v
                    for i, v in enumerate(dist_list_max(curr_losses))
                }
                metrics = {
                    "step": state.step,
                    "wps": wps,
                    "avg_loss_AVG": avg_loss_AVG,
                    "max_loss_MAX": max_loss_MAX,
                    "avg_acc_AVG": avg_acc_AVG,
                    "avg_clm_loss_AVG": avg_clm_loss_AVG,
                    "max_clm_loss_MAX": max_clm_loss_MAX,
                    "avg_critic_loss_AVG": avg_critic_loss_AVG,
                    "max_critic_loss_MAX": max_critic_loss_MAX,
                    "batch/avg_bt_AVG": dist_mean(np.mean(batch_times).item()),
                    "batch/prop_bt_AVG": dist_mean(bt_prop),
                    "batch/max_bt_MAX": dist_max(max(batch_times)),
                    "batch/prop_bt_MAX": bt_prop_MAX,
                }
                metrics.update(avg_future_losses_AVG)
                metrics.update(max_future_losses_MAX)
                metrics.update(agg_gpu_info)
                ctx.mloggers["train"].log(metrics, state.step)
                ctx.mloggers["timings"].log(ctx.timings.stats(), state.step)

                if spm_router_stats is not None:
                    add_dead_experts_stats(spm_router_stats)
                    ctx.mloggers["spm_router"].log(spm_router_stats, state.step)

                losses.clear()
                all_losses.clear()
                batch_times.clear()
                last_nw = 0

                ctx.checkpointer.check_ok()  # raises if background checkpointing encountered issues

                # Check external (i.e., manual) requests for profiling or GPU
                # checks.
                if should_trigger(
                    dump_dir=Path(args.dump_dir),
                    global_rank=args.slurm.global_rank,
                    trigger_name="profiling",
                ):
                    ctx.profiler.trigger_profiling()

                if should_trigger(
                    dump_dir=Path(args.dump_dir),
                    global_rank=args.slurm.global_rank,
                    trigger_name="gpu_checks",
                ):
                    agg_metrics = check_gpus(
                        log_dir=Path(args.dump_dir) / "gpu_checks",
                        global_rank=args.slurm.global_rank,
                        check_level=1000,  # max_level
                        step=state.step,
                    )
                    ctx.mloggers["gpu_checks"].log(agg_metrics, step=state.step)

        if should_trigger(
            dump_dir=Path(args.dump_dir),
            global_rank=args.slurm.global_rank,
            trigger_name="requeuehold",
        ):
            maybe_slurm_requeuehold()

        should_dump_disk = should_trigger(
            dump_dir=Path(args.dump_dir),
            global_rank=args.slurm.global_rank,
            trigger_name="checkpoint_disk",
        )
        should_dump_blobstore = should_trigger(
            dump_dir=Path(args.dump_dir),
            global_rank=args.slurm.global_rank,
            trigger_name="checkpoint_blobstore",
        )

        # eval and checkpointing might take a while
        deadlock_detector.pause()

        with ctx.step("checkpointing", profile=False):
            if do_dump or should_dump_disk or should_dump_blobstore:
                ctx.profiler.stop_step_if_needed()  # stop profiler if we were doing warmup or recording

            if (
                do_dump
                or (should_dump_disk and storage() == Storage.LOCAL)
                or (should_dump_blobstore and storage() == Storage.BLOBSTORE)
            ):
                ctx.checkpointer.save_latest_checkpoint(
                    model_state=ctx.get_model_state(),
                    optimizer_state=ctx.get_optim_state(state),
                    step=state.step,
                )

            if should_dump_disk and storage() == Storage.BLOBSTORE:
                with try_local_storage():
                    ctx.checkpointer.save_latest_checkpoint(
                        model_state=ctx.get_model_state(),
                        optimizer_state=ctx.get_optim_state(state),
                        step=state.step,
                    )

            if should_dump_blobstore and storage() == Storage.LOCAL:
                logger.warning("Can't dump to blobstore with local storage activated")

        with ctx.step("eval", profile=False):
            if do_eval:
                ctx.checkpointer.wait_for_all()
                ctx.profiler.stop_step_if_needed()  # stop profiler if we were doing warmup or recording
                if args.async_eval_ngpus > 0:
                    if args.slurm.global_rank == 0:
                        # circular imports (State, and import of 'eval' that imports 'train')
                        from xlean.codegen.xlformers.src.eval.launch_eval import launch_eval

                        launch_eval(args=args, step=state.step)
                else:
                    dump_dir = Path(args.dump_dir) / "eval" / str(state.step)
                    scores = run_all_evals(
                        model=model,
                        tokenizer=ctx.tokenizer,
                        args=args.valid,
                        dump_dir=str(dump_dir),
                        world_rank=args.ddp_rank,
                        world_size=args.ddp_size,
                    )
                    logger.info(f"ALL RESULTS: {scores}")
                    ctx.mloggers["eval"].log(scores, state.step)
                    model.train()

        with ctx.step("model_transfer", profile=False):
            if do_model_transfer:
                send_model(orl, model, state.step)

        with ctx.step("gpu_check", profile=False):
            if do_gpu_check:
                agg_metrics = check_gpus(
                    log_dir=Path(args.dump_dir) / "gpu_checks",
                    global_rank=args.slurm.global_rank,
                    check_level=args.gpu_check_level,
                    step=state.step,
                )
                ctx.mloggers["gpu_checks"].log(agg_metrics, step=state.step)

    # end of training
    logger.info(f"Reached {args.steps} steps.")