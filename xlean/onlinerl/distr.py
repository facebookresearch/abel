# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

from collections import Counter, defaultdict
import json
from pathlib import Path
import pickle
import random
import threading
from time import monotonic, perf_counter as timer
from typing import Any, Dict, Generator, Tuple
import uuid
from xlean.interaction.lean import Pos, RepoData, Theorem, TheoremData
from xlean.prover.prover import Sketch
import zmq
from logging import getLogger
import numpy as np

from xlean.metrics import MetricLogger
from xlean.sketch.sketch import postprocess


logger = getLogger()


READY = b"__READY__"
END = b"__END__"


def multi_queue(splits: dict[str, list[Any]], weights: np.ndarray) -> Generator[Any, None, None]:
    """
    Sample the sources; queue fairly a permutation of the data in each source.
    """
    assert all(len(tasks) > 0 for tasks in splits.values())
    names = list(splits.keys())
    split_tasks = list(splits.values())
    iterations = defaultdict(int)
    queues = [random.sample(tasks, len(tasks)) for tasks in splits.values()]
    while True:
        src_id = np.random.choice(len(weights), p=weights)
        yield queues[src_id].pop(0)
        if not queues[src_id]:
            # refill
            queues[src_id] = random.sample(split_tasks[src_id], len(split_tasks[src_id]))
            name = names[src_id]
            iterations[name] += 1
            logger.info(f"Starting iteration {iterations[name]} on {name}.")


def eval_queue(splits: dict[str, list[Any]], n_attempts: int) -> Generator[Any, None, None]:
    for name, tasks in splits.items():
        for i in range(n_attempts):
            logger.info(f"Starting iteration {i} / {n_attempts} on {name}.")
            for t in tasks:
                yield t


def sketch_queue(splits: dict[str, list[Any]], sketches: dict) -> Generator[Any, None, None]:
    for _, tasks in splits.items():
        for thm, pos in tasks:
            assert isinstance(thm, Theorem)
            assert isinstance(pos, Pos)
            key = thm.to_theorem_data()
            logger.info(f"Found {len(sketches[key])} sketches.")
            for sketch in sketches[key]:
                yield thm, pos, sketch


def resumable_eval_queue(splits: dict[str, list[Any]], n_attempts: int, dump_dir: str) -> Generator[Any, None, None]:
    from xlean.onlinerl.worker_utils import read_all_results
    from xlean.interaction.lean import Theorem

    results = read_all_results(dump_dir)
    counts = Counter(r.theorem for r in results)
    logger.info("Found proof attempts on disk:")
    for thm in counts:
        logger.info(f"{thm.repo.url}/{thm.file_path}:{thm.full_name}: {counts[thm]}")
    for i in range(n_attempts):
        for tasks in splits.values():
            for thm, pos in tasks:
                assert isinstance(thm, Theorem)
                if counts.get(thm.to_theorem_data(), 0) <= i:
                    logger.info(f"Sending for attempt {i} on {thm}.")
                    yield thm, pos
                    counts[thm] = counts.get(thm, 0) + 1
                else:
                    logger.info(f"Found attempt {i} on {thm} on disk, skipping.")


def load_sketches(path: str | None) -> dict[TheoremData, list[Sketch]]:
    if path:
        with open(path) as f:
            ds = [json.loads(line) for line in f]

        result = defaultdict(list)
        for d in ds:
            thm = TheoremData.from_dict(d["theorem"])
            try:
                tree = postprocess(d["final"])
                sketch = Sketch(theorem=thm, tree=tree, sample_ids=d["sample_ids"])
                result[thm].append(sketch)
            except:
                logger.exception("Error upon proof parsing, skipping")

        logger.info(f"Loaded sketches for {len(result)} theorems, total: {sum(len(x) for x in result.values())} sketches.")
        return result
    else:
        return {}


class ZMQQueue:
    def __init__(
        self,
        rank: int,
        world_size: int,
        splits: dict[str, list[Any]],
        weights: np.ndarray,
        master_host: str,
        port: int,
        infinite: bool = False,
        n_attempts: int = 1,
        dump_dir: str | None = None,
        sketch_path: str | None = None,
    ):
        self.rank = rank
        self.world_size = world_size
        self.is_master = rank == 0
        self.port = port
        self.infinite = infinite
        self.n_attempts = n_attempts
        self.dump_dir = dump_dir
        self.sketch_path = sketch_path

        if self.is_master:
            self.splits = splits
            self.weights = weights
            deal_thread = threading.Thread(
                target=self._deal,
            )
            deal_thread.start()
        else:
            self.tasks = None
            self.weights = None

        context = zmq.Context.instance()
        self.worker = context.socket(zmq.REQ)
        self.worker.connect(f"tcp://{master_host}:{port}")

    def get_work(self) -> Generator[Any, None, None]:
        while True:
            start = timer()
            # logger.debug(f"Queue client {self.rank} sending READY")
            self.worker.send(READY)
            # logger.debug(f"Queue client {self.rank} sent READY, waiting for task...")
            workload = self.worker.recv()
            # logger.debug(f"Queue client {self.rank} received task")
            if workload == END:
                break
            logger.debug(f"ZMQQueue client {self.rank}: get_work took {timer() - start:.6f}s")
            yield pickle.loads(workload)

    def _deal(self):
        logger.info(f"ZMQQueue dispatcher started on a new thread.")
        context = zmq.Context.instance()
        self.router = context.socket(zmq.ROUTER)
        self.router.bind(f"tcp://*:{self.port}")

        assert self.is_master

        if self.sketch_path:
            sketches = load_sketches(self.sketch_path)
            gen = sketch_queue(self.splits, sketches)
            logger.info(f"Sending each proof sketch once.")
        elif self.infinite:
            gen = multi_queue(self.splits, self.weights)
            logger.info(f"Looping indefinitely.")
        else:
            # gen = eval_queue(self.splits, self.n_attempts)
            gen = resumable_eval_queue(self.splits, self.n_attempts, self.dump_dir)
            logger.info(f"Sending each task {self.n_attempts} times, ordered.")

        for t in gen:
            address, empty, ready = self.router.recv_multipart()
            assert empty == b""
            assert ready == READY
            # logger.debug(f"ZMQQueue: received READY from {address}")
            self.router.send_multipart([
                address,
                b"",
                pickle.dumps(t),
            ])
            # logger.debug(f"ZMQQueue: sent {t} to {address}")

        self._shutdown()

    def _shutdown(self):
        assert self.is_master
        for _ in range(self.world_size):
            address, empty, ready = self.router.recv_multipart()
            assert empty == b""
            assert ready == READY
            self.router.send_multipart([
                address,
                b"",
                END,
            ])


class ResponsiveQueue(ZMQQueue):
    def __init__(
        self,
        rank: int,
        world_size: int,
        splits: Dict[str, list[Any]],
        weights: np.ndarray,
        master_host: str,
        port: int,
        dump_dir: str,
        sample_decay: float,
        sketch_path: str = "",
        sketch_rate: float = 1.0,
    ):
        super().__init__(rank, world_size, splits, weights, master_host, port, True, -1, dump_dir, sketch_path)
        self._counts = defaultdict(int)
        self.sample_decay = sample_decay
        self.sketch_rate = sketch_rate

    def _init_counts(self, dump_dir: str):
        from xlean.onlinerl.worker_utils import read_all_results
        from xlean.prover.hypertree import Status

        results = read_all_results(dump_dir)
        counts = defaultdict(int, Counter(r.theorem for r in results if r.status == Status.PROVED))
        logger.info("Found proofs on disk:")
        for thm in counts:
            logger.info(f"{thm.repo.url}/{thm.file_path}:{thm.full_name}: {counts[thm]}")

        self._counts = counts

    def get_work(self) -> Generator[Any, Any, None]:
        # Note: since we're using last result as a request message (for the dealer
        # and this generator), we are lagging behind one result.
        last_result = None
        while True:
            # start = timer()
            logger.debug(f"Queue client {self.rank} sending {last_result=}")
            self.worker.send(pickle.dumps(last_result))
            # logger.debug(f"Queue client {self.rank} sent READY, waiting for task...")
            workload = self.worker.recv()
            # logger.debug(f"Queue client {self.rank} received task {pickle.loads(workload)}")
            if workload == END:
                break
            # logger.debug(f"ZMQQueue client {self.rank}: get_work took {timer() - start:.6f}s")
            last_result = yield pickle.loads(workload)
            logger.debug(f"Queue client {self.rank} received result {last_result} from prover.")

    def _deal(self):
        # Use weight 1/ (1 + n_proofs)^alpha:
        # the next proof would be the (n+1)st, and we
        # expect information gain to be ~ 1/n_proofs^alpha.

        from xlean.prover.hypertree import Status

        self._init_counts(self.dump_dir)
        logger.info(f"ResponsiveQueue dispatcher started on a new thread.")
        logger.info(f"ResponsiveQueue: Using weights: {self.weights} on {list(self.splits.keys())}")
        context = zmq.Context.instance()
        self.router = context.socket(zmq.ROUTER)
        self.router.bind(f"tcp://*:{self.port}")
        split_tasks = list(self.splits.values())
        sketches = load_sketches(self.sketch_path)

        assert self.is_master

        while True:
            src_id = np.random.choice(len(self.weights), p=self.weights)
            tasks = split_tasks[src_id]
            weights = np.array([1 / (1 + self._counts[thm]) ** self.sample_decay for thm, _ in tasks])
            weights = weights / weights.sum()
            thm_id = np.random.choice(len(tasks), p=weights)

            thm, pos = tasks[thm_id]
            key = TheoremData(
                repo=RepoData(url=thm.repo.url, commit=thm.repo.commit),
                file_path=str(thm.file_path),
                full_name=thm.full_name
            )
            if random.random() <= self.sketch_rate:
                sketch = random.choice(sketches[key]) if key in sketches else None
            else:
                sketch = None
            t = thm, pos, sketch

            address, empty, res = self.router.recv_multipart()
            assert empty == b""
            last_result = pickle.loads(res)
            logger.debug(f"ResponsiveQueue: Received result {last_result} from client.")
            if last_result is not None:
                # logger.debug(f"{type(last_result)}")
                # assert isinstance(last_result, SearchResult)  # triggers for import reasons?
                if last_result.status == Status.PROVED:
                    last_thm = last_result.theorem
                    self._counts[last_thm] += 1
                    logger.debug(f"ResponsiveQueue: Received proof, now got {self._counts[last_thm]} proofs for {last_thm}.")
                    logger.info(f"Proof counts: {list(self._counts.values())}")

            self.router.send_multipart([
                address,
                b"",
                pickle.dumps(t),
            ])


class ProverComms:
    def __init__(self, addr: str) -> None:
        self.addr = addr

    def connect(self) -> None:
        self.ctx = zmq.Context.instance()
        self.sock = self.ctx.socket(zmq.PUSH)
        self.sock.connect(self.addr)

    def send_data(self, data: dict) -> None:
        # logger.debug("Sent item to buffer.")
        self.sock.send_json(data)


class BufferClient:
    def __init__(
            self,
            host: str, 
            buffer_port: int
        ):
        self.host = host
        self.buffer_port = buffer_port
        self.load = 0

    def connect(self):
        self.ctx = zmq.Context.instance()
        self.buffer = self.ctx.socket(zmq.DEALER)
        self.buffer.connect(f"tcp://{self.host}:{self.buffer_port}")

    def maybe_recv(self):
        try:
            empty, msg = self.buffer.recv_multipart(flags=zmq.NOBLOCK)
            # logger.debug(f"Received {len(msg)} bytes")
            assert empty == b""
            return pickle.loads(msg)            
        except zmq.ZMQError as e:
            if e.errno != zmq.EAGAIN:
                raise
            else:
                return None

    def send_status(self, status: int) -> None:
        self.buffer.send_multipart([b"", pickle.dumps((status, monotonic()))])
        # logger.debug(f"Sent status {status}")

class Buffer:
    def __init__(
        self,
        puller_port: int,
        buffer_port: int,
        max_load: int,  # stop sending after this load has been reached
        min_views: int,
        max_views: int,
        max_size: int | None,
        burn_in: int,
        dump_dir: str | Path,
        by_priority: bool,
        prefer_recent: bool,
    ) -> None:
        self.puller_port = puller_port
        self.buffer_port = buffer_port

        # Replay buffer: implemented by list, use heapq if necessary.
        # queue is approximately ascending by Buffer._key
        # and sorted periodically in the main loop.
        # (We can make this all efficient if necessary.)
        self.queue = []

        self.max_load = max_load
        self.min_views = min_views
        self.max_views = max_views
        self.max_size = max_size
        self.burn_in = burn_in
        self.by_priority = by_priority
        self.prefer_recent = prefer_recent
        assert min_views >= 1

        self.log_step = 0
        self.dump_path = Path(dump_dir)
        self.dump_path.mkdir(parents=True, exist_ok=True)
        self.metrics = MetricLogger(outdir=self.dump_path, tag="buffer", log_jsonl=True)
        logger.info(f"Buffer: Created MetricsLogger in {self.dump_path}.")

        self.load()

        # receive data from provers on puller, store in queue,
        # receive current local buffer sizes from trainers on buffer,
        # send data from queue to trainers fairly on buffer.

    def connect(self) -> None:
        self.ctx = zmq.Context.instance()
        self.puller = self.ctx.socket(zmq.PULL)
        self.puller.hwm = 100000
        self.puller.bind(f"tcp://*:{self.puller_port}")
        self.buffer = self.ctx.socket(zmq.ROUTER)
        self.buffer.hwm = 100000
        self.buffer.bind(f"tcp://*:{self.buffer_port}")
        self.buffer.set(zmq.ROUTER_MANDATORY, 1)
        logger.info("Buffer: connected")

    def _key(self, d: Dict[str, Any]) -> Tuple[Any]:
        # n_train -> fair queueing at the end after send
        # model_step -> prefer on-policy
        # uuid -> randomize order (that would otherwise be by arrival since sort is stable)
        if self.prefer_recent:
            return (d["n_train"], -d["model_step"], d["uuid"])
        else:
            return (d["n_train"], d["model_step"], d["uuid"])

    def sort(self):
        self.queue = sorted(self.queue, key=self._key)

    def evict(self) -> int:
        # Note: assumes sorted list.
        # delete items from the back that have been seen too often 
        # while self.queue:
        #     if self.queue[-1]["n_train"] >= self.max_views:
        #         self.queue.pop()
        #     else:
        #         break

        # if the queue is too big, delete items from the back that have been seen enough times
        start_size = len(self.queue)
        while self.queue and self.max_size and len(self.queue) > self.max_size:
            if self.queue[-1]["n_train"] >= self.min_views:
                self.queue.pop()
            else:
                break

        return start_size - len(self.queue)

    def serve(self) -> None:
        poller = zmq.Poller()
        poller.register(self.puller, zmq.POLLIN)
        poller.register(self.buffer, zmq.POLLIN)

        loads: Dict[bytes, float] = {}  # zmq_client_id -> load
        lasts: Dict[bytes, float] = {}  # zmq_client_id -> last update (seconds since epoch)
        
        to_burn = self.burn_in
        last_log = timer()
        last_save = timer()
        n_sent = 0
        n_critic_sent = 0
        n_tactic_sent = 0
        cum_critic = 0.0
        n_recv = 0
        n_critic_recv = 0
        n_tactic_recv = 0
        n_evict = 0  # number evicted voluntarily because of max_size
        n_status_updates = 0

        logged_block = False

        while True:
            sockets = dict(poller.poll(10))  # every 10 ms, check to send out data
            # TODO rewrite to have a separate status thread, receive thread and send thread

            # status updates fom clients
            if self.buffer in sockets:
                client, empty, msg = self.buffer.recv_multipart()
                assert empty == b""
                load, t = pickle.loads(msg)
                prev_t = lasts.get(client)
                n_status_updates += 1
                # logger.debug(f"Received client update from {client.hex()}: load={load} at t={t}")
                # loads_str = " ".join(f"{k.hex()}:{v}" for k, v in loads.items())
                # logger.debug(f"Client {client.hex()} reports load {load}, our last estimate: {loads.get(client)} {loads_str}")
                # only update if the status update is more recent
                if prev_t is None or prev_t < t:
                    loads[client] = load
                    lasts[client] = t

                continue  # first go through all status updates

            # we want the freshest data to be available asap
            if self.puller in sockets:
                item = self.puller.recv_json()
                assert all(k in item for k in ["n_train", "model_step", "size", "text"]), f"received invalid sample: {item}"
                assert item["n_train"] == 0
                item["uuid"] = str(uuid.uuid4())  # for randomizing buffer order between otherwise identical samples
                # n_train=0, recent model -> insert at the left for approximate order
                if to_burn > 0:
                    to_burn -= 1
                    if to_burn <= 0:
                        logger.info(f"Buffer: Reached burn-in.")
                else:
                    self.queue.insert(0, item)
                n_recv += 1
                if "value" in item:
                    n_critic_recv += 1
                else:
                    n_tactic_recv += 1
                # logger.debug(f"Received data, {len(self.queue)=}")

                continue  # go through all received data

            # only send out data if all updates have been dealt with:
            # send from queue if there are connected clients
            # NOTE: if there are ALWAYS updates on the first two, this
            # will never send!
            self.sort()
            while self.queue and loads:
                client = min(loads, key=lambda k: loads[k])
                if loads[client] <= self.max_load:
                    if self.by_priority:
                        idx = 0
                    else:
                        idx = random.randrange(len(self.queue))
                    item = self.queue.pop(idx)  # queue is sorted by priority
                    item["n_train"] += 1
                    item["uuid"] = str(uuid.uuid4())  # use a different order next time
                    if item["n_train"] < self.max_views:
                        self.queue.append(item)  # requeue at the end
                    msg = pickle.dumps(item)
                    self.buffer.send_multipart([client, b"", msg])
                    loads[client] += item["size"]  # update estimate
                    n_sent += 1
                    if "value" in item:
                        n_critic_sent += 1
                        cum_critic += item["value"]
                    else:
                        n_tactic_sent += 1
                    # logger.debug(f"Sent to {client.hex()}")
                    logged_block = False
                else:
                    if not logged_block:
                        # logger.debug(f"Minimum (estimated) client load is {loads[client]} > {self.max_load} = max_load, waiting ...")
                        logged_block = True
                    break

            n_evict += self.evict()

            if timer() - last_log > 60.0:  # log every min
                stats = {
                    "queue_len": len(self.queue),
                    "n_recv": n_recv,
                    "n_critic_recv": n_critic_recv,
                    "n_tactic_recv": n_tactic_recv,
                    "n_status_updates": n_status_updates,
                    "n_sent": n_sent,
                    "n_evict": n_evict,
                    "n_critic_sent": n_critic_sent,
                    "n_tactic_sent": n_tactic_sent,
                    "avg_critic": cum_critic / n_critic_sent if n_critic_sent != 0 else float("nan"),
                    "avg_load": np.mean(list(loads.values())) if loads else np.nan,
                    "min_load": min(loads.values()) if loads else np.nan,
                    "max_load": max(loads.values()) if loads else np.nan,
                }
                for k, v in loads.items():
                    stats[f"load/{k.hex()}"] = v
                self.metrics.log(stats, step=self.log_step)
                self.log_step += 1
                last_log = timer()
                n_sent = 0
                n_critic_sent = 0
                n_tactic_sent = 0
                cum_critic = 0.0
                n_recv = 0
                n_critic_recv = 0
                n_tactic_recv = 0
                n_evict = 0
                n_status_updates = 0

            if timer() - last_save > 900.0:  # dump every 15 min
                self.save()
                last_save = timer()

    def save(self):
        start = timer()
        path = self.dump_path / "tmp.buffer.pkl"
        with path.open("wb") as f:
            pickle.dump(self.queue, f)
        path = path.rename(path.parent / "buffer.pkl")
        logger.info(f"Buffer: Dumped buffer to {path} in {timer() - start:.2f}s")

    def load(self):
        start = timer()
        path = self.dump_path / "buffer.pkl"
        if path.exists():
            with path.open("rb") as f:
                self.queue = pickle.load(f)
        logger.info(f"Buffer: Loaded buffer from {path} in {timer() - start:.2f}s")