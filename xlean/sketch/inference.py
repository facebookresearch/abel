# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

import abc
import random
from queue import Queue

from xlean.codegen.xlformers.lib.fastgen.bulk.generate import BulkGen
from xlean.codegen.xlformers.src.data.datatypes import MessageV2
from xlean.codegen.xlformers.src.data.tokenizer import Tokenizer
from xlean.sketch.gpt import make_message, OpenAIGen

# Note: there's xlean.fastgen with multisample support used for tactic generation
# and xlean.codegen.xlformers.lib.fastgen with paged attention support.
# We need the latter here.
from xlean.codegen.xlformers.lib.fastgen import api

try:
    from xlean.codegen.codegen.util.llm_client import InferencePlatformLlama405B, Query
except ImportError:
    InferencePlatformLlama405B = None
    Query = None


class Dialog(abc.ABC):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()

    @abc.abstractmethod
    def add_message(self, body: str, role: str = "user") -> None:
        pass

    def add_user(self, body: str) -> None:
        self.add_message(body, role="user")

    def add_assistant(self, body: str) -> None:
        self.add_message(body, role="assistant")

    def add_system(self, body: str) -> None:
        self.add_message(body, role="system")

    @abc.abstractmethod
    def assistant(
        self, temperature: float = 0.2, top_p: float = 0.95, max_gen: int = 1024
    ) -> str:
        pass

    @abc.abstractmethod
    def to_list(self) -> list[dict[str, str | None]]:
        """
        Convert to HuggingFace chat format with fields:
            role: str
            content: str | None
        """
        pass

    @staticmethod
    def make(type: str, *args, **kwargs) -> "Dialog":
        cls = {
            "bulk": BulkDialog,
            "fastgen": FastgenDialog,
            "platform": PlatformDialog,
            "gpt": GPTDialog,
        }
        return cls[type](*args, **kwargs)


class LlamaDialog(Dialog):  # still an abc.ABC
    def add_message(self, body: str, role: str = "user") -> None:
        self.dialog.append(MessageV2(source=role, body=body, eot=True))

    def assistant(
        self, temperature: float = 0.2, top_p: float = 0.95, max_gen: int = 1024
    ) -> str:
        self.dialog.append(MessageV2.assistant())
        answer = self._generate_one(temperature, top_p, max_gen)
        self.dialog[-1] = MessageV2.assistant_eot(answer)
        return answer

    @abc.abstractmethod
    def _generate_one(
        self, temperature: float = 0.2, top_p: float = 0.95, max_gen: int = 1024
    ) -> str:
        pass

    def to_list(self) -> list[dict[str, str | None]]:
        return [{"role": msg.source, "content": msg.body} for msg in self.dialog]


class BulkDialog(LlamaDialog):
    def __init__(
        self,
        addr: str = "",
        tokenizer: Tokenizer | None = None,
        prompt: str | None = None,
        **kwargs,
    ) -> None:
        self.dialog: list[MessageV2] = []
        self.gen = BulkGen(farm_addr=addr)
        self.tokenizer = tokenizer
        if prompt is not None:
            self.add_user(prompt)

    def _generate_one(
        self, temperature: float = 0.2, top_p: float = 0.95, max_gen: int = 1024
    ) -> str:
        q = Queue()
        run_id = random.randint(0, 2**32 - 1)
        toks = self.tokenizer.tokenize_dialog(self.dialog, omit_final_eom=True)
        pkt = api.Packet(
            thread_id=f"{run_id:08x}",
            tokens=toks,
            temperature=temperature,
        )
        q.put(pkt)
        q.put(None)
        for reply in self.gen.generate(q):
            assert isinstance(reply, api.Packet)
            return self.tokenizer.decode(reply.tokens)
        raise RuntimeError("No reply from bulkgen")


class FastgenDialog(LlamaDialog):
    def __init__(
        self,
        tokenizer: Tokenizer,
        send_queue: Queue,
        recv_queue: Queue,
        thread_id: int,
        max_seq: int,
        prompt: str | None = None,
        **kwargs,
    ) -> None:
        self.dialog: list[MessageV2] = []
        self.send_queue = send_queue
        self.recv_queue = recv_queue
        self.tokenizer = tokenizer
        self.thread_id = thread_id
        self.max_seq = max_seq
        if prompt is not None:
            self.add_user(prompt)

    def _generate_one(self, temperature = 0.2, top_p: float = 0.95, max_gen: int = 1024):
        run_id = random.randint(0, 2**32 - 1)
        toks = self.tokenizer.tokenize_dialog(self.dialog, omit_final_eom=True)
        pkt = api.Packet(
            thread_id=f"{self.thread_id}_{run_id:08x}",
            tokens=toks,
            temperature=temperature,
        )
        self.send_queue.put(pkt)
        reply = self.recv_queue.get()
        return self.tokenizer.decode(reply.tokens)


class PlatformDialog(Dialog):
    def __init__(
        self,
        prompt: str | None = None,
        **kwargs,
    ) -> None:
        self.dialog = Query()
        self.gen = InferencePlatformLlama405B()
        if prompt is not None:
            self.add_user(prompt)

    def add_message(self, body: str, role: str = "user") -> None:
        return self.dialog.add_message(body, role)

    def assistant(
        self, temperature: float = 0.2, top_p: float = 0.95, max_gen: int = 1024
    ) -> str:
        answer = self.gen.run_query_sync(
            query=self.dialog,
            max_tokens=max_gen,
            temperature=temperature,
            watermark=False,
            timeout_seconds=600,
        )
        self.add_assistant(answer)
        return answer

    def to_list(self) -> list[dict[str, str | None]]:
        return self.dialog.to_huggingface_format()


class GPTDialog(Dialog):
    def __init__(
        self,
        addr: str = "",
        prompt: str | None = None,
        **kwargs,
    ) -> None:
        self.gen = OpenAIGen()
        self.dialog = []
        self.model_name = addr
        if prompt is not None:
            self.add_user(prompt)

    def add_message(self, body: str, role: str = "user") -> None:
        self.dialog.append(make_message(body, role))

    def assistant(
        self, temperature: float = 0.2, top_p: float = 0.95, max_gen: int = 1024
    ) -> str:
        answer = self.gen.call_chat(
            model_name_or_path=self.model_name,
            dialog=self.dialog,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_gen,
        )
        self.add_assistant(answer)
        return answer

    def to_list(self) -> list[dict[str, str | None]]:
        return [
            {"role": msg["role"], "content": msg["content"][0]["text"]}
            for msg in self.dialog
        ]