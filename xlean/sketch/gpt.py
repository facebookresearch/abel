# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

import os
from logging import getLogger, WARNING

from openai import OpenAI
from tenacity import retry
from tenacity.stop import stop_after_attempt
from tenacity.wait import wait_random_exponential

logger = getLogger()
getLogger("filelock").setLevel(WARNING)


def make_message(s: str, role: str = "user") -> dict:
    return {"role": role, "content": [{"type": "text", "text": s}]}


def make_dialog(msgs: list[str]) -> list:
    """
    Make alternating dialog between "user" and "assistant" from the messages,
    starting with "user".
    """
    dialog = []
    for i, msg in enumerate(msgs):
        dialog.append(make_message(msg, "user" if i % 2 == 0 else "assistant"))
    return dialog


def make_dialog_prompt(msg: str) -> list:
    return make_dialog([msg])


class OpenAIGen:
    def __init__(self, api_key: str | None = None):
        """
        Initialize OpenAI client.

        Args:
            api_key: OpenAI API key. If not provided, uses OPENAI_API_KEY env var.
        """
        self.client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))

    @retry(wait=wait_random_exponential(min=30, max=600), stop=stop_after_attempt(3))
    def call_chat(
        self,
        model_name_or_path: str,
        dialog: list[dict],
        temperature: float,
        top_p: float,
        max_tokens: int,
        **model_args,
    ) -> str:
        """
        Calls the OpenAI API to generate completions for the given inputs.

        Args:
            model_name_or_path: The name of the model to use (e.g., "gpt-4o", "gpt-4o-mini").
            dialog: Input dialog so far.
            temperature: The temperature to use.
            top_p: The top_p to use.
            max_tokens: Maximum tokens to generate.
            **model_args: Additional model arguments.

        Returns:
            The response as a string.
        """
        response = self.client.chat.completions.create(
            model=model_name_or_path,
            messages=dialog,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            **model_args,
        )
        return response.choices[0].message.content


def main():
    gen = OpenAIGen()
    for _ in range(100):
        dialog = make_dialog_prompt("hola, como estas ?")
        answer = gen.call_chat("gpt-4o", dialog, temperature=1.0, top_p=0.95, max_tokens=100)
        print(answer)


if __name__ == "__main__":
    main()