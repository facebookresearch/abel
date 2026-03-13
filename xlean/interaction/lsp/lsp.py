# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

import json
import os
import shlex
import subprocess
import time
from dataclasses import dataclass

from logging import getLogger
from pathlib import Path
from typing import Optional

import psutil

from xlean.interaction.lsp.client import LspClient
from xlean.interaction.lsp.endpoint import LspEndpoint

from xlean.interaction.lsp.json_rpc import JsonRpcEndpoint
from xlean.interaction.lsp.structs import (
    CompletionContext,
    CompletionItem,
    CompletionList,
    Diagnostic,
    Diagnostics,
    DocumentSymbol,
    FileProgress,
    Location,
    LocationLink,
    PlainGoal,
    Position,
    Range,
    SignatureHelp,
    SymbolInformation,
    TextDocumentIdentifier,
    TextDocumentItem,
)
from xlean.interaction.utils import execute
from xlean.config import paths

logger = getLogger()

# Setup Lean/elan PATH from config
paths.setup_lean_path()


@dataclass
class InMemoryFile:
    content: str

    def get_range(self, r: Range) -> str:
        lines = self.content.split("\n")
        relevant_lines = lines[r.start.line : r.end.line + 1]
        relevant_lines[0] = relevant_lines[0][r.start.character :]
        relevant_lines[-1] = relevant_lines[-1][: r.end.character + 1]
        return "\n".join(relevant_lines)

    def get_lines(self, r: Range) -> str:
        lines = self.content.split("\n")
        relevant_lines = lines[r.start.line : r.end.line + 1]
        return "\n".join(relevant_lines)


def kill_process_and_descendants(pid: int):
    try:
        parent = psutil.Process(pid)
        for child in parent.children(recursive=True):
            child.terminate()
        parent.terminate()
    except psutil.NoSuchProcess:
        pass


class LeanLsp:
    """
    Lean language server interface.

    This class is a wrapper around the Lean language server. It provides:
    * `run_tmp_file` to run file contents through Lean,
    * `.client` providing the full interface from the `lsp` package with methods such a `.documentSymbol`
      to query all declarations in a file or `.declaration` to query the declaration
      of a symbol at a given position,
    * `get_error` to get a pretty-printed error message from the server response.
    """

    def __init__(self, workspace: str, timeout: int = 60) -> None:
        self.last_diagnostics = None
        self.processed = False
        self.content: str | None = None
        self.open_path: str | None = None
        self.version = 0

        capabilities = json.loads(
            Path(__file__).with_name("capabilities.json").read_text()
        )
        # out, err = execute("lake env lean --version", capture_output=True, cwd=workspace)
        # logger.info(out)
        # logger.error(err)
        self.proc = subprocess.Popen(
            shlex.split("lake env lean --server --threads=2 --memory=10000"),  # 10gb
            stdout=subprocess.PIPE,
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=workspace,
        )

        notify_callbacks = {
            "$/lean/fileProgress": self.file_progress_callback,
            "textDocument/publishDiagnostics": self.publish_diagnostics_callback,
            "workspace/semanticTokens/refresh": self.semantic_tokens_refresh_callback,
        }
        self.rpc_endpoint = JsonRpcEndpoint(self.proc.stdin, self.proc.stdout)
        self.endpoint = LspEndpoint(
            self.rpc_endpoint,
            timeout=timeout,
            notify_callbacks=notify_callbacks,
        )
        self.client = LspClient(self.endpoint)
        res = self.client.initialize(
            processId=0,
            rootUri=f"file://{workspace}",
            rootPath=None,
            initializationOptions=None,
            capabilities=capabilities,
            trace=None,
            workspaceFolders=None,
        )
        logger.debug(f"Lean language server initialized.")
        self.client.initialized()

    def run_tmp_file(self, path: str, content: str) -> str:
        self.processed = False
        self.content = InMemoryFile(content)
        # if self.open_path != path:
        # self.client.didClose(TextDocumentIdentifier(uri=self.open_path))
        self.open_path = path
        self.version = 0
        self.client.didOpen(
            TextDocumentItem(uri=path, languageId="lean", version=0, text=content)
        )
        # else:
        #     self.version += 1
        #     self.client.didChange(
        #         TextDocumentItem(
        #             uri=path, languageId="lean", version=self.version, text=""
        #         ),
        #         contentChanges=content,
        #     )
        while not self.processed:
            time.sleep(0.5)

        return self.last_diagnostics

    def first_error(self, diagnostics: Diagnostics) -> Diagnostic | None:
        for d in diagnostics.diagnostics:
            if d.severity > 0:
                return d
        return None

    def get_error(self, diagnostics: Diagnostics) -> str | None:
        error = self.first_error(diagnostics)
        if not error:
            return None
        tactic = self.content.get_lines(error.range)
        state_before = self.get_state_at(diagnostics.uri, error.range.start)
        if state_before:
            goals_str = "\n\n".join(state_before.goals) if state_before.goals else "--"
            state_str = f"\nProof state:\n\n{goals_str}"
        else:
            state_str = ""
        return f"Error: {error.message}\non line:\n  {tactic}{state_str}"

    def get_state_at(self, path: str, position: Position) -> PlainGoal | None:
        doc = TextDocumentIdentifier(uri=path)
        return self.client.plainGoal(doc, position)

    def file_progress_callback(self, args):
        if not FileProgress.model_validate(args).processing:
            self.processed = True

    def publish_diagnostics_callback(self, args):
        self.last_diagnostics = Diagnostics.model_validate(args)

    def semantic_tokens_refresh_callback(self, args):
        pass

    def close(self):
        self.client.shutdown()
        logger.debug(f"Terminating process {self.proc.pid}")
        kill_process_and_descendants(self.proc.pid)
        # self.proc.terminate()
        time.sleep(2)
        if self.proc.poll() is None:
            logger.debug(f"Killing process {self.proc.pid}")
            self.proc.kill()
            time.sleep(2)
        if self.proc.poll() is None:
            logger.error(f"Process {self.proc.pid} is still alive")
            raise Exception(f"Process {self.proc.pid} is still alive")


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python -m xlean.interaction.lsp.lsp <workspace> <file>")
        sys.exit(1)
    workspace = sys.argv[1]
    filepath = sys.argv[2]
    server = LeanLsp(workspace)
    content = Path(filepath).read_text()
    diag = server.run_tmp_file(filepath, content)
    print(server.get_error(diag))