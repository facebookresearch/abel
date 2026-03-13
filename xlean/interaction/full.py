# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

from logging import getLogger
from pathlib import Path

from xlean.interaction.lean import Pos
from xlean.interaction.lsp.lsp import LeanLsp
from xlean.utils import initialize_logger

logger = getLogger()


class FullProofEnv:
    """Gym-like environment for programmatic interaction with Lean through tactics or commands."""

    def __init__(
        self,
        path: Path | str,
        timeout: int = 60,
    ):
        self.path = Path(path)
        logger.info(f"Initializing FullProofEnv for {self.path}")
        self.server = LeanLsp(self.path, timeout=timeout)

    def get_content(self, file_path: str, pos: Pos, proof: str) -> str:
        content = (self.path / file_path).read_text()
        header = content.split("theorem")[0]  # TODO
        # logger.info(f"HEADER:\n{header}")
        statement = self.get_statement(content, pos)
        # logger.info(f"{statement} := by\n{proof}")
        return f"{header}\n{statement} := by\n{proof}"

    def run_proof(
        self, file_path: str, pos: Pos, proof: str
    ) -> tuple[bool, str | None]:
        """Returns `(success, error_message)`."""
        content = self.get_content(file_path, pos, proof)
        diag = self.server.run_tmp_file(file_path, content)
        error = self.server.first_error(diag)
        if error is None:
            return True, None
        elif error.message == "declaration uses 'sorry'":
            return True, None
        elif error.message.startswith("Error: unsolved goals"):
            return True, error.message.replace("Error: unsolved goals", "Remaining goals:")
        else:
            return False, self.server.get_error(diag)

    def get_statement(self, content: str, pos: Pos) -> str:
        lines = content.splitlines(keepends=True)
        line = pos.line_nb - 1
        col = pos.column_nb - 1
        first_line = lines[line][col:]
        text = "".join([first_line] + lines[line + 1 :])
        return text.split(":=")[0]

    def close(self):
        self.server.close()
        logger.info("Closed FullProofEnv.")


if __name__ == "__main__":
    import os
    initialize_logger()
    # thm = TheoremData(
    #     RepoData(
    #         "https://github.com/faabian/Proofnet",
    #         "34ffe4867458ea5d6ae5d236bffd676963b98490",
    #     ),
    #     "Proofnet/Munkers.lean",
    #     "exercise_13_1",
    # )
    pos = Pos(7, 1)
    # Get proofnet path from environment or use default
    proofnet_path = os.environ.get("XLEAN_PROOFNET_PATH", str(Path.home() / "proofnet"))
    env = FullProofEnv(proofnet_path)

    proof = """
let U : A → Set X := fun x => Classical.choose (h1 x x.2)
have H : A = ⋃₀ (Set.range U : Set _)
ext x
constructor
intro h
simp [U]
refine ⟨x, h, ?_⟩
have := Classical.choose_spec (h1 x h)
exact this.1
intro h
simp at h
rcases h with ⟨y, hy, hxy⟩
have := Classical.choose_spec (h1 y hy)
exact this.2.2 hxy
rw [H]
apply isOpen_sUnion
intro Ux h
simp at h
rcases h with ⟨y, hy, hxy⟩
have := Classical.choose_spec (h1 y hy)
rw [← hxy]
-- exact this.2.1
"""
    # proof = "sorry"
    success, error = env.run_proof("Proofnet/Munkers.lean", pos, proof)
    logger.info(f"SUCCESS: {success}")
    logger.info(f"ERROR: {error}")
    env.close()