# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

from dataclasses import asdict, dataclass, field
from enum import Enum
import re
import os
import subprocess
import sys
import json
import time
import shutil
import psutil
import pexpect
from pathlib import Path
from logging import Logger, getLogger
from tempfile import mkdtemp
from shutil import ignore_patterns
from typing import Tuple, List, Dict, Any, Optional, Union

from xlean.interaction.constants import (
    TMP_DIR,
    TACTIC_CPU_LIMIT,
    TACTIC_MEMORY_LIMIT,
)

from xlean.interaction.utils import append_line, logged_copy, logged_move, to_json_path, execute
from xlean.interaction.trace import get_traced_repo_path
from xlean.interaction.lean import Theorem, LeanGitRepo
from xlean.interaction.traced_data import TracedFile, get_code_without_comments


logger = getLogger()



class RootState(Enum):
    """
    Corresponds to Aesop NodeStates.
    We keep these separate from search_tree.Status to avoid confusion.
    """
    UNKNOWN = "unknown"
    PROVEN = "proven"
    UNPROVABLE = "unprovable"


@dataclass(frozen=True)
class Goal:  # aligns with `GoalResponse`
    gid: int
    tacticState: str  # CamelCase to match Lean4

    def __post_init__(self):
        assert self.tacticState.count("⊢") == 1, self.tacticState

    @property
    def target(self) -> str:
        return "⊢" + self.tacticState.split("⊢")[1]

    @property
    def hypotheses(self) -> str:
        return self.tacticState.split("⊢")[0]

    def __str__(self) -> str:
        return f"gid:{self.gid} {self.target}"


MVarCluster = List[Goal]


def pp_cluster(cluster: MVarCluster) -> str:
    return "{ " + "\n  ".join(str(g) for g in cluster) + " }"


def cut_error(msg: str, sub: str, new: str | None = None) -> str:
    new = new or sub
    if sub in msg:
        return new
    return msg


def reformat_error(msg: str) -> str:
    replacements = [
        ("failed to parse tactic syntax", "syntax error"),
        ("simp made no progress", None),
        ("tactic 'rewrite' failed, equality or iff proof expected", None),
        ("generated proof contains sorry", None),
    ]
    if "unknown identifier" in msg:
        msg = msg[msg.find("unknown identifier"):]
    for sub, new in replacements:
        msg = cut_error(msg, sub, new)
    return msg


@dataclass(frozen=True)
class Response:
    rootState: RootState  # CamelCase to match Lean4
    error: Optional[str]
    clusters: Optional[List[MVarCluster]]
    message: Optional[str] = None  # (not in `Response`)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Response":
        clusters = None if d["clusters"] is None else [[Goal(**g) for g in c] for c in d["clusters"]]
        return Response(rootState=RootState(d["rootState"]), error=d["error"], clusters=clusters, message=d.get("message", None))

    def __hash__(self):
        c = tuple(tuple(c) for c in self.clusters) if self.clusters is not None else None
        return hash((self.rootState, self.error, c, self.message))

    def __str__(self) -> str:
        if self.error:
            return f"Error: {reformat_error(self.error)}"
        elif not self.clusters:
            return f"Proved goal! rootState={self.rootState.value}"
        else:
            c_str = "[" + ",\n".join(pp_cluster(c) for c in self.clusters) + "]"
            return f"Success: rootState={self.rootState.value} clusters={c_str}"


@dataclass(frozen=True)
class Request:
    gid: int
    cmd: str

# for LeanDojo Repl


@dataclass(frozen=True)
class CommandState:
    id: int = field(compare=False)
    message: Optional[str] = field(default=None, compare=False)


@dataclass(frozen=True)
class TacticState:
    pp: str
    id: int = field(compare=False)
    message: Optional[str] = field(default=None, compare=False)
    goals: List[Goal] = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        goals = parse_goals(self.pp)
        assert len(goals) == self.pp.count("⊢")
        object.__setattr__(self, "goals", goals)

    @property
    def num_goals(self) -> int:
        return len(self.goals)


@dataclass(frozen=True)
class ProofFinished:
    tactic_state_id: Optional[int] = None  # for TreeRepl, no single state "finishes" the proof
    message: Optional[str] = field(default=None, compare=False)


@dataclass(frozen=True)
class ProofGivenUp:
    pass


@dataclass(frozen=True)
class LeanError:
    error: str


@dataclass(frozen=True)
class TimeoutError:
    error: str


TacticResult = Union[
    TacticState,  # LeanDojo
    Response,  # TreeRepl
    ProofFinished,  # LeanDojo
    LeanError,
    TimeoutError,
    ProofGivenUp,
]

CommandResult = Union[CommandState, LeanError, TimeoutError]

State = Union[CommandState, TacticState]


class DojoCrashError(Exception):
    @property
    def is_out_of_memory(self) -> bool:
        return str(self) == "OOM"


class DojoHardTimeoutError(Exception):
    pass


class DojoInitError(Exception):
    pass


def _kill_descendants(proc: psutil.Process) -> None:
    for child in proc.children():
        _kill_descendants(child)
    proc.kill()


def get_repl_name(repo: LeanGitRepo, use_tree_repl: bool) -> Tuple[str, str]:
    """
    Returns (repl_filename, repl_project_name).
    """
    if not use_tree_repl:
        return "Lean4Repl.lean", "Lean4Repl"
    if repo.name == "workbook":
        # legacy version
        return "TreeRepl.lean", "TreeRepl"
    else:
        return "RecentTreeRepl.lean", "TreeRepl"


# NOTE: several Envs are alive in parallel in a prover process.
# Provers work through theorems sequentially -- we can `cd` in-proof
# as we like but have to return home after finishing a proof.

# Move in an dout of repo in __init__,
# move in in open_proof,
# move out in close_file.


def find_first_outside_parentheses(text: str, s: str) -> int:
    n_open = 0
    i = 0
    while i < len(text):
        if text[i] == '(':
            n_open += 1
        elif text[i] == ')':
            n_open -= 1
        if n_open == 0:
            if text[i:i+len(s)] == s:
                return i
        i += 1
    return -1


class Env:
    """Gym-like environment for programmatic interaction with Lean through tactics or commands."""

    theorem: Theorem
    env_timeout: Optional[int]  # TODO: does pexpect actually support a global timeout?
    tactic_timeout: Optional[int]
    additional_imports: List[str]
    repo: LeanGitRepo
    file_path: Path
    traced_repo_path: Path
    traced_file: TracedFile
    dump_dir: Path  # dump LeanDojo crash files
    proc: Optional[subprocess.Popen] = None
    is_successful: Optional[bool] = None
    has_timedout: bool = False
    use_tree_repl: bool = False
    _last_request: str | None = None

    def __init__(
        self,
        repo: LeanGitRepo,
        env_timeout: Optional[float] = None,
        tactic_timeout: Optional[float] = None,
        dump_dir: Optional[Path] = None,
        use_tree_repl: bool = False,  # if set, TreeRepl with goal splitting instead of LeanDojo
        fixed_path: Optional[str] = None,  # if set, do not copy mathlib etc. and use this
        logger: Logger | None = None,
    ):
        self.logger = logger or getLogger()
        self.file_path = Path(".")  # placeholder value until set
        self.use_tree_repl = use_tree_repl
        self.repo = repo
        self.dump_dir = dump_dir
        assert (env_timeout is None) or (
            tactic_timeout is None
        ), "only one type of timeout supported at the moment"
        self.env_timeout = env_timeout
        self.tactic_timeout = tactic_timeout
        if (self.env_timeout is None) and (self.tactic_timeout is None):
            self.logger.warning("Using Lean 4 without a hard timeout may hang indefinitely.")

        self.logger.info(f"Initializing Env for {self.repo}")


        try:
            # self._install_handlers()  # TODO

            # Optionally copy and `cd` into the repo.
            self.origin_dir = Path.cwd()
            if fixed_path is not None:
                raise NotImplementedError
                self.traced_repo_path = Path(fixed_path)
                self.repo_dir = fixed_path
                os.chdir(fixed_path)
                self.tmp_dir = None
            else:
                # Work in a temporary directory.
                self.tmp_dir = Path(mkdtemp(dir=TMP_DIR))
                # os.chdir(self.tmp_dir)
                self.logger.info(f"Using tmp dir: {self.tmp_dir}")
                self.traced_repo_path = get_traced_repo_path(self.repo)
                self.repo_dir = self.tmp_dir / self.repo.name
                shutil.copytree(
                    self.traced_repo_path,
                    self.repo_dir,
                    ignore=ignore_patterns("*.dep_paths", "*.ast.json", "*.trace.xml"),
                )
                # os.chdir(self.repo.name)

            # Copy the Repl code to the current directory (where the Lean repo resides).
            repl_filename, repl_project_name = get_repl_name(self.repo, self.use_tree_repl)
            repl_src = Path(__file__).with_name(repl_filename)
            dst_name = repl_project_name + ".lean"
            logged_copy(repl_src, self.repo_dir / dst_name)
            # Add Repl as dependency.
            # self.logger.info(os.getcwd())
            append_line(self.repo_dir / "lakefile.lean", f"lean_lib {repl_project_name}", prepend_newline=True, append_newline=True)
            if (self.repo_dir / "lakefile.olean").exists():
                (self.repo_dir / "lakefile.olean").unlink()
            if (self.repo_dir / ".lake/lakefile.olean").exists():
                (self.repo_dir / ".lake/lakefile.olean").unlink()
            # Build Repl.
            execute(f"lake build {repl_project_name}", capture_output=True, cwd=self.repo_dir)
            # os.chdir(self.origin_dir)

        except Exception:
            self.close()
            raise

    def open_proof(
        self, theorem: Theorem, additional_imports: List[str] = []
    ) -> TacticState | Response:
        # os.chdir(self.repo_dir)
        self.uses_tactics = True

        # assert theorem.repo.name == self.repo.name, (theorem.repo.name, self.repo.name)
        self.theorem = theorem
        self.file_path = theorem.file_path
        self.additional_imports = additional_imports
        self.is_successful = False
        self.has_timedout = False
        self.logger.info(f"Opening proof for {self.theorem.full_name}")
        init_state = self._open()
        assert isinstance(init_state, TacticState) or isinstance(init_state, Response)
        return init_state

    def _open(self) -> TacticState | Response:
        # Replace the human-written proof with a `repl` tactic.
        # try:
        #     self.traced_file = self._locate_traced_file(self.traced_repo_path)
        # except FileNotFoundError:
        #     raise DojoInitError(
        #         f"Cannot find the *.ast.json file for {self.file_path} in {self.traced_repo_path}."
        #     )

        self._modify_file()

        # Initialize the env process.
        self.logger.info(f"Opening {self.file_path}")
        assert re.fullmatch(r"\d+g", TACTIC_MEMORY_LIMIT)
        memory_limit = 1024 * int(TACTIC_MEMORY_LIMIT[:-1])
        cmd = f"lake env lean --threads={TACTIC_CPU_LIMIT} --memory={memory_limit} {self.file_path}"
        # self.proc = subprocess.Popen(
        #     shlex.split(cmd),
        #     stdin=subprocess.PIPE,
        #     stdout=subprocess.PIPE,
        #     stderr=subprocess.STDOUT,
        #     universal_newlines=True,
        #     encoding="utf-8",
        #     bufsize=1,
        #     cwd=self.repo_dir,
        # )
        self.proc = pexpect.spawn(
            cmd, timeout=self.env_timeout,
            maxread=1,
            encoding="utf-8",
            echo=False,
            cwd=self.repo_dir,
            use_poll=True,
        )
        return self._get_initial_state()

    def _save_crashed_file(self) -> None:
        dst_dir = self.dump_dir / "lean_dojo_crashes"
        dst_dir.mkdir(exist_ok=True, parents=True)
        logged_copy(self.repo_dir / self.file_path, dst_dir / self.file_path.name)

    def _get_initial_state(self) -> TacticState | Response:
        # if self.traced_file.has_prelude:
        #     raise DojoInitError(
        #         "Currently LeanDojo does not support interacting with proofs in prelude files."
        #     )

        try:
            res = json.loads(self._read_next_line()[0])
        except EOFError:
            self._save_crashed_file()
            raise DojoInitError("EOF (received empty line on init)")

        assert res["error"] is None

        if self.uses_tactics:
            if not self.use_tree_repl:
                assert res["tacticState"] != "no goals"
            if self.use_tree_repl:
                init_state = Response.from_dict(res)
            else:
                init_state: State = TacticState(
                    self._post_process(res["tacticState"]),
                    res["sid"],
                )
        else:
            raise RuntimeError

        self.start_time = time.monotonic()

        return init_state

    def close_file(self):
    # has to be called before moving to another Env, i.e. when closing a proofc
        self.logger.info(f"Closing file {self.file_path}")
        self.has_timedout = False
        self.is_successful = None
        # Close the lean process for this file.
        self._cleanup_proc()
        # Restore the file to its original contents.
        bak = self.repo_dir / (str(self.file_path) + ".bak")
        if os.path.exists(bak):
            logged_move(bak, self.repo_dir / self.file_path)
        # os.chdir(self.origin_dir)

    def _locate_traced_file(self, traced_repo_path: Path) -> TracedFile:
        json_path = to_json_path(traced_repo_path, self.file_path, self.repo)
        return TracedFile.from_traced_file(traced_repo_path, json_path, self.repo)

    # def _install_handlers(self) -> None:
    #     self.old_sigint = signal.signal(signal.SIGINT, self._exit_gracefully)
    #     self.old_sigterm = signal.signal(signal.SIGTERM, self._exit_gracefully)

    # def _uninstall_handlers(self) -> None:
    #     signal.signal(signal.SIGINT, self.old_sigint)
    #     signal.signal(signal.SIGTERM, self.old_sigterm)

    def _exit_gracefully(self, signum: Any, frame: Any) -> None:
        self.logger.info("Prover received SIGTERM or SIGINT, exiting gracefully.")
        sys.exit(-1)

    def _cleanup(self) -> None:
        try:
            self._cleanup_proc()
            # Restore the file to its original contents.
            bak = self.repo_dir / (str(self.file_path) + ".bak")
            if os.path.exists(bak):
                logged_move(bak, self.repo_dir / self.file_path)
        finally:
            self._cleanup_tmp_dir()
            # self._uninstall_handlers()
            # os.chdir(self.origin_dir)

    def _cleanup_proc(self) -> None:
        """Clean up the subprocess."""
        if self.proc:
            self.logger.info(f"Cleaning up the subprocess {self.proc.pid}.")
            kill_descendants(self.proc.pid)
            # _kill_descendants(psutil.Process(self.proc.pid))
            self.proc = None

    def _cleanup_tmp_dir(self) -> None:
        """Clean up the temporary directory."""
        self.logger.info(f"Cleaning up the temporary directory {self.tmp_dir}.")
        # os.chdir(self.origin_dir)
        if self.tmp_dir is not None and os.path.exists(self.tmp_dir):
            shutil.rmtree(self.tmp_dir)

    def close(self):
        self._cleanup()

    def _post_process(self, tactic_state: str) -> str:
        """Post-process the pretty-printed tactic state.

        Args:
            tactic_state (str): _description_

        Returns:
            str: _description_
        """
        m = re.match(r"\d+ goals\n", tactic_state)
        if m is not None:
            return tactic_state[m.end() :]
        else:
            return tactic_state

    def _get_imports(self) -> str:
        repl = "TreeRepl" if self.use_tree_repl else "Lean4Repl"
        imports = [repl] + self.additional_imports
        return "\n".join(f"import {_}" for _ in imports) + "\n\n"

    def _modify_file(self) -> None:
        self.logger.info(f"Modifying {self.file_path}")

        # Save the orignal file.
        logged_copy(self.repo_dir / self.file_path, self.repo_dir / (str(self.file_path) + ".bak"))

        # Write the modified code to the file.
        if self.uses_tactics:
            # Interaction through tactics.
            # modified_code = self._modify_proof()
            modified_code = self._modify_proof_str_based()
        else:
            raise RuntimeError
        
        with (self.repo_dir / self.file_path).open("wt") as oup:
            oup.write(modified_code)

    def _modify_proof_str_based(self) -> str:
        repl = "tree_repl" if self.use_tree_repl else "lean_dojo_repl"
        with (self.repo_dir / self.theorem.file_path).open() as f:
            content = f.read()
        name = self.theorem.full_name.split(".")[-1]
        # search for "theorem {full_name}"
        matches = re.findall(f"((theorem|lemma)\s+.*{name})\s", content)
        if len(matches) != 1:
            raise DojoInitError(
                f"String-based proof locating failed for {name} ({self.theorem.full_name}) in {self.theorem.file_path}"
            )
        thm_str = matches[0][0]
        pre, post = content.split(thm_str, maxsplit=1)
        idx = find_first_outside_parentheses(post, ":=")
        if idx < 0:
            raise DojoInitError(f"String-based proof locating could not find `:=` proof for {self.theorem.full_name} in {self.theorem.file_path}")
        stmt = post[:idx]
        assert post[idx:idx+2] == ":="
        rest = post[idx:].replace(":=", f":= by {repl}\n", 1)
        return (
            self._get_imports() +
            pre +
            "\nset_option maxHeartbeats 0 in\n" +
            thm_str +
            stmt +
            rest
        )

    def _modify_proof(self) -> str:
        # Modify the proof and set up the `repl` tactic.
        traced_theorem = self.traced_file.get_traced_theorem(self.theorem)
        if traced_theorem is None:
            raise DojoInitError(
                f"Failed to locate the theorem with `{self.theorem.full_name}` as its fully qualified name"
            )
        proof_start, proof_end = traced_theorem.locate_proof()
        lean_file = self.traced_file.lean_file
        proof = lean_file[proof_start:proof_end]
        code_import = self._get_imports()
        repl = "tree_repl" if self.use_tree_repl else "lean_dojo_repl"
        code_proof = f"by\n  {repl}\n  sorry\n"
        # add `:=` before proofs that used `|` pattern matching
        if proof.lstrip().startswith("|"):
            code_proof = " :=" + code_proof

        code_before_theorem = get_code_without_comments(
            lean_file,
            lean_file.start_pos,
            traced_theorem.start,
            self.traced_file.comments,
        )
        code_thereom = lean_file[traced_theorem.start : proof_start]
        modified_code = (
            code_import
            + code_before_theorem
            + "\nset_option maxHeartbeats 0 in\n"
            + code_thereom
            + code_proof
            + lean_file[proof_end:]
        )

        return str(modified_code)

    def run_tac(self, state: Union[TacticState, Goal], tactic: str, source: str = "") -> TacticResult:
        assert isinstance(tactic, str), f"Invalid tactic {tactic}"
        if isinstance(state, TacticState):
            return self.run_tac_leandojo(state, tactic)
        elif isinstance(state, Goal):
            return self.run_tac_treerepl(state, tactic, source)
        else:
            raise RuntimeError(
                f"Attempting to run a tactic on an invalid state {state}."
            )

    def run_tac_leandojo(self, state: TacticState, tactic: str) -> TacticResult:
        req = json.dumps({"sid": state.id, "cmd": tactic}, ensure_ascii=False)
        res = self._submit_request(req)

        if res["error"] is not None:
            if "kernel type check failed" in res["error"]:
                # TODO fix repl, only fail individual tactic
                raise DojoCrashError(res["error"])
            elif "proof contains `sorry`" in res["error"]:
                return ProofGivenUp()
            elif "try_for_time tactic failed, timeout" in res["error"]:
                return TimeoutError(res["error"].strip())
            else:
                return LeanError(res["error"].strip())
        elif res["tacticState"] == "no goals":
            self.is_successful = True
            return ProofFinished(res["sid"], res["message"])
        else:
            tactic_state = self._post_process(res["tacticState"])
            return TacticState(
                tactic_state,
                res["sid"],
                res["message"],
            )

    def run_tac_treerepl(self, subgoal: Goal, tactic: str, source: str) -> TacticResult:
        req = json.dumps(asdict(Request(gid=subgoal.gid, cmd=tactic)))
        res = self._submit_request(req)

        result = Response.from_dict(res)
        # self.logger.debug(f"{tactic} -- {source=} -- {result}")

        if result.error is not None:
            if "kernel type check failed" in res["error"]:
                # TODO fix repl, only fail individual tactic
                raise DojoCrashError(res["error"])
            elif "proof contains `sorry`" in result.error:
                return ProofGivenUp()
            elif "try_for_time tactic failed, timeout" in result.error:
                return TimeoutError(res["error"].strip())
            else:
                return LeanError(result.error.strip())
        elif result.rootState == RootState.PROVEN:
            self.is_successful = True

        return result

    def _submit_request(self, req: str) -> Dict[str, Any]:
        """Submit a request to Lean and get the response.

        Args:
            req (str): _description_

        Raises:
            DojoCrashError: _description_

        Returns:
            Dict[str, Any]: _description_
        """
        self._last_request = req

        self._check_alive()
        # self.logger.debug(req)
        self.proc.sendline(req)
        try:
            res, msg = self._read_next_line()
        except EOFError:
            self.logger.debug(f"EOF on request: {req}")
            self._save_crashed_file()
            raise DojoCrashError("Unexpected EOF (received empty line)")
        try:
            result: Dict[str, Any] = json.loads(res)
        except json.decoder.JSONDecodeError:
            raise DojoCrashError(f"Invalid JSON: {res}")

        result["message"] = msg
        return result

    def _check_alive(self) -> None:
        if self.proc.isalive():
            return
        exit_code = self.proc.exitstatus
        # exit_code = self.proc.poll()
        if exit_code is None:
            return
        elif exit_code == 137:
            raise DojoCrashError("OOM")
        else:
            raise DojoCrashError(f"Unknown exit code: {exit_code}")

    def _read_next_line(self) -> Tuple[str, str]:
        """Read the next line from `self.proc`.

        Raises:
            EOFError: _description_
            DojoCrashError: _description_
            DojoInitError: _description_

        Returns:
            str: _description_
        """
        _REPL_PROMPT = "REPL>"
        msg: List[str] = []
        while True:
            try:
                index = self.proc.expect(["\n", f"{_REPL_PROMPT}.*?\n"], timeout=self.tactic_timeout)
                if index == 0:
                    if self.proc.before == "":
                        raise EOFError
                    else:
                        msg.append(self.proc.before.strip())
                        continue
                self._check_alive()
                res = self.proc.match.string[len(_REPL_PROMPT) :].strip()
                return res, "\n".join(msg) + self.proc.before
            except pexpect.EOF:
                raise EOFError
            except pexpect.TIMEOUT:
                self.logger.debug(f"Tactic timed out")
                self.has_timedout = True
                raise DojoHardTimeoutError()

    # def _read_next_line(self) -> Tuple[str, str]:
    #     """Read the next line from `self.proc`.

    #     Raises:
    #         EOFError: _description_
    #         DojoCrashError: _description_
    #         DojoInitError: _description_

    #     Returns:
    #         str: _description_
    #     """
    #     if self.proc.stdout is None:
    #         raise RuntimeError("self.proc.stdout is not initialized")
    #     msg: List[str] = []
    #     while True:
    #         line_orig = self.proc.stdout.readline()
    #         line = line_orig.strip()
    #         if line == "":
    #             self.logger.debug(f"EOF error on read_next_line, received whitespace only: {repr(line_orig)}")
    #             output = self.proc.stdout.read()
    #             self.logger.debug(f"Remaining output in the buffer:\n{repr(output)}")
    #             raise EOFError
    #         if line.startswith(_REPL_PROMPT):
    #             self._check_alive()
    #             return line[len(_REPL_PROMPT) :].strip(), "\n".join(msg)
    #         elif "error: " in line or "Error:" in line:
    #             if (
    #                 "error: deep recursion was detected" in line
    #                 or "error: [fatal] not_a_theorem" in line
    #                 or "kernel type check failed" in line
    #             ):
    #                 self._save_crashed_file()
    #                 raise DojoCrashError(line)
    #             elif "error: unknown package" in line:
    #                 self._save_crashed_file()
    #                 raise DojoInitError(line)
    #         else:
    #             msg.append(line)


def kill_descendants(pid: int) -> None:
    try:
        _kill_descendants(psutil.Process(pid))
    except psutil.NoSuchProcess:
        pass


def _kill_descendants(proc: psutil.Process) -> None:
    for child in proc.children():
        _kill_descendants(child)
    try:
        proc.kill()
    except psutil.NoSuchProcess:
        pass