# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

"""This module define classes for repos, files, and theorems in Lean. 
Objects of these classes contain only surface information, without extracting any trace.
"""

import base64
import re
import os
import json
import toml
import time
import urllib
import webbrowser
from pathlib import Path
from logging import getLogger
from functools import cache
from github import Github, Auth
from dataclasses import dataclass, field
from github.Repository import Repository
from typing import List, Dict, Any, Generator, Union, Optional, Tuple

from xlean.interaction.utils import (
    execute,
    read_url,
    to_json_path,
    url_exists,
    get_repo_info,
    working_directory,
)
from xlean.interaction.constants import LEAN4_URL, CACHE_DIR

logger = getLogger()


GITHUB_ACCESS_TOKEN = os.getenv("GITHUB_ACCESS_TOKEN", None)
"""GiHub personal access token is optional. 
If provided, it can increase the rate limit for GitHub API calls.
"""

if GITHUB_ACCESS_TOKEN:
    logger.debug("Using GitHub personal access token for authentication")
    GITHUB = Github(auth=Auth.Token(GITHUB_ACCESS_TOKEN))
    # GITHUB.get_user().login
else:
    logger.debug(
        "Using GitHub without authentication. Don't be surprised if you hit the API rate limit."
    )
    GITHUB = Github()


@cache
def lean4_repo():
    """The GitHub Repo for Lean 4 itself."""
    return GITHUB.get_repo("leanprover/lean4")


@cache
def lean4_nightly_repo():
    """The GitHub Repo for Lean 4 nightly releases."""
    return GITHUB.get_repo("leanprover/lean4-nightly")


_URL_REGEX = re.compile(r"(?P<url>.*?)/*")


def normalize_url(url: str) -> str:
    return _URL_REGEX.fullmatch(url)["url"]  # Remove trailing `/`.


@cache
def url_to_repo(url: str, num_retries: int = 2) -> Repository:
    url = normalize_url(url)
    backoff = 1

    while True:
        try:
            return GITHUB.get_repo("/".join(url.split("/")[-2:]))
        except Exception as ex:
            if num_retries <= 0:
                raise ex
            num_retries -= 1
            logger.debug(f'url_to_repo("{url}") failed. Retrying...')
            time.sleep(backoff)
            backoff *= 2


@cache
def get_latest_commit(url: str) -> str:
    """Get the hash of the latest commit of the Git repo at ``url``."""
    repo = url_to_repo(url)
    return repo.get_branch(repo.default_branch).commit.sha


def cleanse_string(s: Union[str, Path]) -> str:
    """Replace : and / with _ in a string."""
    return str(s).replace("/", "_").replace(":", "_")


@cache
def _to_commit_hash(repo: Repository, label: str) -> str:
    """Convert a tag or branch to a commit hash."""
    logger.debug(f"Querying the commit hash for {repo.name} {label}")

    for branch in repo.get_branches():
        if branch.name == label:
            return branch.commit.sha

    for tag in repo.get_tags():
        if tag.name == label:
            return tag.commit.sha

    raise ValueError(f"Invalid tag or branch: `{label}` for {repo}")


@dataclass(eq=True, unsafe_hash=True)
class Pos:
    """Position in source files.

    We use 1-index to keep it consistent with code editors such as Visual Studio Code.
    """

    line_nb: int
    """Line number
    """

    column_nb: int
    """Column number
    """

    @classmethod
    def from_str(cls, s: str) -> "Pos":
        """Construct a :class:`Pos` object from its string representation, e.g., :code:`"(323, 1109)"`."""
        assert s.startswith("(") and s.endswith(
            ")"
        ), f"Invalid string representation of a position: {s}"
        line, column = s[1:-1].split(",")
        line_nb = int(line)
        column_nb = int(column)
        return cls(line_nb, column_nb)

    def __iter__(self) -> Generator[int, None, None]:
        yield self.line_nb
        yield self.column_nb

    def __repr__(self) -> str:
        return repr(tuple(self))

    def __lt__(self, other):
        return self.line_nb < other.line_nb or (
            self.line_nb == other.line_nb and self.column_nb < other.column_nb
        )

    def __le__(self, other):
        return self < other or self == other


@dataclass(frozen=True)
class LeanFile:
    """A Lean source file (:file:`*.lean`)."""

    root_dir: Path = field(repr=False)
    """Root directory of the traced repo this :class:`LeanFile` object belongs to.

    ``root_dir`` must be an absolute path, e.g., :file:`/home/kaiyu/traced_lean-example/lean-example`
    """

    path: Path
    """Relative path w.r.t. ``root_dir``
    
    E.g., :file:`lean-example/src/example.lean`
    """

    code: List[str] = field(init=False, repr=False)
    """Raw source code as a list of lines."""

    endwith_newline: bool = field(init=False, repr=False)
    """Whether the last line ends with a newline."""

    num_bytes: List[int] = field(init=False, repr=False)
    """The number of UTF-8 bytes of each line, including newlines.
    """

    def __post_init__(self) -> None:
        assert (
            self.root_dir.is_absolute()
        ), f"Root directory must be an absolute path: {self.root_dir}"
        assert self.path.suffix == ".lean", f"File extension must be .lean: {self.path}"
        assert not self.path.is_absolute(), f"Path must be a relative path: {self.path}"

        code = []
        endwith_newline = None
        num_bytes = []

        for line in self.abs_path.open("rb"):
            if b"\r\n" in line:
                raise RuntimeError(
                    f"{self.abs_path} contains Windows-style line endings. This is discouraged (see https://github.com/leanprover-community/mathlib4/pull/6506)."
                )
            if line.endswith(b"\n"):
                endwith_newline = True
                line = line[:-1]
            else:
                endwith_newline = False
            code.append(line.decode("utf-8"))
            num_bytes.append(len(line) + 1)

        object.__setattr__(self, "code", code)
        object.__setattr__(self, "endwith_newline", endwith_newline)
        object.__setattr__(self, "num_bytes", num_bytes)

    @property
    def abs_path(self) -> Path:
        """Absolute path of a :class:`LeanFile` object.

        E.g., :file:`/home/kaiyu/traced_lean-example/lean-example/src/example.lean`
        """
        return self.root_dir / self.path

    @property
    def num_lines(self) -> int:
        """Number of lines in a source file."""
        return len(self.code)

    def num_columns(self, line_nb: int) -> int:
        """Number of columns in a source file."""
        return len(self.get_line(line_nb))

    @property
    def start_pos(self) -> Pos:
        """Return the start position of a source file.

        Returns:
            Pos: A :class:`Pos` object representing the start of this file.
        """
        return Pos(1, 1)

    @property
    def end_pos(self) -> Pos:
        """Return the end position of a source file.

        Args:
            zero_indexed (bool, optional): Whether to use 0-index instead of 1-index. Defaults to False.

        Returns:
            Pos: A :class:`Pos` object representing the end of this file.
        """
        # Line and column numbers are 1-indexed by default.
        line_nb = self.num_lines
        column_nb = 1 + len(self.code[-1])
        return Pos(line_nb, column_nb)

    def convert_pos(self, byte_idx: int) -> Pos:
        """Convert a byte index (:code:`String.Pos` in Lean 4) to a :class:`Pos` object."""
        n = 0
        for i, num_bytes in enumerate(self.num_bytes, start=1):
            n += num_bytes
            if n > byte_idx:
                line_byte_idx = byte_idx - (n - num_bytes)
                if line_byte_idx == 0:
                    return Pos(i, 1)

                line = self.get_line(i)
                m = 0

                for j, c in enumerate(line, start=1):
                    m += len(c.encode("utf-8"))
                    if m >= line_byte_idx:
                        return Pos(i, j + 1)

        raise ValueError(f"Invalid byte index {byte_idx} in {self.path}.")

    def offset(self, pos: Pos, delta: int) -> Pos:
        """Off set a position by a given number."""
        line_nb, column_nb = pos
        num_columns = len(self.get_line(line_nb)) - column_nb + 1
        if delta <= num_columns:
            return Pos(line_nb, column_nb + delta)
        delta_left = delta - num_columns - 1

        for i in range(line_nb, self.num_lines):
            line = self.code[i]
            l = len(line)
            if delta_left <= l:
                return Pos(i + 1, delta_left + 1)
            delta_left -= l + 1

        if delta_left == 0 and self.endwith_newline:
            return Pos(self.num_lines + 1, 1)

        raise ValueError(f"Invalid offset {delta} in {self.path}: {pos}.")

    def get_line(self, line_nb: int) -> str:
        """Return a given line of the source file.

        Args:
            line_nb (int): Line number (1-indexed).
        """
        return self.code[line_nb - 1]

    def __getitem__(self, key) -> str:
        """Return a code segment given its start/end positions.

        This enables ``lean_file[start:end]``.

        Args:
            key (slice): A slice of two :class:`Pos` objects for the start/end of the code segment.
        """
        assert isinstance(key, slice) and key.step is None
        if key.start is None:
            start_line = start_column = 1
        else:
            start_line, start_column = key.start
        if key.stop is None:
            end_line = self.num_lines
            end_column = 1 + len(self.get_line(end_line))
        else:
            end_line, end_column = key.stop
        if start_line == end_line:
            assert start_column <= end_column
            return self.get_line(start_line)[start_column - 1 : end_column - 1]
        else:
            assert start_line < end_line
            code_slice = [self.code[start_line - 1][start_column - 1 :]]
            for line_nb in range(start_line + 1, end_line):
                code_slice.append(self.get_line(line_nb))
            code_slice.append(self.get_line(end_line)[: end_column - 1])
            return "\n".join(code_slice)


_COMMIT_REGEX = re.compile(r"[0-9a-z]+")
_LEAN4_VERSION_REGEX = re.compile(r"leanprover/lean4:(?P<version>.+?)")

URL = TAG = COMMIT = VERSION = str


def get_lean4_version_from_config(toolchain: str) -> VERSION:
    """Return the required Lean version given a ``lean-toolchain`` config."""
    m = _LEAN4_VERSION_REGEX.fullmatch(toolchain.strip())
    assert m is not None, "Invalid config."
    return m["version"]


def get_lean4_commit_from_config(config_dict: Dict[str, Any]) -> COMMIT:
    """Return the required Lean commit given a ``lean-toolchain`` config."""
    version = get_lean4_version_from_config(config_dict["content"].strip())

    if version == "nightly":
        latest_tag = lean4_nightly_repo().get_tags()[0]
        return latest_tag.commit.sha
    elif version.startswith("nightly"):
        return _to_commit_hash(lean4_nightly_repo(), version)
    else:
        return _to_commit_hash(lean4_repo(), version)


GITHUB_CACHE = CACHE_DIR / "github.json"


@dataclass(frozen=True)
class RepoInfoCache:
    """To minize the number of network requests, we cache and re-use the info
    of all repos, assuming it does not change during the execution of LeanDojo."""

    tag2commit: Dict[Tuple[URL, TAG], COMMIT] = field(default_factory=dict)
    lean_version: Dict[Tuple[URL, COMMIT], str] = field(default_factory=dict)
    lean_version2commit: Dict[VERSION, COMMIT] = field(default_factory=dict)

    @staticmethod
    def from_file() -> "RepoInfoCache":
        if GITHUB_CACHE.exists():
            with GITHUB_CACHE.open() as f:
                d = json.loads(f.read())
                d["tag2commit"] = {tuple(pair[0]): pair[1] for pair in d["tag2commit"]}
                d["lean_version"] = {
                    tuple(pair[0]): pair[1] for pair in d["lean_version"]
                }
                return RepoInfoCache(**d)
        else:
            return RepoInfoCache()

    def save(self):
        with GITHUB_CACHE.open("w") as f:
            d = {
                "tag2commit": list(self.tag2commit.items()),
                "lean_version": list(self.lean_version.items()),
                "lean_version2commit": self.lean_version2commit,
            }
            f.write(json.dumps(d))
        logger.debug(f"Saved info_cache to {GITHUB_CACHE}")


info_cache = RepoInfoCache.from_file()


_GIT_REQUIREMENT_REGEX = re.compile(
    r"require\s+(?P<name>\S+)\s+from\s+git\s+\"(?P<url>.+?)\"(\s+@\s+\"(?P<rev>\S+)\")?"
)


def is_supported_version(v) -> bool:
    """Check if ``v`` is at least `v4.3.0-rc2`."""
    if not v.startswith("v"):
        return False
    v = v[1:]
    major, minor, patch = [int(_) for _ in v.split("-")[0].split(".")]
    if major < 4 or (major == 4 and minor < 3):
        return False
    if (
        major > 4
        or (major == 4 and minor > 3)
        or (major == 4 and minor == 3 and patch > 0)
    ):
        return True
    assert major == 4 and minor == 3 and patch == 0
    if "4.3.0-rc" in v:
        rc = int(v.split("-")[1][2:])
        return rc >= 2
    else:
        return True


@dataclass(frozen=True)
class RepoData:
    url: str
    commit: str


@dataclass(frozen=True)
class LeanGitRepo:
    """Git repo of a Lean project."""

    url: str
    """The repo's Github URL.

    Note that we only support Github as of now.
    """

    commit: str
    """The repo's commit hash.
    
    You can also use tags such as ``v3.5.0``. They will be converted to commit hashes.
    """

    repo: Repository = field(init=False, repr=False)
    """A :class:`github.Repository` object.
    """

    lean_version: str = field(init=False, repr=False)
    """Required Lean version.
    """

    local_path: str | None = None
    """Use instead of url/commit to designate purely local projects."""

    def __post_init__(self) -> None:
        if self.local_path is not None:
            # assert self.url == ""
            # assert self.commit == ""
            object.__setattr__(self, "repo", None)
            object.__setattr__(self, "lean_version", None)
            return

        if "github.com" not in self.url:
            raise ValueError(f"{self.url} is not a Github URL")
        if not self.url.startswith("https://"):
            raise ValueError(f"{self.url} is not a valid URL")
        object.__setattr__(self, "url", normalize_url(self.url))
        object.__setattr__(self, "repo", url_to_repo(self.url))

        # Convert tags or branches to commit hashes
        if not (len(self.commit) == 40 and _COMMIT_REGEX.fullmatch(self.commit)):
            if (self.url, self.commit) in info_cache.tag2commit:
                commit = info_cache.tag2commit[(self.url, self.commit)]
            else:
                commit = _to_commit_hash(self.repo, self.commit)
                assert _COMMIT_REGEX.fullmatch(commit), f"Invalid commit hash: {commit}"
                info_cache.tag2commit[(self.url, self.commit)] = commit
            object.__setattr__(self, "commit", commit)

        # Determine the required Lean version.
        if (self.url, self.commit) in info_cache.lean_version:
            lean_commit = info_cache.lean_version[(self.url, self.commit)]
        elif self.is_lean4:
            lean_commit = self.commit
        else:
            config = self.get_config("lean-toolchain")
            version = get_lean4_version_from_config(config["content"])
            if version in info_cache.lean_version2commit:
                lean_commit = info_cache.lean_version2commit[version]
            else:
                lean_commit = get_lean4_commit_from_config(config)
                info_cache.lean_version2commit[version] = lean_commit

            if not is_supported_version(version):
                logger.warning(
                    f"{self} relies on an unsupported Lean version: {lean_commit}"
                )
        info_cache.lean_version[(self.url, self.commit)] = lean_commit
        object.__setattr__(self, "lean_version", lean_commit)

    def to_dict(self) -> Dict[str, str]:
        return {
            "url": self.url,
            "commit": self.commit,
            # "lean_version": self.lean_version,
        }

    def to_repo_data(self) -> RepoData:
        return RepoData(**self.to_dict())

    @classmethod
    def from_path(cls, path: Path) -> "LeanGitRepo":
        """Construct a :class:`LeanGitRepo` object from the path to a local Git repo."""
        url, commit = get_repo_info(path)
        return cls(url, commit)

    @property
    def name(self) -> str:
        if self.local_path is not None:
            return Path(self.local_path).name
        else:
            return self.repo.name

    @property
    def is_lean4(self) -> bool:
        return self.url == LEAN4_URL

    @property
    def commit_url(self) -> str:
        return os.path.join(self.url, f"tree/{self.commit}")

    def show(self) -> None:
        """Show the repo in the default browser."""
        webbrowser.open(self.commit_url)

    def exists(self) -> bool:
        return url_exists(self.commit_url)

    @property
    def ssh(self) -> str:
        ssh = self.url.replace("https://github.com/", "git@github.com:")
        if not ssh.endswith(".git"):
            ssh = ssh + ".git"
        return ssh

    def clone_and_checkout(self) -> None:
        """Clone the repo to the current working directory and checkout a specific commit."""
        logger.debug(f"Cloning {self}")
        execute(f"git clone -n --recursive {self.ssh}", capture_output=True)
        with working_directory(self.name):
            execute(
                f"git checkout {self.commit} && git submodule update --recursive",
                capture_output=True,
            )

    def get_dependencies(
        self, path: Union[str, Path, None] = None
    ) -> Dict[str, "LeanGitRepo"]:
        """Return the dependencies required by the target repo.

        Args:
            path (Union[str, Path, None], optional): Root directory of the repo if it is on the disk.

        Returns:
            Dict[str, :class:`LeanGitRepo`]: A dictionary mapping the name of each
            dependency to its :class:`LeanGitRepo` object.
        """
        logger.debug(f"Querying the dependencies of {self}")

        toolchain = (
            self.get_config("lean-toolchain")
            if path is None
            else {"content": (Path(path) / "lean-toolchain").open().read()}
        )
        commit = get_lean4_commit_from_config(toolchain)
        deps = {"lean4": LeanGitRepo(LEAN4_URL, commit)}

        try:
            lake_manifest = (
                self.get_config("lake-manifest.json", num_retries=0)
                if path is None
                else json.load((Path(path) / "lake-manifest.json").open())
            )
            for pkg in lake_manifest["packages"]:
                deps[pkg["name"]] = LeanGitRepo(pkg["url"], pkg["rev"])
        except Exception:
            lakefile = (
                self.get_config("lakefile.lean")
                if path is None
                else {"content": (Path(path) / "lakefile.lean").open().read()}
            )
            for name, repo in self._parse_lakefile_dependencies(lakefile["content"]):
                if name not in deps:
                    deps[name] = repo
                for dd_name, dd_repo in repo.get_dependencies().items():
                    deps[dd_name] = dd_repo

        return deps

    def _parse_lakefile_dependencies(
        self, lakefile: str
    ) -> List[Tuple[str, "LeanGitRepo"]]:
        _LOCAL_REQUIREMENT_REGEX = r"require \S+ from \""
        if re.search(_LOCAL_REQUIREMENT_REGEX, lakefile):
            raise ValueError("Local dependencies are not supported.")

        deps = []

        for m in _GIT_REQUIREMENT_REGEX.finditer(lakefile):
            url = m["url"]
            if url.endswith(".git"):
                url = url[:-4]
            if url.startswith("git@"):
                url = "https://" + url[4:].replace(":", "/")

            rev = m["rev"]
            if rev is None:
                commit = get_latest_commit(url)
            elif len(rev) == 40 and _COMMIT_REGEX.fullmatch(rev):
                commit = rev
            else:
                try:
                    commit = _to_commit_hash(url_to_repo(url), rev)
                except ValueError:
                    commit = get_latest_commit(url)
                assert _COMMIT_REGEX.fullmatch(commit)

            deps.append((m["name"], LeanGitRepo(url, commit)))

        return deps

    def get_license(self) -> Optional[str]:
        """Return the content of the ``LICENSE`` file."""
        assert "github.com" in self.url, f"Unsupported URL: {self.url}"
        url = self.url.replace("github.com", "raw.githubusercontent.com")
        license_url = f"{url}/{self.commit}/LICENSE"
        try:
            return read_url(license_url)
        except urllib.error.HTTPError:
            return None

    def _get_config_url(self, filename: str) -> str:
        assert "github.com" in self.url, f"Unsupported URL: {self.url}"
        url = self.url.replace("github.com", "raw.githubusercontent.com")
        return f"{url}/{self.commit}/{filename}"

    def get_config(self, filename: str, num_retries: int = 2) -> Dict[str, Any]:
        """Return the repo's files."""
        # config_url = self._get_config_url(filename)
        # content = read_url(config_url, num_retries)
        content = base64.b64decode(self.repo.get_contents(path=filename, ref=self.commit).content).decode("utf8")
        if filename.endswith(".toml"):
            return toml.loads(content)
        elif filename.endswith(".json"):
            return json.loads(content)
        else:
            return {"content": content}

    @property
    def traced_repo_path(self) -> str:
        from xlean.interaction.trace import (
            get_traced_repo_path,
        )  # circular import

        return get_traced_repo_path(self)

    def get_traced_theorem(self, theorem: "Theorem"):
        """Slow because TracedFile is built each time."""
        # circular imports
        from xlean.interaction.traced_data import TracedFile
        from xlean.interaction.utils import to_json_path

        json_path = to_json_path(self.traced_repo_path, Path(theorem.file_path), self)
        traced_file = TracedFile.from_traced_file(
            self.traced_repo_path, json_path, self
        )
        return traced_file.get_traced_theorem(theorem)


@dataclass(frozen=True)
class TheoremData:
    repo: RepoData
    file_path: str
    full_name: str
    position: Pos | None = None
    statement: str | None = None

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "TheoremData":
        if "lean_version" in d["repo"]:
            del d["repo"]["lean_version"]
        d["repo"] = RepoData(**d["repo"])
        return TheoremData(**d)


def _remove_after_last(s: str, sub: str) -> str:
    last = s.rfind(sub)
    return s if last == -1 else s[:last]


@dataclass(frozen=True)
class Theorem:
    """Theorem in Lean.

    Theorems are named constants of type :code:`Prop`. They are typically defined
    using the keywords :code:`theorem` or :code:`lemma`, but it's possible to use other
    keywords such as :code:`def` or :code:`instance`
    """

    repo: LeanGitRepo
    """Lean repo the theorem comes from.
    """

    file_path: Path
    """Lean source file the theorem comes from.
    """

    full_name: str
    """Fully qualified name of the theorem.
    """

    def __post_init__(self) -> None:
        if isinstance(self.file_path, str):
            object.__setattr__(self, "file_path", Path(self.file_path))
        assert (
            self.file_path.suffix == ".lean"
        ), f"File extension must be .lean: {self.file_path}"

    @property
    def uid(self) -> str:
        """Unique identifier of the theorem."""
        return f"{cleanse_string(self.repo.url)}@{cleanse_string(self.repo.commit)}:{cleanse_string(self.file_path.__str__())}:{cleanse_string(self.full_name)}"

    @property
    def uhash(self) -> str:
        """Unique hash of the theorem."""
        return str(hash(self.uid)).replace("-", "0")

    @cache
    def get_statement(self, start: Pos) -> str:
        from xlean.interaction.trace import get_traced_repo_path
        from xlean.interaction.traced_data import TracedFile

        traced_repo_path = get_traced_repo_path(self.repo)
        json_path = to_json_path(traced_repo_path, self.file_path, self.repo)
        traced_file = TracedFile.from_traced_file(traced_repo_path, json_path, self.repo)
        traced_theorem = traced_file.get_traced_theorem(self)
        proof_start, _ = traced_theorem.locate_proof()
        lean_file = traced_file.lean_file
        stmt = lean_file[start:proof_start]
        return _remove_after_last(stmt, ":=").strip()
        # Proofs can also start with `|` pattern matching.
        # `locate_proof`` should find those too and cut them, but maybe we have trailing `|` at the end of the statement.
        # TODO: check

    def to_dict(self) -> Dict[str, str]:
        return {
            "repo": self.repo.to_dict(),
            "file_path": str(self.file_path),
            "full_name": self.full_name,
        }

    def to_theorem_data(self, position: Pos | None = None) -> TheoremData:
        return TheoremData(
            repo=self.repo.to_repo_data(),
            file_path=str(self.file_path),
            full_name=self.full_name,
            position=position,
            statement=self.get_statement(position) if position else None,
        )