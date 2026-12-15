"""Workspace sandbox guards, safe subprocess runner, and snapshot diff tracker."""

from __future__ import annotations

import difflib
import fnmatch
import os
import re
import signal
import subprocess
from typing import Dict, List, Optional, Tuple


class GuardError(Exception):
    """Raised when an operation violates workspace, scope, or command policy."""


_DEFAULT_BLOCKED_CMD_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("recursive root/home/wildcard delete", re.compile(r"(?:^|[;&|]\s*)rm\s+-[a-zA-Z]*[rR][a-zA-Z]*[fF]?[a-zA-Z]*\s+(?:/\s*$|/\*|\.\.(?:/|\\|$)|~(?:/|$)|\*)", re.IGNORECASE)),
    ("recursive root delete (flags after)", re.compile(r"(?:^|[;&|]\s*)rm\s+-[a-zA-Z]*[fF][a-zA-Z]*[rR][a-zA-Z]*\s+(?:/\s*$|/\*|\.\.(?:/|\\|$)|~(?:/|$)|\*)", re.IGNORECASE)),
    ("windows recursive drive delete", re.compile(r"\b(?:rmdir|rd)\s+.*?/s\b.*?(?:[a-zA-Z]:\\|\*)", re.IGNORECASE)),
    ("git push", re.compile(r"(?:^|[;&|]\s*)git\s+push\b", re.IGNORECASE)),
    ("git reset --hard", re.compile(r"(?:^|[;&|]\s*)git\s+reset\s+--hard\b", re.IGNORECASE)),
    ("git clean -f", re.compile(r"(?:^|[;&|]\s*)git\s+clean\b[^\n]*\s-[a-zA-Z]*f", re.IGNORECASE)),
    ("disk format mkfs", re.compile(r"\bmkfs(?:\.[a-z0-9]+)?\b", re.IGNORECASE)),
    ("raw disk dd", re.compile(r"\bdd\s+if=", re.IGNORECASE)),
    ("system power control", re.compile(r"(?:^|[;&|]\s*)(?:shutdown|reboot|poweroff)\b", re.IGNORECASE)),
    ("windows drive format", re.compile(r"(?:^|[;&|]\s*)format\s+[a-zA-Z]:", re.IGNORECASE)),
]


def _to_posix(path_str: str) -> str:
    return path_str.replace("\\", "/")


def _normalize_pattern(pattern: str) -> str:
    norm = _to_posix(pattern.strip())
    while norm.startswith("./"):
        norm = norm[2:]
    return norm


def _match_target_pattern(rel_posix: str, pattern: str) -> bool:
    norm = _normalize_pattern(pattern)
    if not norm:
        return False
    if norm.endswith("/"):
        prefix = norm.rstrip("/")
        return rel_posix == prefix or rel_posix.startswith(prefix + "/")
    if "**" in norm:
        # Convert glob with ** to a simple regex for Python 3.8 compatibility
        regex_parts: List[str] = ["^"]
        i = 0
        n = len(norm)
        while i < n:
            if norm[i : i + 3] == "**/":
                regex_parts.append("(?:.*/)?")
                i += 3
            elif norm[i : i + 2] == "**":
                regex_parts.append(".*")
                i += 2
            elif norm[i] == "*":
                regex_parts.append("[^/]*")
                i += 1
            elif norm[i] == "?":
                regex_parts.append("[^/]")
                i += 1
            else:
                regex_parts.append(re.escape(norm[i]))
                i += 1
        regex_parts.append("$")
        if re.match("".join(regex_parts), rel_posix):
            return True
    if fnmatch.fnmatch(rel_posix, norm):
        return True
    if rel_posix == norm:
        return True
    return False


class WorkspaceGuard:
    """Enforces workspace root containment, target_files write scope, and command safety."""

    def __init__(
        self,
        cwd: str,
        target_files: Optional[List[str]] = None,
        sandbox: str = "workspace-write",
        extra_blocked_patterns: Optional[List[str]] = None,
    ) -> None:
        if not cwd or not os.path.isdir(cwd):
            raise GuardError("Workspace directory does not exist: %s" % cwd)
        if sandbox not in ("workspace-write", "read-only"):
            raise GuardError("Invalid sandbox mode %r; expected 'workspace-write' or 'read-only'." % sandbox)

        self.root = os.path.realpath(os.path.abspath(cwd))
        self.sandbox = sandbox
        self.target_files = [p.strip() for p in (target_files or []) if isinstance(p, str) and p.strip()]
        self._extra_patterns: List[Tuple[str, re.Pattern]] = []
        for raw in extra_blocked_patterns or []:
            try:
                self._extra_patterns.append(("custom rule (%s)" % raw, re.compile(raw, re.IGNORECASE)))
            except re.error:
                pass

    def resolve_path(self, path_str: str) -> Tuple[str, str]:
        if not path_str or not isinstance(path_str, str):
            raise GuardError("Path must be a non-empty string.")
        candidate = path_str.strip()
        if os.path.isabs(candidate):
            joined = candidate
        else:
            joined = os.path.join(self.root, candidate)
        real = os.path.realpath(joined)
        try:
            common = os.path.commonpath([self.root, real])
        except ValueError as exc:
            raise GuardError("Path escapes workspace root: %s" % path_str) from exc
        if common != self.root:
            raise GuardError("Path escapes workspace root: %s" % path_str)

        rel = os.path.relpath(real, self.root)
        rel_posix = _to_posix(rel)
        if rel_posix == ".":
            rel_posix = ""
        return real, rel_posix

    def check_read(self, path_str: str) -> Tuple[str, str]:
        return self.resolve_path(path_str)

    def check_write(self, path_str: str) -> Tuple[str, str]:
        if self.sandbox == "read-only":
            raise GuardError("Write denied: worker is running in read-only sandbox mode.")
        real, rel_posix = self.resolve_path(path_str)
        if not rel_posix:
            raise GuardError("Cannot write to workspace root directory itself.")
        parts = [p for p in rel_posix.split("/") if p]
        if parts and parts[0] == ".git":
            raise GuardError("Write denied: modifying '.git/' internals is forbidden (%s)." % rel_posix)

        if self.target_files:
            if not any(_match_target_pattern(rel_posix, pat) for pat in self.target_files):
                raise GuardError(
                    "Write denied: '%s' is outside allowed target_files %s. "
                    "Stop and call finish(status='blocked', blocker=...) to request wider target_files."
                    % (rel_posix, self.target_files)
                )
        return real, rel_posix

    def check_command(self, command: str) -> None:
        if self.sandbox == "read-only":
            raise GuardError("Command execution denied: worker is running in read-only sandbox mode.")
        if not command or not isinstance(command, str) or not command.strip():
            raise GuardError("Command must be a non-empty string.")

        for label, pattern in _DEFAULT_BLOCKED_CMD_PATTERNS + self._extra_patterns:
            if pattern.search(command):
                raise GuardError("Command blocked by safety guard (%s): %s" % (label, command))


def _kill_process_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            )
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    else:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except Exception:
            try:
                proc.terminate()
            except Exception:
                pass
        try:
            proc.wait(timeout=2)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass


def run_subprocess_with_timeout(
    command: str,
    cwd: str,
    timeout_sec: float,
) -> Tuple[int, str, bool]:
    """Run shell command in cwd with process-tree timeout cleanup."""
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("GIT_TERMINAL_PROMPT", "0")

    popen_kwargs: Dict[str, object] = {
        "shell": True,
        "cwd": cwd,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "env": env,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
    else:
        popen_kwargs["start_new_session"] = True

    proc = subprocess.Popen(command, **popen_kwargs)  # type: ignore[arg-type]
    timed_out = False
    try:
        raw_out, _ = proc.communicate(timeout=timeout_sec)
        exit_code = proc.returncode if proc.returncode is not None else -1
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_process_tree(proc)
        try:
            raw_out, _ = proc.communicate(timeout=3)
        except Exception:
            raw_out = b""
        exit_code = -1

    text = raw_out.decode("utf-8", errors="replace") if raw_out else ""
    if timed_out:
        suffix = "\n[Timed out after %.1fs and terminated process tree]" % timeout_sec
        text = (text + suffix).strip()
    return exit_code, text, timed_out


class FileSnapshotTracker:
    """Tracks pre-worker file contents to produce isolated diffs even on dirty repos."""

    def __init__(self) -> None:
        self._originals: Dict[str, Optional[bytes]] = {}
        self._abs_paths: Dict[str, str] = {}

    def record_before_write(self, rel_posix: str, abs_path: str) -> None:
        if rel_posix in self._originals:
            return
        self._abs_paths[rel_posix] = abs_path
        if os.path.exists(abs_path) and os.path.isfile(abs_path):
            with open(abs_path, "rb") as fh:
                self._originals[rel_posix] = fh.read()
        else:
            self._originals[rel_posix] = None

    @staticmethod
    def capture_git_status(cwd: str) -> Optional[Dict[str, str]]:
        try:
            proc = subprocess.run(
                ["git", "status", "--porcelain", "-uall"],
                cwd=cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=5,
                check=False,
            )
        except Exception:
            return None
        if proc.returncode != 0:
            return None
        status_map: Dict[str, str] = {}
        out = proc.stdout.decode("utf-8", errors="replace")
        for line in out.splitlines():
            if len(line) < 4:
                continue
            code = line[:2]
            path_part = line[3:].strip()
            if " -> " in path_part:
                path_part = path_part.split(" -> ", 1)[1].strip()
            path_part = path_part.strip('"')
            status_map[_to_posix(path_part)] = code
        return status_map

    @staticmethod
    def _is_binary(data: Optional[bytes]) -> bool:
        if not data:
            return False
        return b"\x00" in data[:8192]

    def build_diff_report(
        self,
        cwd: str,
        max_diff_chars: int,
        before_git: Optional[Dict[str, str]] = None,
    ) -> Tuple[List[str], List[str], str]:
        changed_files: List[str] = []
        diff_chunks: List[str] = []

        for rel_posix in sorted(self._originals.keys()):
            abs_path = self._abs_paths[rel_posix]
            before_bytes = self._originals[rel_posix]
            if os.path.exists(abs_path) and os.path.isfile(abs_path):
                with open(abs_path, "rb") as fh:
                    after_bytes: Optional[bytes] = fh.read()
            else:
                after_bytes = None

            if before_bytes == after_bytes:
                continue

            changed_files.append(rel_posix)
            if self._is_binary(before_bytes) or self._is_binary(after_bytes):
                diff_chunks.append("--- a/%s\n+++ b/%s\n[binary file changed]" % (rel_posix, rel_posix))
                continue

            before_lines = (
                before_bytes.decode("utf-8", errors="replace").splitlines(keepends=True)
                if before_bytes is not None
                else []
            )
            after_lines = (
                after_bytes.decode("utf-8", errors="replace").splitlines(keepends=True)
                if after_bytes is not None
                else []
            )
            from_label = "/dev/null" if before_bytes is None else "a/%s" % rel_posix
            to_label = "/dev/null" if after_bytes is None else "b/%s" % rel_posix
            udiff = "".join(
                difflib.unified_diff(
                    before_lines,
                    after_lines,
                    fromfile=from_label,
                    tofile=to_label,
                    n=3,
                )
            )
            if udiff:
                diff_chunks.append(udiff.rstrip("\n"))

        untracked_or_cmd_changed: List[str] = []
        if before_git is not None:
            after_git = self.capture_git_status(cwd)
            if after_git is not None:
                changed_set = set(changed_files)
                for path_key, code in sorted(after_git.items()):
                    if path_key in changed_set:
                        continue
                    if path_key not in before_git or before_git[path_key] != code:
                        untracked_or_cmd_changed.append(path_key)

        full_diff = "\n".join(diff_chunks)
        if len(full_diff) > max_diff_chars:
            half = max(200, max_diff_chars - 160)
            full_diff = (
                full_diff[:half]
                + "\n\n... [diff truncated at %d chars; inspect files directly in workspace] ...\n"
                % max_diff_chars
            )

        return changed_files, untracked_or_cmd_changed, full_diff
