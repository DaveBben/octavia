#!/usr/bin/env python3
"""Claude Code hook that gates turns and pull requests on ./check. Usage: gate.py stop | pr | --self-test

  stop  On Stop, when Claude has finished its turn: runs ./check when the work
        tree changed since ./check last passed. A failure blocks the stop once
        and shows Claude the output; when the next stop still fails, it lets
        the turn end and tells the user.
  pr    On PreToolUse: before a command or tool that opens a pull or merge
        request, runs ./check --full in the repository the command runs in (a
        leading `cd X` or `git -C X`), unless the same tree already passed it,
        and refuses the request when it fails. A pass asks the user first
        when the branch changes more than DIFF_CAP lines against main, or adds
        a line that switches a check off. Mutants no test caught are handed to
        Claude with the result.

A check that fails and then passes on the same tree has a flaky test: the pass
goes through, and the user is shown the earlier failure.

Fails open: no git, no executable ./check at the repository root, or unreadable
input exits 0.
"""

import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

PR_COMMAND = re.compile(r"\b(gh\s+pr|glab\s+mr|tea\s+(pr|pulls))\s+create\b")
PR_TOOL = re.compile(r"create_(pull|merge)_request|(pull|merge)_request_create")
OK = 0  # exit code that lets the turn or the pull request through
BLOCK = 2  # exit code that blocks it and shows Claude the message on stderr
FAILURE_TAIL = 4000  # bytes of a failure's output kept for Claude
FLAKE_TAIL = 1500  # bytes of the earlier failure kept in a flake message
DIFF_CAP = 400  # changed lines past which a pull request asks; review finds fewer defects past 200 to 400
SURVIVOR = re.compile(
    r"^\s+\S+: (?:survived|no tests|timeout|suspicious)$", re.MULTILINE
)
SURVIVOR_CAP = 40  # mutants named to Claude; the rest are counted
# A line that switches a check off for some code, in any of the tools ./check runs.
SUPPRESSION = re.compile(
    r"ruff: disable|per-file-ignores|per_rule_ignores|ignore_missing_imports|ignore_errors"
)
WHITELIST = "vulture_whitelist.py"
# Files that name these settings without using them: the hooks, the rules, prose.
NOT_CODE = re.compile(r"^(\.claude/hooks/|\.semgrep/)|\.md$")


def git(d: str, *args: str) -> bytes | None:
    r = subprocess.run(["git", "-C", d, *args], capture_output=True, check=False)
    return r.stdout if r.returncode == 0 else None


def words(cmd: str) -> list[str]:
    try:
        return shlex.split(cmd)
    except ValueError:
        return cmd.split()


CMD_START = {"(", "{", "&&", "||", ";", "|", "&"}  # a simple command begins after these


def where(cmd: str, cwd: str) -> str:
    """The directory a command runs in: each leading `cd X` or `git -C X`, in order.

    A `cd` counts when it starts a simple command (first token, or right after a
    shell operator like `(` or `&&`), so `( cd x && ... )` and `cd a && cd b` both
    resolve, applied left to right.
    """
    w = words(cmd)
    for i, t in enumerate(w[:-1]):
        starts_command = i == 0 or w[i - 1] in CMD_START
        if (t == "cd" and starts_command) or (
            t == "-C" and i > 0 and w[i - 1] == "git"
        ):
            target = os.path.expandvars(Path(w[i + 1].rstrip(";")).expanduser())
            cwd = str(Path(cwd) / target)
    return cwd


def tree_state(root: str) -> str:
    names = [
        n.decode()
        for n in (
            git(root, "ls-files", "--others", "--exclude-standard", "-z") or b""
        ).split(b"\0")
        if n
    ]
    parts = [
        git(root, "rev-parse", "HEAD"),
        git(root, "diff", "HEAD", "--binary"),
        "\0".join(names).encode(),
        git(root, "hash-object", "--", *names) if names else b"",
    ]
    return hashlib.sha1(
        b"\0".join(p or b"" for p in parts), usedforsecurity=False
    ).hexdigest()


def read(path: Path) -> str:
    try:
        return path.read_text()
    except OSError:
        return ""


def check(root: str, args: list[str], stamp: str) -> tuple[str | None, str | None, str]:
    """Runs ./check with args unless this tree already passed.

    Returns (the output of a failure or None, a flake message or None, the
    output of a pass that ran just now).

    shortcut: the stamp files are read-then-written with no lock, so two hooks
    running at once, or a tree edited mid-run, can stamp a tree as passed that
    was never checked. Assumes one checker at a time; add a lock if the gate is
    ever driven by concurrent agents.
    """
    git_path = git(root, "rev-parse", "--git-path", stamp) or b""
    path = Path(root) / git_path.decode().strip()
    failed = path.with_name(path.name + "-failed")
    key = tree_state(root)
    if read(path) == key:
        return None, None, ""
    r = subprocess.run(
        ["./check", *args], cwd=root, capture_output=True, text=True, check=False
    )
    if r.returncode == 0:
        path.write_text(key)
        earlier = read(failed)
        if earlier.startswith(key + "\n"):
            failed.unlink()
            return (
                None,
                (
                    f"./check {' '.join(args)}".strip()
                    + " failed and then passed on the same tree, so a test "
                    "is flaky. Earlier failure:\n"
                    + earlier[len(key) + 1 :][-FLAKE_TAIL:]
                ),
                r.stdout,
            )
        return None, None, r.stdout
    out = (r.stdout + r.stderr)[-FAILURE_TAIL:]
    failed.write_text(key + "\n" + out)
    return out, None, ""


def passed(flake: str | None) -> tuple[int, str, str]:
    """The OK result, carrying a flake message to the user when there is one."""
    return OK, json.dumps({"systemMessage": flake}) if flake else "", ""


def base_of(root: str) -> str | None:
    """The commit the branch left main at, or None with no main."""
    base = git(root, "merge-base", "HEAD", "main") or git(
        root, "merge-base", "HEAD", "origin/main"
    )
    return base.decode().strip() if base else None


def survivors(out: str) -> str | None:
    """What to tell Claude about the mutants ./check --full listed, or None."""
    names = [line.strip() for line in SURVIVOR.findall(out)]
    if not names:
        return None
    more = len(names) - SURVIVOR_CAP
    return (
        f"./check --full passed, and mutmut found {len(names)} mutants no test caught. "
        "Each means a test let that change to the code through. Before you report "
        "the work as done, look at each with `uv run mutmut show <name>`: strengthen "
        "the test that should have caught it, or say why no caller could tell the "
        "difference. Do not add a test only to kill one.\n"
        + "\n".join(names[:SURVIVOR_CAP])
        + (f"\nand {more} more: uv run mutmut results" if more > 0 else "")
    )


def suppressions(root: str) -> list[str]:
    """Lines the branch adds that switch a check off, as `path: line`."""
    base = base_of(root)
    if not base:
        return []
    diff = (git(root, "diff", "--unified=0", base, "HEAD") or b"").decode(
        errors="replace"
    )
    found, path = [], ""
    for line in diff.splitlines():
        if line.startswith("+++ "):
            path = line[6:]
            continue
        if not line.startswith("+") or NOT_CODE.search(path):
            continue
        text = line[1:].strip()
        listed = path == WHITELIST and text and not text.startswith("#")
        if listed or SUPPRESSION.search(text):
            found.append(f"{path}: {text}")
    return found


def changed_lines(root: str) -> int:
    """Lines the branch adds and removes against main, uv.lock left out; 0 with no main."""
    base = base_of(root)
    if not base:
        return 0
    rows = (git(root, "diff", "--numstat", base, "HEAD") or b"").decode()
    n = 0
    for row in rows.splitlines():
        added, removed, path = row.split("\t", 2)
        if added.isdigit() and removed.isdigit() and Path(path).name != "uv.lock":
            n += int(added) + int(removed)
    return n


def reasons_to_ask(root: str) -> list[str]:
    """Why the user should see this pull request before it opens; empty when none."""
    reasons = []
    n = changed_lines(root)
    if n > DIFF_CAP:
        reasons.append(
            f"This branch changes {n} lines against main, over the {DIFF_CAP}-line "
            "cap for one pull request. Approve only when it cannot be split into "
            "slices that each ship alone."
        )
    off = suppressions(root)
    if off:
        reasons.append(
            f"This branch adds {len(off)} lines that switch a check off. Approve "
            "only the ones you agreed to: " + "; ".join(off[:10])
        )
    return reasons


def opened(root: str, flake: str | None, note: str | None) -> tuple[int, str, str]:
    """The result of a pull request whose ./check --full passed."""
    spec: dict[str, object] = {}
    reasons = reasons_to_ask(root)
    if reasons:
        spec["permissionDecision"] = "ask"
        spec["permissionDecisionReason"] = " ".join(reasons)
    if note:
        spec["additionalContext"] = note
    if not spec:
        return passed(flake)
    out: dict[str, object] = {
        "hookSpecificOutput": {"hookEventName": "PreToolUse", **spec}
    }
    if flake:
        out["systemMessage"] = flake
    return OK, json.dumps(out), ""


def gate(mode: str, inp: dict[str, object]) -> tuple[int, str, str]:
    """Returns (exit code, stdout, stderr) for one hook call."""
    cwd = str(inp.get("cwd") or Path.cwd())
    tool = str(inp.get("tool_name", ""))
    tool_input = inp.get("tool_input")
    command = str(
        (tool_input if isinstance(tool_input, dict) else {}).get("command", "")
    )
    if mode == "pr":
        cwd = where(command, cwd)
    top = git(cwd, "rev-parse", "--show-toplevel")
    is_pr = (tool == "Bash" and PR_COMMAND.search(command)) or PR_TOOL.search(tool)
    if (
        not top
        or not os.access(Path(top.decode().strip()) / "check", os.X_OK)
        or (mode == "pr" and not is_pr)
    ):
        return OK, "", ""
    root = top.decode().strip()
    if mode == "stop":
        out, flake, _ = check(root, [], "guardrails-check")
        if out is None:
            return passed(flake)
        if inp.get("stop_hook_active"):
            return (
                OK,
                json.dumps(
                    {"systemMessage": "./check still fails; the turn ended anyway."}
                ),
                "",
            )
        return (
            BLOCK,
            "",
            "./check failed. Fix the cause; never silence a check to pass it.\n" + out,
        )
    out, flake, said = check(root, ["--full"], "guardrails-full")
    if out is None:
        return opened(root, flake, survivors(said))
    return (
        BLOCK,
        "",
        "./check --full failed, so the pull request was not opened. Fix the cause, then open it again.\n"
        + out,
    )


def _run(cwd: str, *a: str) -> None:
    subprocess.run(a, cwd=cwd, check=True, capture_output=True)


def _write(path: str, text: str) -> None:
    Path(path).write_text(text)


def _executable(path: str, text: str) -> None:
    Path(path).write_text(text)
    Path(path).chmod(0o755)


def _repo(parent: str, check_body: str) -> str:
    """A fresh git repository under parent whose executable ./check runs check_body."""

    d = tempfile.mkdtemp(dir=parent)
    _run(d, "git", "init", "-q", d)
    _executable(f"{d}/check", "#!/bin/sh\n" + check_body)
    return d


def self_test() -> None:
    # where() resolves the directory a PR command runs in.
    assert where("cd x && gh pr create", "/a") == "/a/x", "a leading cd"
    assert where("( cd x && gh pr create )", "/a") == "/a/x", "a cd inside a subshell"
    assert where("cd x && cd y && gh pr create", "/a") == "/a/x/y", (
        "chained cd, in order"
    )
    assert where("git -C x pr", "/a") == "/a/x", "git -C"
    # One parent dir holds every test repo, so the single context manager cleans
    # them all up; nothing is left in TMPDIR after the run.
    with tempfile.TemporaryDirectory() as parent:
        _scenarios(parent)
        _cap_scenario(parent)
        _ask_scenarios(parent)
    print("self-test passed")


def _cap_scenario(parent: str) -> None:
    t = _repo(parent, "exit 0\n")

    def git_t(*a: str) -> None:
        _run(t, "git", "-c", "user.name=t", "-c", "user.email=t@t", *a)

    def pr() -> tuple[int, str, str]:
        return gate(
            "pr",
            {"cwd": t, "tool_name": "Bash", "tool_input": {"command": "gh pr create"}},
        )

    git_t("checkout", "-q", "-b", "main")
    git_t("add", "check")
    git_t("commit", "-q", "-m", "x")
    git_t("checkout", "-q", "-b", "big")
    _write(f"{t}/big.txt", "x\n" * (DIFF_CAP + 1))
    git_t("add", "big.txt")
    git_t("commit", "-q", "-m", "big")
    code, out, _ = pr()
    assert code == OK, "a branch over the cap is not refused"
    assert '"ask"' in out, "a branch over the cap asks"
    git_t("checkout", "-q", "main")
    assert pr()[1] == "", "a branch under the cap does not ask"


def _ask_scenarios(parent: str) -> None:
    # ./check passes and lists two mutants the way the real one does.
    t = _repo(
        parent,
        "echo 'mutmut: 2 mutants no test caught; not gated.'\n"
        "echo '    pkg.mod.x_f__mutmut_1: survived'\n"
        "echo '    pkg.mod.x_f__mutmut_2: no tests'\n",
    )

    def git_t(*a: str) -> None:
        _run(t, "git", "-c", "user.name=t", "-c", "user.email=t@t", *a)

    def pr() -> str:
        return gate(
            "pr",
            {"cwd": t, "tool_name": "Bash", "tool_input": {"command": "gh pr create"}},
        )[1]

    git_t("checkout", "-q", "-b", "main")
    git_t("add", "check")
    git_t("commit", "-q", "-m", "x")
    git_t("checkout", "-q", "-b", "work")
    _write(f"{t}/a.py", "x = 1  # ruff: disable[E501]\n")
    _write(f"{t}/{WHITELIST}", "# a comment\n_.unused\n")
    _write(f"{t}/notes.md", "ruff: disable is how you switch a rule off\n")
    git_t("add", ".")
    git_t("commit", "-q", "-m", "work")
    out = pr()
    assert "pkg.mod.x_f__mutmut_1: survived" in out, "survivors reach Claude"
    assert "pkg.mod.x_f__mutmut_2: no tests" in out, "and so do untested mutants"
    assert '"ask"' in out, "an added suppression asks"
    assert "adds 2 lines" in out, "the code line and the whitelist line, not the prose"
    again = pr()
    assert "survived" not in again, "a tree that already passed lists no mutants"
    assert '"ask"' in again, "but still asks about the suppression"
    assert survivors("mutmut: every mutant was caught\n") is None, "no survivors"


def _scenarios(parent: str) -> None:
    t = tempfile.mkdtemp(dir=parent)

    def run(*a: str) -> None:
        _run(t, *a)

    def write(path: str, text: str) -> None:
        _write(path, text)

    def executable(path: str, text: str) -> None:
        _executable(path, text)

    def runs() -> int:
        return len(Path(f"{t}/.git/runs").read_text().splitlines())

    def pr(cmd: str, tool: str = "Bash") -> int:
        return gate(
            "pr", {"cwd": t, "tool_name": tool, "tool_input": {"command": cmd}}
        )[0]

    def repo(check_body: str) -> str:
        return _repo(parent, check_body)

    run("git", "init", "-q", "-b", "main")
    assert gate("stop", {"cwd": t})[0] == OK, "no ./check passes"
    # ./check counts its runs and fails while the file `red` exists or new.txt says bad.
    executable(
        f"{t}/check",
        "#!/bin/sh\necho run >> .git/runs\n"
        '[ ! -e red ] && ! grep -qs bad new.txt || { echo "lint: bad"; exit 1; }\n',
    )
    run("git", "add", "check")
    run("git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "x")
    assert gate("stop", {"cwd": t})[0] == OK, "green tree passes"
    assert runs() == 1, "green tree ran ./check once"
    assert gate("stop", {"cwd": t})[0] == OK, "unchanged tree passes"
    assert runs() == 1, "unchanged tree is not checked again"
    write(f"{t}/red", "x")
    code, _, err = gate("stop", {"cwd": t})
    assert code == BLOCK, "a failure blocks the stop"
    assert "lint: bad" in err, "and shows the output"
    code, out, _ = gate("stop", {"cwd": t, "stop_hook_active": True})
    assert code == OK, "the second failure lets the turn end"
    assert "still fails" in out, "and tells the user"
    assert pr("gh pr create --fill") == BLOCK, "gh pr create on a red tree is refused"
    assert pr("glab mr create") == BLOCK, "glab mr create"
    assert pr("", "mcp__github__create_pull_request") == BLOCK, (
        "an MCP tool that opens a pull request"
    )
    assert pr("gh pr list") == OK, "other gh commands pass"
    Path(f"{t}/red").unlink()
    assert pr("gh pr create --fill") == OK, "green tree opens the pull request"
    write(f"{t}/new.txt", "ok")
    assert gate("stop", {"cwd": t})[0] == OK, "a new untracked file that passes"
    write(f"{t}/new.txt", "bad")
    assert gate("stop", {"cwd": t})[0] == BLOCK, (
        "an edit to an untracked file is checked again"
    )
    Path(f"{t}/new.txt").unlink()
    o = repo("exit 1\n")  # a second repository whose ./check always fails
    assert pr(f"cd {o}; gh pr create --fill") == BLOCK, (
        "cd then gh pr create checks that directory"
    )
    os.environ["GATE_WT"] = o
    assert pr("cd $GATE_WT && gh pr create --fill") == BLOCK, (
        "a variable in cd is expanded"
    )
    # a third repository whose ./check fails on its first run only
    f = repo('echo run >> .git/runs\n[ "$(wc -l < .git/runs)" -gt 1 ]\n')
    assert gate("stop", {"cwd": f})[0] == BLOCK, "the first run fails"
    code, out, _ = gate("stop", {"cwd": f})
    assert code == OK, "a pass on the tree that failed"
    assert "flaky" in out, "is reported as flaky"
    print("self-test passed")


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        sys.exit(0)
    try:
        hook_input = json.load(sys.stdin)
    except ValueError:
        sys.exit(0)
    code, out, err = gate(sys.argv[1] if len(sys.argv) > 1 else "", hook_input)
    sys.stdout.write(out)
    sys.stderr.write(err)
    sys.exit(code)
