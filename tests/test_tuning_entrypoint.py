"""Exercise the container's source selection using disposable real Git remotes."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess

import pytest

ENTRYPOINT = Path(__file__).resolve().parents[1] / "deploy/tuning-i7/entrypoint.sh"
CANONICAL = "https://github.com/LaForestLabs/KiCraft.git"
LEGACY = "https://codeberg.org/LaForestLabs/KiCraft.git"
FORK = "https://example.invalid/fork/KiCraft.git"


@pytest.mark.parametrize(("mode", "refusal"), [
    ("fresh", None),
    ("legacy_shallow", None),
    ("legacy_explicit", None),
    ("fork_fresh", None),
    ("fork_warm", None),
    ("fork_mismatch", "origin does not match"),
    ("dirty", "checkout has staged, unstaged or untracked changes"),
    ("untracked", "checkout has staged, unstaged or untracked changes"),
    ("wrong_branch", "checked-out branch does not match"),
    ("detached", "detached HEAD"),
    ("diverged", "local HEAD is not an ancestor"),
])
def test_volume_selects_source_without_touching_runs(tmp_path, mode, refusal):
    home = tmp_path / "home"
    home.mkdir()
    volume = tmp_path / "volume"
    runs = volume / "runs/i7"
    runs.mkdir(parents=True)
    run = runs / "checkpoint.json"
    run.write_bytes(b"private checkpoint\n")
    worktree = volume / "KiCraft"
    venv_bin = volume / "venv/bin"
    venv_bin.mkdir(parents=True)
    (venv_bin / "python").symlink_to("/bin/false")
    boundary = venv_bin / "pip"
    # Stop at the install boundary; no package access or tuner dispatch.
    boundary.write_text("#!/bin/sh\nexit 91\n")
    boundary.chmod(0o700)
    env = {
        "PATH": os.environ["PATH"], "HOME": str(home), "LANG": "C.UTF-8",
        "GIT_CONFIG_NOSYSTEM": "1", "GIT_AUTHOR_NAME": "Fixture",
        "GIT_AUTHOR_EMAIL": "fixture@example.invalid", "GIT_COMMITTER_NAME": "Fixture",
        "GIT_COMMITTER_EMAIL": "fixture@example.invalid", "KICRAFT_DATA": str(volume),
    }

    def git(*args, cwd=tmp_path, stdin=None):
        return subprocess.run(["git", *args], cwd=cwd, env=env, input=stdin,
                              text=True, capture_output=True, check=True).stdout.strip()

    def commit(remote, version, parent=None):
        blob = git("hash-object", "-w", "--stdin", cwd=remote, stdin=version + "\n")
        tree = git("mktree", cwd=remote, stdin=f"100644 blob {blob}\tversion.txt\n")
        parents = ("-p", parent) if parent else ()
        return git("commit-tree", tree, *parents, "-m", version, cwd=remote)

    legacy = tmp_path / "legacy.git"
    canonical = tmp_path / "canonical.git"
    fork = tmp_path / "fork.git"
    for path, url, branch in [(legacy, LEGACY, "main"), (canonical, CANONICAL, "main"),
                              (fork, FORK, "route")]:
        git("init", "--bare", "--initial-branch", branch, str(path))
        git("config", "--global", f"url.{path.as_uri()}.insteadOf", url)
    legacy_base = commit(legacy, "old-base")
    old = commit(legacy, "latest-legacy", legacy_base)
    git("update-ref", "refs/heads/main", old, cwd=legacy)
    git("fetch", "--no-tags", str(legacy), "main", cwd=canonical)
    new = commit(canonical, "canonical", old)
    git("update-ref", "refs/heads/main", new, cwd=canonical)
    fork_base = commit(fork, "fork-base")
    fork_latest = commit(fork, "fork-latest", fork_base)
    git("update-ref", "refs/heads/route", fork_base, cwd=fork)

    if mode in {"fork_fresh", "fork_warm"}:
        env.update(KICRAFT_REPO=FORK, KICRAFT_BRANCH="route")
    elif mode == "legacy_explicit":
        env["KICRAFT_REPO"] = LEGACY
    if mode not in {"fresh", "fork_fresh"}:
        if mode == "fork_warm":
            git("clone", "--branch=route", FORK, str(worktree))
        elif mode == "fork_mismatch":
            git("update-ref", "refs/heads/main", fork_base, cwd=fork)
            git("clone", "--branch=main", FORK, str(worktree))
        else:
            git("clone", "--depth=1", "--branch=main", LEGACY, str(worktree))
        if mode == "diverged":
            local = commit(worktree, "local-work", old)
            git("update-ref", "refs/heads/main", local, cwd=worktree)
            git("restore", "--source=HEAD", "--staged", "--worktree", "version.txt", cwd=worktree)
        elif mode == "dirty":
            (worktree / "version.txt").write_text("local uncommitted work\n")
        elif mode == "untracked":
            (worktree / "operator.txt").write_text("local operator file\n")
        elif mode == "wrong_branch":
            git("switch", "-c", "not-main", cwd=worktree)
        elif mode == "detached":
            git("switch", "--detach", cwd=worktree)
        initial = git("rev-parse", "HEAD", cwd=worktree)
        origin = git("config", "--get", "remote.origin.url", cwd=worktree)
        contents = (worktree / "version.txt").read_bytes()
        dirty = git("status", "--porcelain", cwd=worktree)
    git("update-ref", "refs/heads/route", fork_latest, cwd=fork)

    result = subprocess.run(["bash", str(ENTRYPOINT), "/bin/false"], cwd=tmp_path,
                            env=env, text=True, capture_output=True, timeout=10)
    assert run.read_bytes() == b"private checkpoint\n"
    if refusal:
        assert result.returncode == 1 and refusal in result.stderr
        assert "reconcile the checkout" in result.stderr
        assert git("rev-parse", "HEAD", cwd=worktree) == initial
        assert git("config", "--get", "remote.origin.url", cwd=worktree) == origin
        assert git("status", "--porcelain", cwd=worktree) == dirty
        assert (worktree / "version.txt").read_bytes() == contents
    else:
        assert result.returncode == 91, result.stderr  # Reached the install boundary.
        expected_url, expected_head = {
            "fork_fresh": (FORK, fork_latest), "fork_warm": (FORK, fork_latest),
            "legacy_explicit": (LEGACY, old),
        }.get(mode, (CANONICAL, new))
        assert git("config", "--get", "remote.origin.url", cwd=worktree) == expected_url
        assert git("rev-parse", "HEAD", cwd=worktree) == expected_head
        assert not git("status", "--porcelain", cwd=worktree)
        if mode == "legacy_shallow":
            assert git("rev-parse", "HEAD~2", cwd=worktree) == legacy_base
            assert git("rev-parse", "origin/main", cwd=worktree) == new
