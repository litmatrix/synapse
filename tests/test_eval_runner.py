"""Tests for evaluation runner git provenance helpers."""

from __future__ import annotations

from pathlib import Path

from synapse.eval.runner import _git_commit

_COMMIT = "0123456789abcdef0123456789abcdef01234567"
_OTHER_COMMIT = "fedcba9876543210fedcba9876543210fedcba98"


def test_git_commit_reads_detached_head(tmp_path: Path) -> None:
    git_dir = tmp_path / ".git"
    git_dir.mkdir()
    (git_dir / "HEAD").write_text(f"{_COMMIT}\n", encoding="utf-8")

    assert _git_commit(tmp_path) == _COMMIT


def test_git_commit_reads_loose_and_packed_refs(tmp_path: Path) -> None:
    git_dir = tmp_path / ".git"
    (git_dir / "refs" / "heads").mkdir(parents=True)
    (git_dir / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (git_dir / "refs" / "heads" / "main").write_text(f"{_COMMIT}\n", encoding="utf-8")
    assert _git_commit(tmp_path) == _COMMIT

    packed_repo = tmp_path / "packed"
    packed_git = packed_repo / ".git"
    packed_git.mkdir(parents=True)
    (packed_git / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (packed_git / "packed-refs").write_text(
        f"# pack-refs with: peeled fully-peeled sorted\n{_OTHER_COMMIT} refs/heads/main\n"
        f"^{_COMMIT}\n",
        encoding="utf-8",
    )
    assert _git_commit(packed_repo) == _OTHER_COMMIT


def test_git_commit_reads_worktree_gitdir_and_handles_missing_or_invalid(
    tmp_path: Path,
) -> None:
    worktree = tmp_path / "worktree"
    worktree.mkdir()
    git_dir = tmp_path / "repo" / ".git" / "worktrees" / "worktree"
    (git_dir / "refs" / "heads").mkdir(parents=True)
    (git_dir / "commondir").write_text("../..", encoding="utf-8")
    (git_dir / "HEAD").write_text("ref: refs/heads/feature\n", encoding="utf-8")
    common_refs = tmp_path / "repo" / ".git" / "refs" / "heads"
    common_refs.mkdir(parents=True)
    (common_refs / "feature").write_text(f"{_COMMIT}\n", encoding="utf-8")
    (worktree / ".git").write_text(f"gitdir: {git_dir}\n", encoding="utf-8")

    assert _git_commit(worktree) == _COMMIT
    assert _git_commit(tmp_path / "missing") is None

    invalid = tmp_path / "invalid"
    (invalid / ".git").mkdir(parents=True)
    (invalid / ".git" / "HEAD").write_text("not-a-hash\n", encoding="utf-8")
    assert _git_commit(invalid) is None
