import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "scripts/ci/check_frozen_files.py"
)


def git(repo, *args):
    return subprocess.check_output(
        ["git", *args],
        cwd=repo,
        text=True,
    ).strip()


def write_file(repo, path, content):
    file = repo / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(content, encoding="utf-8")


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.name", "Guard Test")
    git(tmp_path, "config", "user.email", "test@example.com")
    git(tmp_path, "config", "commit.gpgsign", "false")

    write_file(
        tmp_path,
        "docs/FROZEN_FILES.txt",
        "backend/core/schemas.py\nbackend/services/features/*\n",
    )

    write_file(
        tmp_path,
        "backend/core/schemas.py",
        "# Original schema\n",
    )

    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "Initial commit")

    base = git(tmp_path, "rev-parse", "HEAD")

    return tmp_path, base


def run_guard(repo_path, base):
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--base",
            base,
            "--head",
            "HEAD",
        ],
        cwd=repo_path,
        check=False,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    ("path", "message", "expected"),
    [
        ("README.md", "Update README", 0),
        ("backend/core/schemas.py", "Change schema", 1),
        (
            "backend/core/schemas.py",
            "Change schema\n\nCCR-OK: additive",
            0,
        ),
        (
            "backend/services/features/new_feature.py",
            "Change features",
            1,
        ),
        (
            "backend/core/schemas.py",
            "Change schema\n\nCCR-OK:",
            1,
        ),
        (
            "docs/FROZEN_FILES.txt",
            "Change frozen-file list",
            1,
        ),
    ],
)
def test_frozen_file_guard(repo, path, message, expected):
    repo_path, base = repo

    write_file(repo_path, path, "# Updated\n")

    if path == "docs/FROZEN_FILES.txt":
        write_file(
            repo_path,
            path,
            "backend/core/schemas.py\n",
        )

    git(repo_path, "add", "-A")
    git(repo_path, "commit", "-qm", message)

    result = run_guard(repo_path, base)

    assert result.returncode == expected, (
        result.stdout + result.stderr
    )


def test_renamed_frozen_file_is_rejected(repo):
    repo_path, base = repo

    original = repo_path / "backend/core/schemas.py"
    original.rename(repo_path / "renamed_schema.py")

    git(repo_path, "add", "-A")
    git(repo_path, "commit", "-qm", "Rename schema")

    result = run_guard(repo_path, base)

    assert result.returncode == 1