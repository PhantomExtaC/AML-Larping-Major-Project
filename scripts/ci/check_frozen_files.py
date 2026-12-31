import argparse
import fnmatch
import re
import subprocess
import sys

POLICY_PATH = "docs/FROZEN_FILES.txt"


def git(*args: str) -> bytes:
    return subprocess.run(
        ["git", *args],
        check=True,
        capture_output=True,
    ).stdout


def read_patterns(ref: str) -> set[str]:
    content = git(
        "show", f"{ref}:{POLICY_PATH}"
    ).decode("utf-8-sig")

    patterns = {
        line.strip()
        for line in content.splitlines()
        if line.strip() and not line.strip().startswith("#")
    }

    if not patterns:
        raise ValueError("Frozen-file list is empty.")

    return patterns


def check_frozen_files(base: str, head: str) -> int:
    merge_base = git(
        "merge-base", base, head
    ).decode().strip()

    # Use the committed policy, not local uncommitted changes.
    patterns = read_patterns(head)

    # Preserve the existing policy when it already exists.
    existing_policy = git(
        "ls-tree", "--name-only", merge_base, "--", POLICY_PATH
    ).decode().strip()

    if existing_policy:
        patterns.update(read_patterns(merge_base))
        patterns.add(POLICY_PATH)

    # Disable rename detection so renamed protected files
    # are detected as deletions and additions.
    changed = git(
        "diff",
        "--name-only",
        "--no-renames",
        "-z",
        merge_base,
        head,
        "--",
    ).decode("utf-8").split("\0")

    violations = sorted(
        {
            path
            for path in changed
            if path
            and any(
                fnmatch.fnmatchcase(path, pattern)
                for pattern in patterns
            )
        }
    )

    if not violations:
        print("PASS: No frozen files changed.")
        return 0

    messages = git(
        "log",
        "--format=%B",
        f"{merge_base}..{head}",
    ).decode("utf-8")

    approved = any(
        re.fullmatch(r"CCR-OK:[ \t]+\S.*", line)
        for line in messages.splitlines()
    )

    if approved:
        print("PASS: CCR-OK marker found.")
        for path in violations:
            print(f"  Approved change: {path}")
        return 0

    print("FAIL: Frozen files changed without a CCR-OK marker.")

    for path in violations:
        print(f"  Protected file: {path}")

    return 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check frozen-file changes in a pull request."
    )

    parser.add_argument("--base", default="origin/main")
    parser.add_argument("--head", default="HEAD")

    args = parser.parse_args()

    try:
        return check_frozen_files(args.base, args.head)
    except (subprocess.CalledProcessError, ValueError) as exc:
        print(f"ERROR: Frozen-file guard failed: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())