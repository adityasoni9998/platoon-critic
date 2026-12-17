"""Prepare SWE-smith reference information once. Each rendering worker loads the JSON map on first use."""

from __future__ import annotations

import json
import os
import re
import subprocess
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

DEFAULT_OUT = Path("/tmp/platoon-critic/swe-smith-xml")


@cache
def _references() -> dict[str, str]:
    path = Path(os.environ.get("SWE_SMITH_PRIVILEGED_INFO", DEFAULT_OUT / "privileged.json"))
    return json.loads(path.read_text(encoding="utf-8"))


def gold_info(task_id: str) -> str | None:
    return _references().get(task_id)


def reverse_patch(patch: str) -> str:
    """Reverse SWE-smith's textual Git diffs. File names stay fixed, including for additions and deletions."""
    if not patch.startswith("diff --git ") or not patch.endswith("\n"):
        raise ValueError("Expected a complete SWE-smith Git diff")
    result, additions = [], []
    in_hunk = False
    # Keep a missing-newline marker attached to its line as we move deletions after additions.
    for line in re.findall(r"[^\n]*\n(?:\\ No newline at end of file\n)?", patch):
        if in_hunk and line.startswith("-"):
            additions.append("+" + line[1:])
            continue
        if in_hunk and line.startswith("+"):
            result.append("-" + line[1:])
            continue
        result.extend(additions)
        additions.clear()
        if line.startswith("diff --git "):
            if not re.fullmatch(r"diff --git a/(.+) b/\1\n", line):
                raise ValueError(f"Unsupported file change: {line}")
            in_hunk = False
        elif line.startswith("@@ "):
            line = re.sub(r"^@@ -(\d+(?:,\d+)?) \+(\d+(?:,\d+)?) @@", r"@@ -\2 +\1 @@", line)
            in_hunk = True
        elif line.startswith("index "):
            line = re.sub(r"^index (\w+)\.\.(\w+)", r"index \2..\1", line)
        elif line.startswith("new file mode "):
            line = line.replace("new file mode", "deleted file mode", 1)
        elif line.startswith("deleted file mode "):
            line = line.replace("deleted file mode", "new file mode", 1)
        elif line.startswith("+++ "):
            previous = result.pop()
            result.append(re.sub(r"^\+\+\+ (b/)?", lambda m: "--- a/" if m[1] else "--- ", line))
            line = re.sub(r"^--- (a/)?", lambda m: "+++ b/" if m[1] else "+++ ", previous)
        result.append(line)
    return "".join(result + additions)


def verify_patches(bugs: list[str], fixes: list[str]) -> None:
    """Have Git parse both directions and compare each file's path and insertion/deletion counts."""

    def stats(patches, *flags):
        command = ["git", "apply", "--numstat", "-z", *flags]
        return subprocess.check_output(command, input="".join(patches).encode()).split(b"\0")[:-1]

    # Git reports the files in reverse order with --reverse. Neither command modifies a working tree.
    if stats(bugs, "--reverse")[::-1] != stats(fixes):
        raise ValueError("Reversed patches disagree with git apply --reverse")


def locations(file_changes: list[dict]) -> str:
    """Use the CodeScout file, module and entity names as recorded for the task."""
    files, modules, functions = set(), set(), set()
    for entry in file_changes:
        files.add(entry["file"])
        changes = entry.get("changes") or {}
        for kind in ("edited", "added"):
            modules.update(changes.get(f"{kind}_modules") or [])
            functions.update(changes.get(f"{kind}_entities") or [])
    return "".join(
        f"Ground truth {label}:\n" + "\n".join(sorted(names)) + "\n\n"
        for label, names in (("files", files), ("modules", modules), ("functions and methods", functions))
        if names
    )


def _test_files(tests: list[str]) -> str:
    """Keep each pytest path once. Some unittest IDs give only a method and class."""
    paths = set()
    missing = 0
    for test in tests:
        path, separator, _ = test.partition("::")
        if separator and path:
            paths.add(path)
        else:
            missing += 1
    lines = sorted(paths)
    if missing:
        lines.append(f"(Tests without a file path: {missing})")
    return "\n".join(lines) or "(none)"


def format_info(fix: str, where: str, fail_to_pass: list[str], pass_to_pass: list[str]) -> str:
    return f"""Ground truth reference patch:
{fix.rstrip("\n")}

{where}Files containing Fail-to-Pass tests:
{_test_files(fail_to_pass)}

Files containing Pass-to-Pass tests:
{_test_files(pass_to_pass)}

Reward criteria:
Reward is 1 if all required Fail-to-Pass tests pass and all required Pass-to-Pass tests continue to pass, otherwise 0.
Alternative correct solutions are acceptable and need not match the reference patch exactly."""


def build_references(ids: set[str]) -> dict[str, str]:
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    def shards(dataset: str):
        source = snapshot_download(dataset, repo_type="dataset", allow_patterns="data/train-*.parquet")
        return sorted(Path(source).glob("data/train-*.parquet"))

    where = {}
    for file in shards("adityasoni17/SWE-smith-py-code-search"):
        for batch in pq.ParquetFile(file).iter_batches(
            columns=["instance_id", "patch", "file_changes"], batch_size=512
        ):
            for row in batch.to_pylist():
                if row["instance_id"] in ids:
                    where[row["instance_id"]] = (row["patch"], locations(row["file_changes"]))

    info = {}
    matched = 0
    for file in shards("SWE-bench/SWE-smith"):
        bugs, fixes = [], []
        columns = ["instance_id", "patch", "FAIL_TO_PASS", "PASS_TO_PASS"]
        for batch in pq.ParquetFile(file).iter_batches(columns=columns, batch_size=256):
            # Avoid materializing long regression test lists for issues outside these rollouts.
            selected = [task in ids for task in batch.column("instance_id").to_pylist()]
            for row in batch.filter(selected).to_pylist():
                task, bug = row["instance_id"], row["patch"]
                if task in info:
                    raise ValueError(f"Duplicate issue {task}")
                location_patch, location_text = where.get(task, (bug, ""))
                if location_patch != bug:
                    raise ValueError(f"Inconsistent task patches for {task}")
                fix = reverse_patch(bug)
                if reverse_patch(fix) != bug:
                    raise ValueError(f"Patch did not round-trip for {task}")
                bugs.append(bug)
                fixes.append(fix)
                matched += bool(location_text)
                info[task] = format_info(fix, location_text, row["FAIL_TO_PASS"], row["PASS_TO_PASS"])
        if bugs:
            verify_patches(bugs, fixes)
    print(f"{len(info):,} of {len(ids):,} issues have patches and tests, {matched:,} also have locations.")
    return info


def main() -> None:
    import argparse
    from concurrent.futures import ThreadPoolExecutor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--out", type=Path, help="JSON file to create (defaults to privileged.json in --rollouts)")
    args = parser.parse_args()
    output = args.out or args.rollouts / "privileged.json"
    if output.exists():
        parser.error(f"{output} already exists")
    with ThreadPoolExecutor(16) as pool:
        ids = set(pool.map(lambda p: json.loads(p.read_text())["task_name"], args.rollouts.glob("*/*/result.json")))
    if not ids:
        parser.error(f"No rollouts under {args.rollouts}")
    info = build_references(ids)
    if not info:
        parser.error("No matching SWE-smith tasks")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        path = Path(directory) / output.name
        with path.open("w", encoding="utf-8") as out:
            json.dump(info, out, sort_keys=True)
        path.rename(output)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
