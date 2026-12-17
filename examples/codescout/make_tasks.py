"""Write CodeScout's tasks as a Harbor dataset: one directory per issue, all on one image.

    python make_tasks.py --image /path/to/codescout.sif --limit 10000
    python make_tasks.py --image /path/to/codescout.sif --output /tmp/platoon-critic/codescout/verified_tasks \\
        --dataset adityasoni17/SWE-bench_Verified-code-search --split test

Each task's healthcheck, which platoon waits for before the agent starts, clones the issue's branch (SWE-smith), or
fetches its ``base_commit`` when the dataset names one (SWE-bench), without history, into the working directory, so a
single image (git, ripgrep, tmux, bash and python3) serves every repository.  ``--limit`` takes that many tasks in the
order ``--seed`` shuffles them into, so a larger limit adds to a smaller one's tasks.
"""

from __future__ import annotations

import argparse
import json
import random
import shlex
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from jinja2 import Template

HERE = Path(__file__).parent
DATASET = "adityasoni17/SWE-smith-py-code-search"
GIT_URL = "https://github.com/{repo}.git"

TASK_TOML = """\
version = "1.0"

[agent]
timeout_sec = 600.0

[verifier]
timeout_sec = 60.0

[environment]
docker_image = {image}
workdir = {workdir}

[environment.healthcheck]  # clones the repository; asked again when a clone fails
command = {clone}
timeout_sec = 300.0
interval_sec = 5.0
retries = 3
"""


def write_task(row: dict, output: Path, image: str, instruction: Template) -> None:
    """Write the task directory of one dataset row."""

    task_id, repo = row["instance_id"], row["repo"]
    workdir = f"/workspace/{repo.replace('/', '_')}_{task_id}"
    url, path = shlex.quote(GIT_URL.format(repo=repo)), shlex.quote(workdir)
    if commit := row.get("base_commit"):
        clone = (  # HEAD names a commit once the checkout is done
            f"git -C {path} rev-parse -q --verify HEAD || {{ git init -q {path} && "
            f"git -C {path} fetch -q --depth 1 {url} {shlex.quote(commit)} && git -C {path} checkout -q FETCH_HEAD; }}"
        )
    else:
        clone = (
            f"test -f {path}/.git/HEAD || "
            f"git clone -q --depth 1 --single-branch --branch {shlex.quote(task_id)} {url} {path}"
        )
    task = output / task_id
    (task / "tests").mkdir(parents=True, exist_ok=True)
    # A JSON string is a TOML basic string.
    toml = TASK_TOML.format(image=json.dumps(image), workdir=json.dumps(workdir), clone=json.dumps(clone))
    (task / "instruction.md").write_text(instruction.render(instance=row, working_dir=workdir))
    (task / "tests" / "gold.json").write_text(json.dumps({"file_changes": row["file_changes"]}))
    (task / "tests" / "score.py").write_text((HERE / "score.py").read_text())
    (task / "tests" / "test.sh").write_text("python3 /tests/score.py\n")
    (task / "task.toml").write_text(toml)  # last: it is what makes the directory a task


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--image", required=True, help="every task's image: a .sif or .sqsh file, or a reference")
    parser.add_argument(
        "--output", type=Path, default=Path("/tmp/platoon-critic/codescout/tasks"), help="the dataset's directory"
    )
    parser.add_argument("--dataset", default=DATASET, help="the Hugging Face dataset of issues and gold locations")
    parser.add_argument("--split", default="train")
    parser.add_argument("--limit", type=int, help="how many tasks to write (default: all)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from datasets import load_dataset

    rows = load_dataset(args.dataset, split=args.split)
    order = list(range(len(rows)))
    random.Random(args.seed).shuffle(order)
    instruction = Template((HERE / "user_prompt.j2").read_text())
    rows = rows.select(order[: args.limit])
    with ThreadPoolExecutor(32) as pool:
        for _ in pool.map(lambda row: write_task(row, args.output, args.image, instruction), rows):
            pass
    print(f"{len(rows)} tasks in {args.output}")


if __name__ == "__main__":
    main()
