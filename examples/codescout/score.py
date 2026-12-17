"""CodeScout's reward, which each task's ``tests/test.sh`` computes in the task's sandbox.

reward = file F1 + module F1 + entity F1 (each weighted 1) when the agent submitted exactly one ``localization_finish``
call, plus 1 when it finished in exactly ``TURN_BONUS_TURNS`` model turns; an episode that did not finish scores 0.

Reads what the harness's runner wrote (``/tmp/platoon-codescout/result.json``) and the task's gold locations
(``gold.json`` beside this file), and writes ``/logs/verifier/reward.json``.  A runner that failed (a model call or a
tool raised) measures nothing of the policy: no reward file is written, which platoon takes for an error and does not
train.  ``make_tasks.py`` copies this file into every task; it runs on the image's ``python3``, standard library only.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path

TURN_BONUS_TURNS = 4  # the turn budget the system prompt states
RESULT_FILE = Path("/tmp/platoon-codescout/result.json")  # run_codescout.py's --result-file
REWARD_FILE = Path("/logs/verifier/reward.json")


def parse_structured_outputs(structured_locations: Sequence[dict]) -> tuple[list[str], list[str], list[str]]:
    """Convert structured locations into file, module, and entity labels."""
    files: set[str] = set()
    modules: set[str] = set()
    entities: set[str] = set()

    for location in structured_locations:
        file_path = location.get("file")
        class_name = location.get("class_name")
        function_name = location.get("function_name")
        if not isinstance(file_path, str) or not file_path.strip():
            return [], [], []

        files.add(file_path)
        if class_name:
            modules.add(f"{file_path}:{class_name}")
        elif function_name:
            modules.add(f"{file_path}:{function_name}")

        if class_name and function_name:
            entities.add(f"{file_path}:{class_name}.{function_name}")
        elif function_name:
            entities.add(f"{file_path}:{function_name}")

    return list(files), list(modules), list(entities)


def compute_f1_score(predicted: Sequence[str], expected: Sequence[str]) -> float:
    """Exact-match F1, zero for empty ground truth."""
    predicted_set = set(predicted)
    expected_set = set(expected)
    if not expected_set:
        return 0.0
    true_positives = len(predicted_set & expected_set)
    precision = true_positives / len(predicted_set) if predicted_set else 0.0
    recall = true_positives / len(expected_set)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def multilevel_localization_f1_reward(
    instance: dict,
    structured_locations: list[dict] | None = None,
    file_level_weight: float = 1.0,
    module_level_weight: float = 1.0,
    entity_level_weight: float = 1.0,
) -> tuple[float, dict[str, float]]:
    """Score submitted locations against file/module/entity ground truth."""
    if structured_locations is None:
        return 0.0, {"file_reward": 0.0, "module_reward": 0.0, "entity_reward": 0.0}

    expected_files: set[str] = set()
    expected_modules: set[str] = set()
    expected_entities: set[str] = set()
    for file_change in instance.get("file_changes", []) or []:
        if file_change.get("file"):
            expected_files.add(file_change["file"])
        changes = file_change.get("changes") or {}
        expected_modules.update(changes.get("edited_modules") or [])
        expected_entities.update(changes.get("edited_entities") or [])

    predicted_files, predicted_modules, predicted_entities = parse_structured_outputs(structured_locations)
    file_score = compute_f1_score(predicted_files, expected_files)
    module_score = compute_f1_score(predicted_modules, expected_modules)
    entity_score = compute_f1_score(predicted_entities, expected_entities)
    reward = file_score * file_level_weight + module_score * module_level_weight + entity_score * entity_level_weight
    return reward, {"file_reward": file_score, "module_reward": module_score, "entity_reward": entity_score}


def codescout_reward(
    instance: dict, result: dict, turn_bonus_turns: int | None = TURN_BONUS_TURNS
) -> tuple[float, dict[str, float]]:
    """The episode's reward from the runner's result (``status``, ``num_turns``, ``locations``); ``turn_bonus_turns``
    None gives no turn bonus."""

    num_turns = int(result.get("num_turns") or 0)
    components: dict[str, float] = {
        "num_turns": float(num_turns),
        "turn_bonus": 0.0,
        "localization_f1": 0.0,
        "file_reward": 0.0,
        "module_reward": 0.0,
        "entity_reward": 0.0,
        "submitted": 0.0,
    }
    if result.get("status") != "finished":
        return 0.0, components
    turn_bonus = 1.0 if turn_bonus_turns is not None and num_turns == turn_bonus_turns else 0.0
    components["turn_bonus"] = turn_bonus
    locations = result.get("locations")
    if locations is None:
        return turn_bonus, components
    f1, levels = multilevel_localization_f1_reward(instance, locations)
    components.update(levels)
    components["localization_f1"] = f1
    components["submitted"] = 1.0
    return turn_bonus + f1, components


def main() -> None:
    result = json.loads(RESULT_FILE.read_text())
    if result.get("exit_code") == 1 and result.get("error"):
        sys.exit(f"the runner failed: {result['error']}")
    gold = json.loads((Path(__file__).parent / "gold.json").read_text())
    reward, components = codescout_reward(gold, result)
    REWARD_FILE.write_text(json.dumps({"reward": reward, **components}))


if __name__ == "__main__":
    main()
