"""A step's batch as the trajectories of turns GAE runs over (:func:`collect`), from the tags
:class:`~platoon_critic.tags.Tags` wrote into its rows.

A trajectory may train as several rows: when a prompt does not extend the previous prompt and completion (a prefix
break in rendering, or a context compaction, after which the harness's prompt starts over from a summary), platoon
starts a new training sequence.  The rows of one trajectory share its tag (``_ppo_trajectory``) and are put back in
the order its calls were made (``_ppo_row``), so that GAE runs over the whole trajectory, never resetting at a row's
end.  Each turn is one model call: its action tokens in its row (``_ppo_calls``) and its reward (``_ppo_rewards``).  A
compaction's summary call is a turn like any other: it gets a value, no reward unless a span names one, and an
advantage of its own.

A turn trains only when its tokens include action tokens of the row's mask.  Rows without tags (those of environment
entries that PPO does not credit, in a mixture, and those of unscored agents) take no part.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from platoon_critic.gae import Turn
from platoon_critic.tags import CALLS, REWARDS, ROW, TRAJECTORY, is_tagged


@dataclass
class StepRows:
    """The rows of a step's batch that PPO credits, by their index in the batch (``rows``), and the trajectories of
    turns over them (each turn's ``row`` an index into ``rows``)."""

    rows: list[int] = field(default_factory=list)
    trajectories: list[list[Turn]] = field(default_factory=list)


def collect(datums: list) -> StepRows:
    """The trajectories of the batch ``datums`` (the module's docstring)."""

    step = StepRows()
    by_trajectory: dict[int, list[tuple[int, int]]] = {}  # a trajectory: (each row's place, its index in datums)
    for index, datum in enumerate(datums):
        if not is_tagged(datum):
            continue
        inputs = datum.loss_fn_inputs
        by_trajectory.setdefault(inputs[TRAJECTORY].data[0], []).append((inputs[ROW].data[0], index))
    for rows in by_trajectory.values():
        turns = []
        for _, index in sorted(rows):  # the trajectory's rows in the order its calls were made
            inputs = datums[index].loss_fn_inputs
            local = len(step.rows)
            step.rows.append(index)
            mask = inputs["mask"].to_numpy() > 0
            spans = inputs[CALLS].to_numpy().reshape(-1, 2)
            for (start, end), reward in zip(spans.tolist(), inputs[REWARDS].to_numpy().tolist(), strict=True):
                turns.append(Turn(row=local, start=start, end=end, train=bool(mask[start:end].any()), reward=reward))
        if turns:
            step.trajectories.append(turns)
    return step
