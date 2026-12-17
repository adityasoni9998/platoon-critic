"""platoon-critic: PPO with a critic for platoon's ``rl`` trainer, as a step hook, a batch transform and a credit
estimator.

``hook`` holds the step hook, ``platoon_critic:PPOHook``, which owns the critic: it adds the PPO transform to the
trainer's batch transforms, awaits the critic's training as each step ends, and saves and restores the critic with the
run's checkpoints.  ``transform`` holds that transform, which credits each step's batch: the critic's forward, GAE and
whitening over the batch, and the critic's training round, started beside the policy's update.  ``tags`` holds the
credit estimator, ``credit: platoon_critic:Tags``, which tags each row with its place in its trajectory as its group
settles, since the transform sees plain datums.  Their parts: ``trajectories`` rebuilds a batch's trajectories from
the tags, ``gae`` computes advantages and value targets in numpy alone, ``critic`` is the client of the critic's Tinker
server, and ``config`` holds the options.  A config uses them as

    environments:
      - ...
        credit: platoon_critic:Tags
        credit_options: {reward_mode: turn}
    trainer_options:
      hooks:
        - hook: platoon_critic:PPOHook
          options: {critic: {url: http://node:10614}, ...}

They build on platoon's experimental step-hook and credit APIs and on its ``rl`` trainer's batch transforms, which a
minor release of platoon may change: this package pins the release it is built against.
"""

from platoon_critic.config import CriticConfig, PPOConfig, TagsOptions, parse_config, parse_tags_options
from platoon_critic.hook import PPOHook
from platoon_critic.tags import Tags
from platoon_critic.transform import PPOTransform

__all__ = [
    "CriticConfig",
    "PPOConfig",
    "PPOHook",
    "PPOTransform",
    "Tags",
    "TagsOptions",
    "parse_config",
    "parse_tags_options",
]
