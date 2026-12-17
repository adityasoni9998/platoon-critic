"""``platoon-critic train <config> [key=value ...]``: train a critic alone, on recorded rollouts
(:mod:`platoon_critic.offline`).  The overrides are written as ``platoon train``'s; a configuration error
exits with 78, as platoon's do."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys

from platoon.train.supervise import EXIT_CONFIG
from platoon.utils.config import ConfigError, resolve_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="platoon-critic", description="Train a critic for Platoon.")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("train", help="train a critic on recorded rollouts, without a policy")
    command.add_argument("config", help="the YAML config (platoon_critic.offline.config.TrainCriticConfig)")
    command.add_argument("overrides", nargs="*", metavar="key=value", help="settings that override the config's")
    args = parser.parse_args(argv)

    from platoon_critic.offline.config import TrainCriticConfig
    from platoon_critic.offline.train import train

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        asyncio.run(train(resolve_config(args.config, args.overrides, TrainCriticConfig).config))
    except ConfigError as error:
        print(f"platoon-critic: {error}", file=sys.stderr)
        return EXIT_CONFIG
    return 0


if __name__ == "__main__":
    sys.exit(main())
