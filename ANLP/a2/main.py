#!/usr/bin/env python3
"""Entry point for Assignment 2 (Advanced NLP, Monsoon 2026).

Usage:
    python main.py part1 [--config configs/part1_moe_lr2p8e-3.yaml] [--variant moe_top1]
    python main.py part2 [--config configs/part2_full.yaml] [--optimizer muon]
    python main.py part3 --config configs/part3_decoding.yaml

Each subcommand loads its YAML config and hands off to the corresponding
entry point in src/part{1,2,3}. `--variant` / `--optimizer` run a single
ablation; without them, all variants/optimizers in the config run in order
(shared data prep is cached on disk, so single runs are incremental).
"""
from __future__ import annotations

import argparse

import yaml

PART1_VARIANTS = [
    "dense",            # variant 1: standard 2-layer MLP
    "moe_top1",         # variant 2: 4 experts, 1 active
    "moe_top2",         # variant 3: 4 experts, 2 active
    "moe_shared1_routed1",  # variant 4: 1 shared + 3 routed, 1 routed active
    "moe_top2_wide",    # variant 5: 4 experts, 2 active, active params == dense
]

PART2_OPTIMIZERS = ["adamw", "nadamw", "lion", "muon", "sophia"]


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def cmd_part1(args: argparse.Namespace) -> None:
    from src.part1.train import run

    cfg = load_config(args.config)
    variants = [args.variant] if args.variant else cfg.get("variants", PART1_VARIANTS)
    run(cfg, variants, cfg["output_dir"])


def cmd_part2(args: argparse.Namespace) -> None:
    from src.part2.train import run

    cfg = load_config(args.config)
    optimizers = [args.optimizer] if args.optimizer else cfg.get("optimizers_to_run", PART2_OPTIMIZERS)
    run(cfg, optimizers, cfg["output_dir"])


def cmd_part3(args: argparse.Namespace) -> None:
    from src.part3.eval import run

    cfg = load_config(args.config)
    run(cfg, cfg["output_dir"])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Assignment 2: MoE, optimizers, decoding strategies."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p1 = sub.add_parser("part1", help="train one (or all) FFN variants (MoE ablation)")
    p1.add_argument("--config", default="configs/part1_moe_lr2p8e-3.yaml")
    p1.add_argument("--variant", choices=PART1_VARIANTS, default=None,
                    help="run a single FFN variant instead of all of them")
    p1.set_defaults(func=cmd_part1)

    p2 = sub.add_parser("part2", help="train the dense model with one (or all) optimizers")
    p2.add_argument("--config", default="configs/part2_full.yaml")
    p2.add_argument("--optimizer", choices=PART2_OPTIMIZERS, default=None,
                    help="run a single optimizer instead of all of them")
    p2.set_defaults(func=cmd_part2)

    p3 = sub.add_parser("part3", help="decoding-strategy evaluation on ROCStories")
    p3.add_argument("--config", default="configs/part3_decoding.yaml")
    p3.set_defaults(func=cmd_part3)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
