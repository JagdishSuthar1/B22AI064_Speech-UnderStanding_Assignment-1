from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List


ROOT = Path(__file__).resolve().parent
OFFICIAL_DIR = ROOT / "official_impl"
DEFAULT_CONFIG = OFFICIAL_DIR / "configs" / "ECAPA_SFAP_AE.yaml"
RESULTS_DIR = ROOT / "results"
RUNS_META = RESULTS_DIR / "runs_metadata.json"


def ensure_dir(path: Path) -> None:
	path.mkdir(parents=True, exist_ok=True)


def save_run_metadata(meta: Dict) -> None:
	ensure_dir(RESULTS_DIR)
	if RUNS_META.exists():
		with RUNS_META.open("r", encoding="utf-8") as f:
			data = json.load(f)
	else:
		data = {"runs": []}
	data["runs"].append(meta)
	with RUNS_META.open("w", encoding="utf-8") as f:
		json.dump(data, f, indent=2)


def build_command(args: argparse.Namespace) -> List[str]:
	save_path = ROOT / "results" / "checkpoints" / args.run_name
	ensure_dir(save_path)

	# Preset knobs for each experiment type.
	mode_overrides = {
		"baseline": {"adv_alpha": "0.0", "disc_iteration": "1"},
		"proposed": {"adv_alpha": "0.5", "disc_iteration": "5"},
		"improved": {"adv_alpha": "0.35", "disc_iteration": "3"},
	}

	selected = mode_overrides[args.mode]

	cmd = [
		sys.executable,
		"trainSpeakerNet.py",
		"--config",
		str(args.config),
		"--save_path",
		str(save_path),
		"--seed",
		str(args.seed),
		"--max_epoch",
		str(args.max_epoch),
		"--test_interval",
		str(args.test_interval),
		"--adv_alpha",
		selected["adv_alpha"],
		"--disc_iteration",
		selected["disc_iteration"],
		"--train_list",
		str(args.train_list),
		"--test_list",
		str(args.test_list),
		"--train_path",
		str(args.train_path),
		"--test_path",
		str(args.test_path),
	]

	if args.batch_size is not None:
		cmd.extend(["--batch_size", str(args.batch_size)])
	if args.initial_model:
		cmd.extend(["--initial_model", str(args.initial_model)])
	if args.eval_frames is not None:
		cmd.extend(["--eval_frames", str(args.eval_frames)])
	if args.max_frames is not None:
		cmd.extend(["--max_frames", str(args.max_frames)])
	if args.no_augment:
		cmd.extend(["--augment", "False"])
	if args.mixedprec:
		cmd.append("--mixedprec")
	if args.distributed:
		cmd.append("--distributed")

	return cmd


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Q2 training wrapper")
	parser.add_argument("--mode", choices=["baseline", "proposed", "improved"], required=True)
	parser.add_argument("--run_name", type=str, required=True)
	parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
	parser.add_argument("--seed", type=int, default=42)
	parser.add_argument("--max_epoch", type=int, default=30)
	parser.add_argument("--test_interval", type=int, default=1)
	parser.add_argument("--batch_size", type=int, default=None)
	parser.add_argument("--eval_frames", type=int, default=400)
	parser.add_argument("--max_frames", type=int, default=200)
	parser.add_argument("--train_list", type=Path, default=OFFICIAL_DIR / "datasets" / "manifests" / "train_list.txt")
	parser.add_argument("--test_list", type=Path, default=OFFICIAL_DIR / "datasets" / "manifests" / "veri_test_cleaned.txt")
	parser.add_argument("--train_path", type=Path, default=OFFICIAL_DIR / "datasets" / "voxceleb2")
	parser.add_argument("--test_path", type=Path, default=OFFICIAL_DIR / "datasets" / "voxceleb1")
	parser.add_argument("--initial_model", type=Path, default=None)
	parser.add_argument("--mixedprec", action="store_true")
	parser.add_argument("--distributed", action="store_true")
	parser.add_argument("--no_augment", action="store_true")
	return parser.parse_args()


def main() -> None:
	args = parse_args()

	ensure_dir(ROOT / "results" / "checkpoints")
	ensure_dir(ROOT / "results" / "logs")

	cmd = build_command(args)

	run_meta = {
		"run_name": args.run_name,
		"mode": args.mode,
		"seed": args.seed,
		"max_epoch": args.max_epoch,
		"test_interval": args.test_interval,
		"config": str(args.config),
		"command": " ".join(cmd),
	}
	save_run_metadata(run_meta)

	print("[Q2] Launching training run:")
	print(" ".join(cmd))
	subprocess.run(cmd, cwd=str(OFFICIAL_DIR), check=True)


if __name__ == "__main__":
	main()
