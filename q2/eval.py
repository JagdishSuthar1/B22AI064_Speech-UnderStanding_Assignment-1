from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OFFICIAL_DIR = ROOT / "official_impl"
DEFAULT_CONFIG = OFFICIAL_DIR / "configs" / "ECAPA_SFAP_AE.yaml"


def ensure_dir(path: Path) -> None:
	path.mkdir(parents=True, exist_ok=True)


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Q2 evaluation wrapper")
	parser.add_argument("--run_name", type=str, required=True)
	parser.add_argument("--checkpoint", type=Path, required=True)
	parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
	parser.add_argument("--eval_frames", type=int, default=400)
	parser.add_argument("--test_list", type=Path, default=OFFICIAL_DIR / "datasets" / "manifests" / "veri_test_cleaned.txt")
	parser.add_argument("--test_path", type=Path, default=OFFICIAL_DIR / "datasets" / "voxceleb1")
	parser.add_argument("--save_scores", action="store_true")
	return parser.parse_args()


def main() -> None:
	args = parse_args()

	run_dir = ROOT / "results" / "eval" / args.run_name
	metrics_dir = ROOT / "results" / "metrics"
	ensure_dir(run_dir)
	ensure_dir(metrics_dir)

	cmd = [
		sys.executable,
		"trainSpeakerNet.py",
		"--eval",
		"--config",
		str(args.config),
		"--initial_model",
		str(args.checkpoint),
		"--save_path",
		str(run_dir),
		"--eval_frames",
		str(args.eval_frames),
		"--test_list",
		str(args.test_list),
		"--test_path",
		str(args.test_path),
	]

	print("[Q2] Launching evaluation:")
	print(" ".join(cmd))
	result = subprocess.run(
		cmd,
		cwd=str(OFFICIAL_DIR),
		check=True,
		capture_output=True,
		text=True,
	)

	print(result.stdout)
	if result.stderr.strip():
		print("[stderr]")
		print(result.stderr)

	# Parse VEER and MinDCF from final line style in official code.
	veer = None
	mindcf = None
	for line in result.stdout.splitlines():
		line = line.strip()
		if "VEER" in line and "MinDCF" in line:
			parts = line.replace(",", " ").split()
			for i, token in enumerate(parts):
				if token == "VEER" and i + 1 < len(parts):
					try:
						veer = float(parts[i + 1])
					except ValueError:
						pass
				if token == "MinDCF" and i + 1 < len(parts):
					try:
						mindcf = float(parts[i + 1])
					except ValueError:
						pass

	metrics = {
		"run_name": args.run_name,
		"checkpoint": str(args.checkpoint),
		"veer_percent": veer,
		"mindcf": mindcf,
		"config": str(args.config),
		"eval_frames": args.eval_frames,
	}

	out_file = metrics_dir / f"{args.run_name}.json"
	with out_file.open("w", encoding="utf-8") as f:
		json.dump(metrics, f, indent=2)

	print(f"[Q2] Metrics saved to: {out_file}")


if __name__ == "__main__":
	main()
