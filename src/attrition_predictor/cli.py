"""Command-line interface for dataset acquisition, training, and single-record prediction."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from attrition_predictor.config import load_config, setup_logging
from attrition_predictor.data.loader import download_ibm_hr_dataset
from attrition_predictor.models.predict import AttritionPredictor
from attrition_predictor.models.train import train_and_evaluate


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="attrition",
        description="Employee Attrition Predictor CLI (data, train, predict).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    dl = sub.add_parser("download-data", help="Download public IBM HR Attrition CSV.")
    dl.add_argument("--output", type=str, default=None, help="Target CSV output path.")
    dl.add_argument("--config", type=str, default=None, help="Optional YAML config path.")

    tr = sub.add_parser("train", help="Run leak-free CV benchmarking, training, and reporting.")
    tr.add_argument("--csv", type=str, default=None, help="Path to HR-Employee-Attrition.csv.")
    tr.add_argument("--config", type=str, default=None, help="Optional YAML config path.")
    tr.add_argument(
        "--no-charts",
        action="store_true",
        help="Skip generating PNG plots during training.",
    )

    pr = sub.add_parser("predict", help="Score a JSON employee profile from file or inline JSON.")
    pr.add_argument("--input-json", type=str, required=True, help="JSON string or path to JSON.")
    pr.add_argument("--model", type=str, default=None, help="Optional model artifact path.")
    pr.add_argument("--top-n", type=int, default=5, help="Number of SHAP drivers to return.")

    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute CLI subcommand."""
    setup_logging()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "download-data":
        cfg = load_config(args.config)
        path = download_ibm_hr_dataset(output_path=args.output, config=cfg)
        print(f"Dataset saved to: {path}")
        return 0

    if args.command == "train":
        metadata = train_and_evaluate(
            csv_path=args.csv,
            config_path=args.config,
            generate_charts=not args.no_charts,
        )
        print(json.dumps(metadata, indent=2))
        return 0

    if args.command == "predict":
        raw_arg = args.input_json
        candidate_path = Path(raw_arg)
        payload_text = (
            candidate_path.read_text(encoding="utf-8") if candidate_path.exists() else raw_arg
        )
        payload = json.loads(payload_text)
        predictor = AttritionPredictor.from_artifact(model_path=args.model)
        result = predictor.predict_one(payload, top_n=args.top_n)
        result.pop("explanation", None)
        print(json.dumps(result, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
