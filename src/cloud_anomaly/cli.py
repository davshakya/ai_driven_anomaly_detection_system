from __future__ import annotations

import argparse
from pathlib import Path

from cloud_anomaly.agent import MonitoringAgent
from cloud_anomaly.pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cloud anomaly detection and monitoring toolkit.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo_parser = subparsers.add_parser("demo", help="Generate synthetic metrics and run the full pipeline.")
    demo_parser.add_argument("--periods", type=int, default=480)
    demo_parser.add_argument("--frequency", default="5min")
    demo_parser.add_argument("--seed", type=int, default=42)
    demo_parser.add_argument("--output-dir", default="outputs")

    run_parser = subparsers.add_parser("run", help="Run the pipeline against an exported CSV file.")
    run_parser.add_argument("--input", required=True)
    run_parser.add_argument("--output-dir", default="outputs")

    agent_parser = subparsers.add_parser("agent", help="Collect live metrics from the current instance.")
    agent_parser.add_argument("--output", required=True)
    agent_parser.add_argument("--interval", type=int, default=60)
    agent_parser.add_argument("--iterations", type=int, default=1)
    agent_parser.add_argument("--instance-id", default=None)
    agent_parser.add_argument("--region", default="unknown-region")
    agent_parser.add_argument("--probe-url", default=None)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "demo":
        artifacts = run_pipeline(
            output_dir=args.output_dir,
            generate_demo_data=True,
            periods=args.periods,
            frequency=args.frequency,
            seed=args.seed,
        )
        print(artifacts.summary_path)
        return

    if args.command == "run":
        artifacts = run_pipeline(input_path=args.input, output_dir=args.output_dir)
        print(artifacts.summary_path)
        return

    if args.command == "agent":
        agent = MonitoringAgent(
            output_path=Path(args.output),
            instance_id=args.instance_id or Path.cwd().name,
            region=args.region,
            probe_url=args.probe_url,
        )
        agent.run(interval_seconds=args.interval, iterations=args.iterations)
        print(Path(args.output))
        return


if __name__ == "__main__":
    main()
