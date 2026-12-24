import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import load_nids_config
from src.engine import HybridNIDSEngine
from src.explainer import AlertExplainer


def load_flows(path: Path, limit: int | None = None) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        df = pd.read_parquet(path)
    elif suffix == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported input format '{suffix}'. Use .parquet or .csv.")
    if limit is not None and limit > 0:
        df = df.iloc[:limit]
    return df.reset_index(drop=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.cli",
        description="Run the 4-tier hybrid NIDS engine and optional alert explainability.",
    )
    parser.add_argument("--input", type=Path, required=True, help="Path to .parquet or .csv flow file.")
    parser.add_argument("--limit", type=int, default=None, help="Optional maximum number of flows to score.")
    parser.add_argument("--explain", action="store_true", help="Generate JSON alert cards for triggered alerts.")
    parser.add_argument(
        "--include-watchlist",
        action="store_true",
        help="Include LOW (watchlist) flows when generating alert cards.",
    )
    parser.add_argument("--max-alerts", type=int, default=20, help="Maximum number of alert cards to explain.")
    parser.add_argument("--top-k", type=int, default=5, help="Top features per alert card explanation.")
    parser.add_argument("--output", type=Path, default=None, help="Optional path to save JSON report.")
    parser.add_argument("--strict-finite", action="store_true", help="Fail if NaN or Inf values appear in features.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_nids_config()
    engine = HybridNIDSEngine(config)
    df = load_flows(args.input, limit=args.limit)

    if args.explain:
        explainer = AlertExplainer(engine)
        res, cards = explainer.explain_alerts(
            df,
            include_watchlist=args.include_watchlist,
            top_k=args.top_k,
            max_alerts=args.max_alerts,
            strict_finite=args.strict_finite,
        )
    else:
        res = engine.predict_batch(df, strict_finite=args.strict_finite)
        cards = []

    summary: dict[str, Any] = {
        "input_file": str(args.input),
        "n_flows": res.n_flows,
        "tier_counts": res.tier_counts(),
        "latency": {
            "brain1_ms_per_1k": round(res.brain1_ms_per_1k, 3),
            "brain2_ms_per_1k": round(res.brain2_ms_per_1k, 3),
            "total_ms_per_1k": round(res.total_ms_per_1k, 3),
            "flows_per_sec": round(res.flows_per_sec, 1),
        },
    }
    if args.explain:
        summary["explained_alert_count"] = len(cards)
        summary["alerts"] = cards

    print(
        f"Scored {res.n_flows:,} flows in {res.total_sec:.3f}s "
        f"({res.total_ms_per_1k:.2f} ms/1k | {res.flows_per_sec:,.0f} flows/sec)"
    )
    print(f"Tiers: {summary['tier_counts']}")

    if args.explain and cards:
        print(f"Generated {len(cards)} alert cards (showing first):")
        print(json.dumps(cards[0], indent=2))

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"Saved report to {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())