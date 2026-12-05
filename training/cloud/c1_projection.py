import argparse
import json
import statistics
from pathlib import Path

from config import PRESETS

PRICES = (2.0, 3.0, 4.0)


def project(log_path, warm_skip=10, overhead=1.08):
    rows = [json.loads(line) for line in Path(log_path).read_text().splitlines() if line.strip()]
    rates = [r["tokens_per_second"] for r in rows if "tokens_per_second" in r and r.get("step", 0) > warm_skip]
    if not rates:
        raise SystemExit("no post-warmup throughput rows; run more benchmark steps")
    cfg = PRESETS["gpu_350m"]()
    total = cfg.batch_size * cfg.grad_accum_steps * cfg.block_size * cfg.max_iters
    rate = statistics.median(rates)
    hours = total / rate / 3600 * overhead
    return {"median_tokens_per_second": round(rate), "samples": len(rates), "total_tokens": total,
            "projected_gpu_hours": round(hours, 1),
            "projected_cost_usd": {f"{p:.2f}/h": round(hours * p) for p in PRICES},
            "overhead_factor": overhead}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--warm-skip", type=int, default=10)
    args = ap.parse_args(argv)
    print(json.dumps(project(args.log, args.warm_skip), indent=2))


if __name__ == "__main__":
    main()
