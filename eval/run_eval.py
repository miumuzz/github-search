#!/usr/bin/env python
"""Gold-set evaluation for github_search (recall@k / MRR / anchor positions).

Usage:
    python eval/run_eval.py --no-ai
    python eval/run_eval.py --only q1 --no-ai
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import Config  # noqa: E402
from core.search import run_search  # noqa: E402


def evaluate_query(spec: dict, config: Config, use_ai: bool, sort_mode: str = "relevance") -> dict:
    started = time.time()
    result = run_search(spec["query"], config, use_ai=use_ai, sort_mode=sort_mode)
    ranked = [item["full_name"].lower() for item in result["results"]]
    anchors = [anchor.lower() for anchor in spec["anchors"]]
    ranks = {}
    for anchor in anchors:
        ranks[anchor] = (ranked.index(anchor) + 1) if anchor in ranked else None

    recall = {}
    for k in spec.get("k", [10, 20]):
        hits = sum(1 for rank in ranks.values() if rank is not None and rank <= k)
        recall[str(k)] = round(hits / len(anchors), 3) if anchors else 0.0
    first_rank = min((rank for rank in ranks.values() if rank is not None), default=None)

    return {
        "id": spec["id"],
        "query": spec["query"],
        "anchor_count": len(anchors),
        "recall_at": recall,
        "mrr": round(1.0 / first_rank, 3) if first_rank else 0.0,
        "first_anchor_rank": first_rank,
        "anchor_ranks": ranks,
        "top20": [
            {"rank": item["rank"], "full_name": item["full_name"], "relevance": item.get("relevance_score")}
            for item in result["results"]
        ],
        "warnings": result["warnings"],
        "stats": result["stats"],
        "elapsed_s": round(time.time() - started, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run gold-set evaluation")
    parser.add_argument("--queries", default=str(Path(__file__).parent / "queries.json"))
    parser.add_argument("--no-ai", action="store_true", help="skip LLM, use rules only")
    parser.add_argument("--sort", default="relevance", help="ai / relevance / stars / updated")
    parser.add_argument("--only", default="", help="evaluate only this query id")
    parser.add_argument("--out", default="", help="report path (default: eval/reports/eval-<timestamp>.json)")
    args = parser.parse_args()

    spec = json.loads(Path(args.queries).read_text(encoding="utf-8"))
    config = Config.from_env()
    use_ai = not args.no_ai
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "use_ai": use_ai and config.llm_configured,
        "llm_configured": config.llm_configured,
        "sort_mode": args.sort,
        "queries": [],
    }

    for query_spec in spec["queries"]:
        if args.only and query_spec["id"] != args.only:
            continue
        item = evaluate_query(query_spec, config, use_ai, sort_mode=args.sort)
        report["queries"].append(item)
        print(
            f"[{item['id']}] recall@10={item['recall_at'].get('10')} "
            f"recall@20={item['recall_at'].get('20')} MRR={item['mrr']} "
            f"first_anchor_rank={item['first_anchor_rank']}"
        )
        missing = [name for name, rank in item["anchor_ranks"].items() if rank is None]
        if missing:
            print("  missing:", ", ".join(missing))

    out = Path(args.out) if args.out else (
        Path(__file__).parent / "reports" / f"eval-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved:", out)


if __name__ == "__main__":
    main()
