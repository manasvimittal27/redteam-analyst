"""Proposer -> skeptic -> judge, end to end. No LLM required.

    python -m redteam.pipeline                     # every scenario in data/quickbite/
    python -m redteam.pipeline --variant simpson_courier_pay

Ground truth is never read here.
"""

import argparse
from pathlib import Path

import duckdb
import pandas as pd

from redteam.judge import judge
from redteam.models import Insight, Judgement, Question
from redteam.proposer import propose
from redteam.questions import QUESTIONS
from redteam.skeptic import attack


def connect_parquet(variant_dir: Path) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    for f in sorted(Path(variant_dir).glob("*.parquet")):
        con.execute(f"CREATE VIEW {f.stem} AS SELECT * FROM read_parquet('{f.as_posix()}')")
    return con


def connect_frames(tables: dict[str, pd.DataFrame]) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    for name, df in tables.items():
        con.register(name, df)
    return con


def run(con: duckdb.DuckDBPyConnection, question: Question) -> tuple[Insight, Judgement]:
    insight = propose(con, question)
    return insight, judge(insight, attack(con, insight))


def report(variant: str, insight: Insight, j: Judgement) -> str:
    lines = [f"━━ {variant}", f"Q: {insight.question.text}", f"Claim: {insight.claim}",
             f"Verdict: {j.verdict}" + (f"  (robustness {j.robustness_score}, {j.band})" if j.robustness_score else "")]
    for c in j.checks:
        mark = {"pass": "✓", "fail": "✗", "abstain": "–"}[c.status]
        lines.append(f"  {mark} {c.name}{' [gate]' if c.gate else ''}: {c.summary}")
    lines.append(f"What would change my mind: {j.what_would_change_my_mind}")
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="all", choices=["all", *QUESTIONS])
    ap.add_argument("--data", type=Path, default=Path("data/quickbite"))
    args = ap.parse_args(argv)
    for v in (QUESTIONS if args.variant == "all" else [args.variant]):
        vdir = args.data / v
        if not vdir.exists():
            raise SystemExit(f"{vdir} not found: run `python -m redteam.data.generate` first")
        insight, j = run(connect_parquet(vdir), QUESTIONS[v])
        print(report(v, insight, j), end="\n\n")


if __name__ == "__main__":
    main()
