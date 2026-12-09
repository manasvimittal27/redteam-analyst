"""Write QuickBite variants to Parquet, with ground truth sealed in a separate folder.

    python -m redteam.data.generate                  # all variants, default config
    python -m redteam.data.generate --variant simpson_courier_pay --seed 7

Data goes to data/quickbite/<variant>/<table>.parquet (git-ignored: regenerate it).
Ground truth goes to ground_truth/<variant>.json. Only the evaluation harness may
read ground truth; it must never be passed to the proposer, skeptic or judge.
"""

import argparse
import json
from pathlib import Path

import duckdb

from redteam.data.quickbite import VARIANTS, Config, make_variant


def write_variant(name: str, cfg: Config, out_dir: Path, truth_dir: Path) -> dict[str, int]:
    tables, truth = make_variant(name, cfg)
    vdir = out_dir / name
    vdir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    for table, df in tables.items():
        con.register("df", df)
        con.execute(f"COPY df TO '{(vdir / f'{table}.parquet').as_posix()}' (FORMAT parquet)")
        con.unregister("df")
    con.close()
    truth_dir.mkdir(parents=True, exist_ok=True)
    (truth_dir / f"{name}.json").write_text(json.dumps(truth, indent=2, default=str))
    return {table: len(df) for table, df in tables.items()}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="all", choices=["all", *VARIANTS])
    ap.add_argument("--seed", type=int, default=Config.seed)
    ap.add_argument("--out", type=Path, default=Path("data/quickbite"))
    ap.add_argument("--truth-dir", type=Path, default=Path("ground_truth"))
    args = ap.parse_args(argv)

    cfg = Config(seed=args.seed)
    names = list(VARIANTS) if args.variant == "all" else [args.variant]
    for name in names:
        counts = write_variant(name, cfg, args.out, args.truth_dir)
        print(f"{name:30s} " + "  ".join(f"{t}={n:,}" for t, n in counts.items()))
    print(f"\nData -> {args.out}/   Ground truth (sealed) -> {args.truth_dir}/")


if __name__ == "__main__":
    main()
