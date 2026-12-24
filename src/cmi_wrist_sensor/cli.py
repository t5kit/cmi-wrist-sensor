"""Command line: cmi <command>

  cmi download                     fetch the competition files
  cmi split [--force]              build and freeze the CV folds (folds.csv); run once
  cmi preprocess --exp <yaml>      train.csv -> per-sequence feature caches (IMU only / all sensors)
  cmi train --exp <yaml>           cross-validate both views, log the result, fit the final models
  cmi predict --exp <yaml>         a CSV of sequences (default: test.csv) -> predictions.csv
  cmi results                      list logged experiments
  cmi kaggle <deps|build|push|status|fetch> --exp <yaml>
  cmi kaggle <sub-build|sub-push|sub-status|submit> --exp <yaml>
                                   run preprocess + train as a private Kaggle notebook (CPU)

Common option: --paths kaggle (default: local). --exp / --paths accept short names or file paths.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

from cmi_wrist_sensor.config import load_config


def cmd_download(args: argparse.Namespace) -> int:
    import importlib.util

    if importlib.util.find_spec("kaggle") is None:
        print("The kaggle package is required: `uv sync` (dev) or `pip install kaggle six`")
        return 1
    cfg = load_config(paths=args.paths)
    out = cfg.data_root
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "kaggle", "competitions", "download"]
    cmd += ["-c", cfg["competition"]["kaggle_slug"], "-p", str(out)]
    if subprocess.run(cmd, check=False).returncode != 0:
        print(
            "Download failed. Join the competition, accept its rules and check ~/.kaggle/kaggle.json"
        )
        return 1
    for z in out.glob("*.zip"):
        with zipfile.ZipFile(z) as zf:
            zf.extractall(out)
        print(f"Extracted {z.name} (zip kept)")
    return 0


def cmd_split(args: argparse.Namespace) -> int:
    from cmi_wrist_sensor.data import load_train, sequence_table
    from cmi_wrist_sensor.evaluation import check_no_group_leak, make_folds

    cfg = load_config(paths=args.paths)
    if cfg.folds_csv.exists() and not args.force:
        print(f"Already exists (frozen): {cfg.folds_csv}")
        return 0
    seqs = sequence_table(load_train(cfg), cfg)
    folds = make_folds(seqs, n_splits=cfg["cv"]["n_splits"], seed=cfg["cv"]["seed"])
    check_no_group_leak(seqs, folds)
    cfg.folds_csv.parent.mkdir(parents=True, exist_ok=True)
    folds.to_csv(cfg.folds_csv, index=False)
    print(f"Created {cfg.folds_csv}")
    print(folds["fold"].value_counts().sort_index().rename("sequences").to_string())
    return 0


def cmd_preprocess(args: argparse.Namespace) -> int:
    from cmi_wrist_sensor.preprocess import run_preprocess

    run_preprocess(load_config(args.exp, paths=args.paths), overwrite=args.overwrite)
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from cmi_wrist_sensor.train import run_cv

    run_cv(load_config(args.exp, paths=args.paths), log=not args.no_log)
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    from cmi_wrist_sensor.predict import run_predict

    run_predict(
        load_config(args.exp, paths=args.paths),
        input_csv=Path(args.input) if args.input else None,
        demographics_csv=Path(args.demographics) if args.demographics else None,
        output=Path(args.output) if args.output else None,
        model_path=Path(args.model) if args.model else None,
    )
    return 0


def cmd_results(args: argparse.Namespace) -> int:
    from cmi_wrist_sensor.tracking import load_results

    rows = load_results()
    if not rows:
        print("No results yet (experiments/results.jsonl)")
        return 0
    for r in rows:
        score = "-" if r["cv_score"] is None else f"{r['cv_score']:.4f}"
        detail = (r.get("config") or {}).get("scores", {})
        extra = " ".join(f"{k}={v:.4f}" for k, v in detail.items())
        print(f"{r['timestamp']}  {r['experiment']:<28} {r['status']:<10} {score}  {extra}")
    return 0


def cmd_kaggle(args: argparse.Namespace) -> int:
    from cmi_wrist_sensor import kaggle_job, kaggle_submit

    cfg = load_config(args.exp)  # local paths: folds.csv and outputs/ live on this machine
    if args.action == "sub-build":
        kaggle_submit.build_submission(cfg, args.exp)
        return 0
    if args.action == "sub-push":
        return kaggle_submit.push_submission(cfg, args.exp)
    if args.action == "sub-status":
        return kaggle_submit.submission_status(cfg)
    if args.action == "submit":
        return kaggle_submit.submit(cfg)
    if args.action == "deps":
        return kaggle_job.push_deps()
    if args.action == "build":
        kaggle_job.build_job(cfg, args.exp)
        return 0
    if args.action == "push":
        return kaggle_job.push_job(cfg, args.exp, gpu=args.gpu)
    if args.action == "status":
        return kaggle_job.job_status(cfg)
    return kaggle_job.fetch_output(cfg)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cmi", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, fn, *, exp: bool = False):
        p = sub.add_parser(name)
        p.add_argument("--paths", default="local", help="paths config: local / kaggle / a file")
        if exp:
            p.add_argument("--exp", required=True, help="experiment config (short name or file)")
        p.set_defaults(func=fn)
        return p

    add("download", cmd_download)
    add("split", cmd_split).add_argument(
        "--force", action="store_true", help="rebuild folds (avoid)"
    )
    add("preprocess", cmd_preprocess, exp=True).add_argument("--overwrite", action="store_true")
    add("train", cmd_train, exp=True).add_argument("--no-log", action="store_true")
    p = add("predict", cmd_predict, exp=True)
    p.add_argument("--input", help="CSV of sequences (default: test.csv)")
    p.add_argument("--demographics", help="CSV of subjects (default: test_demographics.csv)")
    p.add_argument("--output", help="default: outputs/<exp>/predictions.csv")
    p.add_argument("--model", help="default: outputs/<exp>/model.joblib")
    add("results", cmd_results)
    p = sub.add_parser("kaggle", help="run preprocess + train as a private Kaggle notebook")
    p.add_argument(
        "action",
        choices=[
            "deps",
            "build",
            "push",
            "status",
            "fetch",
            "sub-build",
            "sub-push",
            "sub-status",
            "submit",
        ],
    )
    p.add_argument("--gpu", action="store_true", help="allow GPU quota (push only)")
    p.add_argument("--exp", required=True, help="experiment config (short name or file)")
    p.set_defaults(func=cmd_kaggle)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
