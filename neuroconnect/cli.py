"""Command-line interface for the NeuroConnectAI research pipeline."""

from __future__ import annotations

import argparse
from typing import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="neuroconnect",
        description=(
            "NeuroConnectAI: ABIDE I (C-PAC CC200) functional connectivity "
            "research pipeline."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_download = subparsers.add_parser(
        "download", help="Download ABIDE I C-PAC CC200 ROI time series via Nilearn."
    )
    p_download.add_argument(
        "--n-subjects",
        type=int,
        default=None,
        help="Optional limit on number of subjects to download (default: all).",
    )

    p_prepare = subparsers.add_parser(
        "prepare",
        help="Run QC, compute Fisher-z connectivity matrices, and create dataset splits.",
    )
    p_prepare.add_argument(
        "--n-subjects",
        type=int,
        default=None,
        help="Optional limit on number of subjects (default: all).",
    )

    p_train = subparsers.add_parser(
        "train",
        help="Train Dummy, SVM, MLP, MLP_no_dropout, PCA_MLP, and CNN models.",
    )
    p_train.add_argument("--epochs", type=int, default=100)
    p_train.add_argument("--batch-size", type=int, default=32)

    p_eval = subparsers.add_parser(
        "evaluate",
        help="Compute bootstrap ROC-AUC CIs, p-values, ROC curves, and confusion matrices.",
    )
    p_eval.add_argument("--bootstrap", type=int, default=2000)

    subparsers.add_parser(
        "site-test",
        help="Run leave-one-site-out (LOSO) SVM generalization benchmark.",
    )

    p_viz = subparsers.add_parser(
        "visualize",
        help="Generate group difference map, gradient x input attribution, and connectogram.",
    )
    p_viz.add_argument("--top-k", type=int, default=20)

    p_all = subparsers.add_parser(
        "run-all",
        help="Run the full pipeline: prepare -> train -> evaluate -> site-test -> visualize.",
    )
    p_all.add_argument("--n-subjects", type=int, default=None)
    p_all.add_argument("--epochs", type=int, default=100)
    p_all.add_argument("--batch-size", type=int, default=32)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "download":
        from neuroconnect.download import run_download

        run_download(n_subjects=args.n_subjects)
    elif args.command == "prepare":
        from neuroconnect.prepare import run_prepare

        run_prepare(n_subjects=args.n_subjects)
    elif args.command == "train":
        from neuroconnect.train import run_train

        run_train(epochs=args.epochs, batch_size=args.batch_size)
    elif args.command == "evaluate":
        from neuroconnect.evaluate import run_evaluate

        run_evaluate(n_bootstrap=args.bootstrap)
    elif args.command == "site-test":
        from neuroconnect.site_test import run_site_test

        run_site_test()
    elif args.command == "visualize":
        from neuroconnect.visualize import run_visualize

        run_visualize(top_k=args.top_k)
    elif args.command == "run-all":
        from neuroconnect.evaluate import run_evaluate
        from neuroconnect.prepare import run_prepare
        from neuroconnect.site_test import run_site_test
        from neuroconnect.train import run_train
        from neuroconnect.visualize import run_visualize

        run_prepare(n_subjects=args.n_subjects)
        run_train(epochs=args.epochs, batch_size=args.batch_size)
        run_evaluate()
        run_site_test()
        run_visualize()
    else:
        parser.error(f"Unknown command: {args.command}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
