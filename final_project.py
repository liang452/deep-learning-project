"""Command-line entry points for PACE jobs and the final-project notebook."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    sub = result.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare", help="Prepare all MUSDB songs and MUSAN noise")
    prepare.add_argument("--data-root", default="data")
    prepare.add_argument("--download", action="store_true")
    prepare.add_argument("--keep-archives", action="store_true")
    for command in ("train", "benchmark", "evaluate", "freeze", "analyze", "examples"):
        item = sub.add_parser(command)
        item.add_argument("--config", default="configs/final.json")
        if command in ("train", "benchmark", "evaluate", "examples"):
            item.add_argument("--data-root", default="data")
            item.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
            item.add_argument("--threads", type=int, default=4)
        if command in ("train", "benchmark"):
            item.add_argument("--variant", choices=("control", "vocal", "noise", "combined"), default="control")
            item.add_argument("--output", required=True)
            item.add_argument("--resume", action="store_true")
            item.add_argument("--stop-after-steps", type=int)
        if command == "benchmark":
            item.add_argument("--steps", type=int, default=20)
        if command in ("freeze", "evaluate", "examples"):
            item.add_argument("--run-root", default="outputs/final/training")
        if command == "evaluate":
            item.add_argument("--model", choices=("pretrained", "control", "vocal", "noise", "combined"), required=True)
            item.add_argument("--split", choices=("valid", "test"), default="valid")
            item.add_argument("--results-root", default="outputs/final/evaluation")
            item.add_argument("--shard-index", type=int, default=0)
            item.add_argument("--num-shards", type=int, default=1)
            item.add_argument("--max-conditions", type=int)
        if command == "analyze":
            item.add_argument("--results-root", default="outputs/final/evaluation")
            item.add_argument("--split", choices=("valid", "test"), default="test")
            item.add_argument("--output", default="outputs/final/report")
            item.add_argument("--allow-partial", action="store_true")
        if command == "examples":
            item.add_argument("--candidates", required=True)
            item.add_argument("--split", choices=("valid", "test"), default="test")
            item.add_argument("--output", default="outputs/final/report/listening")
            item.add_argument("--limit", type=int, default=2)
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "prepare":
        from final_data import prepare_full_data
        _, _, splits = prepare_full_data(args.data_root, args.download, args.keep_archives)
        import torch
        from final_training import load_train_model
        torch.hub.set_dir(str(Path(args.data_root) / "torch-cache"))
        load_train_model(torch.device("cpu"))
        print("Pretrained UMXHQ vocal weights are cached for the GPU jobs.")
        print(json.dumps({k: len(v) for k, v in splits.items()}, indent=2))
        return
    from final_config import load_config, atomic_json
    config = load_config(args.config)
    if args.command in ("train", "benchmark", "evaluate", "examples"):
        import torch
        if args.threads < 1:
            raise ValueError("threads must be positive")
        torch.set_num_threads(args.threads)
        torch.hub.set_dir(str(Path(args.data_root) / "torch-cache"))
        hq, noise = Path(args.data_root) / "musdb18-hq", Path(args.data_root) / "musan/noise"
    if args.command in ("train", "benchmark"):
        from final_training import train
        target_config = config
        if args.command == "benchmark":
            target_config = replace(config, max_steps=args.steps, validate_every=args.steps,
                                    checkpoint_every=args.steps)
        started = time.perf_counter()
        report = train(hq, noise, args.output, target_config, args.variant, args.device,
                       args.resume, args.stop_after_steps)
        if args.command == "benchmark":
            import pandas as pd
            history = pd.read_csv(Path(args.output) / "history.csv")
            seconds_per_step = history.training_seconds.sum() / args.steps
            per_validation = history.validation_seconds.mean()
            report.update({"benchmark_wall_seconds": time.perf_counter() - started,
                "seconds_per_training_step": seconds_per_step,
                "estimated_one_run_hours": (seconds_per_step * config.max_steps +
                    per_validation * ((config.max_steps + config.validate_every - 1) // config.validate_every)) / 3600,
                "note": "Estimate excludes queue waits, initial hashing/setup, and final grid evaluation"})
            atomic_json(Path(args.output) / "benchmark.json", report)
        print(json.dumps(report, indent=2))
    elif args.command == "freeze":
        from final_evaluation import freeze_selection
        print(json.dumps(freeze_selection(args.run_root, config), indent=2))
    elif args.command == "evaluate":
        from final_evaluation import evaluate
        frame = evaluate(hq, noise, args.run_root, args.results_root, config, args.model,
                         args.split, args.device, args.shard_index, args.num_shards, args.max_conditions)
        print(f"Saved {len(frame)} rows in this shard")
    elif args.command == "analyze":
        from final_analysis import analyze
        coverage, _, _ = analyze(args.results_root, args.split, args.output, args.allow_partial)
        print(coverage.to_string(index=False))
    elif args.command == "examples":
        from final_qualitative import export_examples
        export_examples(hq, noise, args.run_root, args.candidates, args.output,
                        config, args.split, args.device, args.limit)


if __name__ == "__main__":
    main()
