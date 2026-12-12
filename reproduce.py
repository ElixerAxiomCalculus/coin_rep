"""Reproduce the Gupta Archer coin attribution experiments."""
import argparse
import importlib
import json
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

sys.dont_write_bytecode = True

from reprolib import data, runtime
from reprolib.files import ROOT, add_historical_imports, writable, write_json

EXPERIMENTS = ("evaluate-preprocessing", "evaluate-image-ablation",
               "evaluate-stage1", "evaluate-stage2", "evaluate-reserve")
COMMANDS = ("doctor", "verify-package", "verify-source", "acquire-data", "prepare-data", "verify-data", "verify-reference-results",
            "smoke-test", *EXPERIMENTS, "compare-results", "generate-figures", "all")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "generated" / "data")
    parser.add_argument("--prepared-dir", type=Path, default=ROOT / "generated" / "prepared")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "generated" / "runs")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "generated" / "models")
    parser.add_argument("--baseline-run-dir", type=Path, help="Compare with a prior clean run instead of the archive")
    parser.add_argument("--comparison-stages", nargs="+", choices=EXPERIMENTS,
                        help="Explicitly restrict comparison to the named experiments")
    parser.add_argument("--run-dir", type=Path, help="Read completed runs from this directory for comparison")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "generated" / "feature_cache")
    parser.add_argument("--dino-repo", type=Path)
    parser.add_argument("--data-archive", type=Path)
    parser.add_argument("--esrgan-weights", type=Path)
    parser.add_argument("--extra-variants", action="store_true")
    parser.add_argument("--image-variants", nargs="+", default=["RAW_RGB", "CLAHE_GRAY", "GRAY", "BICUBIC_RGB_X4", "BICUBIC_CLAHE_X4"])
    parser.add_argument("--cache", action="store_true", help="Enable reusable feature caches")
    parser.add_argument("--no-cache", dest="cache", action="store_false")
    parser.set_defaults(cache=False)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--acknowledge-reused-reserve", action="store_true",
                        help="Confirm this is reproduction on a previously examined internal reserve")
    parser.add_argument("--authorised-figure1", action="store_true",
                        help="Confirm permission to create the annotated specimen figure")
    parser.add_argument("--figure1-specimen", default="G0000_71261835532a")
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.command in {"evaluate-reserve", "all"} and not args.acknowledge_reused_reserve:
        parser.error("This is a previously examined internal reserve. Supply --acknowledge-reused-reserve.")
    args.output_dir = writable(args.output_dir)
    args.prepared_dir = args.prepared_dir.resolve()
    args.no_cache = not args.cache
    return args


def doctor(args):
    dependencies = {name: version for name, version in runtime.versions().items()}
    status = {
        "packages": dependencies, "missing_packages": [name for name, version in dependencies.items() if version is None],
        "raw_data": args.data_dir.is_dir(),
        "prepared_variant_manifest": (args.prepared_dir / "variant_manifest.csv").is_file(),
        "checkpoints": {name: (args.model_dir / "checkpoints" / name).is_file()
                        for name in (*runtime.CNN_FILES.values(), *runtime.DINO_FILES.values())},
    }
    add_historical_imports()
    status["imports"] = {}
    for name in ("pipeline_v2", "v18_research", "v18_multiscale_pyramid", "v18_holdout_evaluation"):
        try:
            importlib.import_module(name)
            status["imports"][name] = "OK"
        except Exception as error:
            status["imports"][name] = str(error)
    try:
        import torch
        cuda = torch.cuda.is_available()
        status["runtime"] = runtime.runtime_info(torch.device("cuda" if cuda and not args.cpu else "cpu"))
        if cuda:
            status["cuda_tensor_probe"] = (torch.ones(1, device="cuda") * 2).item() == 2
    except Exception as error:
        status["runtime_error"] = str(error)
    try:
        status["dino_verified_python_tree"] = runtime.checked_dino_tree(args.dino_repo or args.model_dir / "dinov2")
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        status["dino_checkout_error"] = str(error)
    print(json.dumps(status, indent=2))
    return int(bool(status["missing_packages"] or not status["raw_data"] or not status["prepared_variant_manifest"]
                    or not all(status["checkpoints"].values()) or "dino_checkout_error" in status
                    or "runtime_error" in status or any(v != "OK" for v in status["imports"].values())))


def experiment(args, command):
    add_historical_imports()
    import v12_multiclass_classifier as v12

    run = runtime.Run(args, args.output_dir / command, command)
    runtime.ACTIVE = run
    try:
        v12.STUDY = args.prepared_dir
        dino = tuple(runtime.DINO_FILES)
        if command == "evaluate-stage1":
            import v18_research as stage
            run.require_files(dino=dino[:2])
            stage.run_evaluate(Namespace(output_dir=run.working, cpu=args.cpu, dino_repo=run.dino,
                                         batch_size=args.batch_size, no_cache=args.no_cache, max_folds=10))
        elif command in {"evaluate-stage2", "evaluate-reserve"}:
            name = "v18_multiscale_pyramid" if command == "evaluate-stage2" else "v18_holdout_evaluation"
            stage = importlib.import_module(name)
            run.require_files(dino=dino, convnext=True)
            stage.evaluate(Namespace(output_dir=run.working, cpu=args.cpu, dino_repo=run.dino,
                                     batch_size=args.batch_size, no_cache=args.no_cache, bootstrap=1000,
                                     acknowledge_reused_reserve=args.acknowledge_reused_reserve))
            runtime.verify_source()
        elif command == "smoke-test":
            from reprolib.smoke import run_smoke
            run.require_files()
            run_smoke(run)
        else:
            run.require_files()
            script = (ROOT / "Features Engineering v2" / "preprocessing_integration.py" if command == "evaluate-preprocessing"
                      else ROOT / "Image Processing" / "classification_ablation.py")
            flags = ["--study-dir", str(args.prepared_dir), "--output-dir", str(run.working)]
            if command == "evaluate-image-ablation":
                data.verify_prepared_variants(args.prepared_dir, args.image_variants, run.output)
                flags += ["--variants", *args.image_variants]
            if args.cpu:
                flags += ["--cpu"]
            # Direct imports keep Torch Hub rooted at the selected model directory.
            previous = sys.argv
            try:
                sys.argv = [str(script), *flags]
                importlib.import_module(script.stem).main()
            finally:
                sys.argv = previous
            run.report()
    finally:
        runtime.ACTIVE = None


def main():
    args = parse_args()
    command = args.command
    if command == "doctor":
        return doctor(args)
    if command == "verify-source":
        source = runtime.verify_source()
        print(json.dumps({"aggregate_sha256": source["aggregate_sha256"], "files": len(source["files"])}, indent=2))
        return 0
    if command == "verify-package":
        from reprolib.release import verify_package
        print(json.dumps(verify_package(), indent=2))
        return 0
    if command in {"acquire-data", "all"} and (command != "all" or not args.data_dir.exists()):
        print(data.acquire(args.data_dir, args.data_archive))
    if command in {"prepare-data", "all"} and (command != "all" or not args.prepared_dir.exists()):
        data.prepare(args.data_dir, args.prepared_dir, extra=args.extra_variants or bool(args.esrgan_weights),
                     esrgan_weights=args.esrgan_weights)
        print(f"Prepared images at {args.prepared_dir}")
    if command in {"verify-data", "all"}:
        print(json.dumps(data.verify(args.data_dir, args.prepared_dir, args.output_dir / "verify-data"), indent=2))
    if command in {"verify-reference-results", "all"}:
        from reprolib.results import verify_reference
        archive = verify_reference(args.output_dir / "reference-audit")
        print(json.dumps({key: archive[key] for key in
                          ("validated_development_folds", "v18j_development", "v18j_reserve")}, indent=2))
    if command == "smoke-test":
        experiment(args, command)
    if command in EXPERIMENTS:
        experiment(args, command)
    if command == "all":
        for operation in ("smoke-test", "evaluate-preprocessing", "evaluate-stage1", "evaluate-stage2", "evaluate-reserve"):
            experiment(args, operation)
    status = 0
    if command in {"compare-results", "all"}:
        from reprolib.results import compare_results
        stages = args.comparison_stages
        if command == "all" and stages is None:
            stages = tuple(stage for stage in EXPERIMENTS if stage != "evaluate-image-ablation")
        report = compare_results(args.run_dir or args.output_dir, args.output_dir / "comparison",
                                 stages=stages, baseline=args.baseline_run_dir)
        print(json.dumps(report, indent=2))
        status = report["exit_code"]
    if command in {"generate-figures", "all"}:
        from reprolib.figures import generate
        generate(args.output_dir / "figures", args)
    return status


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as error:
        print(f"Reproduction error: {error}", file=sys.stderr)
        sys.exit(1)

