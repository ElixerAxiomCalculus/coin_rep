"""Independent prediction aggregation and one-to-one clean-run comparisons."""
import csv
import math
import statistics
from collections import Counter, defaultdict

import numpy as np

from .data import frozen_split
from .files import PROVENANCE, REFERENCE, V18J, load_json, read_csv, writable, write_csv, write_json
from .protocol import fold_manifest

STAGES = {
    "evaluate-stage1": "evaluation_v1",
    "evaluate-stage2": "evaluation_v2",
    "evaluate-reserve": "holdout_evaluation",
    "evaluate-preprocessing": "preprocessing_comparison",
    "evaluate-image-ablation": "image_classification_ablation",
}
FOLD_METRICS = ("accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "top3_accuracy")


def index(rows, keys):
    result = {}
    for row in rows:
        key = tuple(row[field] for field in keys)
        if key in result:
            raise ValueError(f"Duplicate result key: {key}")
        result[key] = row
    return result


def groups(rows, keys):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[k] for k in keys)].append(row)
    return result


def ruler_labels():
    return sorted({r["ruler"] for r in frozen_split()["specimens"].values()})


def counts(rows, labels):
    label_index = {name: i for i, name in enumerate(labels)}
    truth = [row.get("true_ruler", row.get("ruler")) for row in rows]
    y = np.asarray([label_index[label] for label in truth])
    predicted = np.asarray([label_index[row["predicted_ruler"]] for row in rows])
    top3 = []
    for row, true in zip(rows, truth):
        if "correct" in row and int(row["correct"]) != (row["predicted_ruler"] == true):
            raise ValueError(f"Stored top-1 flag differs for {row['specimen_id']}")
        if "top3_rulers" in row:
            ranked = row["top3_rulers"].split(" | ")
            if len(ranked) != 3 or len(set(ranked)) != 3 or not set(ranked) <= set(labels):
                raise ValueError(f"Invalid top-3 for {row['specimen_id']}")
            # Tied decision scores can produce a different ordering between argmax and argsort.
            top3.append(true in ranked)
            if int(row["top3_correct"]) != top3[-1]:
                raise ValueError(f"Stored top-3 flag differs for {row['specimen_id']}")
    return y, predicted, np.asarray(top3, dtype=bool) if top3 else None


def from_counts(y, pred, top3, labels):
    n = len(labels)
    matrix = np.bincount(n * y + pred, minlength=n*n).reshape(n, n)
    actual, called = matrix.sum(axis=1), matrix.sum(axis=0)
    correct = matrix.diagonal()
    precision = np.divide(correct, called, out=np.zeros(n), where=called != 0)
    recall = np.divide(correct, actual, out=np.zeros(n), where=actual != 0)
    denominator = actual + called
    f1 = np.divide(2 * correct, denominator, out=np.zeros(n), where=denominator != 0)
    present = actual > 0
    metrics = dict(accuracy=float(correct.sum()/len(y)), balanced_accuracy=float(recall[present].mean()),
                   macro_precision=float(precision.mean()), macro_recall=float(recall.mean()),
                   macro_f1=float(f1.mean()), represented_rulers=int(present.sum()))
    if top3 is not None:
        metrics.update(top3_accuracy=float(top3.mean()), correct_top3=int(top3.sum()))
    metrics.update(correct_top1=int(correct.sum()), n_specimens=len(y),
                   macro_f1_present_classes=float(f1[present].mean()))
    categories = [dict(ruler=label, support=int(actual[i]), true_positives=int(correct[i]),
                       predicted_appearances=int(called[i]), precision=float(precision[i]),
                       recall=float(recall[i]), f1=float(f1[i])) for i, label in enumerate(labels)]
    return metrics, categories, matrix


def aggregate(rows, labels):
    return from_counts(*counts(rows, labels), labels)


def check_values(computed, stored, context):
    tolerance = load_json(PROVENANCE / "comparison_policy.json")["archived_metric_absolute_tolerance"]
    for metric, value in computed.items():
        if metric not in stored:
            raise ValueError(f"Archived value missing: {context} {metric}")
        reference = float(stored[metric])
        if not math.isclose(float(value), reference, rel_tol=0, abs_tol=tolerance):
            raise ValueError(f"Archived value differs: {context} {metric} {value} vs {reference}")


def check_matrix(matrix, path, labels):
    block = read_csv(path)
    if len(block) != len(labels) or [r[""] for r in block] != labels or list(block[0])[1:] != labels:
        raise ValueError(f"Bad confusion matrix labels: {path}")
    stored = np.asarray([[int(row[label]) for label in labels] for row in block])
    if not np.array_equal(matrix, stored):
        raise ValueError(f"Archived confusion matrix differs: {path}")


def fold_stage(directory, labels, preprocessing=False):
    predictions = read_csv(directory / "test_predictions.csv")
    index(predictions, ("profile", "seed", "fold", "specimen_id"))
    historic_folds = index(read_csv(directory / "fold_metrics.csv"), ("profile", "seed", "fold"))
    compiled = defaultdict(list)
    full_folds = []
    per_category = []
    for key, rows in groups(predictions, ("profile", "seed", "fold")).items():
        fold, _, _ = aggregate(rows, labels)
        stored = historic_folds[key]
        evidence = {k: fold[k] for k in FOLD_METRICS if k in fold}
        if "represented_rulers" in stored:
            evidence["represented_rulers"] = fold["represented_rulers"]
        check_values(evidence, stored, key)
        record = {k: float(stored[k]) for k in FOLD_METRICS}
        record.update(evidence)
        compiled[key[0]].append(record)
        full_folds.append(dict(profile=key[0], seed=key[1], fold=key[2],
                               **{k: record[k] for k in FOLD_METRICS}))
    if len(full_folds) != len(historic_folds):
        raise ValueError(f"Unexpected archived fold records: {directory}")
    summary = index(read_csv(directory / "summary_metrics.csv"), ("profile",))
    rebuilt = {}
    for profile, block in compiled.items():
        stats = {f"{key}_{name}": fn(v[key] for v in block) for key in FOLD_METRICS
                 for name, fn in (("mean", statistics.mean), ("std", statistics.stdev))}
        check_values(stats, summary[profile,], profile)
        rebuilt[profile] = stats
    for (profile,), rows in groups(predictions, ("profile",)).items():
        _, categories, matrix = aggregate(rows, labels)
        path = directory / f"confusion_{profile}.csv" if preprocessing else directory / "confusion_matrices" / f"{profile}.csv"
        check_matrix(matrix, path, labels)
        per_category.extend(dict(profile=profile, **row) for row in categories)
    if not preprocessing:
        archived_classes = index(read_csv(directory / "per_ruler_metrics.csv"), ("profile", "ruler"))
        for row in per_category:
            key = row["profile"], row["ruler"]
            compare = {k: row[k] for k in ("true_positives", "predicted_appearances", "precision", "recall", "f1")}
            check_values({**compare, "appearances": row["support"]}, archived_classes[key], key)
        # Recheck the aggregate inputs against per-fold predictions and stored paired differences.
        for (profile, seed, fold), rows in groups(predictions, ("profile", "seed", "fold")).items():
            path = directory / "folds" / f"seed{seed}_fold{fold}.predictions.csv"
            detailed = [r for r in read_csv(path) if r["profile"] == profile]
            if detailed != rows:
                raise ValueError(f"Fold records differ from aggregate predictions: {profile} {seed} {fold}")
        baseline = {(r["seed"], r["fold"]): r for r in full_folds if r["profile"] == "V16_DINO_FIXED_50"}
        fold_index = index(full_folds, ("profile", "seed", "fold"))
        for row in read_csv(directory / "paired_deltas_vs_v16.csv"):
            record = fold_index[row["profile"], row["seed"], row["fold"]]
            comparator = baseline[row["seed"], row["fold"]]
            check_values({f"delta_{k}": record[k] - comparator[k] for k in FOLD_METRICS}, row, record["profile"])
        seed_groups = groups(read_csv(directory / "paired_deltas_vs_v16.csv"), ("profile", "seed"))
        for row in read_csv(directory / "paired_seed_means.csv"):
            seed_key = row["profile"], row["seed"]
            verify_paired_seed_mean(row, seed_groups[seed_key], seed_key)
    else:
        for row in read_csv(directory / "per_class_recall.csv"):
            record = index(per_category, ("profile", "ruler"))[row["profile"], row["ruler"]]
            check_values(dict(evaluation_count=record["support"], correct=record["true_positives"],
                              recall=record["recall"]), row, row["ruler"])
        verify_paired_folds(directory, "profile", "P0_RAW_FULL", "paired_fold_deltas_vs_P0.csv")
    return rebuilt, full_folds, per_category


def verify_paired_seed_mean(stored, folds, key):
    deltas = {f"delta_{k}": statistics.mean(float(r[f"delta_{k}"]) for r in folds) for k in FOLD_METRICS}
    check_values(deltas, stored, key)


def verify_paired_folds(directory, key, comparator, name):
    fold_index = index(read_csv(directory / "fold_metrics.csv"), (key, "seed", "fold"))
    for row in read_csv(directory / name):
        record = fold_index[row[key], row["seed"], row["fold"]]
        baseline = fold_index[comparator, row["seed"], row["fold"]]
        check_values({f"delta_{k}": float(record[k]) - float(baseline[k]) for k in FOLD_METRICS}, row, row[key])


def wilson(correct, n):
    z = 1.959963984540054
    p = correct / n
    denominator = 1 + z*z/n
    center = (p + z*z/(2*n)) / denominator
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denominator
    return max(0., center-half), min(1., center+half)


def reserve_stage(directory, labels):
    rows = read_csv(directory / "predictions.csv")
    index(rows, ("profile", "specimen_id"))
    archived = index(read_csv(directory / "metrics.csv"), ("profile",))
    archived_classes = index(read_csv(directory / "per_ruler_metrics.csv"), ("profile", "ruler"))
    archive_json = load_json(directory / "metrics.json")
    split = frozen_split()
    metrics, categories, arrays = {}, [], {}
    for (profile,), block in groups(rows, ("profile",)).items():
        if [r["specimen_id"] for r in block] != split["reserved_ids"] or any(
            r["true_ruler"] != split["specimens"][r["specimen_id"]]["ruler"] for r in block
        ):
            raise ValueError(f"Reserve prediction membership differs for {profile}")
        arrays[profile] = counts(block, labels)
        met, classes, matrix = from_counts(*arrays[profile], labels)
        low, high = wilson(met["correct_top1"], met["n_specimens"])
        record = {key: met[key] for key in ("correct_top1", "correct_top3", "n_specimens",
                                            "accuracy", "top3_accuracy", "macro_f1_present_classes")}
        record.update(classes_with_true_support=met["represented_rulers"], macro_f1_all18=met["macro_f1"],
                      balanced_accuracy_present_classes=met["balanced_accuracy"],
                      accuracy_wilson_95_low=low, accuracy_wilson_95_high=high)
        check_values(record, archived[profile,], profile)
        check_matrix(matrix, directory / f"confusion_matrix_{profile}.csv", labels)
        for row in classes:
            key = profile, row["ruler"]
            fields = ("support", "precision", "recall", "f1") if row["support"] else ("support",)
            check_values({k: row[k] for k in fields}, archived_classes[key], key)
            if not row["support"] and any(archived_classes[key][field] for field in ("precision", "recall", "f1")):
                raise ValueError(f"Unexpected archived metrics for an absent reserve category: {key}")
            categories.append(dict(profile=profile, **row))
        metrics[profile] = record
    # Recreate the archived class-stratified bootstrap using stored labels and top-three outcomes.
    y = arrays[V18J][0]
    bins = [np.flatnonzero(y == cls) for cls in np.unique(y)]
    rng = np.random.default_rng(20261104)
    selections = [np.concatenate([rng.choice(b, size=len(b), replace=True) for b in bins]) for _ in range(1000)]
    bootstrap = {}
    for profile, (truth, pred, top3) in arrays.items():
        draws = [from_counts(truth[s], pred[s], top3[s], labels)[0] for s in selections]
        bootstrap[profile] = draws
        for metric, archived_interval in archive_json["bootstrap_percentile_intervals"][profile].items():
            key = "balanced_accuracy" if metric == "balanced_accuracy_present_classes" else metric
            lo, hi = np.percentile([r[key] for r in draws], [2.5, 97.5])
            check_values({"p2_5": lo, "p97_5": hi}, archived_interval, (profile, metric))
    paired = []
    for comparator, (truth, pred, top3) in arrays.items():
        if comparator == V18J:
            continue
        j_correct = arrays[V18J][1] == truth
        other_correct = pred == truth
        for metric in ("accuracy", "top3_accuracy", "macro_f1_present_classes", "balanced_accuracy"):
            delta = [a[metric] - b[metric] for a, b in zip(bootstrap[V18J], bootstrap[comparator])]
            lo, hi = np.percentile(delta, [2.5, 97.5])
            field = "balanced_accuracy_present_classes" if metric == "balanced_accuracy" else metric
            paired.append(dict(profile=V18J, comparator=comparator, metric=field,
                               delta=metrics[V18J][field]-metrics[comparator][field],
                               paired_bootstrap_low=float(lo), paired_bootstrap_high=float(hi),
                               top1_j_only=int((j_correct & ~other_correct).sum()),
                               top1_comparator_only=int((~j_correct & other_correct).sum())))
    return metrics, categories, paired


def verify_reference(output):
    output = writable(output)
    folds = fold_manifest()
    labels = ruler_labels()
    archive = {}
    for command, name in STAGES.items():
        directory = REFERENCE / name
        if command == "evaluate-image-ablation":
            # The original diagnostic did not export specimen predictions.
            rows = read_csv(directory / "fold_metrics.csv")
            for (variant,), block in groups(rows, ("variant",)).items():
                summary = index(read_csv(directory / "summary_metrics.csv"), ("variant",))[variant,]
                computed = {f"{key}_{stat}": fn(float(r[key]) for r in block) for key in FOLD_METRICS
                            for stat, fn in (("mean", statistics.mean), ("std", statistics.stdev))}
                check_values(computed, summary, variant)
            verify_paired_folds(directory, "variant", "RAW_RGB", "paired_fold_deltas_vs_raw.csv")
            archive[name] = {"fold_summary_verified": True, "predictions_archived": False}
            continue
        if command == "evaluate-reserve":
            metrics, categories, paired = reserve_stage(directory, labels)
            archive[name] = metrics
            write_csv(output / f"{name}_paired.csv", paired)
        else:
            archive[name], fold_rows, categories = fold_stage(directory, labels, command == "evaluate-preprocessing")
            write_csv(output / f"{name}_fold_metrics.csv", fold_rows)
        write_csv(output / f"{name}_per_category.csv", categories)
    report = {
        "validated_development_folds": len(folds), "archive": archive,
        "v18j_development": archive["evaluation_v2"][V18J],
        "v18j_reserve": archive["holdout_evaluation"][V18J],
        "preprocessing_top3_evidence": "Preprocessing integration lists top-1 decisions only. Its top-3 mean and sample SD were recalculated from archived fold values.",
    }
    write_json(output / "archived_metric_verification.json", report)
    return report


def comparison_table(path, keys, side, record):
    if not path.is_file():
        return {}, set(), [dict(side=side, record=record, issue="missing_required_output")]
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or not set(keys) <= set(fields):
            return {}, set(fields), [dict(side=side, record=record, issue="invalid_header")]
        rows = {}
        issues = []
        for row in reader:
            key = tuple(row[k] for k in keys)
            if not all(key) or None in row or None in row.values():
                issues.append(dict(side=side, record=record, issue="malformed_row", line=reader.line_num))
            elif key in rows:
                issues.append(dict(side=side, record=record, issue="duplicate_key", key=list(key)))
            else:
                rows[key] = row
        if not rows:
            issues.append(dict(side=side, record=record, issue="no_records"))
    return rows, set(fields), issues


def compare_metric_table(experiment, file, keys, left, right, left_fields, right_fields):
    missing, additional = set(left) - set(right), set(right) - set(left)
    missing_columns = left_fields - right_fields
    missing_cells = []
    deltas = []
    for key in sorted(left.keys() & right.keys()):
        for metric in sorted((left_fields & right_fields) - set(keys)):
            old, new = left[key][metric], right[key][metric]
            if not new and old:
                missing_cells.append(dict(key=list(key), metric=metric))
                continue
            if not old and not new:
                continue
            try:
                a, b = float(old), float(new)
            except ValueError:
                a, b = old, new
                delta = absolute = None
                differs = a != b
            else:
                if not math.isfinite(a) or not math.isfinite(b):
                    missing_cells.append(dict(key=list(key), metric=metric, issue="non_finite_value"))
                    continue
                delta, absolute = b-a, abs(b-a)
                differs = a != b
            deltas.append(dict(experiment=experiment, record=file, key=" / ".join(key), metric=metric,
                               archived=a, generated=b, signed_difference=delta, absolute_difference=absolute,
                               different=differs))
    counts = dict(missing_rows=[list(k) for k in sorted(missing)],
                  additional_rows=[list(k) for k in sorted(additional)],
                  missing_columns=sorted(missing_columns),
                  missing_or_invalid_cells=missing_cells,
                  compared_cells=len(deltas), disagreements=sum(r["different"] for r in deltas))
    return counts, deltas


def compare_predictions(experiment, old, new, truth, ordered_top3):
    common = sorted(old.keys() & new.keys())
    missing, extra = set(old) - set(new), set(new) - set(old)
    by_profile = {}
    disagreements = []
    incomplete = []
    for key in sorted(old.keys() | new.keys()):
        a, b = old.get(key, {}), new.get(key, {})
        present = key in old and key in new
        same_truth = present and a.get(truth) == b.get(truth)
        same1 = same_truth and a.get("predicted_ruler") == b.get("predicted_ruler")
        same3 = same_truth and a.get("top3_rulers") == b.get("top3_rulers")
        fields = (truth, "predicted_ruler", "top3_rulers") if ordered_top3 else (truth, "predicted_ruler")
        if present:
            needed = {side: [field for field in fields if not record.get(field)] for side, record in
                      (("reference", a), ("generated", b))}
            if any(needed.values()):
                incomplete.append(dict(key=list(key), missing_fields=needed))
            tally = by_profile.setdefault(key[0], dict(predictions=0, matching_top1=0,
                                                       matching_ordered_top3=0 if ordered_top3 else None))
            tally["predictions"] += 1
            tally["matching_top1"] += same1 and all(a.get(k) and b.get(k) for k in (truth, "predicted_ruler"))
            if ordered_top3:
                tally["matching_ordered_top3"] += same3 and bool(a.get("top3_rulers")) and bool(b.get("top3_rulers"))
        if not same1 or (ordered_top3 and not same3):
            disagreements.append(dict(experiment=experiment, key=" / ".join(key),
                                      archived=a.get("predicted_ruler", ""), generated=b.get("predicted_ruler", ""),
                                      archived_top3=a.get("top3_rulers", ""), generated_top3=b.get("top3_rulers", "")))
    return dict(common=len(common), missing=len(missing), additional=len(extra),
                missing_prediction_rows=[list(k) for k in sorted(missing)],
                additional_prediction_rows=[list(k) for k in sorted(extra)],
                missing_prediction_fields=incomplete, by_profile=by_profile,
                matching_top1=sum(r["matching_top1"] for r in by_profile.values()),
                matching_ordered_top3=sum(r["matching_ordered_top3"] for r in by_profile.values())
                if ordered_top3 else None), disagreements


def compare_results(root, destination, *, stages=None, baseline=None):
    output = writable(destination)
    stages = tuple(STAGES if stages is None else dict.fromkeys(stages))
    if not stages or set(stages) - set(STAGES):
        raise ValueError("Choose at least one known comparison experiment")
    metrics, disagreements, report = [], [], {}
    for command in stages:
        reference = REFERENCE / STAGES[command] if baseline is None else baseline / command / "results"
        generated = root / command / "results"
        reserve = command == "evaluate-reserve"
        ablation = command == "evaluate-image-ablation"
        prep = command == "evaluate-preprocessing"
        keys = ("variant",) if ablation else ("profile",)
        files = [("metrics.csv" if reserve else "summary_metrics.csv", keys)]
        if not reserve:
            files.append(("fold_metrics.csv", (*keys, "seed", "fold")))
        if not ablation:
            files.append(("per_class_recall.csv" if prep else "per_ruler_metrics.csv", (*keys, "ruler")))
        run = dict(metric_tables={}, metric_disagreements=0, missing_variants=[], unexpected_variants=[],
                   output_issues=[], missing_prediction_evidence=[])
        incomplete = False
        variant_reference, variant_generated = [], []
        for filename, row_keys in files:
            left, left_fields, left_issues = comparison_table(reference / filename, row_keys, "reference", filename)
            right, right_fields, right_issues = comparison_table(generated / filename, row_keys, "generated", filename)
            run["output_issues"].extend(left_issues + right_issues)
            table, deltas = compare_metric_table(command, filename, row_keys, left, right, left_fields, right_fields)
            metrics.extend(deltas)
            run["metric_tables"][filename] = table
            run["metric_disagreements"] += table["disagreements"]
            incomplete |= any(table[key] for key in ("missing_rows", "additional_rows", "missing_columns",
                                                     "missing_or_invalid_cells"))
            if ablation:
                variant_reference.append({k[0] for k in left})
                variant_generated.append({k[0] for k in right})
        if ablation:
            expected = set.union(*variant_reference)
            observed = set.union(*variant_generated)
            run.update(predictions_archived=False, prediction_evidence="not_recorded_by_original_diagnostic",
                       variants_compared=sorted(expected & set.intersection(*variant_generated)),
                       missing_variants=sorted(expected - set.intersection(*variant_generated)),
                       unexpected_variants=sorted(observed - expected))
            incomplete |= bool(run["missing_variants"] or run["unexpected_variants"])
            stage_disagreements = []
        else:
            file = "predictions.csv" if reserve else "test_predictions.csv"
            pred_keys = (*keys, "specimen_id") if reserve else (*keys, "seed", "fold", "specimen_id")
            old, _, old_issues = comparison_table(reference / file, pred_keys, "reference", file)
            new, _, new_issues = comparison_table(generated / file, pred_keys, "generated", file)
            evidence, stage_disagreements = compare_predictions(command, old, new, "true_ruler" if reserve else "ruler",
                                                                 ordered_top3=not prep)
            run.update(evidence)
            run["prediction_evidence"] = "top1_only_in_original_integration" if prep else "top1_and_ordered_top3_required"
            run["missing_prediction_evidence"] = old_issues + new_issues
            incomplete |= bool(old_issues or new_issues or evidence["missing"] or evidence["additional"]
                               or evidence["missing_prediction_fields"])
            disagreements.extend(stage_disagreements)
        provenance = root / command / "execution_provenance.json"
        if provenance.is_file():
            run["execution_provenance"] = load_json(provenance)
        else:
            run["output_issues"].append(dict(side="generated", record="execution_provenance.json",
                                             issue="missing_required_output"))
        incomplete |= bool(run["output_issues"])
        run["incomplete"] = incomplete
        run["prediction_disagreements"] = len(stage_disagreements)
        if incomplete:
            run["status"] = "INCOMPLETE"
        elif run["metric_disagreements"] or stage_disagreements:
            run["status"] = "DIFFERENCES"
        else:
            run["status"] = "METRICS_MATCH_PREDICTIONS_UNAVAILABLE" if ablation else "MATCH"
        report[command] = run
    summary = {"reference": "archive" if baseline is None else "prior_clean_run", "experiments": report,
               "prediction_disagreements": len(disagreements),
               "metric_disagreements": sum(run["metric_disagreements"] for run in report.values()),
               "incomplete_experiments": [name for name, run in report.items() if run["incomplete"]]}
    summary["exit_code"] = (4 if summary["incomplete_experiments"] else
                            3 if summary["prediction_disagreements"] or summary["metric_disagreements"] else 0)
    write_json(output / "comparison.json", summary)
    write_csv(output / "prediction_disagreements.csv", disagreements,
              ("experiment", "key", "archived", "generated", "archived_top3", "generated_top3"))
    write_csv(output / "metric_differences.csv", metrics,
              ("experiment", "record", "key", "metric", "archived", "generated", "signed_difference",
               "absolute_difference", "different"))
    return summary
