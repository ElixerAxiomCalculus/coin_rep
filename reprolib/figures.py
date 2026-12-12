"""Publication graphics and supplementary tables from frozen evidence."""

import shutil
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.patches import FancyArrowPatch, Rectangle

from .data import frozen_split, verify
from .files import FEATURES, REFERENCE, ROOT, V18J, load_json, read_csv, writable, write_csv
from .results import groups, verify_reference

INK = "#152c3d"
BLUE = "#1b627d"
OCHRE = "#ae6322"
PALE = "#e9f2f5"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "svg.fonttype": "none",
    "svg.hashsalt": "gupta-archer-v1", "axes.spines.top": False,
    "axes.spines.right": False, "axes.labelcolor": INK, "text.color": INK,
})


def save(fig, stem):
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", metadata={"Date": None})
    fig.savefig(stem.with_suffix(".png"), dpi=400, bbox_inches="tight", metadata={"Software": "Gupta Archer reproduction"})
    plt.close(fig)


def distributions(split):
    development = Counter(split["specimens"][sid]["ruler"] for sid in split["development_ids"])
    reserve = Counter(split["specimens"][sid]["ruler"] for sid in split["reserved_ids"])
    return [dict(category=label, development=development[label], reserve=reserve[label],
                 total=development[label] + reserve[label]) for label in sorted(development)]


def figure_counts(rows, destination):
    records = sorted(rows, key=lambda r: (-r["total"], r["category"]))
    axis_labels = [r["category"] for r in records]
    development, reserve, totals = ([r[name] for r in records] for name in ("development", "reserve", "total"))
    fig, ax = plt.subplots(figsize=(8.1, 5.4), layout="constrained")
    ax.barh(axis_labels, development, color=BLUE, label="Development")
    ax.barh(axis_labels, reserve, left=development, color=OCHRE, label="Internal reserve")
    for index, total in enumerate(totals):
        ax.text(total + 2, index, str(total), va="center", fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, max(totals) * 1.15)
    ax.set_xlabel("Specimens", loc="left")
    ax.xaxis.grid(True, color="#d5dde1", linewidth=.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower right", frameon=False)
    save(fig, destination / "figure_2_category_distribution")


def figure_architecture(destination):
    fig, ax = plt.subplots(figsize=(12.1, 5.9))
    ax.set(xlim=(0, 14), ylim=(0, 7))
    ax.axis("off")

    def box(x, y, w, h, title, lines, accent=BLUE):
        ax.add_patch(Rectangle((x, y), w, h, facecolor="white", edgecolor=accent, linewidth=1.05))
        ax.add_patch(Rectangle((x, y+h-.46), w, .46, facecolor=accent, edgecolor=accent, linewidth=1.05))
        ax.text(x+.13, y+h-.23, title, weight="bold", color="white", va="center", fontsize=9)
        ax.text(x+.13, y+(h-.46)/2, lines, va="center", fontsize=8.2, linespacing=1.32)

    def arrow(a, b, color=INK):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, linewidth=1, color=color))

    box(.12, 4.45, 2.05, 1.55, "Paired TIFF", "Obverse  |  Reverse\n128 × 128 RGB each")
    box(2.86, 4.45, 4.0, 2.07, "Dual-view transformer",
        "DINOv2 S/14, B/14-reg, L/14-reg\n518 px, 37 × 37 patches, five rotations\nCLS and three spatial pooling regions\nWeights  0.25 / 0.40 / 0.35")
    box(2.86, 2.38, 4.0, 1.75, "Dual-view domain features",
        "ResNet50, ConvNeXt-Base, fan-LBP,\nspatial RootSIFT, surface/chromaticity\nWeights  0.20 / 0.20 / 0.22 / 0.18 / 0.20")
    box(2.86, .3, 4.0, 1.75, "Obverse-only anatomy",
        "Chestplate ResNet50 and B/14-reg over\nchestplate plus inscription corridor\nWeights  0.55 / 0.45", OCHRE)
    box(.12, .3, 2.05, 1.5, "Training boxes", "Chestplate and bow\nannotations", OCHRE)
    box(7.55, 2.38, 2.72, 2.45, "Independent SVMs",
        "Ten balanced linear SVMs\nStandardise the specimen's\n18 scores, then fuse scores\nwithin each stream.")
    box(10.97, 2.38, 2.9, 2.45, "V18-J score fusion",
        "0.50  Transformer\n0.35  Domain features\n0.15  Anatomy\nRank 18 ruler categories")
    arrow((2.17, 5.44), (2.86, 5.44))
    arrow((2.17, 4.8), (2.86, 3.45))
    arrow((1.72, 4.45), (2.86, 1.72), OCHRE)
    arrow((2.17, .85), (2.86, .85), OCHRE)
    arrow((6.86, 5.37), (7.55, 4.52))
    arrow((6.86, 3.56), (7.55, 3.56))
    arrow((6.86, 1.25), (7.55, 2.68), OCHRE)
    arrow((10.27, 3.56), (10.97, 3.56))
    save(fig, destination / "figure_3_architecture")


def figure_confusion(destination):
    path = REFERENCE / "evaluation_v2" / "confusion_matrices" / f"{V18J}.csv"
    rows = read_csv(path)
    labels = [r[""] for r in rows]
    counts = np.array([[int(r[c]) for c in labels] for r in rows])
    shades = counts / counts.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(10.4, 9.1), layout="constrained")
    edges = np.arange(len(labels)+1) - .5
    img = ax.pcolormesh(edges, edges, shades, cmap="Blues", norm=Normalize(0, 1), shading="flat")
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_xticks(range(len(labels)), labels, rotation=58, ha="right", rotation_mode="anchor", fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.set(xlabel="Predicted attribution", ylabel="Catalogue attribution")
    ax.tick_params(length=0)
    for row in range(len(labels)):
        for col in range(len(labels)):
            ax.text(col, row, str(counts[row, col]), fontsize=6.8, ha="center", va="center",
                    color="white" if shades[row, col] > .54 else INK if counts[row, col] else "#7a8790")
    scale = fig.colorbar(img, ax=ax, fraction=.036, pad=.035, label="Share within catalogue category")
    scale.solids.set_rasterized(False)
    save(fig, destination / "figure_4_development_confusion")


def figure_annotated(destination, args):
    from PIL import Image

    verify(args.data_dir, args.prepared_dir)
    sid = args.figure1_specimen
    ann = FEATURES / "parts" / "annotation_datasets_v1"
    rows = [r for r in read_csv(ann / "combined_annotation_index.csv") if r["specimen_id"] == sid]
    heads = [r for r in read_csv(FEATURES / "head/production_v1/manual_heads_160.csv") if r["specimen_id"] == sid]
    if not rows and not heads:
        raise ValueError(f"No packaged annotation available for {sid}")
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.4), layout="constrained")
    colors = ("#1df0ff", "#ffff50", "#ff437d", "#60ff70")
    for ax, side, title in zip(axes, ("Left", "Right"), ("Obverse", "Reverse")):
        with Image.open(args.prepared_dir / "variants" / "RAW_RGB" / side / f"{sid}.png") as image:
            ax.imshow(np.array(image), extent=(0, 128, 128, 0))
        boxes = [(r["part"].replace("_", " "), *(float(r[key]) for key in ("x_128", "y_128", "w_128", "h_128")))
                 for r in rows if r["side"] == side]
        if side == "Left" and heads:
            x, y, x1, y1 = (float(heads[0][k]) for k in ("x0", "y0", "x1", "y1"))
            boxes.insert(0, ("head", x, y, x1-x, y1-y))
        for i, (name, x, y, w, h) in enumerate(boxes):
            color = colors[i % len(colors)]
            ax.add_patch(Rectangle((x, y), w, h, fill=False, linewidth=1.55, edgecolor=color, label=name))
        ax.set_title(title)
        ax.set_axis_off()
        if boxes:
            ax.legend(loc="upper center", bbox_to_anchor=(.5, -.015), frameon=False, fontsize=7, ncols=2,
                      labelcolor=INK, facecolor=PALE)
    fig.suptitle(f"Gupta Archer specimen {sid}", fontsize=11)
    save(fig, destination / "figure_1_annotated_specimen")


def generate(destination, args):
    destination = writable(destination)
    destination.mkdir(parents=True, exist_ok=True)
    # These figures report archived results even when clean-run predictions differ.
    rows = distributions(frozen_split())
    figure_counts(rows, destination)
    figure_architecture(destination)
    figure_confusion(destination)
    if args.authorised_figure1:
        figure_annotated(destination, args)
    supplement = destination / "supplement"
    supplement.mkdir(exist_ok=True)
    verify_reference(supplement)
    write_csv(supplement / "dataset_partition_distribution.csv", rows)
    method = load_json(ROOT / "method.json")
    write_csv(supplement / "fusion_coefficients.csv", [
        dict(level=level, component=name, weight=weight)
        for level, weights in method["fusion"].items() for name, weight in weights.items()
    ])
    for stage in ("evaluation_v1", "evaluation_v2", "preprocessing_comparison", "image_classification_ablation"):
        shutil.copyfile(REFERENCE / stage / "summary_metrics.csv", supplement / f"{stage}_summary_metrics.csv")
    for stage in ("evaluation_v1", "evaluation_v2"):
        records = read_csv(supplement / f"{stage}_fold_metrics.csv")
        totals = []
        for (profile, seed), values in groups(records, ("profile", "seed")).items():
            averages = {metric: float(np.mean([float(row[metric]) for row in values]))
                        for metric in values[0] if metric not in ("profile", "seed", "fold")}
            totals.append(dict(profile=profile, seed=seed, **averages))
        write_csv(supplement / f"{stage}_seed_means.csv", totals)
    archive = REFERENCE / "holdout_evaluation"
    reserve = load_json(archive / "metrics.json")
    uncertainty = [
        dict(profile=profile, method="class-stratified percentile bootstrap", metric=metric,
             lower=interval["p2_5"], upper=interval["p97_5"])
        for profile, values in reserve["bootstrap_percentile_intervals"].items()
        for metric, interval in values.items()
    ]
    uncertainty.extend([
        dict(profile=row["profile"], method="Wilson", metric="accuracy",
             lower=row["accuracy_wilson_95_low"], upper=row["accuracy_wilson_95_high"])
        for row in reserve["metrics"]
    ])
    write_csv(supplement / "holdout_evaluation_uncertainty.csv", uncertainty)
    shutil.copyfile(REFERENCE / "image_classification_ablation" / "fold_metrics.csv",
                    supplement / "image_classification_ablation_fold_metrics.csv")
    print(f"Generated Figures 2–4 and supplementary tables at {destination}")
    if not args.authorised_figure1:
        print("Figure 1 requires explicit source image permission")

