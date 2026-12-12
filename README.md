# Gupta Archer coin attribution reproduction package

This package accompanies *Numismatically informed dual-view feature fusion for ruler attribution of low-resolution Gupta Archer coins*. It contains the historical experiment source, frozen partitions, anatomical annotations, reference predictions and tools to reproduce and audit the reported experiments. [Release audit](RELEASE_AUDIT.md) records the verified scope and remaining differences.

## Method and evaluation

V18-J (`V18_J_FULL_BALANCED_HYBRID`) fits ten independent class-balanced linear SVMs. The dual-view branches use three DINOv2 scales, two CNN representations, fan-LBP, spatial RootSIFT and surface texture and chromaticity. The obverse-only branch uses a chestplate CNN and combined chestplate and inscription-corridor transformer features. Each SVM's category scores are standardised per specimen and fused with the locked weights in [method.json](method.json). The 36,966 dimensions describe the sum across representations. Regional priors and the RootSIFT vocabulary are fitted on the corresponding training partition.

The five development seeds are 11, 23, 37, 53 and 71. Each seed has two complementary 205/205 folds drawn from 410 specimens in 405 near-duplicate groups. The folds support architecture development and selection. The reserve consists of 97 previously examined specimens and is an internal evaluation. Earlier research used all 507 specimens. V16 is a comparator. The historical preprocessing comparisons used specimen-level folds on the full dataset and remain separate from the V18 grouped development protocol.

## Dataset

Mamoon, I. A., et al. (2024). *A novel dataset of Gupta archer type coins for machine learning-based classification*. Data in Brief, 57, 110934. [Dataset publication](https://doi.org/10.1016/j.dib.2024.110934).

Download the 507 paired TIFF files using the package command below. The verified acquisition pin is `c90ec390c5877a3fe2ef23e040beaaf237bba804`. The branch of the historical research record contains no original dataset commit identifier. The selected acquisition pin matches every locally audited TIFF by Git blob ID and SHA-256. [Original dataset and image credits](https://github.com/Dataset-of-Ancient-Coins/Dataset-of-Gupta-Archer-Type-Coins-with-Annotations).

```sh
python reproduce.py acquire-data
python reproduce.py prepare-data --extra-variants
python reproduce.py verify-data
```

For a manual download, use the [pinned ZIP](https://codeload.github.com/Dataset-of-Ancient-Coins/Dataset-of-Gupta-Archer-Type-Coins-with-Annotations/zip/c90ec390c5877a3fe2ef23e040beaaf237bba804). Pass the downloaded ZIP as `--data-archive /path/to/file.zip` to `acquire-data`, or point `--data-dir` at the extracted `data` folder on subsequent commands. Preserve the complete directory and file names, including Unicode characters. The base preparation regenerates RAW_RGB and CLAHE_GRAY for both views. The additional flag also regenerates GRAY and the bicubic variants. Preparation saves decoded RGB and PNG byte SHA-256 fingerprints for every generated specimen, side and variant, together with a provenance receipt. Each TIFF is 256 × 128 RGB, with the left half providing the obverse and the right half the reverse.

## Installation

Run commands from the root of the extracted package. Use Python 3.13 and Git. The verification environment used Python 3.13.5. Provisions for Windows and Linux use the corresponding official PyTorch wheels. Linux installation was documented and remains untested here.

Windows PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Linux:

```sh
python3.13 -m venv .venv
source .venv/bin/activate
```

### Tested numerical configuration

The earlier clean runs used Windows x64 with Python 3.13.5, PyTorch `2.7.1+cu118`, a CPU-tagged Torchvision build importing as `0.22.1+cpu`, CUDA runtime 11.8, cuDNN 9.1.0 and an RTX 4070 Laptop GPU. The historical archive identifies an RTX 4050 Laptop GPU. Its exact dependency versions and DINOv2 source revision were not recovered. [Recorded environment](provenance/environment.json).

To install the observed direct versions in a Windows x64 Python 3.13 environment, install the two Torch packages separately. The official indexes provide the corresponding CPython 3.13 Windows wheels. The upstream same-index install recommendations use matching wheel flavors. That alternative combination and a fresh reconstruction of these commands were not used for the reported clean evaluations. [CUDA 11.8 PyTorch wheels](https://download.pytorch.org/whl/cu118/torch/), [CPU Torchvision wheels](https://download.pytorch.org/whl/cpu/torchvision/), [upstream installation commands](https://pytorch.org/get-started/previous-versions/).

```powershell
python -m pip install -r requirements.txt
python -m pip install --no-deps -r requirements-opencv.txt
python -m pip install --index-url https://download.pytorch.org/whl/cu118 "torch==2.7.1+cu118"
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu "torchvision==0.22.1+cpu"
python -c "import cv2, numpy, torch, torchvision; print(numpy.__version__, cv2.__version__, torch.__version__, torchvision.__version__, torch.version.cuda, torch.cuda.is_available())"
```

For Python 3.9 or newer, OpenCV 4.12.0.88 declares `numpy>=2,<2.3.0`. The observed environment used NumPy 2.5.4 with that OpenCV build. The separate OpenCV install intentionally keeps the documented metadata conflict and `pip check` can report it. The installed runtime passed the package's imaging and evaluation checks. An environment with a different NumPy or Torchvision build is a separate configuration.

Use `--cpu` if running without CUDA. The CPU path uses FP32. Only the Windows CPU smoke test was exercised. Linux and full CPU evaluation remain untested. CUDA uses FP16 autocast on selected feature paths and stores FP32 arrays. CUDA benchmarks and numerical kernels depend on the runtime and hardware.

### Pretrained backbones

Set up `generated/models/dinov2` as a clean checkout at the package's DINOv2 source pin:

```sh
git clone https://github.com/facebookresearch/dinov2.git generated/models/dinov2
git -C generated/models/dinov2 checkout --detach 7764ea0f912e53c92e82eb78a2a1631e92725fc8
```

Download the following files to `generated/models/checkpoints/`, keeping their names. On Windows, use a browser or `curl.exe -fL -o <destination> <url>`. On Linux, use a browser or `curl -fL -o <destination> <url>`. Downloads total about 2.1 GB.

| Backbone | Official checkpoint |
| --- | --- |
| DINOv2 ViT-S/14 | [dinov2_vits14_pretrain.pth](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth) |
| DINOv2 ViT-B/14-reg | [dinov2_vitb14_reg4_pretrain.pth](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth) |
| DINOv2 ViT-L/14-reg | [dinov2_vitl14_reg4_pretrain.pth](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth) |
| ResNet50 IMAGENET1K_V2 | [resnet50-11ad3fa6.pth](https://download.pytorch.org/models/resnet50-11ad3fa6.pth) |
| ConvNeXt-Base IMAGENET1K_V1 | [convnext_base-6075fbad.pth](https://download.pytorch.org/models/convnext_base-6075fbad.pth) |

[Model fingerprints](provenance/model_fingerprints.json) records the archived model-state hashes and the newly acquired checkpoint-file hashes. The selected DINOv2 source revision is a portability pin. The historical DINOv2 source revision is unknown. Experiment commands require local checkpoints and verify the available fingerprints. They use `--model-dir` to locate checkpoints and `--dino-repo` to override the source path with another clean checkout at the same pin.

### Optional historical Real-ESRGAN ablation

Install `requirements-esrgan.txt`, download the [official RealESRGAN_x4plus.pth release asset](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth), then use a fresh prepared-data directory. The V18 pipeline uses RAW_RGB and requires CLAHE_GRAY to satisfy the historical loader.

```sh
python -m pip install -r requirements-esrgan.txt
python reproduce.py prepare-data --prepared-dir generated/prepared-esrgan --extra-variants --esrgan-weights generated/models/RealESRGAN_x4plus.pth
python reproduce.py evaluate-image-ablation --prepared-dir generated/prepared-esrgan --image-variants RAW_RGB CLAHE_GRAY GRAY BICUBIC_RGB_X4 BICUBIC_CLAHE_X4 ESRGAN_RGB_X4 ESRGAN_CLAHE_X4
```

The optional installer may try to reconcile OpenCV's NumPy metadata. Restore the pinned core environment for V18 evaluation if the optional installer changes versions. The preparation code loads the optional model only after its checkpoint bytes match the recorded portable SHA-256. Before classification, the image-ablation command checks every requested image for its expected dimensions, RGB pixels and PNG SHA-256, and validates the preparation receipt and checkpoint provenance. Prepare into a fresh directory if an older prepared set predates the fingerprint receipt. The historical decoded-pixel comparison covers RAW_RGB. Additional variants are verified against the current preparation fingerprints.

## Reproduction workflow

```sh
python reproduce.py doctor
python reproduce.py verify-reference-results
python reproduce.py smoke-test
python reproduce.py evaluate-preprocessing
python reproduce.py evaluate-image-ablation
python reproduce.py evaluate-stage1
python reproduce.py evaluate-stage2
python reproduce.py evaluate-reserve --acknowledge-reused-reserve
python reproduce.py compare-results
python reproduce.py generate-figures
python reproduce.py verify-package
```

For an end-to-end run on fresh output paths:

```sh
python reproduce.py all --acknowledge-reused-reserve --output-dir generated/full-run
```

`all` runs the manuscript preprocessing comparison, smoke test, both V18 development stages, the acknowledged reserve, result comparison and figures. Run the separate diagnostic ablation as shown above. `--data-dir`, `--prepared-dir`, `--output-dir`, `--model-dir` and `--cache-dir` accept external directories. Commands write under `generated/` by default. Individual evaluation commands create a new subdirectory per stage and reject an existing one. For a retry, select a fresh output root and compare completed stages under a single output root.

The bundled clean-run comparison can be rechecked with `python reproduce.py compare-results --run-dir verification/clean_runs`. Its comparison files are written under the selected output directory.

Caches are disabled by default, including both reads and writes. `--cache` opts in to study-specific, content-addressed caches. Caches contain frozen features only. The recorded dependencies include ordered IDs, input pixels, loaded model state, checkpoint bytes, source tree, code, numerical environment and, for anatomical representations, explicit training membership and geometry.

`doctor` reports dependencies, imports, data and model availability and CUDA usability. If the GPU runs out of memory, try a lower `--batch-size` for S/14 and B/14-reg extraction or use `--cpu`. ViT-L uses the historical fixed batch of eight. Execution differences are captured in run provenance. A run that changes the batch size should be reported with that change. A missing variant error means the requested ablation includes a variant that was not prepared. A fingerprint error means the files or checkout must be checked against the published pins.

Exit codes for comparison and normal command failures are listed below.

| Exit | Meaning |
| --- | --- |
| 0 | Every requested comparison has complete matching evidence. A matching metric-only experiment explicitly reports that specimen predictions are unavailable. |
| 1 | Execution or integrity verification failed. |
| 2 | Invalid command arguments. |
| 3 | The requested reports are complete and one or more metric values or exact prediction labels or ordered lists differ. |
| 4 | Required evidence is missing or structurally incomplete, including missing or additional rows or variants. This takes precedence when differences are also present. |

Archive arithmetic continues to use an absolute tolerance of `1e-12` for reaggregation. Recorded-value comparisons report every numeric disagreement, and prediction comparison uses exact labels and ordered lists when both records are required. A missing required prediction export is reported separately from the image-ablation diagnostic, whose original experiment exported metrics only. Comparison reports distinguish missing and additional metric rows, missing and unexpected variants, missing columns or cells and missing required outputs.

## Final frozen numerical verification

The release source and execution configuration are listed in [the definitive source manifest](provenance/final_execution_source.json). The aggregate SHA-256 hashes the canonical sorted path-to-file-SHA mapping. The runner checks this manifest before both experiments and after scoring. Their runtime records also preserve checkpoint and model-state hashes. [Final frozen evidence](verification/final_frozen/).

```sh
python reproduce.py verify-source
python reproduce.py evaluate-stage2 --no-cache --output-dir generated/new-freeze
python reproduce.py evaluate-reserve --no-cache --acknowledge-reused-reserve --output-dir generated/new-freeze
python reproduce.py compare-results --run-dir generated/new-freeze --comparison-stages evaluate-stage2 evaluate-reserve --output-dir generated/new-freeze-vs-archive
python reproduce.py compare-results --run-dir generated/new-freeze --baseline-run-dir verification/clean_runs --comparison-stages evaluate-stage2 evaluate-reserve --output-dir generated/new-freeze-vs-earlier
```

Select a fresh evaluation directory. An existing run directory is rejected. A plain comparison requests all five experiments, including the metric-only image-ablation diagnostic. The `all` workflow compares the four experiments it executes and the diagnostic has its own command.

### Preprocessing outcomes

The integrated RAW_RGB macro-F1 was **0.3965734732** in the archive and **0.3791358339** in the earlier clean run. In that clean integrated comparison, applying CLAHE to the deep branch gave the highest macro-F1. The separate seven-variant frozen ResNet diagnostic favoured CLAHE_GRAY and reproduced its recorded aggregate metrics exactly. V18-J retained its final RAW_RGB configuration. No new preprocessing selection or architecture optimization was performed.

## Reference results

| V18-J measure | Archived value |
| --- | ---: |
| Development macro-F1, mean (sample SD) | 0.5051828907 (0.0346332469) |
| Development balanced accuracy | 0.5719065966 |
| Development accuracy | 0.6682926829 |
| Development top-3 accuracy | 0.8931707317 |
| Internal reserve top-1 | 74/97 (0.7628865979) |
| Internal reserve top-3 | 91/97 (0.9381443299) |
| Internal reserve macro-F1, 14 represented categories | 0.6404266369 |
| Internal reserve macro-F1, all 18 categories | 0.4981096064 |
| Internal reserve balanced accuracy, 14 categories | 0.6756079027 |

The pooled development V18-J confusion matrix has 2,050 validation predictions for 410 distinct specimens. [REPRODUCIBILITY.md](REPRODUCIBILITY.md) explains the clean-run comparison policy and actual results.

## Package layout and outputs

- `Features Engineering v2/` holds the historical evaluation implementation, annotation CSVs and frozen split.
- `Image Processing/` holds the TIFF preprocessing and historical image-ablation implementation and manifests.
- `reference_results/` holds the archived Stage 1, Stage 2, reserve and preprocessing records.
- `provenance/` holds the source revision, checksums, explicit folds, portable input fingerprints, model fingerprints and environment evidence.
- `reprolib/`, `reproduce.py` and `tests/` hold the standalone interface and checks.
- `publication/` holds Figures 2–4 in SVG and PNG and supplementary CSVs based on the archived evidence.
- `verification/` holds selected generated comparisons and audit evidence from the clean runs.
- `generated/runs/` is the default destination for new run provenance, metrics, prediction differences, figures and tables.

Figure 1 uses data acquired from the original dataset. Run `generate-figures --authorised-figure1 --figure1-specimen <ID>` only when permission covers the selected image and intended use. The archive candidate excludes the specimen image and annotated derivative. Figures 2–4 do not contain coin images.

## Citation and rights

The software creators are Sayak Mondal, Lakshyajeet Narsinghani, and Vamsi Indrakanti. Use [CITATION.cff](CITATION.cff) to cite this package. The authors approved the MIT licence for the original project software. [Licensing and third-party notices](LICENSING.md) describes the scope of that approval. No dataset images, external checkpoint weights or DINOv2 source are included.

