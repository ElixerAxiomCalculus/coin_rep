# Release audit

**PARTIALLY VERIFIED** · Candidate software version 1.0.0 · Audit date 12 December 2026

The pinned archive and strict data and model checks passed. The clean numerical results do not exactly reproduce the archive. The package is ready for private author review. Author approval, rights clearance and the final creator list remain open.

## Repository and source

The original checkout was on `main` at `1b8a2007a66c0af5d2a2b40480801d674927cc83` and contained two existing tracked deletions under the production-model directory. It remained on that revision with those changes. A read-only remote query verified the research branch tip. A selective archive from an isolated temporary bare repository supplied the historical files for the package. The Windows archive applied CRLF line endings. The inventory records both byte representations. See [source commit and split checksums](provenance/source_commit.txt).

- [Complete included-file inventory](provenance/file_inventory.csv) gives every package path, purpose, original path and commit where applicable, Git-blob, Windows-archive and packaged SHA-256 and disposition.
- [Original Git file checksums](provenance/source_checksums.sha256) cover all selected historical blobs in the pinned commit.
- [Package checksums](PACKAGE_CHECKSUMS.sha256) cover archive candidates except the checksum manifest itself.
- [Public archive allowlist](PUBLIC_ARCHIVE_ALLOWLIST.txt) is the exact file list for any author-approved ZIP.
- [Portability and sanitisation changes](PATCH_NOTES.md) identify the modified source and its justification.

## Final directory tree

```text
reproduce/
  README.md, REPRODUCIBILITY.md, RELEASE_AUDIT.md, PATCH_NOTES.md
  CITATION.cff, LICENSING.md, method.json, reproduce.py
  requirements.txt, requirements-opencv.txt, requirements-esrgan.txt
  PACKAGE_CHECKSUMS.sha256, PUBLIC_ARCHIVE_ALLOWLIST.txt
  Features Engineering v2/
    historical Python modules
    head/production_v1/
    parts/annotation_datasets_v1/obverse/ and reverse/
    v16_research/audit_v1/ and split/
  Image Processing/
    historical Python modules and src/
    enhancement_study/
  reference_results/
    evaluation_v1/ and evaluation_v2/ with folds/ and confusion_matrices/
    holdout_evaluation/
    image_classification_ablation/, image_quality/, preprocessing_comparison/
  provenance/
  reprolib/
  tests/
  publication/
    Figure 2, Figure 3, Figure 4 as SVG and PNG
    supplement/
  verification/
    clean_runs/ and comparison/ (earlier evidence)
    final_frozen/ (separate final-run evidence)
```

**Total allowlisted size** · 35,446,444 bytes across 345 files, uncompressed. The allowlist and checksum manifest are included in this total.

## Installation, execution and evidence

Full Windows and Linux setup and official model download URLs are in the [README](README.md). The observed numerical dependencies can be installed with these commands after activating a Python 3.13 virtual environment.

```sh
python -m pip install -r requirements.txt
python -m pip install --no-deps -r requirements-opencv.txt
python -m pip install --index-url https://download.pytorch.org/whl/cu118 "torch==2.7.1+cu118"
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu "torchvision==0.22.1+cpu"
git clone https://github.com/facebookresearch/dinov2.git generated/models/dinov2
git -C generated/models/dinov2 checkout --detach 7764ea0f912e53c92e82eb78a2a1631e92725fc8
```

These commands request the direct wheel tags observed in the clean Windows CUDA run. The upstream matched-tag CPU and CUDA installation paths represent other configurations. Neither a fresh installation of these exact commands nor a full CPU or Linux evaluation was verified. The OpenCV command preserves the documented NumPy metadata conflict.

```sh
python reproduce.py acquire-data
python reproduce.py prepare-data --extra-variants
python reproduce.py verify-data
python reproduce.py doctor
python reproduce.py verify-reference-results
python -B -m unittest discover -s tests -v
python reproduce.py smoke-test
python reproduce.py evaluate-preprocessing
python reproduce.py evaluate-stage1 --no-cache
python reproduce.py evaluate-stage2 --no-cache
python reproduce.py evaluate-reserve --no-cache --acknowledge-reused-reserve
python reproduce.py compare-results
python reproduce.py generate-figures
python reproduce.py verify-package
```

The full image ablation used `prepare-data --extra-variants --esrgan-weights <checkpoint> --prepared-dir <fresh-dir>`, then `evaluate-image-ablation --prepared-dir <fresh-dir> --image-variants RAW_RGB CLAHE_GRAY GRAY BICUBIC_RGB_X4 BICUBIC_CLAHE_X4 ESRGAN_RGB_X4 ESRGAN_CLAHE_X4`. Model, data and output paths were set to the audited temporary directories. Stage 2 and the reserve used TIFFs acquired from the verified dataset ZIP. The original-regeneration and independent-preparation results passed the same fixed pixel checks.

The earlier 11 automated tests passed with independently acquired TIFFs. They cover imports and syntax, labels and counts, annotations, archived folds and their grouped training boundaries, vocabulary and geometry isolation, feature dimensions, SVM and fusion parameters, score standardisation, cache policy and invalidation, metric arithmetic, output paths and real data. The standalone copy passed preparation, integrity checking, doctor and the real-image CPU smoke test. The real-image CUDA smoke test also passed. A first smoke attempt selected too few annotated training specimens for the historical prior estimator. The smoke sampling was corrected and re-run. A first image-ablation attempt requested super-resolution variants before those images existed. The diagnostic passed after those variants were prepared separately.

## Clean run and comparison

Both V18 development stages used ten frozen folds and fresh feature extraction. The reserve was run separately with explicit acknowledgement. No reusable feature caches were read or written. The archived metrics, raw confusion counts, grouped memberships, and the reserve bootstrap calculations were independently verified.

| V18-J measure | Archived | Clean run | Absolute difference |
| --- | ---: | ---: | ---: |
| Development macro-F1 | 0.5051828907 | 0.5055153080 | 0.0003324172 |
| Development macro-F1 sample SD | 0.0346332469 | 0.0348044757 | 0.0001712287 |
| Development balanced accuracy | 0.5719065966 | 0.5719650761 | 0.0000584795 |
| Development accuracy | 0.6682926829 | 0.6687804878 | 0.0004878049 |
| Development top-3 accuracy | 0.8931707317 | 0.8936585366 | 0.0004878049 |
| Reserve accuracy | 0.7628865979 | 0.7628865979 | 0.0000000000 |
| Reserve top-3 accuracy | 0.9381443299 | 0.9381443299 | 0.0000000000 |
| Reserve macro-F1, represented categories | 0.6404266369 | 0.6404266369 | 0.0000000000 |
| Reserve macro-F1, all 18 categories | 0.4981096064 | 0.4981096064 | 0.0000000000 |
| Reserve balanced accuracy, represented categories | 0.6756079027 | 0.6756079027 | 0.0000000000 |

| Comparison | Common predictions | Matching top-1 | Matching ordered top-3 |
| --- | ---: | ---: | ---: |
| Stage 1, all profiles | 20,500 | 20,455 | 20,278 |
| Stage 2, all profiles | 20,500 | 20,452 | 20,148 |
| Stage 2, V18-J | 2,050 | 2,045 | 2,014 |
| Internal reserve, all profiles | 388 | 388 | 383 |
| Internal reserve, V18-J | 97 | 97 | 93 |
| Preprocessing, all profiles | 7,605 | 6,603 | Unavailable |

Stage 2 and reserve backbone state matches and clean numerical settings are recorded under [clean runs](verification/clean_runs). [Fold, per-category and summary differences](verification/comparison/metric_differences.csv) and [prediction differences](verification/comparison/prediction_disagreements.csv) contain the detailed comparisons. The seven-variant ResNet diagnostic was recalculated. The largest absolute difference among compared numeric fold and summary cells was 0. The records lack individual predictions.

## Preprocessing comparison

The integrated RAW_RGB macro-F1 was 0.3965734732 archived and 0.3791358339 in the earlier clean run. The clean integrated comparison favoured applying CLAHE to the deep branch. The separate seven-variant ResNet diagnostic favoured CLAHE_GRAY and reproduced the recorded aggregate metrics exactly. V18-J retained the final RAW_RGB configuration and no new preprocessing selection or architecture optimization was performed.

The observed Windows configuration used an RTX 4070 Laptop GPU with CUDA PyTorch `2.7.1+cu118` and CPU-tagged Torchvision `0.22.1+cpu`. The archived historical GPU was an RTX 4050 Laptop GPU. The complete historical dependency versions and DINOv2 source revision remain unavailable. OpenCV 4.12.0.88 declares NumPy below 2.3, and NumPy 2.5.4 was used in the observed environment. The documented matched-tag upstream options represent different installations. [Installation and environment evidence](README.md#tested-numerical-configuration).

## Final frozen evaluation

Stage 2 and the acknowledged reused internal reserve completed in fresh output directories, with reusable feature caches disabled and no change to the scientific implementation. Both verified execution source SHA-256 `b99e75a1a9d7a0cd262d3a059acab7616d3a13b3699ef5ac4b4b412f1e44c05a` and matched all five historical Stage 2 backbone states. Exact commands, complete path-redacted console logs, independently reaggregated results and both comparison reports are in [the final evidence directory](verification/final_frozen/). The previously stored clean-run evidence and all archived files were checked byte for byte against the independent audit and preserved.

| V18-J measure | Archived | Earlier clean | Final frozen |
| --- | ---: | ---: | ---: |
| Development macro-F1 | 0.5051828907 | 0.5055153080 | 0.5055153080 |
| Development macro-F1 sample SD | 0.0346332469 | 0.0348044757 | 0.0348044757 |
| Development balanced accuracy | 0.5719065966 | 0.5719650761 | 0.5719650761 |
| Development accuracy | 0.6682926829 | 0.6687804878 | 0.6687804878 |
| Development top-3 accuracy | 0.8931707317 | 0.8936585366 | 0.8936585366 |
| Internal reserve accuracy | 0.7628865979 | 0.7628865979 | 0.7628865979 |
| Internal reserve top-3 accuracy | 0.9381443299 | 0.9381443299 | 0.9381443299 |
| Internal reserve macro-F1 across represented categories | 0.6404266369 | 0.6404266369 | 0.6404266369 |
| Internal reserve macro-F1 across all categories | 0.4981096064 | 0.4981096064 | 0.4981096064 |
| Internal reserve balanced accuracy across represented categories | 0.6756079027 | 0.6756079027 | 0.6756079027 |

| V18-J comparison | Rows | Matching top-1 | Matching ordered top-three |
| --- | ---: | ---: | ---: |
| Development against archive | 2,050 | 2,045 | 2,014 |
| Development against earlier clean run | 2,050 | 2,050 | 2,048 |
| Reused internal reserve against archive | 97 | 97 | 93 |
| Reused internal reserve against earlier clean run | 97 | 97 | 97 |

[Full three-way V18-J metric deltas](verification/final_frozen/v18j_three_way_metrics.csv), [archived versus final comparison](verification/final_frozen/compare_archive/comparison.json), [earlier versus final comparison](verification/final_frozen/compare_earlier_clean/comparison.json).

The final runs used the documented Windows CUDA PyTorch and CPU-tagged Torchvision combination. The historical environment and source revision limitations remain. The package status remains **PARTIALLY VERIFIED** under the exact prediction comparison policy.

The final release candidate passed all **19 automated tests** in an unrelated Windows directory using the allowlisted files and externally supplied, verified TIFF and prepared inputs. The portable run checked the package and source hashes, independently revalidated archived metrics and reproduced both final comparison reports byte for byte. [Complete test output and check outcomes](verification/final_frozen/checks/).

The hardened preparation check verified 5,070 views over five requested variants. It matched the optional Real-ESRGAN checkpoint to its portable SHA-256 and rejected a request lacking verified Real-ESRGAN preparation before classification. [Preprocessing integrity evidence](verification/final_frozen/preprocessing_integrity/).

## Privacy, licences and exclusions

- The included text and SVG files were scanned for private filesystem paths, email addresses, access tokens, secret keys and copied credentials. Archive candidates were checked for unexpected file types. Retained names identify manuscript authors, attributions or numismatic classes.
- Original annotation hashes were preserved. Workstation path prefixes were removed only from the listed manifests and preprocessing audit metadata. Files under the original research directory were left in place.
- The archive candidate excludes dataset TIFFs, generated coin PNGs, image-derived Figure 1, source dataset spreadsheets, pretrained or trained weights, third-party source checkouts, virtual environments, caches, repository history, IDE settings, raw runtime logs, temporary files and unrelated experiments or production bundles.
- The vector and high-resolution raster manuscript figures contain original programmatic artwork and archived statistics. The selected image rights for Figure 1 and original software licence and creator approvals remain open. MIT is a proposal. [Licensing notices](LICENSING.md).
- The package records decoded pixel identity and checkpoint state identity, but the clean run and archived decisions differ. The original V18 runtime and DINOv2 source revision remain unverified. Linux and full CPU evaluation were not executed.

No publication or Zenodo record was created.
