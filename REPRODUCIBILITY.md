# Reproducibility record

**PARTIALLY VERIFIED**. The reference arithmetic, data and recorded model states were verified. The clean runs differ from the historical predictions.

## Historical source and integrity

The package uses research commit `92278dca496b6fb44d576eece968008cafb55acc` on `feature/v18-cuda-transformer-fusion`. The split checksum `295629959934fe16cba364a3c24d6dfa4c88c8caa96c1a3beb177baa93c441fc` covers the canonical split payload. The committed JSON blob and Windows-materialised file have separate byte checksums in [source_commit.txt](provenance/source_commit.txt).

- All 507 TIFFs retrieved under the new dataset pin passed their SHA-256 checks against the locally audited dataset. The original research did not record a dataset revision or independent TIFF SHA-256 manifest.
- All 1,014 locally recovered historical RAW_RGB PNGs matched their frozen PNG byte hashes. All 1,014 clean regenerated views matched the decoded RGB arrays extracted from those verified files. Nine clean PNGs also matched file bytes, while 1,005 matched at the decoded pixel level. No actual RGB differences were detected.
- All seven Windows-materialised annotation manifests matched the frozen annotation hashes. Runtime checks verify the sanitised files against separately recorded hashes. The coordinates and labels match the original annotations across 760 rows.
- The 410 development and 97 reserve IDs, 405 development duplicate groups and all ten archived V18 fold memberships were verified. Both development stages and all archived profiles give the same memberships. The original grouped algorithm also yielded the same ordered partitions in the observed environment.
- All five fitted backbone representations matched the Stage 2 model-state fingerprints during the clean evaluation. The original DINOv2 source revision and historical checkpoint-file hashes remain unknown. A new source pin and hashes of the actual acquired checkpoints are recorded separately. The historical reserve report has no independent backbone fingerprint block.

The historical records identify CUDA on an NVIDIA GeForce RTX 4050 Laptop GPU. This verification used Windows, an RTX 4070 Laptop GPU, driver 621.01, Python 3.13.5, PyTorch 2.7.1+cu118, torchvision 0.22.1+cpu, CUDA runtime 11.8 and cuDNN 9.1.0. Dense feature extraction used CUDA FP16 autocast and FP32 storage in both runs as indicated by source and observed configuration. Some comparator paths use full precision. The exact historical V18 software environment could not be recovered. The historical DINOv2 source revision is also unknown. A nearby V12 rerun has its own archived snapshot. The CPU-tagged Torchvision build ran alongside CUDA-enabled PyTorch. OpenCV 4.12.0.88 requires NumPy below 2.3 in its metadata for Python 3.9 or newer, and the observed environment used NumPy 2.5.4. The tested direct versions and the separate upstream installation option are distinguished in [README.md](README.md). See [environment.json](provenance/environment.json).

## Prediction and metric comparison

The comparison aligns development predictions by profile, seed, fold and specimen ID, and reserve predictions by profile and specimen ID. Top-1 and ordered top-3 labels must match exactly. All numeric deltas are reported. The predeclared absolute tolerance of 1e-12 applies only to arithmetic reaggregation of archived values. The evaluation does not use rounding to accept changed predictions.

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

Clean internal reserve counts for V18-J were **74/97 top-1 and 91/97 top-3**. The archived counts were 74/97 and 91/97.

| Comparison | Common predictions | Matching top-1 | Matching ordered top-3 |
| --- | ---: | ---: | ---: |
| Stage 1, all profiles | 20,500 | 20,455 | 20,278 |
| Stage 2, all profiles | 20,500 | 20,452 | 20,148 |
| Stage 2, V18-J | 2,050 | 2,045 | 2,014 |
| Internal reserve, all profiles | 388 | 388 | 383 |
| Internal reserve, V18-J | 97 | 97 | 93 |
| Preprocessing, all profiles | 7,605 | 6,603 | Unavailable |

| Experiment | Greatest absolute fold macro-F1 difference across profiles |
| --- | ---: |
| image-ablation | 0.0000000000 |
| preprocessing | 0.1082897794 |
| stage1 | 0.0297619048 |
| stage2 | 0.0333333333 |

Across the compared runs, 1,581 rows had a changed top-1 decision, a changed ordered top-3 list, or a missing or additional key. The full aligned evidence includes [prediction disagreements](verification/comparison/prediction_disagreements.csv), [metric differences](verification/comparison/metric_differences.csv) and [per-profile counts](verification/comparison/comparison.json). The largest differences above describe absolute changes across paired folds. The clean P0 preprocessing macro-F1 was 0.3791358339 compared with 0.3965734732 in the archive. The integrated preprocessing prediction records contain top-1 labels. The comparison derives their fold and class outcomes from those labels and verifies archived top-3 summaries from archived fold metrics.

The integrated comparison's earlier clean run favoured CLAHE on the deep branch, with original and clean RAW_RGB macro-F1 of 0.3965734732 and 0.3791358339. The separate seven-variant ResNet diagnostic favoured CLAHE_GRAY and reproduced its recorded aggregate metrics exactly. Its archived and clean fold and summary cells also matched exactly. Its records lack individual predictions. V18-J retained RAW_RGB unchanged. No new preprocessing selection or architecture optimization was performed.

Input identity and matching backbone states do not establish identical floating-point features or classifier decisions across environments. The source-selected architecture, coefficients, training and reserve allocations, seeds and classifier parameters were kept fixed. The cause of the remaining numerical differences was not isolated.

## Interpretation and limits

The development folds were used for architecture selection. The reserve was already examined by the research programme. The reproduced reserve measurements describe a reused internal reserve and do not provide an independent external estimate. The historical preprocessing comparisons span all 507 specimens and are kept separate from development-only V18 evaluation.

The independent archive replay verified the stored summaries, per-category metrics, confusion matrices, fold deltas and reserve bootstrap intervals using the prediction records or the most granular available archived evidence. Confidence intervals computed from the reserve predictions quantify resampling uncertainty within this collection. They do not account for prior reuse or catalogue label uncertainty.

The package was copied to an unrelated Windows directory and ran with the independently downloaded dataset. The source repository and its original paths were absent. Syntax checks, imports, the 11 automated checks, Windows CUDA and CPU smoke tests and publication figure regeneration were exercised. Linux installation and a complete FP32 CPU evaluation were not executed. Figure 1 is excluded pending permission for the selected original image. The original DINOv2 source, full V18 environment and image-specific redistribution permissions remain unresolved. Per-run code fingerprints record the execution snapshots. Later reporting and verification changes kept the evaluation mathematics fixed.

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

See [RELEASE_AUDIT.md](RELEASE_AUDIT.md) for release inventory, commands and author-review gates.
