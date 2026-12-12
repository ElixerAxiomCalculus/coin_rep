# Portability patch notes

All historical source and evidence was read from Git commit `92278dca496b6fb44d576eece968008cafb55acc`. The inventory preserves SHA-256 for the raw Git blobs, the Windows materialisation and the installed files. The checkout configuration rendered LF text as CRLF during Git archiving. Byte comparisons verified that this was the only change made by the archive operation. The frozen historical annotation hashes match the CRLF materialisation. Evidence moved into `reference_results/` retains its text and data contents except for the documented path sanitisation.

- `v18_research.py` uses the checked local DINOv2 source and rejects model-state mismatches. Its global and anatomical ROI caches use ordered inputs and complete run fingerprints. The package wrapper supplies verified fold IDs and the no-cache default.
- `v18_multiscale_pyramid.py` propagates the DINOv2 source and cache policy to S/14, B/14-reg and L/14-reg, verifies ConvNeXt state and records dimensions, fold membership and anatomical geometry. It no longer uses the split-only cache key or the skip-verification default.
- `v18_holdout_evaluation.py` integrates strict frozen input verification and explicit acknowledgement for the reused reserve. It propagates cache and model-source settings, fingerprints reserve features and reports the ten actual dimensions. Development fitting and reserve scoring keep the original order and parameters.
- `v17_research.py` adds an adapter that supplies verified portable paths and split evidence. The original grouped algorithm remains callable for comparison with the prediction-derived fold records. The V16 historical module, split generation algorithm and archived split remain unchanged.
- `preprocessing_integration.py` and `classification_ablation.py` accept CPU selection. The latter accepts a separate output directory for standalone execution.
- Six part manifests and the combined annotation index have workstation prefixes removed and path separators normalised. All IDs, labels, sides and coordinates were compared row by row against the exact historical bytes. The head manifest is copied byte for byte from the Windows materialisation. Original annotation hashes remain in the frozen split and `provenance/annotations.json`.
- The historical enhancement run and source-audit summaries had workstation prefixes removed from path-valued fields. Raw images and the paths those summaries originally referenced are absent from the release candidate.
- `head_detector_v2.py` and `head_refinement_h3b.py` supply transitive imports used by historical modules. The earlier dynamic `coin_autolabel.py` loader runs only for legacy detector workflows. V18 reaches the annotation loader and the fixed region estimator, so detector assets, legacy modules and trained detectors are excluded.
- `pipeline_v2.py`, its project Real-ESRGAN wrappers and `preprocessing_integration.py` provide the reachable preprocessing closure. Real-ESRGAN and BasicSR are dynamically imported only for optional super-resolution preparation.
- `reprolib/` implements verification, prediction reaggregation, comparison, figure generation and public acquisition. It does not generate substitute historical predictions or estimate new model parameters beyond the historical fitting procedure.



## Final hardening

- Result comparison checks all required metric tables and prediction evidence, distinguishes incomplete output from recorded numerical differences and validates the scope of metric-only experiments. Comparing with the archived references and a prior run uses the same row keys.
- Data preparation records RGB and PNG SHA-256 values for every generated image and checks the pinned optional Real-ESRGAN checkpoint before loading it. Image ablation verifies every requested variant against its preparation receipt before classification. Only RAW_RGB views have historical decoded-pixel references.
- The final execution manifest pins packaged Python source and declared execution configuration. Stage 2 and reserve runs verify the fingerprint at entry and after scoring. Their logs and results are retained separately from the earlier runs.
- Historical inputs, exact archived result files, scientific implementations and parameters were preserved.
