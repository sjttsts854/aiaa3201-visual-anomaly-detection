# Active execution checkpoint

User request: implement/evaluate all optional technical extensions and additional
controlled experiments; finish expanded report/demo/reproducible bundles. Original
360 experiments and report remain protected. Do not stop after a plan.

## Current owners and queue (2026-11-25)

- root: coordination,analyze_expanded.py,README_EXPANDED.md,persistence,finalaudit.
- dino_extensions agent: run_dino.py/benchmark_expanded.py. GPU inference session
  38087 COMPLETE360/360, exit0. State dino_queue_all.json;86.15min,zeroerrors.
  GPU releasedtobaselines; nativeCPUmetrics stillrunningextra6categories.
- baselines agent: baseline/logit engines,run_baselines.py,benchmark_baselines.py.
  Template108 andCAE18 nativeCOMPLETE. CUDA normals-only smoke50192passed.
  CAE18 GPU48754 andC36 GPU43321 bothCOMPLETE/exited0. GPUreleasedtorobustness.
  C36 nativeCPU session47051 running,2threads. Actualtagsnormal_cae(shot0),
  cutpaste_head(shots1/8). Addedauthorizednormal-only template_mechanism.py
  follow-up216records(72clean+144perturbed),all6cats8shot3seeds,4variants,
  brightness.7/translation+.03W,-.03H;predeclaredposthoc,2CPUthreads,noGPU.
- data_robustness agent:12categorydata,corruptions,qualitative,run_robustness.py.
  Smoke22811PASSED. GPUformal228session92697/logrobustness_inference.logrunning.
  CPUcategoryqueue88493/native_queue.jsonrunning,max2workers×2threads.
  NativeCPU evaluation may overlap completed categories. Allnative formal metrics;
  source/weight/prediction/map hashes,validpadding masks,distinct progress files.
- metrics_reliability agent: exactnativeAP/AUPRO,ext_evaluate,F360,conformal.
  Legacy full/balanced144 native supplement COMPLETE; originalRGB8shot18 recovery
  COMPLETE with2880mapSHA256 and3240scoresexact; no temporarymapsremain.
  AllthreeDINOshardsCOMPLETE/exited0. Final522metric-recordauditpassed
  evaluation/dino_native_audit.json. Allcore+newDINOAP/AUPROcomplete.
- clip agent: CLIPsetup/runner,Dfusion,expanded demo/package/video scripts. Demo
  CPU smoke passed1/114. ConditionalGPU authorization AFTER robustness228 exits
  and114nativeconfig readiness: calibrate,12fixedoutputs,videoZIP,freshunpackverify.
- scientific_review agent: independentreview passed100randomnative-metric cases,
  report_expanded/main.tex and build_report_assets.py; draftcompilation/layout.
  Current8body+1referencePDF. Alsoownswrite_supplement.py. Wakeforfinalrewrite
  afterallresults; includeC/CAEnegativefindings,newthresholdtransferPCB4case,
  isolatedCPUmemory,templatenormal-onlymechanismfollow-upresults.

## Important remaining steps

1. Finish all above inference/evaluation; no cached timing claims.
2. Run isolated benchmark_expanded.py and benchmark_baselines.py ONLY after
   competing projectCPU/GPU jobs stop. Fresh feature extraction,1warmup+3rounds.
   Also run profile_memory.py --run:42separateprocess profiles,7methods×6cats,
   onebank+backbone each,Windows peak_wset and10mssampledphaseRSS/CUDApeaks.
3. Run demo_expanded --calibrate (114configurations,20normals each,interactive
   per-imagePCAreset threshold),verifyfixedexamples,package_expanded_demo.
4. Run analyze_expanded --require-complete. Complete report assets/manuscript,
   enforce6-8bodypages excludingreferences,render/check everypage.
5. Final source/result checks,expanded repository/code/demoZIPs,READMEstatus.
6. Persist final artifacts; local originalversions preserved; publishnothing.

Root delivery scripts now added: delivery_audit.py (actualtuples,currentresults,
   originalhashes,54trainedcheckpoints,benchmarks,PDFfreshness/pagecount/noPENDING,
   archiveSHA+alias+freshunpacked validation); package_review.py (reviewZIP,
   codeonlyZIP,reportsourceZIP,resultssupplement). Historicaloutputs are archived
   under recorded_results/outputs to avoid absolute-path resume collisions.
   Freshmachine reproduces originalfullsuite before expandedanchorvalidation.
   scientific_review owns write_supplement.py + finalreportrefresh.
FinalPDFvisualQA mustwrite report_expanded/qa/final_build.json withpdf_sha256,
   reviewed_all_pages:true andsource_sha256 mappings aftereverypagereview.
Finaldemo validation: outputs/extensions_20261125/demo/unpacked_validation.json
   complete:true,archive_sha256 mustmatch finalZIP. No archiveeditingafterthat.
PreparedLibrarybatch helperready at ../tmp/library_upload_project2/library_upload.py
   withall3currentcloudcompanions; useonebatchforfinalPDF/ZIPs,explicitfolderbelow.

## Blocked external component

CLIP source/checkpoints are missing. Shell sockets denied10013. Browser GitHub
permission initially declined; user requestedretry, but savedpermissionpolicy
blockedwithoutprompt. User then explicitlysaid: cannotfindpermissionentry,
proceedwithotherexperiments. NO furtherdownloadworkarounds. CLIP andD are
implemented but UNEVALUATED. Dfusion code uses32 separate developmentnormals,
not20democalibration. Files extensions/BLOCKERS.json and CLIP_PROVENANCE.md.

## Scientific constraints

- OriginalE full4shotprotocol remainsprimary; A/B/C/A+E expand1&8shot only.
-12categoryextension onlyfull/balanced. Noindependentseedsinventedforzero-shot.
-Two-layer768D25%bank=50%original384Dfullpayload. Realizedforegroundfractions
  can differ fromtarget. SampledprocessRSS is notisolatedper-methodpeakRAM.
-Reportnegativeforeground/alignmentresults;3seedsarenotsignificanceproof.
-Noqueryscoreper-imagenormalization. AllnativepixelAP/AUPRO formal,8connectivity,
 0.30FPRAUPRO. CleanFPR thresholds reused for corruptions.
-Syntheticfixedbeforeformal:logits avoid float32sigmoid saturation; actual
 engine.identity hash binds checkpoint. CAEuses128extra normals,15epochs.

## Persistent transfer checkpoint

Library folder successfullycreated:
libdir_6b06be5079fc81919de9e85b38754870 (/AIAA3201/Project2_Expanded).
Initialcodecheckpoint saved as
libfile_fde3_f-ae80911f41408191a2293cd5610a2d5e_5fdc0780d3648191bd858916d38139ad.
Currentversion1 (68source/protocol/reportscaffoldfiles),backingfile
file_00000000f3608206ad8272076ba665fc;localxattrsupdated.
Helper: ../tmp/library_helpers_project2/library_file_transfer.py.
Defaultcreate without directory_id failed404; explicitfolder succeeded.
Finalartifactupload should use explicitdirectory_id and applyreturnedxattrs.

The current24KiB+state JSONs and processlogs are authoritative. This note is a
handoffcheckpoint; inspect state ratherthanassuming a job hascompleted.

## Expanded dependency audit correction

The imported NumPy runtime is 2.0.1, despite installed distribution metadata
reporting 2.0.0. The expanded lock now pins 2.0.1; original core lock and all
frozen run identities remain unchanged. No packages were installed or altered.
Both observations are saved in runtime_import_versions.json. This correction
describes the measured runtime, not a claim of fresh-environment validation.

## Checkpoint at 2026-11-25 21:07 Asia/Shanghai

- Clean scope complete:882 runs,882 native pixelAUROC,684 scheduled nativeAP/PRO.
- Template mechanism complete216 records;72 clean parity groups,12960 scores,
  zero experiment errors, one recorded infrastructure interruption.
- Robust GPU inference complete228; actual PID43648 exited0, shell+observer agree;
  all inference hashes verified. CPU native queue remains active for final classes.
- Clip/demo agent now ownsGPU for78 remaining calibrations, video/package and
  fresh-unpacked verification;36 template demo calibrations already complete.
- DINO and baseline timing code corrected BEFORE measurement:4threads uniformly,
  no mixed interrupted timing attempts, measured-onlyqueryGPU peaks. Independent
  preflight11checks passed. Frozen model/profiler/source/result hashes unchanged.
- Root extension CPU regression:37passed in3.95s, evidenceJSONsaved.
- Scientific review added gated memory/latency resource tables/figures; no final
  PDF compile yet. Await actual measurements then rebuild/inspect all9PDFpages.
- Quiet stage must wait for EVERYrobustCPU/demo/plot process exit, then sequential:
  benchmark_expanded, benchmark_baselines, profile_memory--run (42workers).
  No otherProject2Python, reportrendering/tests/package during measuredruns.
- requirements-expanded-lock.txt nowpins actually importedNumPy2.0.1; installed
  metadata2.0.0 remains recorded. No packageschanged; original corelockpreserved.
- New extensions/write_completion_zh.py writesREADME_RESULTS_ZH.md onlyafterlocal
  deliveryauditpasses; notyetexecuted. package_review excludesduplicatedfresh-
  unpackpayload while retaining validation_actual_outputs JSONevidence.
- Currentlocal extension_checkpoint.zip has118files/450339bytes. Requiredprepared
  uploadhelper failed BEFOREpreparation with tools/list networkfailure. Last
  confirmed durablecheckpoint remainsversion1, notthecurrentlocalZIP. Do notclaim
  newbackup saved. Helpercopiesare ../tmp/library_upload_project2/. Allproject
  filesremaininrequestedlocalProject2. Finaluploadsnotyetattempted.

## 2026-11-25 21:39 Asia/Shanghai: scientific grids and demo verified

- Clean experiments: 882 configurations (360 preserved + 522 new), all native
  pixel AUROC complete; 684 scheduled native AP/AUPRO evaluations complete.
- Robustness: 228 formal configurations and independent completion audit passed;
  the separate 72 post-hoc padding-score diagnostics preserve all formal results.
  Template nuisance diagnosis: 216 records complete. All these workers exited.
- Demo: 114 calibrations ready; final fresh extraction independently reproduced
  score, raw map and native map exactly for ten methods with network disabled.
  Both actual validation processes exited 0. The frozen demo ZIP and required-name
  alias share SHA256 acec7b1ec7210f3acaac796ea61e7c18c27dcabcac3798883a3078a67f071211.
  A 48-second H.264 walkthrough contains all twelve fixed cases, including misses.
- CAE-only deterministic cuDNN policy restored bitwise formal parity; all 114
  demo configurations were rescored. Earlier attempts and path failures remain
  recorded. No frozen model or formal accuracy output was changed.
- Independent performance preflight v2 passed 14 checks, including method-scoped
  cuDNN settings. DINO benchmark now has exclusive CPU/GPU authorization; baseline
  benchmark and 42 fresh-process memory profiles remain queued sequentially.
  No report rendering, tests, packaging or other Project2 Python runs during timing.
- Final PDF rebuild, visual review, delivery audit and review archives follow the
  actual measurements. AnomalyCLIP/D and public publication remain incomplete for
  the already documented asset-access and user-approval reasons, respectively.

## 2026-11-25 22:07 Asia/Shanghai: quiet measurements finished

- DINO timing exited 0: 168 blocks (42 warm-up, 126 measured), 42 fresh builds;
  all 42 formal calibration-score checksums and repeat checksums match exactly.
  Full / balanced25: 166.223 / 76.728 ms per image, 1.878 / 2.951 s mean build,
  119.5 / 29.875 MiB retained vectors. OpenCV/Torch/FAISS each use four threads.
- Baseline timing exited 0: 144 blocks, 2880 queries, all 36 category-method
  groups exactly match formal scores and all repeats. Mean ms/image: RGB 35.085,
  SSIM 38.553, ECC+RGB 73.308, ECC+SSIM 105.007, CAE 15.159, C 27.878.
  CPU methods' residual shared-process CUDA counters are not GPU requirements.
- All 42 fresh-process memory workers completed in 758.45 s, queue exit 0 and
  independent audit exit 0; all source/plan/bank/formal-score bindings passed.
  Full / balanced25 mean lifetime CPU peaks: 1949.238 / 1998.530 MiB; query-end
  RSS means: 1595.367 / 1533.738 MiB; maximum CUDA allocation 122.093 MiB for both.
  Construction materializes the full candidate bank, so vector savings do not
  imply lower construction peaks. All measured workers are now stopped.
- Scientific review is authorized to rebuild complete tables, supplement,
  resource figures and the final PDF. Root will inspect every final PDF page,
  bind the visual review to exact source/PDF hashes, then run the delivery gate
  and create the local review archives. Demo ZIP remains frozen and validated.

## 2026-11-25 22:15 Asia/Shanghai: final local delivery gate passed

- Final expanded report: eight body pages plus one reference page. Root inspected
  every final rendered page and all three new resource figures. Column fragments
  and the memory-plot legend were corrected without changing scientific values.
  PDF SHA256: 547dd9a9f2c9d1e75fa874fc8d3faca06783ef073342c0502e573d6e6e9da76a.
- The completeness-enforced delivery audit exited 0 with all 25 gates passed,
  including original-file preservation, scientific grids, trained checkpoints,
  timing and memory audits, report freshness/pages, and offline unpacked demo.
  Local readiness explicitly excludes blocked AnomalyCLIP/D, public release,
  unknown student identities and optional arXiv publication.
- Generated README_RESULTS_ZH.md from verified measurements. Final report and
  standalone video copies are byte-identical to the reviewed originals. Local
  review archives now follow, with CRC and every-payload SHA256 verification.
  No agent experiment, profile, render or model process remains running.
