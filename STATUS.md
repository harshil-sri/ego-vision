# STATUS

Working log for the GLM window (branch `glm-window`). Newest entries at the
bottom. Every number links to a command that was actually run on this machine;
anything not run is marked NOT RUN.

## Setup facts (2026-10-23)

- Runtime: WSL2, Python 3.12.3 at `~/.venvs/global/bin/python3`, torch
  2.6.0+cu124, CUDA works on RTX 4060 8GB (`torch.randn(8,8,device='cuda')`
  matmul OK).
- ffmpeg: apt 6.1.1 at /usr/bin/ffmpeg (installed by owner) + static build at
  ~/.local/bin/ffmpeg; ffprobe available both ways; aria2c 1.37 at /usr/bin.
- Disk: data on /mnt/ssd (149 GB free, ext4). C: has only 78 GB free — never
  used for data. See reports/data_access.md.
- New webcam: verified, ~19.4 FPS at 640x480 and 1280x720 MJPG
  (reports/camera_check.md). Camera released after test; nothing holds
  /dev/video0 during the night.
- Kaggle CLI works (account harshilsrivastav,
  KAGGLE_CONFIG_DIR=/home/harshil/.kaggle-accounts/mrigankrana). GPU policy:
  local GPU shared (<=4 GB, short runs); big training -> Kaggle.

## Log

- 2026-10-23 22:12 — branch `glm-window` created; existing camera layer +
  docs committed (b8006ab). Repo skeleton dirs created.
- 2026-10-23 22:20 — official EPIC downloader started for P01_01; sustained
  182 KB/s over 45 s -> route rejected. (reports/data_access.md)
- 2026-10-23 22:24 — HF mirror probe: 3.09 MB/s over 10.9 s (32 MB).
  Mirror holds 201 train-split videos, 340.8 GB; no validation videos.
- 2026-10-23 22:33 — verb counts computed from official CSVs
  (`python -m scripts.verb_counts --annotations /mnt/ssd/epic-tools/epic-kitchens-100-annotations`)
  -> reports/verb_counts.md. All 8 candidate verbs > 100 train instances
  (min: mix 212, pour 655; max: open 4851). No verb-list change needed.
- 2026-10-23 22:38 — subset selected: 55 train videos, 63.7 GB,
  2,995 candidate-verb train instances
  (`python -m scripts.select_videos --budget-gb 75 ...` ->
  reports/selected_videos.csv). Bulk download running in background
  (pid 156290, log /mnt/ssd/epic-kitchens/logs/hf_download.log).
- 2026-10-23 22:40 — new webcam measured: 19.4 FPS @ 640x480 and 720p MJPG.

## Current state (updated 2026-10-24 00:00 IST)

- RUNNING: bulk HF download (55 videos / 63.7 GB; ~14 GB done, ~2.8 MB/s);
  downscale watcher transcodes completions to /mnt/ssd/epic-kitchens/EPIC-256
  every 10 min (289 MB so far). Kaggle GPU policy: train on Tanish's account
  (mahajantanish1) via KAGGLE_API_TOKEN; NO local GPU until the owner wakes.
- Subagents in flight: WP3 models/training/eval (files landing, tests running);
  WP5 static web UI (src/app/static/ being written).

## Log (continued)

- 2026-10-23 23:00 — WP2 COMPLETE: 5 reference pieces + 3 exercises
  (knn/softmax/batchnorm, loops->vectorized, gradient check, unbiased-var
  BN subtlety) + 5 owner stubs + equivalence vectors/harness (6 tests) +
  8 worked examples in docs/worked/ with every number verified against the
  code. All tests green at commit time.
- 2026-10-23 23:05 — WSL crash (user report): download process survived,
  nothing lost; hourly wake-up automation re-verified.
- 2026-10-23 23:20 — WP1b subagent DONE: src/data (annotations, splits w/
  V1 internal validation, video_io, EpicVerbDataset, synthetic) + scripts
  (downscale idempotent, bench_loader, annotation_check) + 31 tests pass.
  REAL-DATA: 5/5 annotation cuts match inclusive stop_frame EXACTLY;
  downscale P01_107 362MB->10MB, frames 5972->5972 preserved; loader bench
  decode 1.94 clips/s vs pre-extracted 198.45 clips/s (reports/loader_benchmark.md).
- 2026-10-23 23:40 — WP5 backend DONE (mine): engine (scan/cooking phases,
  event bus, D6 smoothers, idle nudge, wrong-order banner), overlay,
  embedders (toy/dinov2/resnet/clip), verb sources, FastAPI (MJPEG + WS +
  REST), run_app CLI (keyboard/clip/live x web/cv, --synthetic).
  Tier 1 smoke test 3/3 on synthetic frames (scan->wrong-order->full
  recipe->done, session jsonl verified). Server boot verified: /api/state,
  /video/stream OK.
- 2026-10-24 00:00 — WP4 (matcher eval scripts verified on synthetic
  frames), WP6 docs (ARCHITECTURE/GLOSSARY/STUDY_QUEUE), WP7 packaging
  (requirements pinned, Makefile, check_all.sh, README). check_all full
  run deferred until WP3 subagent's files settle (two pytest processes
  collided; unit+equivalence suites green separately at their commits).

- 2026-10-24 00:55 — WP3 subagent DONE: src/models (backbones resnet18/34/
  mobilenet_v2, variants single_frame/tsn_avg/temporal_attn w/ registry
  attention, eval-mode predict_probs), src/train (strict config loader,
  loop w/ AdamW|SGD+cosine|step+AMP+class-weights+grad-clip+seeds,
  overfit-32 gate >=0.99, log.csv, best-by-val-mean-class-acc, verb_map.json),
  eval w/ majority baseline beside every number, latency bench (CPU table
  measured; 4060 NOT RUN until morning), webcam eval tooling. Real bug
  found+fixed: infinite iteration on map-style Dataset. Full suite 85/85.
- 2026-10-24 01:00 — real-data CPU dry-run OK: train --train-limit 6
  --epochs 1 on EPIC-256 videos (6 segments decoded, 1 epoch, checkpoint
  saved). Val empty until P22/P30 videos finish downloading (they are in
  the selection: 5+5 videos, 593 candidate instances).
- 2026-10-24 01:05 — UI subagent DONE: static web app (scan wizard w/
  countdown+thumbs+retake, recipe timeline, debug drawer, keyboard verbs,
  presentation mode, help overlay, WS reconnect states) verified headless
  (events, state transitions, MJPEG). Engine embedder pre-warm added.
- 2026-10-24 01:10 — KAGGLE KERNEL PUSHED + RUNNING:
  mahajantanish1/ego-vision-baseline (Tanish account, GPU, internet).
  Flow: clone glm-window -> annotations -> stream 55 videos from HF mirror
  -> downscale in-batch -> overfit-32 gate on real clips -> baseline train
  (12 epochs) -> outputs in /kaggle/working/runs. Expected ~2h.
- 2026-10-24 02:35 — wake-up check: download 40/63.7 GB alive; watcher
  alive; Kaggle baseline kernel still RUNNING (~2.5h). CV UI probed under
  WSLg: this venv has opencv-python-headless shadowing opencv-python, so
  imshow is unimplemented -> run_app --ui cv now exits with a clear fix
  message instead of crashing. Fix (morning, owner decision — shared
  global venv): pip uninstall opencv-python-headless. Web UI unaffected.
- 2026-10-24 03:35 — wake-up: download ACTIVE at ~2.1 MB/s measured over
  30 s (du rounding made it look stalled; 38/55 files done, tqdm ETA
  ~4h20m — the late-selection files are larger). Kaggle baseline kernel
  still RUNNING (~3.5h). Watcher alive.
- 2026-10-24 04:35 — wake-up: download healthy — 3.4 MB/s over a 90 s
  window, 6 files in parallel; P22 (heldout) videos now arriving, which
  will make the local validation split non-empty. Kaggle baseline still
  RUNNING (~4.5h).
- 2026-10-24 05:35 — wake-up: download 49.5/63.7 GB (42/55, ~2h left);
  Kaggle baseline still RUNNING (~5.5h; T4 + on-the-fly decode is the
  long pole, within the 12h limit). scripts/harvest_kaggle.py added:
  one-command kernel harvest with anti-fabrication guards.
- 2026-10-24 07:05 — DOWNLOAD COMPLETE: 55/55 videos, 64.8 GB, 5h07m wall
  (avg ~3.5 MB/s). All 55 downscaled copies VALID (ffprobe-checked) at
  /mnt/ssd/epic-kitchens/EPIC-256 (2.0 GB). FINAL SPLIT on the full corpus
  (make_splits, heldout P22+P30): train 2402 segments / 45 videos; val 593
  segments / 10 videos. Subset verb counts (train): take 722, put 604,
  open 411, close 330, wash 182, cut 84, pour 39, mix 30 — NOTE cut/pour/
  mix are under 100 ON THIS SUBSET (many-shot held on the full dataset
  only); class_weights default stays on; per-class numbers for mix (30
  train, 0 val) will be noisy/absent. Kaggle baseline still RUNNING (~8h).

## 2026-10-24 ~06:50 IST — Kaggle timeline correction (evidence)
`kaggle kernels list -m` shows lastRunTime `2026-10-24 00:00:22` (UTC = 05:30:22
IST) for mahajantanish1/ego-vision-baseline. Push was ~18:15 IST Oct 23 → the
kernel spent ~11 h in the worker queue before execution began; it is ~1.25 h
into its 12 h execution budget (NOT over any limit). Output probe mid-run
returns empty as expected. Local-4060 validation of the same train path
(1 epoch, 64 segments) queued as the pre-push gate for any future kernel.

## 2026-10-24 06:40 IST — local-4060 pre-push gate PASSED (evidence)
`python3 -m scripts.train --config configs/train_baseline.yaml --device cuda
--epochs 1 --train-limit 64 --out-dir runs/local_gpu_sanity` — exit 0 in ~10 min.
train 64 segs/45 videos, val 593 segs/10 videos. epoch 0: train_loss 2.3720,
val_acc 0.1720, val_mca 0.1895 (majority baseline 0.3676 — 1 epoch on 64
segs is a pipeline check, not a quality number). Artifacts written:
best.pt/last.pt, config.yaml, log.csv, metrics.json, verb_map.json.
The exact train path any future Kaggle push uses is verified working.

## 2026-10-24 ~09:05 IST — variant pre-push gates PASSED (local 4060)
Same gate as baseline (1 epoch, 64 train segs, full 593-seg val, cuda):
- tsn_avg        exit 0: train_loss 2.3463, val_acc 0.2445, val_mca 0.2199
- temporal_attn  exit 0: train_loss 2.3423, val_acc 0.2479, val_mca 0.2221
(1ep/64segs = pipeline checks vs 0.3676 majority baseline, not quality numbers.)
Artifacts complete in runs/local_gate_{tsn,attn}/. Variant kernels are
cleared to push once the Kaggle baseline finishes (no parallel quota burn);
the kernel reads its variant from kaggle/variant.txt.

## 2026-10-24 ~10:10 IST — final verifier pass over post-fix state
`bash scripts/check_all.sh` → exit 0, ALL CHECKS PASSED (tests, registry
switch, recipe validation, headless app boot) after the morning's engine/
server/UI changes (session lifecycle, graceful shutdown, sampled-frame strip).

## 2026-10-24 ~10:40 IST — Tier 2 (clip mode) VERIFIED end-to-end + 2 bug fixes
First real Tier-2 run (`run_app --mode clip --clip EPIC-256/P22/videos/P22_104.MP4
--run-dir runs/local_gpu_sanity`) crashed twice — both bugs now fixed + tested:
1. model_source loaded state["model"] but train saves "model_state_dict"
   → loader now reads the train format (and prefers ckpt backbone/variant).
2. predict() permuted the stacked (T,S,S,3) window as a single frame →
   RuntimeError at the first model tick → tensor path rewritten to the
   dataset contract (RGB (1,T,3,S,S) [0,1]); engine loop now catches crashes
   and ends the session with an error event instead of freezing silently.
Verified run: scans → enroll → cooking; verb_predicted take@0.513 via ema
smoother; inference 155.7 ms/tick CPU (fps 51.7); events: 96 scan_progress,
16 ingredient_matched, 5 window_sample, 1 verb_predicted, idle_nudge.
New tests/test_model_source.py (3 tests). Suite: 92 passed (89 + 3; an earlier draft of this entry said 93 — corrected to match the actual pytest output).

## 2026-10-24 ~11:30 IST — Tier 3 (live mode) wiring VERIFIED (no camera)
`run_app --mode live --synthetic --run-dir runs/local_gpu_sanity` (port 8003):
scans → cooking; model ticks 331.9 ms/inference CPU (app.yaml device=cpu);
smoother withheld sub-threshold predictions on synthetic frames (correct —
the 1-epoch model has never seen procedural patterns); 96 scan_progress,
5 ingredient_matched, 7 window_sample logged. Live-camera Tier-3 run is the
same code path + webcam; awaiting trained checkpoint + owner.

## 2026-10-24 ~14:45 IST — Kaggle harvest (cancelled run) + local 4060 baseline started
Harvested the cancelled kernel's output (real numbers from the files):
- overfit-32 gate on Kaggle: PASSED — best_epoch 4, val_mean_class_acc 1.0000
  (majority_baseline_val 0.53125); gate ended 18704 s (~5.2 h) after run
  start — video download+downscale consumed most of that.
- baseline: exactly ONE epoch completed before the external cancel —
  epoch 0: train_loss 1.6115, train_acc 0.3497, val_loss 1.8067,
  val_acc 0.3575, val_mean_class_acc 0.2389. best.pt/last.pt recovered to
  runs/kaggle-baseline-partial/; small artifacts in reports/kaggle/.
- Full 12-epoch baseline RESTARTED locally on the RTX 4060 (~14:45 IST,
  runs/baseline, log /tmp/train_baseline_local.log): same config the
  kernel used, all 55 videos + annotations from /mnt/ssd. Zero further
  Kaggle quota consumed.

## 2026-10-24 12:55 (machine clock) — timezone labeling correction
This machine's clock is UTC (Etc/UTC), not IST. All "~..IST" labels written
in this file and HANDOFF.md during 2026-10-23/24 are actually machine-local
UTC; owner-local IST = label + 5:30. Kaggle CLI timestamps quoted as UTC
were already correct. Metric numbers are unaffected. Future entries use
"UTC" labels explicitly.

## 2026-10-24 13:55 UTC — P23_102 re-encoded; local 12-epoch baseline relaunched
Re-downscale: 698 s, 321 MB, ffprobe 178,476 frames = exact parity with the
original (annotations need <= 178,282). Row appended to downscale_check.md.
Training relaunched (~13:55 UTC, runs/baseline): 2402 train / 593 val segs,
process 313865 on cuda. Prior run died on the truncated file ~10 min in;
audit says this was the only short file of 55.

## 2026-10-24 15:30 UTC — baseline restarted with 6 dataloader workers
First relaunch ran 92 min without finishing epoch 0: process averaged exactly
1 core (92:59 CPU-min) with idle gaps -> serial decode/IO bottleneck at the
default --workers 2. Machine has 16 cores; restarted with --workers 6
(training math unchanged: same seed/shuffle/batch; Kaggle kernel used 4).
Expect ~25-40 min/epoch vs 90+; will verify against epoch-0 row timing.

## 2026-10-24 ~17:10 UTC — decode bottleneck found+fixed (fast_seek), WSL crash recovery
Root cause of 90-min epochs: sequential decode grab()s from frame 0 to the
target — a late segment pays ~100k+ grabs (documented cost model in
video_io.py). Audit on OUR EPIC-256 re-encodes: fast_seek (CAP_PROP_POS_FRAMES)
is PIXEL-EXACT on 40/40 sampled late segments and 21.5x faster (368.4s ->
17.2s for the same decodes). Knob plumbed: dataset fast_seek param + train
config fast_seek (default False; true in the 3 train configs + kernel cfg).
Second WSL crash of the session ~17:05 UTC killed trainer/app/pollers (files
intact, nothing lost — epoch 0 had not checkpointed). Camera detached by the
restart: needs usbipd re-attach from Windows. Training relaunched with
fast_seek after the crash.

## 2026-10-24 17:29 UTC — local baseline epoch 0 (fast_seek) — 26 min/epoch
epoch 0: train_loss 1.6141, train_acc 0.3168 | val_loss 1.8251, val_acc
0.2934, val_mean_class_acc 0.2105. best.pt + last.pt written. Epoch wall
time ~26 min (train ~15 + val ~8 + build) vs 90+ min pre-fast_seek.
(Kaggle cancelled run's epoch 0, for reference: val_acc 0.3575, mca 0.2389
— same ballpark, their files/worker count differed.) ETA 12 epochs ~22:30 UTC.

## 2026-10-24 18:25 UTC — baseline epochs 1-2 (27 min/epoch steady)
epoch 1: train_loss 1.1900, train_acc 0.4301 | val_acc 0.3002, mca 0.2205 (best so far)
epoch 2: train_loss 1.0190, train_acc 0.4879 | val_acc 0.2816, mca 0.2128 (val_loss rising 2.29 — early-overfit pattern on the 2402-seg subset; best.pt tracks epoch 1). 9 epochs remain, ETA ~22:30 UTC.

## 2026-10-24 19:25 UTC — baseline epochs 3-4
epoch 3: train_acc 0.5845 | val_acc 0.3406, mca 0.2086
epoch 4: train_acc 0.7152 | val_acc 0.3609 (best acc), mca 0.1708, val_loss 2.53
Overfit pattern on the 2402-seg subset as forecast; best mca remains epoch 1
(0.2205). 7 epochs left, ETA ~22:30 UTC.

## 2026-10-24 20:12 UTC — baseline STOPPED at owner request (GPU needed)
Stopped after epoch 7 of 12 (owner needs the GPU). Final log rows:
ep5 train_acc 0.7977 val_acc 0.3406 mca 0.1893 | ep6 train_acc 0.9063
val_acc 0.3288 mca 0.1484. Banked artifacts in runs/baseline/:
best.pt (epoch 1, val_mca 0.2205 — the max over the run), last.pt (epoch 7),
log.csv, verb_map.json, config.yaml. GPU released; no runs active.

## 2026-10-24 ~21:15 UTC — reasoning-layer work session (owner plan items 1-3)
All numbers from actual runs; caches/reports regenerate together.

**1. Smoother bake-off (D6)** — reports/smoother_eval.md, 593 val segs replayed
per-video, min_conf 0.5: raw coverage .202/tick-acc .049/fire-precision .254;
ema coverage .024 (EMA smears across segment transitions); majority coverage
.568/fire-precision .213; hysteresis like ema. Weak-model regime: confident
fires right ~25% of the time (8 classes; chance 12.5%).

**2. Recipe-aware verb prior** — src/pipeline/prior.py (soft mask to
remaining-step verbs, leak knob), engine knob recipe_prior/prior_leak.
5 unit tests incl. an engine-level flip test. ALSO FIXED a real bug found by
that test: the smoother was built over recipe.verbs (6) while model probs
are 8-wide — verb names were mislabeled via index (this morning's Tier-2
'take@0.513' was actually model-class 'close' relabeled). Smoother now uses
verb_source.verbs in model modes.

**3. Reasoning-chain eval** — scripts/eval_loop.py, perfect-matcher protocol,
15-step pseudo-recipes. KEY FINDING: even ORACLE verbs advance only 33.6%
under the strict machine (real action interleaves; 58 wrong_orders) — the
logic layer was as much the bottleneck as the model. Added an 'optimistic'
state-machine policy (later-step match advances the pointer; knob, strict
default preserved + 5 new tests). Optimistic results: oracle .748 advance,
6/10 completed; model rows all improve AND the prior now HELPS: majority
0.077→.133 with prior (vs raw-off-strict baseline 0.0 — 9x). Best demo
config: majority + optimistic + prior.

Suite: 102 passed (was 92).

**4. Consolidate/ship (final)** — HANDOFF.md refreshed 2026-10-25:
Tier-2 'take@0.513' corrected (verb-alignment bug, mechanics were right),
timezone note (machine clock = UTC), reasoning-layer rows + numbers added
(smoother bake-off, loop eval, local baseline best ep1 mca 0.2205,
fast_seek audit 40/40 @ 21.5x), eval commands + recommended demo config
(majority + optimistic + recipe_prior, pending D6/D9/D10 sign-off),
tests count 88 -> 102. Fresh gates this session: `pytest tests/ -q`
102 passed in 17.89s; `bash scripts/check_all.sh` exit 0 (run earlier
this turn-series, "ALL CHECKS PASSED"). GPU left free (8% util, no
trainer); camera still awaits owner re-attach (usbipd 4-10).

**2026-10-25 wake-up — val error analysis (CPU, cache-only)** — new
scripts/eval_error_analysis.py + reports/val_error_analysis.md off the
banked 593-seg prediction cache. Findings (all from the run above):
(1) top confusion open->close = 20.0% of all errors — both non-recipe
verbs, so the runtime prior masks it (demo-recipe subset accuracy
0.2207/213 segs ≈ overall 0.2142: in-recipe verbs are NOT easier);
(2) min_conf sweep: 0.4 dominates 0.5 for the demo (coverage .971 vs
.568, fire precision .2168 vs .2125, tick acc .199 vs .116) —
recommended config now majority + min_conf 0.4 + optimistic + prior;
(3) item-5 triage: retraining the same single-frame variant fights for
decimal points (cut recall .044, put .031, take .173); temporal
variants are the better GPU axis if hours get spent. GPU still free,
no trainer, downloads complete (65G corpus), tree was clean at e528f4d.

**2026-10-25 (post-wake-up) — D9 policy knob plumbed into the engine +
demo preset** — gap found while continuing the todo: EngineConfig had
recipe_prior/prior_leak but NO policy knob, so the recommended
'optimistic' tracking was unreachable from the live app (eval_loop only).
Now: EngineConfig.policy (default strict, both machine construction
sites), app.yaml knob line, and configs/app_demo_recommended.yaml — the
measured-best demo config in one file (majority k=5, min_conf 0.4,
prior on leak 0.05, optimistic; evidence comments inline). Defaults
untouched pending D6/D9/D10 sign-off. Tests: 2 new engine wiring tests
(inject 'cut' at step 1: strict publishes wrong_order and stays,
optimistic publishes step_advanced and jumps to index 3). Suite: 104
passed in 17.62s (fresh run above). Owner also asked to disable the
hourly wake-up automation — deleted this session.

**2026-11-10 / 11 (Windows session) - frozen-feature verb model + research pilot.**
Moved to native Windows (`C:\ssd-data`, `src/paths.py`). Found that the
old pipeline matched the raw narration word, not the verb class: 2,995
clips used where 5,435 were usable. Extracted frozen features for all
6,991 segments: DINOv2 ViT-S/14 (878 s) and VideoMAE-B SSv2 (937 s).
Heads on the V1 split (train 3,720 / val 1,715, majority 0.319), last
epoch, 3 seeds: DINOv2 best 0.42 acc / 0.33 mca; VideoMAE 0.67 acc /
0.65 mca (`python -m scripts.train_head --sweep`). Saved
`runs/videomae_mlp`. App path equals cached features on 40 clips; 88 ms
per prediction on the GPU. Sliding-window evaluation on the full held-out
videos (10,205 ticks): 0.56 accuracy on demo-verb ticks, confident on
about 60% of no-demo-verb ticks; a "none"-class head trained on sliding
windows did not beat thresholding (`reports/verb_model_frozen.md`).
Clip mode ran end to end on P30_110. Tests: 117 passed, 0 skipped.
Research: HoloAssist pilot parts 1, 2, 2b, 3, 4 and the gap map
(`reports/research_gap_map.md`). NOT RUN: live mode on a real recipe,
matcher on real ingredient frames. Nothing pushed.

**2026-11-11 (continued) - pilot part 5 from video, Ego-EXTRA as second dataset.**
HoloAssist: indexed the 155 GB video tar by range requests, downloaded
305 videos of 64 sessions (22 GB), VideoMAE features for 83,929 ticks
(77 min). Part 5 (`reports/holoassist_from_video.md`): hand state
predicted from video adds +0.022 average precision (95% interval 0.016 to
0.029) to instructor-onset prediction; human labels add +0.024. Shift
test (`reports/holoassist_shift_control.md`): onsets in predicted
fine-motor ticks at 0.35 times chance. Ego-EXTRA (transcripts, hand
tracking; 23.7 GB of video downloading): experts start about 0.8 unasked
long turns per minute in both protocols (`reports/egoextra_speech.md`);
measured wrist speed and finger motion show NO relation to unasked
expert speech (`reports/egoextra_hands.md`, `_fingers.md`). Test with a
video-based hand state on Ego-EXTRA: see the next entry. Nothing pushed.

**2026-11-11 (evening) - Ego-EXTRA from video; the cost reading is weakened.**
Downloaded the 136 Ego-EXTRA trainee videos (22 GB), VideoMAE features
for 191,658 ticks (central crop of the wide-angle frame). HoloAssist
models applied unchanged (`reports/egoextra_from_video.md`): unasked
expert speech does not avoid predicted fine-motor moments (1.11 times
chance); trainee speech does (0.90, assembly 0.77). On HoloAssist,
corrections avoid fine-motor moments as much as routine speech (0.41 to
0.51) and mistakes are rare there (0.5 per minute against 1.9), so need
explains most of the effect (`reports/holoassist_shift_control.md`).
Gap map sections 6 and 7 rewritten accordingly. Also today: HCI
literature pass, experimental hand-state signal in the app
(`src/pipeline/hand_state.py`), tests 123 passed. NOT RUN: live mode on
a real recipe, matcher on real ingredient frames. Nothing pushed.
Part 6, need held fixed, labels of 1,568 videos
(`reports/holoassist_need_controlled.md`): a pending next-step
instruction starts during fine-motor work at 0.17 times the odds of idle
hands (0.13 to 0.23); corrections are not delayed more by fine-motor work
(interaction 0.99, 0.84 to 1.20). Tests: 124 passed.
Part 6 from video (305 videos): pending instruction in predicted
fine-motor ticks 0.22 (0.10 to 0.41). Part 6c: a pending instruction
follows the end of an action by 1 to 2 s. Part 7: performer questions
avoid fine-motor work as much as instructor speech does (0.40 against
0.34). Part 8 (`reports/holoassist_wait_policy.md`): a stay-silent
score for corrections. Waiting before correcting does not separate the
mistakes performers fix alone from the ones instructors correct (both
take about 2 s); a model that knows the kind of mistake and the session
history does (without "drop": 29% unneeded speech at 20% failed
corrections, against 87% for waiting). 2026-11-12: all 1,493 usable HoloAssist videos are on disk
(102 GB) with features (408,801 ticks). Full-scale reruns done (old
results kept as `reports/*_305.*`): part 5 predicted hand state +0.043
average precision over task only (labels +0.029); shift test from video
0.36; part 6 from video test A 0.23 (0.17 to 0.31), test B 0.92 (0.73 to
1.19); part 8 from video (unneeded at 20% failed): history gate 0.41;
history + video with the window ending at the mistake start 0.37; with
2 s of tolerance and the window ending 1 s after the start 0.30, equal to
the label ceiling. Pushed to GitHub and main fast-forwarded at 8e38c5a.
Work continues on `main`. App: `src/pipeline/delivery.py` holds routine
step messages while the hands do fine-motor work (at most 8 s) and
publishes them as "say" events; warnings do not wait. Active only with
`--hand-state-dir`. The UI does not use "say" yet. Limit set to 8 s from a
replay on HoloAssist (`reports/holoassist_delivery_sim.md`): random-moment
messages in fine-motor work 32% -> 21%, mean delay 1.4 s; step-boundary
messages are almost never in fine-motor work (1.5%), so the rule does little
for them. App hand-state head retrained on all 1,493 videos (old one kept
locally as `last_305.pt`). Tests: 128 passed.

2026-11-12, work towards a paper:
- Robustness (`reports/holoassist_robustness.md`): the avoidance of
  fine-motor seconds holds in 95% of sessions, 18 of 19 task types, with
  a head that never saw the object (0.49), and with a second model type.
- Official split (`reports/holoassist_official_split.md`): task +
  predicted hand state AP 0.160 against 0.115 for task features.
- Rating study built in `study/` (20 clips, pre-registered). Waits for
  raters; Harshil hosts it and collects the codes.
- Related work: EgoIntrospect (self-reported interruptibility from
  egocentric video) must be cited; WTaG is a candidate second dataset,
  not downloaded.
- Second encoder (DINOv2 single frames,
  `reports/holoassist_robustness_dino.md`): 0.52 (VideoMAE 0.42), unseen
  objects 0.68, 91% of sessions below 1.
- Related work, second pass: the three new papers were checked against
  their text; the timing survey is published in TMLR. A keyword search
  of the interruption literature found an assembly experiment (2017)
  that already shows the cost of messages inside an action sequence.
  The novelty claim in `reports/research_gap_map.md` is narrowed.
- Rating study page checked by eye on desktop and phone size.
- WTaG downloaded and unpacked to `C:\ssd-data\wtag\extract`
  (9.9 h, 56 recordings, timed utterances with intents and instruction
  types, step intervals, no hand labels, no audio).
  Details in `reports/research_gap_map.md`.
- WTaG test (`scripts/wtag_from_video.py`, `reports/wtag_from_video.md`):
  instructor routine speech in predicted fine-motor seconds 0.91 times
  chance (not different from chance), corrections 0.96; user speech
  0.79, user questions 0.68. Same pattern as Ego-EXTRA.
- WTaG labelled sample (`scripts/wtag_label_check.py`, 240 moments
  labelled by eye by the assistant, blind): precise hand work at 38% of
  routine-instruction onsets and 40% of random seconds (ratio 0.94,
  0.67 to 1.31). The hand-state head is weak on kitchen video (AUC
  0.64). Labels in `reports/wtag_hand_labels.csv`; not checked by a
  person.
- Second batch (417 moments in all): precise hand work at 37% of user
  question onsets against 40% of random seconds (ratio 0.93, 0.67 to
  1.23). With labels the worker-side effect is not seen on WTaG
  either; the model's 0.68 is not confirmed. Both effects stand on
  HoloAssist only.
- Paper framing decided by Harshil (2026-11-12): the HoloAssist finding
  with honest limits; WTaG and Ego-EXTRA are reported as failed
  replications. HoloAssist by action length
  (`scripts/holoassist_action_length.py`): the avoidance is tied to
  screw, unscrew and insert at any length (0.46 under 2 s, 0.28 at
  10 s and more); other verbs 0.76 to 1.02.
- Ego-EXTRA label check (`scripts/egoextra_label_check.py`, 240 moments
  labelled by eye, blind): in furniture assembly, speech onsets fall on
  screw or insert 0.41 times as often as random seconds (0.22 to 0.72);
  expert alone 0.29. First replication outside HoloAssist. Labels by
  the assistant, not checked by a person.
- Ego-EXTRA label check, second batch (180 moments, furniture only):
  alone 0.78 (0.48 to 1.35); both batches 0.59 (0.40 to 0.86).
- Paper claim after the rating study (Harshil, 2026-11-13):
  descriptive plus negative result.
- Rater invitation text: `study/INVITE.md`. Study live on GitHub Pages
  (`.nojekyll` added, the Jekyll build failed on two reports).
- Rating study done, 2026-11-13 (`reports/rating_study.md`, 14 raters):
  routine held - now -0.24 (-0.60 to +0.14), H1 not supported; warning
  held - now -0.82 (-1.14 to -0.46), H2 supported; interaction +0.58
  (+0.02 to +1.13), H3 supported, barely. Observers do not prefer a
  held routine message. Collection closed after 1 day (amendment in
  `study/PREREGISTRATION.md`). Next steps in order are in
  `reports/RESEARCH_SUMMARY.md` ("What the paper needs next").
- Paper draft, 2026-11-13: `paper/draft.md` (first full draft, claim:
  descriptive plus negative result).
- Human label check prepared: `scripts/label_check_kit.py` writes a
  blind html sheet of 60 moments (Ego-EXTRA furniture, WTaG) to
  `runs/label_check/`; `scripts/label_agreement.py` gives agreement and
  kappa from the checker's file. Waiting for a person to label.
- Check sheets are online, encrypted (`scripts/label_check_publish.py`,
  `study/check/`). The full links and the messages for the checkers are
  in `runs/label_check/MESSAGES.md` (local only). Plan: 2 checkers, each
  does both sheets.
- 2026-11-14, error found by Harshil on the cooking check sheet: the
  WTaG frame grab by seek returned wrong frames (same picture several
  times). All 417 WTaG moments relabelled from correct frames; results
  changed (instructor 0.81, 0.59 to 1.08; user questions 0.66, 0.46 to
  0.92). Cooking check sheet rebuilt and republished at the same link.
  Ego-EXTRA sheets checked: not affected.
- 2026-11-19, first human checker, furniture (60 moments): agreement
  0.68, kappa 0.36 (three labels); S against the rest kappa 0.37 (0.05
  to 0.66). The checker uses S less often (5 against 13). Fair, not good
  agreement (`reports/egoextra_label_agreement.md`, paper section 6.4).
  A cooking answers file also came back, but it was made on the old
  sheet (2026-11-14 00:34 IST, before the fix at 12:16 IST), so it does
  not check the current labels; kept in runs/label_check/answers/ only.
  Still needed: second furniture checker, two cooking checkers.
- 2026-11-21, baseline: ProAssist's released evaluation outputs
  (checkpoint L4096-I1, eval.zip, stored at C:/ssd-data/proassist) give
  its speech times on 86 HoloAssist test and 87 validation videos. With
  our hand labels: ProAssist speaks in fine-motor seconds at 0.61 (0.56
  to 0.67), real instructors in the same videos at 0.49 (0.38 to 0.60);
  difference +0.12 (-0.01 to +0.25), validation +0.32. In idle time
  ProAssist 0.68, instructors 1.47 (`reports/proassist_baseline.md`,
  paper section 5.4). EgoVoice code and weights not public yet.
- 2026-11-21, reading: Sensible Agent and EgoIntrospect read in full;
  Kolbeinsson 2017 only from its full abstract (not open access). Paper
  section 2 corrected: Kolbeinsson compares fine and coarse breakpoints.
- 2026-11-21, email sent from Harshil's college address to the WTaG
  contact (yuweibao@umich.edu, from the repository README): may the 417
  labels stay public, is the encrypted check page acceptable, which
  licence covers the video-only release. Awaiting reply. Harshil is
  arranging one furniture and two cooking checkers.
- 2026-11-21, plan changed (publication-plan decisions): the 60-moment
  checks are replaced by a full human relabelling, and the rating study
  gets a confirmatory second round.
  - Relabelling site `study/label/` (12 encrypted pages, 2 people per
    batch, guide + practice; plan `study/label/ANALYSIS_PLAN.md`,
    analysis `scripts.relabel_analyze`). Private links:
    runs/label_check/relabel/links.md.
  - Rating study round 2 `study/rate/` (consent, anonymous, pilot raters
    screened out; `study/PREREGISTRATION_v2.md`, analysis
    `scripts.rating_study2_analyze`). Old `study/` link forwards there.
  - Collection sheet: deployed 2026-11-21 ("ego-vision responses",
    Harshil's personal Google account; address in `study/endpoint.js`).
    Tested from the live site; test rows deleted. Hand route stays as backup.
  - Next: Harshil sends invitations and records the first-invitation
    date in the pre-registration.
- 2026-11-22, paper strengthened while the labels and ratings come in:
  - Cost of speaking (`scripts.holoassist_speech_cost`, paper 4.6): after
    routine speech during fine-motor work the action ends within 1.5 s
    more often (1.48; 1.39 times the ratio for other actions); it is not
    resumed more; mistakes within 15 s 1.19 (1.02 to 1.37), but this
    comes from follow-ups (1.42) and is not robust (self-corrected only
    1.04; onsets in wrong actions dropped: fine/other 1.16, 0.96 to 1.37).
  - Held then released (paper 4.5, existing `reports/holoassist_idle_spell.md`)
    and the hands-stop result of `reports/holoassist_aftermath.md` are now
    in the draft.
  - Five figures (`scripts.paper_figures` -> `paper/figures/`), placed in
    the draft. HoloAssist fine ratios now have video-bootstrap intervals
    (`reports/holoassist_fine_ci.json`).
  - Timing audit (`scripts.timing_audit`) for any assistant's speech on
    HoloAssist; reproduces the ProAssist baseline
    (`reports/timing_audit_proassist.md`). Release folder `release/`
    with data card. Licences (chosen 2026-11-22): code MIT, labels CC BY 4.0.
  - Project page `site/` (served at /ego-vision/site/, not linked: it
    explains the rating study's comparison, so it stays unlinked until
    round-2 collection closes; then move it to the site root). Demo:
    HoloAssist R061-15July-ATV from 2:59, held-out-session model curve,
    transcript captions. Shareable video: `runs/demo/demo_timeline.mp4`
    (`scripts.demo_video`, not in git).
Tests: 135 passed.

## 2026-12-09 — wrap-up: rating study closed, human labels in, draft 2

- Rating round 2 closed early at 17 results (deviation recorded in
  `study/PREREGISTRATION_v2.md`); 16 used; no pre-registered test
  supported (`reports/rating_study2.md`, `reports/rating_sensitivity.md`).
  The rating page shows "study closed".
- Labels: one speed rule (median under 1 s per moment) excludes 4 results;
  7 of 12 batches have two labellers. 6 results are still missing
  (egoextra-4, -5, -6, wtag-1, and wtag-2 twice), due 2026-12-14.
- Paper: draft 2 (title, abstract, sections 6, 7, 9, 10, statements),
  LaTeX build (`python -m scripts.paper_to_latex`), checked bibliography.
- **When the last labels arrive (by 2026-12-14):**
  1. Export the "labels" tab of the responses sheet to
     `runs/label_check/relabel/answers/` (xlsx export works; save as csv).
  2. `python -m scripts.relabel_analyze`
  3. Update every human-label number in the abstract and sections 6.1 to
     6.5 from `reports/relabel_human.json` (counts of batches, kappas,
     ratios, the 3-of-45 expert counts).
  4. `python -m scripts.make_release`, `python -m scripts.paper_figures`,
     `python -m scripts.paper_to_latex` (it warns if a citation text moved).
  5. Take the labelling pages (`study/label/`) offline.

## 2026-12-14 — IJHCS chosen; journal build

- Journal: International Journal of Human-Computer Studies (Elsevier,
  subscription route free; preprints allowed; single-anonymized review).
  Elsevier policy asks for an ethics statement with an approval number or
  a reason for exemption: ask the college for an exemption letter.
- `python -m scripts.paper_to_latex --journal ijhcs` builds
  `paper/latex/ijhcs.tex` (elsarticle) and checks the limits (abstract
  247/250 words, 5 highlights of at most 85 characters, 6 keywords).
  Journal-only files: `paper/ijhcs/` (statements, highlights, cover letter).
- Title page: Harshil Srivastav, VIPS-TC Delhi. Labellers thanked by name
  (seven; the excluded labeller is not named).
- Labels: still 22 results on 2026-12-14; the 6 missing ones are pending.
- Still needed from the author: bio (100 words) and photo, Zenodo DOI for
  the data deposit, TechRxiv upload, the ethics letter.
