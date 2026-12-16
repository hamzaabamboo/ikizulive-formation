# Dance pose tracking models: video + occlusion (researched 2026-12-16)

Target: fixed camera (定点カメラ), 10 similarly dressed dancers, frequent crossings and long occlusions.
Current pipeline: `yolo11x-pose` + BoT-SORT (`pipeline/colab_track.py`) plus hand-written occlusion claims.

Ranking is by fit to that target, not by a single benchmark. Numbers are as published by each source; benchmarks differ, so numbers in different rows are not comparable unless they name the same benchmark.

## Identity tracking through occlusion (the current bottleneck)

DanceTrack is the matching benchmark: dancers, uniform appearance, heavy occlusion, non-linear motion. The DanceTrack authors found association, not detection, is the bottleneck ([arXiv 2111.14690](https://arxiv.org/pdf/2111.14690)).

| # | Model | Output | Occlusion evidence | Code |
|---|---|---|---|---|
| 1 | SAM2MOT (AAAI 2026) | boxes + masks + IDs | DanceTrack test 75.8 HOTA / 83.9 IDF1, zero-shot; cross-object interaction module for occlusion | none: repo holds only README/LICENSE/assets, README says "Incoming" (checked 2026-12-16, last push 2025-11-18) ([TripleJoy/SAM2MOT](https://github.com/TripleJoy/SAM2MOT)) |
| 2 | MOTIP (CVPR 2025) | boxes + IDs | DanceTrack 69.6 HOTA no extra data; 73.7 with val + CrowdHuman | [MCG-NJU/MOTIP](https://github.com/MCG-NJU/MOTIP) |
| 3 | MOTIP2 (2026) | boxes + IDs | DanceTrack 73.4 (L) / 74.8 (X) HOTA no extra data | not verified ([arXiv 2610.10391](https://arxiv.org/pdf/2610.10391v1)) |
| 4 | MATR (2025) | boxes + IDs | DanceTrack 71.3 HOTA with extra data | not verified ([arXiv 2509.21715](https://arxiv.org/html/2509.21715v1)) |
| 5 | SambaMOTR (ICLR 2025) | boxes + IDs | MaskObs tracks through occlusion; DanceTrack 69.0 HOTA (DAB-D-DETR) | [mattiasegu/sambamotr](https://github.com/mattiasegu/sambamotr) |
| 6 | KPR / KPRTrack (ECCV 2024) | ReID + pose tracks | built for multi-person occlusion; top on Occluded-PoseTrack-ReID | [VlSomers/keypoint_promptable_reidentification](https://github.com/vlsomers/keypoint_promptable_reidentification) |
| 7 | OC-SORT (CVPR 2023) | boxes + IDs | ORU/OCR occlusion recovery; DanceTrack 55.1 HOTA (BoT-SORT 54.2 per [survey 2506.13457](https://arxiv.org/pdf/2506.13457)) | [noahcao/OC_SORT](https://github.com/noahcao/OC_SORT) |
| 8 | SAM 3.1 Object Multiplex (Mar 2026) | masks + IDs | joint multi-object tracking; [arXiv 2612.01656](https://arxiv.org/pdf/2612.01656) reports it rarely recovers a target once its object score drops below 0 during occlusion | gated HF weights ([learnopencv](https://learnopencv.com/sam-3-whats-new/)) |

## Multi-person 3D pose/mesh tracking from video

| # | Model | Output | Occlusion evidence | Code |
|---|---|---|---|---|
| 9 | SAM-Body4D (Dec 2025) | per-person SMPL-like mesh tracks | SAM-3 masklets + occlusion-aware mask completion + SAM 3D Body; training-free, multi-human | [gaomingqi/sam-body4d](https://github.com/gaomingqi/sam-body4d) |
| 10b | DETRAM (ECCV 2026, Harvard + NVIDIA) | multi-person SMPL + IDs, box-promptable | PoseTrack21 (CoMotion eval) MOTA 73.6 / IDF1 80.6 / 10.87 FPS A4000 vs CoMotion 71.4 / 79.5 / 5.68; memory bank can drift IDs after long occlusion | none found ([arXiv 2607.09089](https://arxiv.org/html/2607.09089v1), [project](https://vcg.seas.harvard.edu/publications/detram)) |
| 10 | RAM (CVPR 2026) | multi-person 3D motion + IDs | PoseTrack21 74.4 MOTA, +6.4 IDF1 over CoMotion; motion predictor under occlusion | none found ([paper notes](https://en.papernotes.org/CVPR2026/human_understanding/ram_recover_any_3d_human_motion_in-the-wild/)) |
| 11 | Multi-HMR 2 (ECCV 2026) | detection + mesh + tracking | PoseTrack21 IDF1 75.2 / MOTA 65.5 vs 4D-Humans 72.5 / 60.2 | [naver/multi-hmr2](https://github.com/naver/multi-hmr2) |
| 12 | CoMotion (ICLR 2025, Apple) | SMPL tracks, online | PoseTrack21 (fixed eval) MOTA 71.4 / IDF1 79.5 vs 4D-Humans 56.7 / 70.9; trained with DanceTrack pseudo-labels; paper: "does not model tracks through long occlusions nor does it perform re-identification"; 176 ms/frame V100; intrinsics optional ([arXiv 2504.12186](https://arxiv.org/html/2504.12186v1)) | [apple/ml-comotion](https://github.com/apple/ml-comotion) |
| 13 | 4D-Humans / PHALP (PHALP: CVPR 2022) | SMPL + IDs | 3D location/appearance/pose prediction gives object permanence and amodal completion | [arXiv 2305.20091](https://arxiv.org/html/2305.20091v3), [PHALP](https://github.com/brjathu/PHALP) |
| 14 | PromptHMR-video (CVPR 2025) | SMPL-X world-coord, multi-person | box + interaction prompts; GVHMR-style video head | [yufu-wang/PromptHMR](https://github.com/yufu-wang/PromptHMR) |
| 15 | TRACE (CVPR 2023) | one-stage 3D humans + IDs | memory unit tracks through long occlusions | [project](https://www.yusun.work/TRACE/TRACE.html) |
| 16 | GLAMR (CVPR 2022, NVIDIA) | global mesh | generative motion infiller for severe, long occlusion | [project](https://nvlabs.github.io/GLAMR/) |
| 17 | SAM 3D Body (Meta, 2026) | full-body MHR mesh, single image | stated occlusion robustness; mask/keypoint prompts | [HF facebook/sam-3d-body-dinov3](https://huggingface.co/facebook/sam-3d-body-dinov3) |
| 18 | GVHMR (SIGGRAPH Asia 2024) | world-grounded SMPL, single person | RICH WA-MPJPE 78.8 vs WHAM 109.9 | [ACM](https://dl.acm.org/doi/10.1145/3680528.3687565) |
| 19 | TRAM | world-grounded SMPL, single person | best EMDB-2 world metrics in MoVelo table | [arXiv 2611.37331 table](https://arxiv.org/html/2611.37331) |
| 20 | WHAM | world-grounded SMPL, single person | contact-aware refinement | [ResearchGate](https://www.researchgate.net/publication/384181063_WHAM_Reconstructing_World-Grounded_Humans_with_Accurate_3D_Motion) |
| 21 | DanceHMR (SIGGRAPH Asia 2026) | whole-body SMPL-X incl. hands | built for dance hand occlusion and truncation | not verified ([project](https://shenwenhao01.github.io/dancehmr/)) |
| 22 | PARE (ICCV 2021) | SMPL, per frame | part attention as visibility cue for occluded joints | [mkocabas/PARE](https://github.com/mkocabas/PARE/) |

## 2D keypoints (per frame or multi-frame)

| # | Model | Occlusion evidence | Code |
|---|---|---|---|
| 23 | BUCTD (ICCV 2023) | CrowdPose 78.5 AP, OCHuman 47.2 AP | [project](https://cnai.epfl.ch/BUCTD/) |
| 24 | RTMO (CVPR 2024) | CrowdPose 73.2 AP, hard subset 65.3; one-stage, no detector | [mmpose/projects/rtmo](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmo) |
| 25 | ViTPose | OCHuman val >10 AP over MIPNet with GT boxes | [arXiv 2204.12484](https://arxiv.org/pdf/2204.12484) |
| 26 | Sapiens / Sapiens2 (Meta) | 308 keypoints; Sapiens2-5B 82.3 mAP in the wild; CC BY-NC | [sapiens2](https://github.com/facebookresearch/sapiens2) |
| 27 | YOLO26-pose (Ultralytics) | up to +7.2 AP over YOLO11 on COCO pose; stated better on partially hidden keypoints | [docs](https://docs.ultralytics.com/tasks/pose) |
| 28 | PAVE-Net (2025) | end-to-end multi-person video 2D pose | [zgspose/PAVENet](https://github.com/zgspose/PAVENet) |
| 29 | DSTA (CVPR 2024) | multi-frame regression; PoseTrack21 val 83.5 mAP | [zgspose/DSTA](https://github.com/zgspose/DSTA) |
| 30 | CoTracker3 (2024) | point tracks with visibility through occlusion; offline mode best on occluded points | [arXiv 2410.11831](https://arxiv.org/html/2410.11831v1) |

Excluded: Everybody Tracking Every Body (egocentric multi-camera, not fixed camera); juxtapose (SDK wrapper of RTMDet/RTMPose/ByteTrack, canonical repo [ziqinyeow/juxtapose](https://github.com/ziqinyeow/juxtapose)); MotionBERT / MotionAGFormer / STRIDE (single-person 2D-to-3D lifting).

## Claims checked from an external summary

- juxtapose canonical repo is `ziqinyeow/juxtapose`; `byte-pro-max/juxtapose` appears only as a copy on the GitHub topic page.
- "ViTPose significantly more robust than RTMPose under occlusion": no head-to-head OCHuman/CrowdPose source found. Unsourced.
- "SAM 3.1 gives persistent multi-person IDs": contradicted for occlusion recovery by arXiv 2612.01656.
- "OC-SORT/ByteTrack best for group dance": outdated. OC-SORT is 55.1 HOTA on DanceTrack; SAM2MOT is 75.8.
- 4D-Humans: valid, but beaten on PoseTrack21 by Multi-HMR 2 and RAM.

## Pick

- IDs on paper: SAM2MOT, but its code is not released. Runnable ID trackers with DanceTrack checkpoints: MOTIP, SambaMOTR.
- 3D per dancer: SAM-Body4D (needs gated SAM 3 / SAM 3D Body weights) or CoMotion (loads `SMPL_NEUTRAL.pkl` in `src/comotion_demo/utils/smpl_kinematics.py`; SMPL needs registration at smpl.is.tue.mpg.de). Multi-HMR 2 runs with no gated files.
- Bake-off on 4 hardest windows: see `data/output/bakeoff/`.
