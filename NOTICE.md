# Sources and attribution

This AIAA3201 course implementation uses official AnomalyDINO inference and
adapts established normal-memory coverage selection for a controlled VisA study.

- **AnomalyDINO** — Simon Damm and collaborators, WACV 2025.
  [Official source](https://github.com/dammsi/AnomalyDINO), commit
  `dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0`, Apache-2.0.
- **DINOv2** — Meta AI.
  [Official source](https://github.com/facebookresearch/dinov2), commit
  `7764ea0f912e53c92e82eb78a2a1631e92725fc8`, Apache-2.0.
  ViT-S/14 checkpoint SHA-256:
  `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`.
- **VisA / SPot-the-Difference** — Yang Zou and collaborators, Amazon Science,
  ECCV 2022. [Data and preparation](https://github.com/amazon-science/spot-diff),
  commit `2a692ab575001cbde74d402d897a7286086c6199`. VisA images are CC BY 4.0.
  The preparation scripts preserve the official train/test split and reserve
  20 normal training images per category for calibration.
- **PatchCore** — Karsten Roth and collaborators, CVPR 2022.
  [Paper](https://arxiv.org/abs/2106.08265). Its representative-memory approach
  informs the study; its code is not copied into the local selector.
- **AnomalyCLIP** — [Official source](https://github.com/zqhang/AnomalyCLIP).
  The optional adapter requires the official source and pretrained assets.

Datasets, pretrained weights, and upstream repositories are obtained separately
by the setup scripts. Retain the licenses distributed with those resources when
redistributing them.

The README figures in `docs/images/` use VisA images and ground-truth masks
(Amazon Science; CC BY 4.0). They are resized, annotated, and overlaid with saved
model predictions; the difficult-case figure also includes cropped zooms.
The rendering code is in `extensions/qualitative.py` and
`extensions/qualitative_successes.py`.

Authors: Jiatong SHEN (50027187) and Kingfung LUO (50012352).
No additional license is assigned to the students' original work.
