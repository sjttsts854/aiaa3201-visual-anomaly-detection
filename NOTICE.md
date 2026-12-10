# Sources and attribution

This is an AIAA3201 course implementation and controlled experimental study. The
normal-memory selection is a course-level adaptation of established coverage/coreset
ideas. It does not claim that coresets, pretrained DINOv2 features, or PCA foreground
masks are new. The full-bank baseline uses the official AnomalyDINO inference code.

- **AnomalyDINO** — Simon Damm and collaborators, WACV 2025. Official source:
  https://github.com/dammsi/AnomalyDINO, commit
  `dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0`, Apache-2.0.
- **DINOv2** — Meta AI. Official source and pretrained ViT-S/14 weights:
  https://github.com/facebookresearch/dinov2, commit
  `7764ea0f912e53c92e82eb78a2a1631e92725fc8`, Apache-2.0.
  Checkpoint SHA-256:
  `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`.
- **VisA / SPot-the-Difference** — Yang Zou and collaborators, Amazon Science,
  ECCV 2022. Data and preparation: https://github.com/amazon-science/spot-diff,
  commit `2a692ab575001cbde74d402d897a7286086c6199`. VisA images are CC BY 4.0;
  representative images and masks are attributed to this dataset. They are resized
  and overlaid with model predictions in figures. The official train/test split is
  preserved, with 20 normal training images per category held out for calibration.
- **PatchCore** — Karsten Roth and collaborators, CVPR 2022, provides prior work on
  representative normal patch memories. Paper: https://arxiv.org/abs/2106.08265.
  Its code is not copied into the local selector; the conceptual relation is cited.
- **CVPR author kit** — https://github.com/cvpr-org/author-kit, commit
  `a2369342011145be8c85e5ad21a9b61f9fa53473`. The original `cvpr.sty` and
  `ieeenat_fullname.bst` are retained with their source comments.

The report bibliography contains the required readings and distinguishes reproduced
components from the memory-selection study. The course instruction PDF is not
redistributed. The repository archive excludes the dataset, pretrained weights,
environments, caches, and private account configuration. The separately packaged
local demo includes official DINOv2 weights and upstream license files.

Authors: Jiatong SHEN (50027187) and Kingfung LUO (50012352). The user authorized public
GitHub publication on 2026-12-10. Publication does not submit coursework to the course
platform. No additional license is assigned to the students' original work.
