"""Official AnomalyCLIP inference adapter and normal-calibrated score fusion.

The adapter requires the actual official MVTec-trained prompt checkpoint. It
never falls back to standard CLIP prompts or randomly initialized parameters.
Source: https://github.com/zqhang/AnomalyCLIP (test.py / test.sh).
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from .clip_setup import BASE_FILENAME, CHECKPOINT_RELATIVE, SOURCE_DIR, inspect_setup


class AnomalyCLIPPredictor:
    """Frozen, object-agnostic official predictor; no target images fit the model.

    The default 518 x 518 square input follows the official VisA test command.
    Pass image_size=448 only for a separately disclosed resolution-controlled
    extension. DINO's aspect-preserving preprocessing is not claimed identical.
    Returned maps already contain official Gaussian smoothing; the evaluator
    should only resize them to its chosen evaluation dimensions.
    """

    def __init__(self, category: str | None = None, *, device: str = "cuda",
                 image_size: int = 518, features_list: Iterable[int] = (24,),
                 sigma: float = 4.0, verify_hashes: bool = True):
        status = inspect_setup(verify_hashes=verify_hashes)
        if not status["available"]:
            raise FileNotFoundError(
                "Official AnomalyCLIP resources are absent. Run python -m extensions.clip_setup. "
                "Missing: " + "; ".join(status["missing"]))
        if image_size < 14 or image_size % 14:
            raise ValueError("AnomalyCLIP image_size must be a positive multiple of 14")
        features_list = tuple(int(x) for x in features_list)
        if not features_list or len(set(features_list)) != len(features_list) or any(x < 1 or x > 24 for x in features_list):
            raise ValueError("Choose distinct CLIP ViT-L block indices from 1 through 24")
        self.category = category
        self.image_size = image_size
        self.features_list = features_list
        self.sigma = float(sigma)
        if self.sigma < 0:
            raise ValueError("Gaussian sigma cannot be negative")
        self.device = device
        self._torch = importlib.import_module("torch")
        self._torch.manual_seed(111)
        self._torch.backends.cudnn.deterministic = True
        self._torch.backends.cudnn.benchmark = False
        if str(device).startswith("cuda") and not self._torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; pass device='cpu' explicitly")
        source = str(SOURCE_DIR)
        if source not in sys.path:
            sys.path.insert(0, source)
        self._official = importlib.import_module("AnomalyCLIP_lib")
        origin = Path(self._official.__file__).resolve()
        if not origin.is_relative_to(SOURCE_DIR.resolve()):
            raise RuntimeError(f"AnomalyCLIP import resolves outside the verified source: {origin}")
        prompt_module = importlib.import_module("prompt_ensemble")
        if not Path(prompt_module.__file__).resolve().is_relative_to(SOURCE_DIR.resolve()):
            raise RuntimeError("prompt_ensemble import collision; use an isolated Python process")
        parameters = {"Prompt_length": 12, "learnabel_text_embedding_depth": 9,
                      "learnabel_text_embedding_length": 4}
        # Keep the official model name because the upstream builder may use it.
        # The verified local cache contains the exact expected filename/hash, so
        # the upstream loader need not download or modify a global user cache.
        # Loading on CPU also fixes float32 precision.
        self.model, _ = self._official.load(
            "ViT-L/14@336px", device="cpu", design_details=parameters,
            download_root=str(SOURCE_DIR / "pretrained"))
        self.model = self.model.float().eval()
        learner = prompt_module.AnomalyCLIP_PromptLearner(self.model, parameters)
        checkpoint = self._torch.load(SOURCE_DIR / CHECKPOINT_RELATIVE,
                                      map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or "prompt_learner" not in checkpoint:
            raise ValueError("Official prompt checkpoint has an unexpected structure")
        learner.load_state_dict(checkpoint["prompt_learner"], strict=True)
        learner = learner.float().eval().to(device)
        self.model = self.model.to(device)
        self.model.visual.DAPM_replace(DPAM_layer=20)
        self.model.eval().requires_grad_(False)
        learner.requires_grad_(False)
        with self._torch.inference_mode():
            prompts, tokens, compound = learner(cls_id=None)
            text = self.model.encode_text_learn(prompts, tokens, compound).float()
            text = self._torch.stack(self._torch.chunk(text, dim=0, chunks=2), dim=1)
            self.text_features = text / text.norm(dim=-1, keepdim=True)
        # Text features are now fixed; the prompt learner is unnecessary at inference.
        del learner, checkpoint
        transforms = importlib.import_module("torchvision.transforms")
        self.preprocess = transforms.Compose([
            transforms.Resize((image_size, image_size),
                              interpolation=transforms.InterpolationMode.BICUBIC,
                              antialias=None),
            transforms.CenterCrop((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.48145466, 0.4578275, 0.40821073),
                                 (0.26862954, 0.26130258, 0.27577711)),
        ])
        self.metadata = {
            **status, "method": "anomalyclip", "backbone": "CLIP ViT-L/14@336px",
            "input_resolution": [image_size, image_size], "preprocessing": "official square bicubic resize and CLIP normalization",
            "features_list": list(features_list), "dpam_layer": 20, "prompt_parameters": parameters,
            "precision": "float32", "device": device, "target_reference_count": 0,
            "initialization_seed": 111, "reference_selection_seed": None,
            "image_score": "official global image/text abnormal softmax at temperature 0.07",
            "map_kind": "dense_smoothed", "map_sigma_already_applied": self.sigma,
            "map_aggregation": "sum of selected layer maps, no per-image normalization",
            "official_resolution": image_size == 518,
        }

    def fit(self, references=None):
        """Compatibility no-op: AnomalyCLIP uses zero VisA fitting images."""
        return self

    def predict(self, path) -> tuple[float, np.ndarray]:
        if isinstance(path, Image.Image):
            image = path.convert("RGB")
        elif isinstance(path, np.ndarray):
            image = Image.fromarray(np.asarray(path, dtype=np.uint8)).convert("RGB")
        else:
            with Image.open(path) as opened:
                image = opened.convert("RGB")
        tensor = self.preprocess(image).unsqueeze(0).to(self.device)
        with self._torch.inference_mode():
            global_features, patch_features = self.model.encode_image(
                tensor, list(self.features_list), DPAM_layer=20)
            global_features = global_features / global_features.norm(dim=-1, keepdim=True)
            probabilities = ((global_features @ self.text_features.permute(0, 2, 1)) / 0.07).softmax(-1)
            score = float(probabilities[:, 0, 1].item())
            maps = []
            for patch in patch_features:
                patch = patch / patch.norm(dim=-1, keepdim=True)
                similarity, _ = self._official.compute_similarity(patch, self.text_features[0])
                similarity_map = self._official.get_similarity_map(similarity[:, 1:, :], self.image_size)
                maps.append((similarity_map[..., 1] + 1.0 - similarity_map[..., 0]) / 2.0)
            if len(maps) != len(self.features_list):
                raise RuntimeError("Official encoder did not return every requested feature layer")
            raw = self._torch.stack(maps).sum(dim=0)[0].float().cpu().numpy()
        result = gaussian_filter(raw, sigma=self.sigma).astype(np.float32)
        if result.shape != (self.image_size, self.image_size) or not np.isfinite(result).all():
            raise ValueError("AnomalyCLIP returned an invalid map")
        return score, result


class CalibratedScoreFusion:
    """Fixed equal-weight DINO/CLIP score fusion fitted on normal development data.

    This utility fits normal-score location/scale, not model weights. Its global
    transform is shared by all test images; no per-image normalization occurs.
    The experiment uses 32 development normals disjoint from all reference sets
    and the first 20 demo-calibration normals. The latter fit only the separate
    95th-percentile fused-score decision threshold. It is a ranking score, not a
    calibrated defect probability. This is an explicitly extra-normal-data regime.
    """

    def __init__(self, dino_scores, clip_scores, *, clip_weight: float = 0.5):
        if not 0 <= clip_weight <= 1:
            raise ValueError("Fusion weight must lie in [0,1]")
        scores = np.column_stack((dino_scores, clip_scores)).astype(np.float64)
        if scores.ndim != 2 or scores.shape[0] < 2 or not np.isfinite(scores).all():
            raise ValueError("At least two finite paired normal development scores are required")
        self.location = np.median(scores, axis=0)
        q25, q75 = np.percentile(scores, [25, 75], axis=0)
        self.scale = np.maximum(q75 - q25, 1e-6)
        self.weights = np.array([1.0 - clip_weight, clip_weight])
        self.metadata = {"method": "fixed_normal_calibrated_dino_clip_fusion", "clip_weight": clip_weight,
                         "location": self.location.tolist(), "scale": self.scale.tolist(),
                         "development_count": len(scores), "score_is_probability": False,
                         "fitting_data": "separate normal development scores; demo calibration excluded",
                         "weight_selection": "fixed before test evaluation"}

    def score(self, dino_score, clip_score):
        paired = np.stack((np.asarray(dino_score), np.asarray(clip_score)), axis=-1)
        transformed = (paired - self.location) / self.scale
        return transformed @ self.weights


ClipPredictor = AnomalyCLIPPredictor


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--image-size", type=int, default=518)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    predictor = AnomalyCLIPPredictor(device=args.device, image_size=args.image_size)
    score, anomaly_map = predictor.predict(args.image)
    print(json.dumps({"image_score": score, "map_shape": list(anomaly_map.shape),
                      "map_min": float(anomaly_map.min()), "map_max": float(anomaly_map.max()),
                      "metadata": predictor.metadata}, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.output, anomaly_map)
