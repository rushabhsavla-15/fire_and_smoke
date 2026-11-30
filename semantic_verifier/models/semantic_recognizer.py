"""SigLIP 2 zero-shot semantic recognizer with cached text embeddings and calibrated decision policy."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import torch
import yaml
from PIL import Image

from semantic_verifier.models.siglip2_loader import SigLIP2Bundle

ALLOWED_CLASSES = {"fire", "smoke"}


@dataclass
class CategorySpec:
    name: str
    group: str  # "positive" | "negative"
    target_class: str  # "fire" | "smoke" | "background"
    prompts: list[str]


@dataclass
class DecisionConfig:
    aggregation: str = "max"  # "max" | "mean" | "top2_mean"
    score_mode: str = "sigmoid"  # "sigmoid" | "logit"
    fire_threshold: float = 0.0001
    smoke_threshold: float = 0.0001
    min_margin: float = 0.0
    unknown_max_score: float = 0.0
    require_detector_class_match: bool = False


@dataclass
class SemanticResult:
    """Semantic recognition result and final accept/reject decision for one crop."""

    top_category: str
    top_score: float
    best_positive_category: str
    best_positive_class: str
    best_positive_score: float
    best_fire_score: float
    best_smoke_score: float
    best_negative_category: str
    best_negative_score: float
    margin: float
    final_class: str  # "fire" | "smoke" | "background"
    decision: str     # "ACCEPT" | "REJECT"
    reason: str
    category_scores: dict[str, float] = field(default_factory=dict)
    category_logits: dict[str, float] = field(default_factory=dict)


def _extract_pooled(output: Any) -> torch.Tensor:
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if isinstance(output, torch.Tensor):
        return output
    raise TypeError(f"Unexpected feature output type: {type(output)}")


def aggregate_scores(values: list[float], mode: str = "max") -> float:
    if not values:
        return float("-inf")
    if mode == "max":
        return max(values)
    if mode == "mean":
        return sum(values) / len(values)
    if mode == "top2_mean":
        top = sorted(values, reverse=True)[:2]
        return sum(top) / len(top)
    raise ValueError(f"Unsupported aggregation mode: {mode}")


class SigLIP2SemanticRecognizer:
    """Zero-shot semantic recognizer using cached SigLIP 2 text embeddings."""

    def __init__(
        self,
        bundle: SigLIP2Bundle,
        categories_config_path: str | Path,
        decision_config: DecisionConfig | None = None,
        batch_size: int = 32,
    ) -> None:
        self.bundle = bundle
        self.decision_config = decision_config or DecisionConfig()
        self.batch_size = max(1, int(batch_size))

        cfg_path = Path(categories_config_path)
        with cfg_path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        self.allowed_classes = set(raw.get("allowed_classes", ["fire", "smoke"]))
        self.categories: list[CategorySpec] = []
        self._flat_prompts: list[str] = []
        self._cat_prompt_slices: dict[str, slice] = {}

        for cat_name, cat_data in raw["categories"].items():
            prompts = [str(p).strip() for p in cat_data["prompts"] if str(p).strip()]
            if not prompts:
                continue
            start = len(self._flat_prompts)
            self._flat_prompts.extend(prompts)
            end = len(self._flat_prompts)
            self._cat_prompt_slices[cat_name] = slice(start, end)
            self.categories.append(
                CategorySpec(
                    name=cat_name,
                    group=str(cat_data["group"]).lower(),
                    target_class=str(cat_data["target_class"]).lower(),
                    prompts=prompts,
                )
            )

        self._text_embeds = self._encode_all_prompts()
        self._text_embeds_t = self._text_embeds.T.contiguous()
        self._logit_scale = self.bundle.model.logit_scale.exp().detach()
        self._logit_bias = self.bundle.model.logit_bias.detach()
        self._fire_cats = [c.name for c in self.categories if c.group == "positive" and c.target_class == "fire"]
        self._smoke_cats = [c.name for c in self.categories if c.group == "positive" and c.target_class == "smoke"]
        self._neg_cats = [c.name for c in self.categories if c.group == "negative"]

    @torch.inference_mode()
    def _encode_all_prompts(self) -> torch.Tensor:
        """Encode and L2-normalize all prompt texts once at startup."""
        all_embeds = []
        chunk_size = 64
        for i in range(0, len(self._flat_prompts), chunk_size):
            batch_texts = self._flat_prompts[i : i + chunk_size]
            text_inputs = self.bundle.processor(
                text=batch_texts,
                padding="max_length",
                max_length=64,
                truncation=True,
                return_tensors="pt",
            ).to(self.bundle.device)
            feats = _extract_pooled(self.bundle.model.get_text_features(**text_inputs))
            feats = feats / feats.norm(p=2, dim=-1, keepdim=True)
            all_embeds.append(feats.to(dtype=self.bundle.dtype))
        return torch.cat(all_embeds, dim=0)

    @torch.inference_mode()
    def compute_prompt_logits_batch(
        self, images_rgb: Sequence[Image.Image]
    ) -> torch.Tensor:
        """Return logits [N, P] on CPU (float32) for a batch of RGB PIL images."""
        if not images_rgb:
            return torch.empty((0, len(self._flat_prompts)), dtype=torch.float32)

        all_logits = []
        non_blocking = self.bundle.device.startswith("cuda")

        for i in range(0, len(images_rgb), self.batch_size):
            batch_imgs = list(images_rgb[i : i + self.batch_size])
            img_inputs = self.bundle.processor(images=batch_imgs, return_tensors="pt")
            pixel_values = img_inputs["pixel_values"].to(
                device=self.bundle.device,
                dtype=self.bundle.dtype,
                non_blocking=non_blocking,
            )
            img_feats = _extract_pooled(
                self.bundle.model.get_image_features(pixel_values=pixel_values)
            )
            img_feats = img_feats / img_feats.norm(p=2, dim=-1, keepdim=True)
            logits = (img_feats @ self._text_embeds_t) * self._logit_scale + self._logit_bias
            all_logits.append(logits.float().cpu())

        return torch.cat(all_logits, dim=0)

    @torch.inference_mode()
    def compute_prompt_scores_batch(
        self, images_rgb: Sequence[Image.Image]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (logits [N, P], sigmoid_probs [N, P]) for a batch of RGB PIL images."""
        logits_cat = self.compute_prompt_logits_batch(images_rgb)
        if logits_cat.numel() == 0:
            return logits_cat, logits_cat
        probs_cat = torch.sigmoid(logits_cat)
        return logits_cat, probs_cat

    def evaluate_from_prompt_scores(
        self,
        prompt_logits: list[float],
        prompt_probs: list[float],
        detector_class: str | None = None,
        decision_cfg: DecisionConfig | None = None,
    ) -> SemanticResult:
        """Aggregate per-category scores and apply the allowlist/threshold decision policy."""
        cfg = decision_cfg or self.decision_config
        agg = cfg.aggregation
        use_logit = cfg.score_mode == "logit"

        cat_probs: dict[str, float] = {}
        cat_logits: dict[str, float] = {}

        for cat in self.categories:
            sl = self._cat_prompt_slices[cat.name]
            cat_probs[cat.name] = aggregate_scores(prompt_probs[sl], agg)
            cat_logits[cat.name] = aggregate_scores(prompt_logits[sl], agg)

        scores = cat_logits if use_logit else cat_probs

        # Positive scores
        fire_cats = self._fire_cats
        smoke_cats = self._smoke_cats
        neg_cats = self._neg_cats

        best_fire_cat = max(fire_cats, key=lambda k: scores[k])
        best_fire_score = scores[best_fire_cat]
        best_smoke_cat = max(smoke_cats, key=lambda k: scores[k])
        best_smoke_score = scores[best_smoke_cat]

        if best_fire_score >= best_smoke_score:
            best_pos_cat, best_pos_cls, best_pos_score = best_fire_cat, "fire", best_fire_score
        else:
            best_pos_cat, best_pos_cls, best_pos_score = best_smoke_cat, "smoke", best_smoke_score

        best_neg_cat = max(neg_cats, key=lambda k: scores[k])
        best_neg_score = scores[best_neg_cat]

        top_cat = max(scores.keys(), key=lambda k: scores[k])
        top_score = scores[top_cat]

        # Decide which positive class & threshold to test
        if cfg.require_detector_class_match and detector_class in self.allowed_classes:
            eval_cls = detector_class
            eval_score = best_fire_score if eval_cls == "fire" else best_smoke_score
            eval_pos_cat = best_fire_cat if eval_cls == "fire" else best_smoke_cat
        else:
            eval_cls = best_pos_cls
            eval_score = best_pos_score
            eval_pos_cat = best_pos_cat

        threshold = cfg.fire_threshold if eval_cls == "fire" else cfg.smoke_threshold
        margin = eval_score - best_neg_score

        # Decision policy
        if cfg.unknown_max_score is not None and top_score < cfg.unknown_max_score:
            return SemanticResult(
                top_category="unknown",
                top_score=top_score,
                best_positive_category=eval_pos_cat,
                best_positive_class=eval_cls,
                best_positive_score=eval_score,
                best_fire_score=best_fire_score,
                best_smoke_score=best_smoke_score,
                best_negative_category=best_neg_cat,
                best_negative_score=best_neg_score,
                margin=margin,
                final_class="background",
                decision="REJECT",
                reason=f"Unknown/low-confidence content (top_score={top_score:.5f} < {cfg.unknown_max_score:.5f})",
                category_scores=cat_probs,
                category_logits=cat_logits,
            )

        if eval_score < threshold:
            return SemanticResult(
                top_category=top_cat,
                top_score=top_score,
                best_positive_category=eval_pos_cat,
                best_positive_class=eval_cls,
                best_positive_score=eval_score,
                best_fire_score=best_fire_score,
                best_smoke_score=best_smoke_score,
                best_negative_category=best_neg_cat,
                best_negative_score=best_neg_score,
                margin=margin,
                final_class="background",
                decision="REJECT",
                reason=f"Insufficient {eval_cls} evidence ({eval_score:.5f} < {threshold:.5f}); top={top_cat}",
                category_scores=cat_probs,
                category_logits=cat_logits,
            )

        if margin < cfg.min_margin:
            return SemanticResult(
                top_category=top_cat,
                top_score=top_score,
                best_positive_category=eval_pos_cat,
                best_positive_class=eval_cls,
                best_positive_score=eval_score,
                best_fire_score=best_fire_score,
                best_smoke_score=best_smoke_score,
                best_negative_category=best_neg_cat,
                best_negative_score=best_neg_score,
                margin=margin,
                final_class="background",
                decision="REJECT",
                reason=f"Recognized as {best_neg_cat} (margin={margin:.5f} < {cfg.min_margin:.5f})",
                category_scores=cat_probs,
                category_logits=cat_logits,
            )

        return SemanticResult(
            top_category=top_cat,
            top_score=top_score,
            best_positive_category=eval_pos_cat,
            best_positive_class=eval_cls,
            best_positive_score=eval_score,
            best_fire_score=best_fire_score,
            best_smoke_score=best_smoke_score,
            best_negative_category=best_neg_cat,
            best_negative_score=best_neg_score,
            margin=margin,
            final_class=eval_cls if eval_cls in self.allowed_classes else "background",
            decision="ACCEPT" if eval_cls in self.allowed_classes else "REJECT",
            reason=f"Verified genuine {eval_cls} (score={eval_score:.5f}, margin={margin:.5f})",
            category_scores=cat_probs,
            category_logits=cat_logits,
        )

    def recognize_batch(
        self,
        images_rgb: Sequence[Image.Image],
        detector_classes: Sequence[str | None] | None = None,
    ) -> list[SemanticResult]:
        """Run batched SigLIP 2 semantic recognition + decision policy on candidate crops."""
        if not images_rgb:
            return []
        logits_t, probs_t = self.compute_prompt_scores_batch(images_rgb)
        logits_list = logits_t.tolist()
        probs_list = probs_t.tolist()
        det_cls_list = list(detector_classes) if detector_classes is not None else [None] * len(images_rgb)

        return [
            self.evaluate_from_prompt_scores(lg, pr, dcls)
            for lg, pr, dcls in zip(logits_list, probs_list, det_cls_list)
        ]
