"""Out-of-domain (non-aerial / non-farmland) image gate for GreenCover."""
from dataclasses import dataclass

import numpy as np
from PIL import Image
import torch
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

# ImageNet-1k categories that legitimately appear in aerial, satellite,
# landscape, water, or farmland imagery.
LANDSCAPE_CATEGORIES = frozenset(
    {
        "alp",
        "barn",
        "breakwater",
        "cliff",
        "coral reef",
        "corn",
        "dam",
        "dock",
        "geyser",
        "greenhouse",
        "harvester",
        "hay",
        "lakeside",
        "maze",
        "pier",
        "plough",
        "promontory",
        "rapeseed",
        "sandbar",
        "seashore",
        "stone wall",
        "thresher",
        "tractor",
        "valley",
        "volcano",
        "worm fence",
    }
)

# ImageNet texture/pattern classes that top-down crop rows or aerial grids
# frequently trigger at moderate confidence; only reject these at very high confidence.
TEXTURE_CONFUSION_CLASSES = frozenset(
    {
        "bannister",
        "doormat",
        "envelope",
        "mosquito net",
        "prayer rug",
        "shoji",
        "velvet",
        "window screen",
        "window shade",
        "wool",
    }
)


@dataclass
class DomainCheckResult:
    is_valid: bool
    reason: str
    top_label: str
    top_prob: float
    flat_ratio: float


def load_domain_classifier(device="cpu"):
    """Load a lightweight pretrained ImageNet classifier for OOD gating."""
    weights = MobileNet_V3_Small_Weights.DEFAULT
    model = mobilenet_v3_small(weights=weights).to(device).eval()
    categories = list(weights.meta["categories"])
    transforms = weights.transforms()
    return model, categories, transforms


def compute_flat_ratio(pil_img, size=256, diff_threshold=2):
    """Return fraction of pixels with near-zero local gradient (e.g. studio/UI backgrounds)."""
    gray = np.asarray(pil_img.convert("L").resize((size, size)), dtype=np.int16)
    dx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    dy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    flat = (dx < diff_threshold) & (dy < diff_threshold)
    return float(np.mean(flat))


def check_aerial_domain(
    pil_img,
    classifier=None,
    categories=None,
    transforms=None,
    device="cpu",
    reject_threshold=0.55,
):
    """Check whether an image looks like satellite, aerial, or farmland imagery.

    Everyday photos (portraits, indoor scenes, clothing, screenshots, objects)
    trigger high-confidence non-landscape ImageNet predictions, whereas top-down
    satellite/farmland imagery either matches landscape/agricultural classes or
    produces diffuse low-confidence predictions.
    """
    rgb_img = pil_img.convert("RGB")
    flat_ratio = compute_flat_ratio(rgb_img)

    if classifier is None or categories is None or transforms is None:
        return DomainCheckResult(
            is_valid=True,
            reason="Domain classifier unavailable; skipped OOD check.",
            top_label="unknown",
            top_prob=0.0,
            flat_ratio=flat_ratio,
        )

    tensor = transforms(rgb_img).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(classifier(tensor), dim=1)[0]
    top_prob_t, top_idx_t = torch.max(probs, dim=0)
    top_prob = float(top_prob_t.item())
    top_label = str(categories[int(top_idx_t.item())])

    if top_label in LANDSCAPE_CATEGORIES:
        return DomainCheckResult(
            is_valid=True,
            reason=f"Matched landscape/farmland class '{top_label}' ({top_prob:.1%}).",
            top_label=top_label,
            top_prob=top_prob,
            flat_ratio=flat_ratio,
        )

    effective_threshold = 0.80 if top_label in TEXTURE_CONFUSION_CLASSES else reject_threshold
    if top_prob >= effective_threshold:
        return DomainCheckResult(
            is_valid=False,
            reason=(
                f"Detected non-aerial/non-farmland subject: '{top_label}' "
                f"({top_prob:.1%} confidence)."
            ),
            top_label=top_label,
            top_prob=top_prob,
            flat_ratio=flat_ratio,
        )

    if top_prob >= 0.25 and flat_ratio >= 0.45:
        return DomainCheckResult(
            is_valid=False,
            reason=(
                f"Detected uniform background ({flat_ratio:.0%}) with non-aerial "
                f"subject '{top_label}' ({top_prob:.1%})."
            ),
            top_label=top_label,
            top_prob=top_prob,
            flat_ratio=flat_ratio,
        )

    return DomainCheckResult(
        is_valid=True,
        reason="Passed aerial/farmland domain check.",
        top_label=top_label,
        top_prob=top_prob,
        flat_ratio=flat_ratio,
    )
