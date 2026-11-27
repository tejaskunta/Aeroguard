"""Frozen DINOv2 ViT-S/14 backbone + a linear (logistic) head, as a drop-in crop verifier.

Feature = [CLS token, mean of patch tokens] of the final normed layer (2 x 384 = 768 dims), on the
same 224 x 224 crops and ImageNet normalisation as the MobileNetV3 verifier (224 = 16 x 14 patches).
Checkpoint = a dict {"type": "dino_lr", "backbone", "mu", "sd", "w", "b"}; only the head is trained.
"""
import torch

BACKBONE = "vit_small_patch14_dinov2.lvd142m"


def build_backbone(name: str = BACKBONE, pretrained: bool = True):
    import timm
    return timm.create_model(name, pretrained=pretrained, num_classes=0, img_size=224).eval()


@torch.no_grad()
def features(backbone, x: torch.Tensor) -> torch.Tensor:
    """x: preprocessed float batch (B,3,224,224) -> (B,768)."""
    t = backbone.forward_features(x)
    n_prefix = getattr(backbone, "num_prefix_tokens", 1)
    return torch.cat([t[:, 0], t[:, n_prefix:].mean(1)], dim=1)


def make_head(ckpt: dict):
    """Head on standardised features -> one logit per row (shape (B,))."""
    if ckpt.get("head", "linear") == "linear":
        w = torch.as_tensor(ckpt["w"], dtype=torch.float32)
        b = float(ckpt["b"])
        return lambda f: f @ w.to(f.device) + b
    mlp = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(768, 256), torch.nn.GELU(),
                              torch.nn.Dropout(0.2), torch.nn.Linear(256, 1))
    mlp.load_state_dict(ckpt["mlp"])
    mlp.eval()
    return lambda f: mlp.to(f.device)(f).squeeze(1)


class DinoVerifier(torch.nn.Module):
    """Callable like MineClassifier: returns one logit per crop, shape (B, 1)."""

    def __init__(self, ckpt: dict):
        super().__init__()
        self.backbone = build_backbone(ckpt["backbone"], pretrained=True)
        for k in ("mu", "sd"):
            self.register_buffer(k, torch.as_tensor(ckpt[k], dtype=torch.float32))
        self.head = make_head(ckpt)

    @torch.no_grad()
    def forward(self, x):
        f = (features(self.backbone, x) - self.mu) / self.sd
        return self.head(f).unsqueeze(1)


def is_dino_ckpt(obj) -> bool:
    return isinstance(obj, dict) and obj.get("type") == "dino_lr"
