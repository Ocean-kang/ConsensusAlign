from __future__ import annotations

import torch
import torch.nn.functional as F

from consensusalign._wp.linalg import center_and_normalize


def get_last_attention_module(model):
    """Get the attention module of the final DINOv2 transformer block."""
    blocks = getattr(model, "blocks", None)

    if blocks is None or len(blocks) == 0:
        raise RuntimeError("Cannot find model.blocks in DINOv2")

    last_block = blocks[-1]

    # Support DINOv2 BlockChunk.
    inner_blocks = getattr(last_block, "blocks", None)
    if inner_blocks is not None and len(inner_blocks) > 0:
        last_block = inner_blocks[-1]

    attention = getattr(last_block, "attn", None)

    if attention is None:
        raise RuntimeError("Cannot find final block attention module")

    if not hasattr(attention, "qkv"):
        raise RuntimeError("DINOv2 attention module does not expose qkv")

    return attention


class DINOv2Reg:

    def __init__(
        self,
        device: str,
        hub_repo: str = "facebookresearch/dinov2",
        model_name: str = "dinov2_vitb14_reg",
    ):
        self.device = torch.device(device)

        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")

        self.model = torch.hub.load(
            hub_repo,
            model_name,
            pretrained=True,
        )

        self.model.eval().to(self.device)
        self.model_name = model_name

    @torch.inference_mode()
    def encode(
        self,
        images: torch.Tensor,
        need_attention: bool = True,
    ):

        images = images.to(self.device, non_blocking=True)

        captured_inputs = []
        hook = None
        attention_module = None

        if need_attention:

            attention_module = get_last_attention_module(self.model)

            def capture_attention_input(module, inputs):
                if not inputs or not torch.is_tensor(inputs[0]):
                    raise RuntimeError("Invalid DINOv2 attention input")
                captured_inputs.append(inputs[0].detach())

            hook = attention_module.register_forward_pre_hook(
                capture_attention_input
            )

        try:
            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=self.device.type == "cuda",
            ):
                output = self.model.forward_features(images)

        finally:
            if hook is not None:
                hook.remove()

        if not isinstance(output, dict):
            raise RuntimeError("Unexpected DINOv2 forward_features output")

        if "x_norm_patchtokens" not in output:
            raise RuntimeError(
                "DINOv2 output does not contain x_norm_patchtokens"
            )

        patches = output["x_norm_patchtokens"].float()

        if patches.ndim != 3 or patches.shape[-1] != 768:
            raise RuntimeError(
                f"Expected [B,P,768], got {tuple(patches.shape)}"
            )

        attention_maps = None

        if need_attention:

            if not captured_inputs:
                raise RuntimeError(
                    "Failed to capture final DINOv2 attention input"
                )

            # Input to the final attention module, after norm1.
            x = captured_inputs[-1]

            B, N, C = x.shape

            qkv_layer = attention_module.qkv
            num_heads = attention_module.num_heads
            head_dim = C // num_heads

            # Recompute QKV using the original trained projection weights.
            qkv_input = x.to(dtype=qkv_layer.weight.dtype)

            qkv = qkv_layer(qkv_input)

            qkv = qkv.reshape(
                B,
                N,
                3,
                num_heads,
                head_dim,
            )

            q, k, v = qkv.unbind(dim=2)

            # [B, Heads, Tokens, HeadDim]
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)

            scale = float(
                getattr(attention_module, "scale", head_dim ** -0.5)
            )

            # Only compute CLS-to-token attention.
            # This avoids constructing the full [N,N] attention matrix.
            cls_query = q[:, :, 0:1, :].float()

            logits = torch.matmul(
                cls_query,
                k.float().transpose(-2, -1),
            ) * scale

            cls_attention = torch.softmax(
                logits,
                dim=-1,
            ).squeeze(2)

            # DINOv2-Reg has CLS + register tokens + patch tokens.
            # Infer the number of prefix tokens from actual tensor shapes.
            num_prefix_tokens = N - patches.shape[1]

            if num_prefix_tokens < 1:
                raise RuntimeError(
                    f"Invalid prefix token count: {num_prefix_tokens}"
                )

            # Keep only patch attention.
            attention_maps = cls_attention[
                :,
                :,
                num_prefix_tokens:,
            ]

            if attention_maps.shape[-1] != patches.shape[1]:
                raise RuntimeError(
                    f"Attention shape {attention_maps.shape} "
                    f"does not match patch shape {patches.shape}"
                )

            # Renormalize after removing CLS and register tokens.
            attention_maps = attention_maps / (
                attention_maps.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            )

        return patches, attention_maps


class DenseConsensusScorer:

    def __init__(
        self,
        consensus_model,
        vision_name: str,
        text_name: str,
        text_features,
        device: str,
    ):

        self.device = torch.device(device)

        interface = consensus_model.interface(
            vision_name,
            text_name,
        )

        self.mean_x = interface.mean_x.to(self.device).float()
        self.mean_y = interface.mean_y.to(self.device).float()
        self.weight = interface.weight.to(self.device).float()

        self.text_features = text_features.to(self.device).float()

        self.text_centered = center_and_normalize(
            self.text_features,
            self.mean_y,
        )

    @torch.inference_mode()
    def score(
        self,
        patches: torch.Tensor,
        attention_maps: torch.Tensor | None,
        attention_weight: float,
    ):

        batch, num_patches, dim = patches.shape

        # Dense Patch -> ConsensusAlign language space.
        x = center_and_normalize(
            patches.reshape(-1, dim).float(),
            self.mean_x,
        )

        projected = F.normalize(
            x @ self.weight,
            dim=-1,
        )

        patch_scores = (
            projected @ self.text_centered.T
        ).reshape(batch, num_patches, -1)

        if attention_weight <= 0 or attention_maps is None:
            return patch_scores

        batch, heads, patch_count = attention_maps.shape

        # Attention-weighted region features.
        region_features = torch.einsum(
            "bhp,bpd->bhd",
            attention_maps,
            patches.float(),
        )

        region_x = center_and_normalize(
            region_features.reshape(batch * heads, dim),
            self.mean_x,
        )

        region_projected = F.normalize(
            region_x @ self.weight,
            dim=-1,
        )

        region_scores = (
            region_projected @ self.text_centered.T
        ).reshape(
            batch,
            heads,
            self.text_features.shape[0],
        )

        # Select the most relevant attention head for each class.
        best_heads = region_scores.argmax(dim=1)

        gather_index = best_heads.unsqueeze(-1).expand(
            -1,
            -1,
            patch_count,
        )

        selected_attention = torch.gather(
            attention_maps,
            dim=1,
            index=gather_index,
        )

        selected_attention = selected_attention.transpose(1, 2)

        # Normalize patch similarities and attention maps.
        patch_z = (
            patch_scores - patch_scores.mean(dim=1, keepdim=True)
        ) / (
            patch_scores.std(
                dim=1,
                keepdim=True,
                unbiased=False,
            ) + 1e-6
        )

        attention_z = (
            selected_attention
            - selected_attention.mean(dim=1, keepdim=True)
        ) / (
            selected_attention.std(
                dim=1,
                keepdim=True,
                unbiased=False,
            ) + 1e-6
        )

        return patch_z + float(attention_weight) * attention_z
