import torch
import torch.nn as nn


def check_finite_tensor(x, stage, name="tensor", step=None):
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"[{stage}] {name} is not a Tensor")

    if x.numel() == 0:
        raise ValueError(f"[{stage}] {name} is empty")

    finite = torch.isfinite(x)

    if not finite.all():
        valid = x.detach()[finite].float()

        def stat(v):
            return v.item() if v.numel() else None

        print("\n========== NUMERICAL ERROR ==========")
        print(f"Stage: {stage}")
        print(f"Name: {name}")
        print(f"Step: {step}")
        print(f"Shape: {tuple(x.shape)}")
        print(f"Dtype: {x.dtype}")
        print(f"Device: {x.device}")
        print(f"NaN: {torch.isnan(x).sum().item()}")
        print(f"+Inf: {torch.isposinf(x).sum().item()}")
        print(f"-Inf: {torch.isneginf(x).sum().item()}")
        print(f"Finite Min: {stat(valid.min()) if valid.numel() else None}")
        print(f"Finite Max: {stat(valid.max()) if valid.numel() else None}")
        print("=====================================\n")

        raise FloatingPointError(
            f"Non-finite tensor at {stage}/{name}, step={step}"
        )

    return True


def check_feature_dict(features, stage):
    for name, x in features.items():
        if x.ndim != 2:
            raise ValueError(
                f"[{stage}] {name}: expected 2D tensor, got {tuple(x.shape)}"
            )
        check_finite_tensor(x, stage, name)


def check_module_gradients(module, stage, step):
    norms = []

    for name, parameter in module.named_parameters():
        if parameter.grad is None:
            continue

        check_finite_tensor(
            parameter.grad,
            stage,
            f"gradient/{name}",
            step
        )
        norms.append(parameter.grad.detach().float().norm(2))

    if not norms:
        return 0.0

    total_norm = torch.stack(norms).norm(2)

    check_finite_tensor(
        total_norm,
        stage,
        "total_gradient_norm",
        step
    )

    return float(total_norm.detach().cpu())


def check_module_parameters(module, stage, step):
    for name, parameter in module.named_parameters():
        check_finite_tensor(
            parameter,
            stage,
            f"parameter/{name}",
            step
        )
