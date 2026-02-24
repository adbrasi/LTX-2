import torch

from ltx_core.loader.primitives import LoraStateDictWithStrength, StateDict
from ltx_core.quantization.fp8_cast import calculate_weight_float8
from ltx_core.quantization.fp8_scaled_mm import quantize_weight_to_fp8_per_tensor


def apply_loras(
    model_sd: StateDict,
    lora_sd_and_strengths: list[LoraStateDictWithStrength],
    dtype: torch.dtype | None = None,
    destination_sd: StateDict | None = None,
) -> StateDict:
    sd = {}
    if destination_sd is not None:
        sd = destination_sd.sd
    size = 0
    device = torch.device("meta")
    inner_dtypes = set()
    for key, weight in model_sd.sd.items():
        if weight is None:
            continue
        # Skip scale keys - they are handled together with their weight keys
        if key.endswith(".weight_scale"):
            continue
        device = weight.device
        target_dtype = dtype if dtype is not None else weight.dtype
        deltas_dtype = target_dtype if target_dtype not in [torch.float8_e4m3fn, torch.float8_e5m2] else torch.bfloat16

        scale_key = key.replace(".weight", ".weight_scale") if key.endswith(".weight") else None
        is_scaled_fp8 = scale_key is not None and scale_key in model_sd.sd

        has_dora = _has_dora_for_key(lora_sd_and_strengths, key)
        if has_dora:
            fused = _fuse_with_dora(
                lora_sd_and_strengths,
                weight,
                key,
                sd,
                target_dtype,
                device,
                is_scaled_fp8,
                scale_key,
                model_sd,
            )
        else:
            deltas = _prepare_deltas(lora_sd_and_strengths, key, deltas_dtype, device)
            fused = _fuse_deltas(deltas, weight, key, sd, target_dtype, device, is_scaled_fp8, scale_key, model_sd)

        sd.update(fused)
        for tensor in fused.values():
            inner_dtypes.add(tensor.dtype)
            size += tensor.nbytes

    if destination_sd is not None:
        return destination_sd
    return StateDict(sd, device, size, inner_dtypes)


def _prepare_deltas(
    lora_sd_and_strengths: list[LoraStateDictWithStrength], key: str, dtype: torch.dtype, device: torch.device
) -> torch.Tensor | None:
    deltas = []
    prefix = key[: -len(".weight")]
    key_a = f"{prefix}.lora_A.weight"
    key_b = f"{prefix}.lora_B.weight"
    for lsd, coef in lora_sd_and_strengths:
        if key_a not in lsd.sd or key_b not in lsd.sd:
            continue
        product = torch.matmul(lsd.sd[key_b] * coef, lsd.sd[key_a])
        deltas.append(product.to(dtype=dtype, device=device))
    if len(deltas) == 0:
        return None
    elif len(deltas) == 1:
        return deltas[0]
    return torch.sum(torch.stack(deltas, dim=0), dim=0)


def _has_dora_for_key(lora_sd_and_strengths: list[LoraStateDictWithStrength], key: str) -> bool:
    if not key.endswith(".weight"):
        return False

    prefix = key[: -len(".weight")]
    key_a = f"{prefix}.lora_A.weight"
    key_b = f"{prefix}.lora_B.weight"
    dora_key = f"{prefix}.lora_magnitude_vector"
    dora_weight_key = f"{dora_key}.weight"

    for lsd, coef in lora_sd_and_strengths:
        if coef == 0:
            continue
        if key_a not in lsd.sd or key_b not in lsd.sd:
            continue
        if dora_key in lsd.sd or dora_weight_key in lsd.sd:
            return True

    return False


def _fuse_with_dora(
    lora_sd_and_strengths: list[LoraStateDictWithStrength],
    weight: torch.Tensor,
    key: str,
    sd: dict[str, torch.Tensor],
    target_dtype: torch.dtype,
    device: torch.device,
    is_scaled_fp8: bool,
    scale_key: str | None,
    model_sd: StateDict,
) -> dict[str, torch.Tensor]:
    """Fuse LoRA/DoRA deltas for a key. DoRA is fused sequentially to preserve merge semantics."""
    if key in sd:
        return {}

    if not key.endswith(".weight"):
        return _copy_weight_without_lora(weight, key, target_dtype, device, is_scaled_fp8, scale_key, model_sd)

    if is_scaled_fp8:
        current_weight = weight.t().to(torch.float32) * model_sd.sd[scale_key]
    else:
        current_weight = weight.to(torch.float32)

    prefix = key[: -len(".weight")]
    key_a = f"{prefix}.lora_A.weight"
    key_b = f"{prefix}.lora_B.weight"
    dora_key = f"{prefix}.lora_magnitude_vector"
    dora_weight_key = f"{dora_key}.weight"

    found_adapter = False
    for lsd, coef in lora_sd_and_strengths:
        if coef == 0:
            continue
        if key_a not in lsd.sd or key_b not in lsd.sd:
            continue

        found_adapter = True
        delta = torch.matmul(
            lsd.sd[key_b].to(dtype=torch.float32, device=device),
            lsd.sd[key_a].to(dtype=torch.float32, device=device),
        )
        if coef != 1:
            delta = delta * coef

        dora_magnitude = lsd.sd.get(dora_key)
        if dora_magnitude is None:
            dora_magnitude = lsd.sd.get(dora_weight_key)

        if dora_magnitude is None:
            current_weight = current_weight + delta
        else:
            current_weight = _apply_dora_scale(
                current_weight,
                delta,
                dora_magnitude.to(dtype=torch.float32, device=device),
                key,
            )

    if not found_adapter:
        return _copy_weight_without_lora(weight, key, target_dtype, device, is_scaled_fp8, scale_key, model_sd)

    if is_scaled_fp8:
        new_fp8_weight, new_weight_scale = quantize_weight_to_fp8_per_tensor(current_weight)
        return {key: new_fp8_weight, scale_key: new_weight_scale}

    if weight.dtype == torch.float8_e4m3fn and str(device).startswith("cuda"):
        rounded = calculate_weight_float8(current_weight.to(torch.bfloat16), weight)
        return {key: rounded.to(dtype=target_dtype)}

    return {key: current_weight.to(dtype=target_dtype, device=device)}


def _apply_dora_scale(base_weight: torch.Tensor, delta_weight: torch.Tensor, dora_magnitude: torch.Tensor, key: str) -> torch.Tensor:
    """Apply DoRA magnitude scaling for linear layers."""
    merged = base_weight + delta_weight
    if merged.ndim != 2:
        raise ValueError(
            f"DoRA fusion currently supports 2D weights only. Got shape={tuple(merged.shape)} for key={key}"
        )

    magnitude = dora_magnitude.reshape(-1)
    if magnitude.numel() != merged.shape[0]:
        raise ValueError(
            f"DoRA magnitude size mismatch for key={key}: got {magnitude.numel()}, expected {merged.shape[0]}"
        )

    eps = torch.finfo(merged.dtype).eps
    weight_norm = torch.linalg.norm(merged, dim=1).clamp_min(eps)
    dora_factor = (magnitude / weight_norm).unsqueeze(1)
    return dora_factor * merged


def _fuse_deltas(
    deltas: torch.Tensor | None,
    weight: torch.Tensor,
    key: str,
    sd: dict[str, torch.Tensor],
    target_dtype: torch.dtype,
    device: torch.device,
    is_scaled_fp8: bool,
    scale_key: str | None,
    model_sd: StateDict,
) -> dict[str, torch.Tensor]:
    if deltas is None:
        if key in sd:
            return {}
        fused = _copy_weight_without_lora(weight, key, target_dtype, device, is_scaled_fp8, scale_key, model_sd)
    elif weight.dtype == torch.float8_e4m3fn:
        if is_scaled_fp8:
            fused = _fuse_delta_with_scaled_fp8(deltas, weight, key, scale_key, model_sd)
        else:
            fused = _fuse_delta_with_cast_fp8(deltas, weight, key, target_dtype, device)
    elif weight.dtype == torch.bfloat16:
        fused = _fuse_delta_with_bfloat16(deltas, weight, key, target_dtype)
    else:
        raise ValueError(f"Unsupported dtype: {weight.dtype}")

    return fused


def _copy_weight_without_lora(
    weight: torch.Tensor,
    key: str,
    target_dtype: torch.dtype,
    device: torch.device,
    is_scaled_fp8: bool,
    scale_key: str | None,
    model_sd: StateDict,
) -> dict[str, torch.Tensor]:
    """Copy original weight (and scale if applicable) when no LoRA affects this key."""
    result = {key: weight.clone().to(dtype=target_dtype, device=device)}
    if is_scaled_fp8:
        result[scale_key] = model_sd.sd[scale_key].clone()
    return result


def _fuse_delta_with_scaled_fp8(
    deltas: torch.Tensor,
    weight: torch.Tensor,
    key: str,
    scale_key: str,
    model_sd: StateDict,
) -> dict[str, torch.Tensor]:
    """Dequantize scaled FP8 weight, add LoRA delta, and re-quantize."""
    weight_scale = model_sd.sd[scale_key]

    original_weight = weight.t().to(torch.float32) * weight_scale

    new_weight = original_weight + deltas.to(torch.float32)

    new_fp8_weight, new_weight_scale = quantize_weight_to_fp8_per_tensor(new_weight)
    return {key: new_fp8_weight, scale_key: new_weight_scale}


def _fuse_delta_with_cast_fp8(
    deltas: torch.Tensor,
    weight: torch.Tensor,
    key: str,
    target_dtype: torch.dtype,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Fuse LoRA delta with cast-only FP8 weight (no scale factor)."""
    if str(device).startswith("cuda"):
        deltas = calculate_weight_float8(deltas, weight)
    else:
        deltas.add_(weight.to(dtype=deltas.dtype, device=device))
    return {key: deltas.to(dtype=target_dtype)}


def _fuse_delta_with_bfloat16(
    deltas: torch.Tensor,
    weight: torch.Tensor,
    key: str,
    target_dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    """Fuse LoRA delta with bfloat16 weight."""
    deltas.add_(weight)
    return {key: deltas.to(dtype=target_dtype)}
