import argparse
import json
import math
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def parse_client_spec(spec: str) -> tuple[str, Path, float]:
    parts = spec.split("=", 2)
    if len(parts) not in (2, 3):
        raise ValueError(f"Client spec must be name=path or name=path=weight: {spec}")
    name = parts[0]
    path = Path(parts[1])
    weight = float(parts[2]) if len(parts) == 3 else 1.0
    if not name:
        raise ValueError(f"Empty client name in spec: {spec}")
    if weight <= 0:
        raise ValueError(f"Client weight must be positive: {spec}")
    return name, path, weight


def tensor_l2_norm(state: dict[str, torch.Tensor]) -> float:
    total = 0.0
    for tensor in state.values():
        if tensor.is_floating_point():
            total += tensor.float().pow(2).sum().item()
    return math.sqrt(total)


def estimate_epsilon(noise_multiplier: float, sample_rate: float, rounds: int, delta: float) -> float | None:
    try:
        from opacus.accountants import RDPAccountant
    except Exception:
        return None

    accountant = RDPAccountant()
    for _ in range(rounds):
        accountant.step(noise_multiplier=noise_multiplier, sample_rate=sample_rate)
    return float(accountant.get_epsilon(delta=delta))


def link_or_copy(source: Path, target: Path) -> None:
    if target.exists():
        target.unlink()
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Federated averaging for ControlNet adapters with Gaussian DP noise."
    )
    parser.add_argument("--base-controlnet", required=True)
    parser.add_argument("--client", action="append", required=True, help="name=controlnet_dir or name=controlnet_dir=weight")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--clipping-norm", type=float, default=1.0)
    parser.add_argument("--noise-multiplier", type=float, default=0.02)
    parser.add_argument("--delta", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    args = parser.parse_args()

    if args.clipping_norm <= 0:
        raise ValueError("--clipping-norm must be positive")
    if args.noise_multiplier < 0:
        raise ValueError("--noise-multiplier must be non-negative")

    clients = [parse_client_spec(spec) for spec in args.client]
    total_weight = sum(weight for _, _, weight in clients)
    client_weights = [(name, path, weight / total_weight) for name, path, weight in clients]

    base_dir = Path(args.base_controlnet)
    output_root = Path(args.output_root)
    global_dir = output_root / "global_dp_controlnet" / "controlnet"
    global_dir.mkdir(parents=True, exist_ok=True)

    base_weights = load_file(base_dir / "diffusion_pytorch_model.safetensors", device="cpu")
    aggregate_delta: dict[str, torch.Tensor] = {}
    client_records = []

    for name, client_dir, weight in client_weights:
        client_weights_path = client_dir / "diffusion_pytorch_model.safetensors"
        if not client_weights_path.exists():
            raise FileNotFoundError(client_weights_path)
        client_state = load_file(client_weights_path, device="cpu")
        clipped_delta: dict[str, torch.Tensor] = {}

        for key, base_tensor in base_weights.items():
            client_tensor = client_state[key]
            if base_tensor.is_floating_point():
                clipped_delta[key] = client_tensor.float() - base_tensor.float()
            else:
                clipped_delta[key] = client_tensor

        delta_norm = tensor_l2_norm(clipped_delta)
        clip_scale = min(1.0, args.clipping_norm / (delta_norm + 1e-12))

        for key, delta in clipped_delta.items():
            if not delta.is_floating_point():
                continue
            update = delta.mul(clip_scale * weight)
            if key not in aggregate_delta:
                aggregate_delta[key] = update
            else:
                aggregate_delta[key].add_(update)

        client_records.append(
            {
                "name": name,
                "controlnet_dir": str(client_dir),
                "fedavg_weight": weight,
                "delta_l2_norm": delta_norm,
                "clip_scale": clip_scale,
            }
        )

    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    noise_std = args.noise_multiplier * args.clipping_norm / len(client_weights)
    output_state: dict[str, torch.Tensor] = {}
    out_dtype = torch.float16 if args.dtype == "float16" else torch.float32

    for key, base_tensor in base_weights.items():
        if base_tensor.is_floating_point():
            delta = aggregate_delta[key]
            if noise_std > 0:
                delta = delta + torch.randn(delta.shape, generator=generator, dtype=torch.float32) * noise_std
            output_state[key] = (base_tensor.float() + delta).to(out_dtype)
        else:
            output_state[key] = base_tensor

    shutil.copy2(base_dir / "config.json", global_dir / "config.json")
    global_weights = global_dir / "diffusion_pytorch_model.safetensors"
    save_file(output_state, global_weights)

    for name, _, _ in client_weights:
        client_out = output_root / name / "controlnet"
        client_out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(base_dir / "config.json", client_out / "config.json")
        link_or_copy(global_weights, client_out / "diffusion_pytorch_model.safetensors")

    epsilon = estimate_epsilon(
        noise_multiplier=max(args.noise_multiplier, 1e-12),
        sample_rate=1.0,
        rounds=1,
        delta=args.delta,
    )
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "method": "DP-FedAvg over ControlNet weight deltas",
        "base_controlnet": str(base_dir),
        "global_controlnet": str(global_dir),
        "clients": client_records,
        "clipping_norm": args.clipping_norm,
        "noise_multiplier": args.noise_multiplier,
        "noise_std_per_parameter": noise_std,
        "delta": args.delta,
        "epsilon_opacus_rdp_one_round": epsilon,
        "seed": args.seed,
        "dtype": args.dtype,
    }
    manifest_path = output_root / "dp_federated_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
