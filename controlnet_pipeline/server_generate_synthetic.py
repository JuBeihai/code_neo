import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image


def load_mask(path: Path, resolution: int) -> tuple[np.ndarray, Image.Image]:
    arr = np.load(path)
    if arr.ndim == 3:
        arr = arr[..., 0]
    binary = (arr > 0).astype(np.uint8)
    condition = cv2.resize(binary * 255, (resolution, resolution), interpolation=cv2.INTER_NEAREST)
    condition_rgb = np.repeat(condition[..., None], 3, axis=-1)
    return binary, Image.fromarray(condition_rgb)


def save_pair(image: Image.Image, mask: np.ndarray, output_client: Path, name: str, save_resolution: int, save_png: bool) -> None:
    image_dir = output_client / "data_npy"
    label_dir = output_client / "label_npy"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    image_np = np.array(image.convert("RGB"))
    image_np = cv2.resize(image_np, (save_resolution, save_resolution), interpolation=cv2.INTER_LINEAR)
    mask_np = cv2.resize(mask.astype(np.uint8), (save_resolution, save_resolution), interpolation=cv2.INTER_NEAREST)
    mask_np = np.expand_dims(mask_np, axis=-1)

    np.save(image_dir / f"{name}.npy", image_np)
    np.save(label_dir / f"{name}.npy", mask_np)

    if save_png:
        png_image_dir = output_client / "data_png"
        png_label_dir = output_client / "label_png"
        png_image_dir.mkdir(parents=True, exist_ok=True)
        png_label_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image_np).save(png_image_dir / f"{name}.png")
        Image.fromarray(mask_np[..., 0] * 255).save(png_label_dir / f"{name}.png")


def build_pipeline(base_model: str, controlnet_dir: Path, device: str, dtype: torch.dtype, variant: str | None):
    from diffusers import ControlNetModel, StableDiffusionControlNetPipeline

    controlnet = ControlNetModel.from_pretrained(controlnet_dir, torch_dtype=dtype)
    pipe_kwargs = {
        "controlnet": controlnet,
        "safety_checker": None,
        "torch_dtype": dtype,
    }
    if variant:
        pipe_kwargs["variant"] = variant
    pipe = StableDiffusionControlNetPipeline.from_pretrained(base_model, **pipe_kwargs)
    pipe = pipe.to(device)
    if hasattr(pipe, "enable_xformers_memory_efficient_attention"):
        try:
            pipe.enable_xformers_memory_efficient_attention()
        except Exception:
            pass
    return pipe


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--upload-root", required=True)
    parser.add_argument("--mask-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--clients", nargs="+", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--samples-per-client", type=int, default=1000)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--save-resolution", type=int, default=1024)
    parser.add_argument("--num-inference-steps", type=int, default=30)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--controlnet-conditioning-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--variant", default="fp16")
    parser.add_argument("--save-png", action="store_true")
    args = parser.parse_args()

    upload_root = Path(args.upload_root)
    mask_root = Path(args.mask_root)
    output_root = Path(args.output_root)
    dtype = torch.float16 if args.device.startswith("cuda") else torch.float32

    random.seed(args.seed)

    for client in args.clients:
        controlnet_dir = upload_root / client / "controlnet"
        if not controlnet_dir.exists():
            raise FileNotFoundError(f"Missing uploaded ControlNet for {client}: {controlnet_dir}")

        mask_files = sorted((mask_root / client / "label_npy").glob("*.npy"))
        if not mask_files:
            raise FileNotFoundError(f"No masks found for {client} in {mask_root / client / 'label_npy'}")

        selected_masks = [random.choice(mask_files) for _ in range(args.samples_per_client)]
        pipe = build_pipeline(args.base_model, controlnet_dir, args.device, dtype, args.variant)

        for index, mask_path in enumerate(selected_masks):
            mask_np, condition = load_mask(mask_path, args.resolution)
            generator = torch.Generator(device=args.device).manual_seed(args.seed + index)
            image = pipe(
                prompt=args.prompt,
                negative_prompt=args.negative_prompt,
                image=condition,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                controlnet_conditioning_scale=args.controlnet_conditioning_scale,
                generator=generator,
            ).images[0]
            out_name = f"{client}_{index:06d}_{mask_path.stem}"
            save_pair(image, mask_np, output_root / client, out_name, args.save_resolution, args.save_png)

        del pipe
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"Generated {len(selected_masks)} samples for {client}")


if __name__ == "__main__":
    main()
