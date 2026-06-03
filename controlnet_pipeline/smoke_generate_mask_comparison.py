import argparse
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw


def load_condition(mask_path: Path, resolution: int) -> Image.Image:
    mask = np.load(mask_path)
    if mask.ndim == 3:
        mask = mask[..., 0]
    mask = ((mask > 0).astype(np.uint8) * 255)
    mask_image = Image.fromarray(mask, mode="L").resize((resolution, resolution), Image.Resampling.NEAREST)
    return Image.merge("RGB", (mask_image, mask_image, mask_image))


def make_comparison(mask_image: Image.Image, generated: Image.Image, title: str) -> Image.Image:
    width, height = mask_image.size
    header = 34
    canvas = Image.new("RGB", (width * 2, height + header), "white")
    canvas.paste(mask_image, (0, header))
    canvas.paste(generated.resize((width, height)), (width, header))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 10), f"Mask condition | {title}", fill=(0, 0, 0))
    draw.text((width + 10, 10), "Generated image", fill=(0, 0, 0))
    return canvas


def collect_masks(mask_root: Path, clients: list[str], samples_per_client: int, seed: int) -> list[tuple[str, Path]]:
    rng = random.Random(seed)
    selected = []
    for client in clients:
        files = sorted((mask_root / client / "label_npy").glob("*.npy"))
        if not files:
            raise FileNotFoundError(f"No masks found for {client}: {mask_root / client / 'label_npy'}")
        count = min(samples_per_client, len(files))
        for path in rng.sample(files, count):
            selected.append((client, path))
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--controlnet-model", required=True)
    parser.add_argument("--mask-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--clients", nargs="+", required=True)
    parser.add_argument("--samples-per-client", type=int, default=3)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--num-inference-steps", type=int, default=15)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--controlnet-conditioning-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--prompt", default="histopathology nuclei segmentation image, hematoxylin and eosin stain")
    parser.add_argument("--negative-prompt", default="blur, low contrast, artifacts, text, watermark")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    from diffusers import ControlNetModel, StableDiffusionControlNetPipeline

    dtype = torch.float16 if args.device.startswith("cuda") else torch.float32
    controlnet = ControlNetModel.from_pretrained(args.controlnet_model, torch_dtype=dtype)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        args.base_model,
        controlnet=controlnet,
        safety_checker=None,
        torch_dtype=dtype,
        variant="fp16" if dtype == torch.float16 else None,
    ).to(args.device)
    pipe.set_progress_bar_config(disable=False)
    pipe.enable_attention_slicing()
    if hasattr(pipe, "enable_xformers_memory_efficient_attention"):
        try:
            pipe.enable_xformers_memory_efficient_attention()
        except Exception:
            pass

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    samples = collect_masks(Path(args.mask_root), args.clients, args.samples_per_client, args.seed)

    for index, (client, mask_path) in enumerate(samples):
        condition = load_condition(mask_path, args.resolution)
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
        comparison = make_comparison(condition, image, f"{client} / {mask_path.stem}")
        out_path = output_dir / f"{index:02d}_{client}_{mask_path.stem}_comparison.png"
        comparison.save(out_path)
        print(out_path)


if __name__ == "__main__":
    main()
