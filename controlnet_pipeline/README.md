# DSFedMed ControlNet Data Generation Pipeline

This directory fills the part that is only described in the paper: each client
trains a mask-conditioned ControlNet locally, uploads only the ControlNet
adapter, and the server uses Stable Diffusion + uploaded adapters to generate
synthetic image-mask pairs. The generated output is written in the same layout
consumed by `train_fed_sam_kd_sam_sample_2.0.py`.

## Layout

Expected private client data:

```text
Nuclei_1024/
  MoNuSAC2020/
    data_npy/*.npy
    label_npy/*.npy
  TNBC/
    data_npy/*.npy
    label_npy/*.npy
  MoNuSAC2018/
    data_npy/*.npy
    label_npy/*.npy
```

Generated server data:

```text
nuclei_cn_1024_3/
  MoNuSAC2020/
    data_npy/*.npy
    label_npy/*.npy
  TNBC/
    data_npy/*.npy
    label_npy/*.npy
  MoNuSAC2018/
    data_npy/*.npy
    label_npy/*.npy
```

## 1. Client: export local npy data for ControlNet

Run this independently for each client. It converts `data_npy` and `label_npy`
to a diffusers-compatible image folder with `metadata.jsonl`.

```bash
python controlnet_pipeline/prepare_controlnet_dataset.py \
  --client-root /path/to/Nuclei_1024/MoNuSAC2020 \
  --output-dir /path/to/controlnet_work/client_MoNuSAC2020_dataset \
  --prompt "histopathology nuclei segmentation image, hematoxylin and eosin stain" \
  --resolution 512
```

## 2. Client: train the ControlNet adapter

Use the official diffusers ControlNet training example. Keep the Stable
Diffusion backbone frozen and train only the ControlNet adapter, matching the
paper's privacy setup.

```bash
accelerate launch /path/to/diffusers/examples/controlnet/train_controlnet.py \
  --pretrained_model_name_or_path runwayml/stable-diffusion-v1-5 \
  --output_dir /path/to/controlnet_work/client_MoNuSAC2020_controlnet \
  --train_data_dir /path/to/controlnet_work/client_MoNuSAC2020_dataset \
  --image_column image \
  --conditioning_image_column conditioning_image \
  --caption_column text \
  --resolution 512 \
  --learning_rate 1e-5 \
  --train_batch_size 2 \
  --gradient_accumulation_steps 4 \
  --gradient_checkpointing \
  --mixed_precision fp16 \
  --max_train_steps 10000
```

For 8-12GB GPUs, reduce `--train_batch_size` to `1`, increase
`--gradient_accumulation_steps`, and keep `--gradient_checkpointing`.

## 3. Client: upload only adapter weights

This copies the trained adapter directory and writes a manifest with hashes.
In a real federated deployment, this is the only artifact sent to the server.

```bash
python controlnet_pipeline/package_client_controlnet.py \
  --client-name MoNuSAC2020 \
  --controlnet-dir /path/to/controlnet_work/client_MoNuSAC2020_controlnet \
  --upload-root /path/to/server_uploads
```

## 4. Server: generate synthetic DSFedMed data

The server loads each uploaded ControlNet and samples masks from the client
mask folders as structural conditions. It saves generated images as `.npy`,
while copying the corresponding mask as `.npy`.

```bash
python controlnet_pipeline/server_generate_synthetic.py \
  --base-model runwayml/stable-diffusion-v1-5 \
  --upload-root /path/to/server_uploads \
  --mask-root /path/to/Nuclei_1024 \
  --output-root /path/to/nuclei_cn_1024_3 \
  --clients MoNuSAC2020 TNBC MoNuSAC2018 \
  --prompt "histopathology nuclei segmentation image, hematoxylin and eosin stain" \
  --negative-prompt "blur, low contrast, artifacts, text, watermark" \
  --samples-per-client 1000 \
  --resolution 512 \
  --save-resolution 1024 \
  --seed 1337
```

Then point `syn_data_path` in `train_fed_sam_kd_sam_sample_2.0.py` to
`/path/to/nuclei_cn_1024_3`.

## Notes

- The server does not need private real images for generation. It only needs
  uploaded ControlNet adapters and structural masks. If masks are considered
  private in your setting, use generated/public masks instead.
- The paper evaluates ControlNet-generated data quality with FID/FLD, but this
  repository does not include that evaluation code.
- `resolution=512` is practical for Stable Diffusion v1.5 training. The output
  is resized to `1024` because the DSFedMed segmentation code expects 1024x1024
  `.npy` arrays by default.
