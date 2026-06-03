# Code Neo ControlNet Generation

This folder contains the DSFedMed synthetic-data generation part only:

- client data export for ControlNet training
- client-side ControlNet adapter fine-tuning
- adapter packaging/upload
- server-side Stable Diffusion + ControlNet generation

It intentionally excludes the mutual distillation training code.

## Layout

```text
code_neo/
  controlnet_pipeline/
  models/models_sd/
    stable-diffusion-v1-5/
    controlnet-seg/
```

## Client: Train One ControlNet Adapter

```bash
cd /root/mjx/code_neo
bash controlnet_pipeline/train_client_controlnet.sh \
  MoNuSAC2020 \
  /path/to/Nuclei_1024/MoNuSAC2020 \
  /path/to/controlnet_work \
  10000
```

The trained adapter will be written to:

```text
/path/to/controlnet_work/client_MoNuSAC2020_controlnet
```

## Client: Package Upload Artifact

```bash
python controlnet_pipeline/package_client_controlnet.py \
  --client-name MoNuSAC2020 \
  --controlnet-dir /path/to/controlnet_work/client_MoNuSAC2020_controlnet \
  --upload-root /path/to/server_uploads
```

Repeat this for every client.

## Server: Generate Synthetic Data

```bash
python controlnet_pipeline/server_generate_synthetic.py \
  --base-model /root/mjx/code_neo/models/models_sd/stable-diffusion-v1-5 \
  --upload-root /path/to/server_uploads \
  --mask-root /path/to/Nuclei_1024 \
  --output-root /path/to/nuclei_cn_1024_3 \
  --clients MoNuSAC2020 TNBC MoNuSAC2018 \
  --prompt "histopathology nuclei segmentation image, hematoxylin and eosin stain" \
  --negative-prompt "blur, low contrast, artifacts, text, watermark" \
  --samples-per-client 1000 \
  --resolution 512 \
  --save-resolution 1024 \
  --seed 1337 \
  --save-png
```

The output format is:

```text
nuclei_cn_1024_3/
  MoNuSAC2020/data_npy/*.npy
  MoNuSAC2020/label_npy/*.npy
  TNBC/data_npy/*.npy
  TNBC/label_npy/*.npy
  MoNuSAC2018/data_npy/*.npy
  MoNuSAC2018/label_npy/*.npy
```
