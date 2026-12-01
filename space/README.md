---
title: TRELLIS.2 in CUDA C++
emoji: 🧊
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 6.10.0
app_file: app.py
python_version: "3.12"
short_description: TRELLIS.2 image-to-3D, CUDA C++ port vs PyTorch, timed
startup_duration_timeout: 1h
license: other
models:
  - microsoft/TRELLIS.2-4B
  - microsoft/TRELLIS-image-large
  - facebook/dinov3-vitl16-pretrain-lvd1689m
tags:
  - image-to-3d
  - 3d
  - trellis
  - trellis2
  - cuda
  - benchmark
  - mesh
  - glb
---

**TRELLIS.2 image-to-3D in pure CUDA C++, timed live against the official PyTorch pipeline on the same GPU.** [Code](https://github.com/suvadityamuk/trellis2-cuda) · [Kernels](https://huggingface.co/kernels/suvadityamuk/trellis2-cuda) · [Model](https://huggingface.co/microsoft/TRELLIS.2-4B) · [Paper](https://huggingface.co/papers/2512.14692) · [All ports](https://huggingface.co/collections/hugging-3d/trellis2-everywhere-6b062cf7d5ae3eca49def35b)

Image → textured GLB with [TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B), run twice on the same GPU and
timed side by side: once by a C++/CUDA port of the whole pipeline (`1024_cascade`, `to_glb` with remeshing, face
simplification and texture baking), once by the official PyTorch code.

- The port is `lib/libt2.so`, called through `ctypes` by `t2_run.py`, a subprocess of the `@spaces.GPU` worker. It
  links the CUDA 12 runtime, cuBLAS and cuDNN, installed at startup into `/tmp/t2-cu12`; the app's torch is CUDA 13,
  and both cuDNN builds use the soname `libcudnn.so.9`, so they cannot share one process.
- The PyTorch side is the `trellis2` package and the requirements of Microsoft's
  [TRELLIS.2 Space](https://huggingface.co/spaces/microsoft/TRELLIS.2) (torch 2.11, FlashAttention-2, prebuilt sm_120
  FlexGEMM, CuMesh, nvdiffrast and o_voxel wheels, their FlexGEMM autotune cache), run eagerly as in their `example.py`.
  It stays in CPU memory between runs because both pipelines together exceed the 48 GB ZeroGPU slice; moving it to
  the GPU, like the port's weight load, is reported but not counted.

- `lib/libt2.so` is the port's fast build compiled for sm_120 (the RTX PRO 6000 Blackwell behind ZeroGPU), with
  FlashAttention-2 in place of the Hopper-only FlashAttention-3 and the fast build's GPU TELEA texture inpaint (0.3 s
  instead of 7-9 s for the CPU inpaint). On a full RTX PRO 6000 it takes 10-45 s per example at 1M faces / 4096².
  An earlier sm_120 build with the CPU inpaint stayed within the official torch.compile-vs-eager spread of the exact
  build (Chamfer ≤ 1.4e-3 of the bbox diagonal, base-color L1 ≤ 5.9/255 on the five examples); this build with the
  GPU inpaint and the same build with the CPU inpaint differ by Chamfer ≤ 2.0e-3 and L1 ≤ 7.3/255, which includes
  the fast build's run-to-run variation.
- Inputs need a foreground mask: a transparent background is used as is, otherwise rembg (u2net, CPU) removes it.
- Example images are from the [TRELLIS.2 repository](https://github.com/microsoft/TRELLIS.2) (MIT).

`libt2.so` contains nvdiffrast and cuBVH code under NVIDIA's non-commercial source code license, so this build is for
non-commercial use; see `LICENSES/`.

## Related

Part of [TRELLIS.2 everywhere](https://huggingface.co/collections/hugging-3d/trellis2-everywhere-6b062cf7d5ae3eca49def35b), built on Microsoft's [TRELLIS.2](https://huggingface.co/microsoft/TRELLIS.2-4B) ([paper](https://huggingface.co/papers/2512.14692)).

| | Hugging Face | GitHub |
|---|---|---|
| Guide | [The Definitive Fine-Tuning Guide for 3D Generation Models](https://huggingface.co/blog/3d-lora-finetuning) | |
| Fine-tuning (LoRA) | [footwear LoRA](https://huggingface.co/suvadityamuk/trellis-2-finetune-gso) · [trainer Space](https://huggingface.co/spaces/hugging-3d/3d-model-lora-trainer) · [subset builder](https://huggingface.co/spaces/hugging-3d/data-finetuning-subset-builder) | [trellis2-finetuning](https://github.com/suvadityamuk/trellis2-finetuning) |
| Data | [GSO footwear](https://huggingface.co/datasets/suvadityamuk/gso-footwear-trellis2-latents) · [GSO](https://huggingface.co/datasets/hugging-3d/gso-trellis2-latents) · [Smithsonian](https://huggingface.co/datasets/hugging-3d/smithsonian-trellis2-latents) · [NASA](https://huggingface.co/datasets/hugging-3d/nasa-trellis2-latents) latents | |
| Diffusers port | [TRELLIS.2-4B-diffusers-3d](https://huggingface.co/suvadityamuk/TRELLIS.2-4B-diffusers-3d) | [diffusers-3d](https://github.com/suvadityamuk/diffusers-3d) |
| NVIDIA (CUDA C++) | [kernels](https://huggingface.co/kernels/suvadityamuk/trellis2-cuda) · [Space](https://huggingface.co/spaces/suvadityamuk/trellis2-cuda) | [trellis2-cuda](https://github.com/suvadityamuk/trellis2-cuda) |
| Apple Silicon (Metal) | [kernels](https://huggingface.co/kernels/suvadityamuk/trellis2-metal) | [trellis2-metal](https://github.com/suvadityamuk/trellis2-metal) |
| AMD (ROCm/HIP) | [kernels](https://huggingface.co/kernels/suvadityamuk/trellis2-rocm) | [trellis2-rocm](https://github.com/suvadityamuk/trellis2-rocm) |
| TPU (TorchTPU) | | [trellis2-torchtpu](https://github.com/suvadityamuk/trellis2-torchtpu) |
