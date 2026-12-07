# 第三方元件

## 隨附在本專案裡

- **Real-ESRGAN 模型**（`models/realesr-general-x4v3.pth`、`models/realesr-general-wdn-x4v3.pth`）
  - 來源：https://github.com/xinntao/Real-ESRGAN
  - 授權：BSD 3-Clause License，Copyright (c) 2021, Xintao Wang
  - `enhance.py` 裡的 `SRVGGNetCompact` 網路結構也是依照 Real-ESRGAN 的實作重寫。

## 安裝時才下載

- **SeedVR2 ComfyUI／CLI 程式**：https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler（Apache License 2.0）
- **SeedVR2 3B 模型與 VAE**：https://huggingface.co/numz/SeedVR2_comfyUI（Apache License 2.0），原始模型來自 ByteDance Seed 的 SeedVR2：https://github.com/ByteDance-Seed/SeedVR
- **Python**：https://www.python.org（PSF License）
- **PyTorch**：https://pytorch.org（BSD-style License）
- **FFmpeg**（透過 imageio-ffmpeg 取得）：https://ffmpeg.org（LGPL／GPL）
- 其他 Python 套件見 `tools/requirements-fast.txt`、`tools/requirements-ai.txt`，各自依其授權。
