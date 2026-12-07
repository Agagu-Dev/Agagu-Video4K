"""安裝後的自我檢查。usage: python selftest.py fast|ai   （失敗時 exit code 1）"""
import os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)


def fail(msg):
    print(f"  [X]  {msg}")
    sys.exit(1)


def ok(msg):
    print(f"  [OK] {msg}")


def check_fast():
    import numpy as np
    import torch
    if not torch.cuda.is_available():
        fail("PyTorch 用不到 NVIDIA 顯卡。請到 NVIDIA 官網把驅動更新到最新版，再執行一次安裝。")
    try:
        torch.zeros(1, device="cuda").add_(1)
    except Exception as e:
        fail(f"顯卡無法執行運算：{e}")
    ok(f"PyTorch {torch.__version__}，顯卡 {torch.cuda.get_device_name(0)}")

    import enhance
    dev = torch.device("cuda")
    model = enhance.load_model(0.5, dev)
    y = enhance.run_frames(model, np.zeros((1, 64, 64, 3), np.uint8), 256, 256, dev)
    if y.shape != (1, 256, 256, 3):
        fail("Real-ESRGAN 測試結果不對")
    ok("Real-ESRGAN 模型可以執行")

    r = subprocess.run([enhance.FFMPEG, "-v", "error", "-f", "lavfi", "-i", "color=black:s=256x256:d=0.2",
                        "-c:v", "h264_nvenc", "-f", "null", "-"], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode:
        fail("顯卡的影片編碼器（NVENC）不能用：" + r.stderr.strip()[-300:]
             + "\n       請更新 NVIDIA 驅動。少數入門顯卡（例如部分 GTX 1650）沒有支援，就無法使用。")
    ok("NVENC 影片編碼可以用")


def check_ai():
    check_fast()
    import importlib
    for name in ("torchvision", "cv2", "diffusers", "peft", "omegaconf", "einops", "rotary_embedding_torch",
                 "gguf", "safetensors", "psutil"):
        try:
            importlib.import_module(name)
        except Exception as e:
            fail(f"套件 {name} 載入失敗：{e}")
    ok("SeedVR2 需要的套件都在")
    import torch
    if not torch.cuda.is_bf16_supported():
        fail("這張顯卡不支援 bfloat16，跑不了 SeedVR2（要 RTX 30 系列以上）")
    import restore
    if not restore.ai_installed():
        fail("SeedVR2 程式或模型不完整")
    sys.path.insert(0, restore.SEEDVR2_DIR)
    try:
        importlib.import_module("src.utils.model_registry")
    except Exception as e:
        fail(f"SeedVR2 程式載入失敗：{e}")
    ok("SeedVR2 程式與模型都在")


if __name__ == "__main__":
    {"fast": check_fast, "ai": check_ai}[sys.argv[1]]()
