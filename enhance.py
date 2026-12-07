"""Fast video/image enhancer: Real-ESRGAN realesr-general-x4v3 on CUDA.

ffmpeg decodes raw frames -> GPU (fp16, whole frames, batched) -> resize to target on GPU
-> ffmpeg NVENC encode, original audio copied. Reading/inference/writing run in parallel threads.

usage: python enhance.py INPUT [--target same|1080|2160|x4] [--denoise 0..1] [--out PATH]
"""
import argparse, json, os, queue, subprocess, sys, threading, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))


def _find_ffmpeg():
    if os.environ.get("ENH_FFMPEG"):
        return os.environ["ENH_FFMPEG"]
    try:  # ComfyUI 的 Python 內附 imageio-ffmpeg（含 NVENC）
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


FFMPEG = _find_ffmpeg()
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


class SRVGGNetCompact(nn.Module):
    """Architecture of realesr-general-x4v3 (from Real-ESRGAN)."""

    def __init__(self, num_feat=64, num_conv=32, upscale=4):
        super().__init__()
        self.upscale = upscale
        body = [nn.Conv2d(3, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
        for _ in range(num_conv):
            body += [nn.Conv2d(num_feat, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
        body += [nn.Conv2d(num_feat, 3 * upscale * upscale, 3, 1, 1)]
        self.body = nn.ModuleList(body)
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x):
        out = x
        for layer in self.body:
            out = layer(out)
        out = self.upsampler(out)
        return out + F.interpolate(x, scale_factor=self.upscale, mode="nearest")


def load_model(denoise, device):
    def sd(name):
        p = torch.load(os.path.join(HERE, "models", name), map_location="cpu", weights_only=True)
        return p.get("params", p.get("params_ema", p))

    a = sd("realesr-general-x4v3.pth")
    if denoise < 1.0:
        # Real-ESRGAN's "denoise strength": blend the plain model with the wdn (weak-denoise) one
        b = sd("realesr-general-wdn-x4v3.pth")
        a = {k: denoise * a[k] + (1 - denoise) * b[k] for k in a}
    m = SRVGGNetCompact()
    m.load_state_dict(a, strict=True)
    return m.eval().half().to(device).to(memory_format=torch.channels_last)


def probe(path):
    """-> (width, height, rate_str, fps, frame_count). 只用 ffmpeg（不需要 ffprobe）。
    寬高取自實際解出的第一格（已套用手機影片的旋轉）。"""
    import re
    from fractions import Fraction
    png = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-map", "0:v:0", "-frames:v", "1",
                          "-f", "image2pipe", "-c:v", "png", "-"], capture_output=True, check=True).stdout
    w, h = int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")
    r = subprocess.run([FFMPEG, "-hide_banner", "-i", path, "-map", "0:v:0", "-c", "copy", "-f", "null", "-"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    err = r.stderr
    m = re.findall(r"frame=\s*(\d+)", err)
    n = int(m[-1]) if m else 0
    fps = 30.0
    for pat in (r"Stream #0:\d+.*?Video:.*?([\d.]+) fps", r"Stream #0:\d+.*?Video:.*?([\d.]+) tbr"):
        mm = re.search(pat, err)
        if mm:
            fps = float(mm.group(1))
            break
    dur = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err)
    if dur and n:
        secs = int(dur.group(1)) * 3600 + int(dur.group(2)) * 60 + float(dur.group(3))
        if secs > 0 and abs(n / secs - fps) / fps > 0.05:  # 可變幀率：用平均幀率，音畫才不會跑掉
            fps = n / secs
    fr = Fraction(fps).limit_denominator(1001)
    return w, h, f"{fr.numerator}/{fr.denominator}", float(fr), n


def target_size(w, h, target):
    if target == "same":
        tw, th = w, h
    elif target == "x4":
        tw, th = w * 4, h * 4
    else:  # short side = target
        t = int(target)
        if w < h:
            tw, th = t, round(h * t / w)
        else:
            tw, th = round(w * t / h), t
    return tw // 2 * 2, th // 2 * 2


@torch.inference_mode()
def run_frames(model, frames_u8, tw, th, device):
    """frames_u8: uint8 numpy (N,H,W,3) -> uint8 numpy (N,th,tw,3)"""
    x = torch.from_numpy(frames_u8).to(device, non_blocking=True)
    x = x.permute(0, 3, 1, 2).half().div_(255).contiguous(memory_format=torch.channels_last)
    y = model(x)
    if (y.shape[-1], y.shape[-2]) != (tw, th):
        if tw <= y.shape[-1] and th <= y.shape[-2]:
            y = F.interpolate(y, size=(th, tw), mode="area")  # downscale: cheap box filter, no aliasing
        else:
            y = F.interpolate(y, size=(th, tw), mode="bicubic")
    y = y.clamp_(0, 1).mul_(255).round_().to(torch.uint8).permute(0, 2, 3, 1).contiguous()
    return y.cpu().numpy()


def batch_for(w, h):
    # keep each batch around ~0.6 MPix of input (8GB VRAM friendly)
    return max(1, min(8, int(600_000 // (w * h))))


def enhance_video(args, model, device):
    w, h, rate, fps, n = probe(args.input)
    tw, th = target_size(w, h, args.target)
    codec = ["hevc_nvenc", "-tag:v", "hvc1"] if tw * th > 2560 * 1440 else ["h264_nvenc"]
    print(f"輸入 {w}x{h} @ {fps:.2f}fps, 約 {n} 格  ->  輸出 {tw}x{th} ({codec[0]})", flush=True)

    dec = subprocess.Popen([FFMPEG, "-v", "error", "-i", args.input, "-map", "0:v:0",
                            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE,
                           bufsize=w * h * 3 * 4)
    enc = subprocess.Popen([FFMPEG, "-v", "error", "-y",
                            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{tw}x{th}", "-r", rate, "-i", "-",
                            "-i", args.input, "-map", "0:v", "-map", "1:a?", "-c:a", "copy",
                            "-c:v", *codec, "-preset", "p5", "-rc", "vbr", "-cq", str(args.cq), "-b:v", "0",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", args.out],
                           stdin=subprocess.PIPE)

    bs = batch_for(w, h)
    fsize = w * h * 3
    q_in, q_out = queue.Queue(maxsize=4), queue.Queue(maxsize=4)

    def reader():
        while True:
            buf = []
            for _ in range(bs):
                b = dec.stdout.read(fsize)
                if len(b) < fsize:
                    break
                buf.append(np.frombuffer(b, np.uint8).reshape(h, w, 3))
            if buf:
                q_in.put(np.stack(buf))
            if len(buf) < bs:
                q_in.put(None)
                return

    def writer():
        while (y := q_out.get()) is not None:
            enc.stdin.write(y.tobytes())
        enc.stdin.close()

    tr, tw_ = threading.Thread(target=reader, daemon=True), threading.Thread(target=writer, daemon=True)
    tr.start(); tw_.start()

    done, t0 = 0, time.time()
    while (batch := q_in.get()) is not None:
        q_out.put(run_frames(model, batch, tw, th, device))
        done += len(batch)
        el = time.time() - t0
        sp = done / el if el else 0
        eta = (n - done) / sp if sp and n else 0
        print(f"\r  {done}/{n or '?'} 格  {sp:.1f} fps  剩約 {eta/60:.1f} 分", end="", flush=True)
    q_out.put(None)
    tw_.join(); dec.wait(); enc.wait()
    print(f"\n完成，耗時 {(time.time()-t0)/60:.1f} 分 -> {args.out}")
    if enc.returncode:
        sys.exit("編碼失敗 (ffmpeg exit %d)" % enc.returncode)


def enhance_image(args, model, device):
    from PIL import Image
    im = np.array(Image.open(args.input).convert("RGB"))
    h, w = im.shape[:2]
    tw, th = target_size(w, h, args.target)
    y = run_frames(model, im[None], tw, th, device)[0]
    Image.fromarray(y).save(args.out)
    print(f"{w}x{h} -> {tw}x{th}  -> {args.out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="*")
    ap.add_argument("--target", help="same / 1080 / 2160 / x4 (短邊像素)")
    ap.add_argument("--denoise", type=float, default=0.5, help="去雜訊強度 0~1 (1=最強)")
    ap.add_argument("--cq", type=int, default=19, help="NVENC 品質, 越小越好越大檔")
    ap.add_argument("--out")
    args = ap.parse_args()

    if not args.inputs:
        print("把影片或圖片拖到「變清晰.bat」上就能使用。")
        return
    if not args.target:
        print("輸出大小：\n  1 = 原解析度，只變清晰\n  2 = 1080p\n  3 = 4K\n  4 = 放大 4 倍")
        c = input("請選 1-4（直接 Enter = 1）：").strip() or "1"
        args.target = {"1": "same", "2": "1080", "3": "2160", "4": "x4"}.get(c, "same")

    try:
        ok = torch.cuda.is_available()
        if ok:
            torch.zeros(1, device="cuda").add_(1)
    except Exception as e:
        ok = False
        print(e)
    if not ok:
        sys.exit("無法使用 NVIDIA 顯卡：請到 NVIDIA 官網把顯卡驅動更新到最新版，再試一次。")
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    model = load_model(args.denoise, device)
    print("GPU:", torch.cuda.get_device_name(0))

    for inp in args.inputs:
        a = argparse.Namespace(**vars(args))
        a.input = inp
        base, ext = os.path.splitext(inp)
        is_img = ext.lower() in IMAGE_EXT
        if not args.out or len(args.inputs) > 1:
            a.out = f"{base}_enhanced_{args.target}" + (".png" if is_img else ".mp4")
        print(f"\n=== {os.path.basename(inp)} ===")
        (enhance_image if is_img else enhance_video)(a, model, device)


if __name__ == "__main__":
    main()
