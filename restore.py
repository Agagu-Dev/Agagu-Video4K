r"""可暫停、可續跑的影片修復。

模式：
  fast  Real-ESRGAN（快，幾分鐘到十幾分鐘）
  720   SeedVR2 3B 輸出 720p（細節重建，慢）
  1080  SeedVR2 3B 輸出 1080p（8GB 顯存要縮小設定，畫質反而不如 720up）
  720up SeedVR2 3B 修到 720p，再用 Real-ESRGAN 放大到 1080p（推薦：比 1080 好看又快一倍）

做法：影片切成很多小段，每段做完就存成 工作中\<名稱>\seg_*.mp4。
中途按 P、關掉視窗、當機或關機都沒關係，下次會從最後完成的那一段接著做。
全部做完才合併成一支影片，並放回原始音軌。

usage: python restore.py [影片 ...] [--mode fast|720|1080|720up]
       不給影片 = 開選單，選要繼續哪支（或全部），也可以刪除進度
"""
import argparse, glob, json, msvcrt, os, queue, re, shutil, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import enhance  # noqa: E402  (Real-ESRGAN 模型與 ffmpeg 工具)

FFMPEG = enhance.FFMPEG

def _work_dir():
    """暫存要放在純英文路徑：SeedVR2 用 OpenCV 存圖，OpenCV 在 Windows 遇到中文路徑會默默存檔失敗。
    Windows 使用者名稱是中文時，%LOCALAPPDATA% 也會有中文，就改放到系統磁碟根目錄。"""
    p = os.path.join(os.environ.get("LOCALAPPDATA", ""), "VideoRestore", "jobs")
    if not os.environ.get("LOCALAPPDATA") or not p.isascii():
        p = os.path.join(os.environ.get("SystemDrive", "C:") + "\\", "VideoRestore", "jobs")
    return p


WORK = _work_dir()
PAUSE_FLAG = os.path.join(HERE, "暫停")  # 有這個檔案就會暫停（給之後的排程用）
# 安裝.bat 會把 SeedVR2 程式放在 runtime\SeedVR2，模型放在 models\SEEDVR2（AI 影片修復是選裝的）
SEEDVR2_DIR = os.path.join(HERE, "runtime", "SeedVR2")
SEEDVR2_MODELS = os.path.join(HERE, "models", "SEEDVR2")
SEEDVR2_FILES = ("seedvr2_ema_3b_fp8_e4m3fn.safetensors", "ema_vae_fp16.safetensors")


def ai_installed():
    return (os.path.exists(os.path.join(SEEDVR2_DIR, "inference_cli.py"))
            and all(os.path.exists(os.path.join(SEEDVR2_MODELS, f)) for f in SEEDVR2_FILES))


MODE_NAME = {"fast": "快速", "720": "高畫質720p", "1080": "高畫質1080p", "720up": "高畫質720p放大1080p"}
UP_DENOISE = 0.3   # 720up 第二步 Real-ESRGAN 的降噪強度：SeedVR2 的輸出已經很乾淨，降太多會把補出來的細節抹掉
CQ = 19            # NVENC 品質（越小越清楚、檔案越大）
FAST_SEG = 600     # 快速模式每段幾格
SEED_OVERLAP = 3   # 前後批次重疊混合幾格，減少閃爍
# 2026-11-30 在 RTX 5070 Laptop 8GB 實測調出來的設定：
#   batch = 一次看幾格（4n+1），越大前後格越一致，但越吃顯存；1080p 用 21 會溢出顯存、變慢 2 倍以上
#   chunk = 每次讀進記憶體幾格；加上重疊 3 格後剛好是整數個 batch（每批前進 batch-3 格）
#   tile  = VAE 分塊大小；預設 1024 會爆顯存（編碼慢 10 倍、解碼直接當掉）
#   實測速度：720p 約 0.45 格/秒，1080p 約 0.18 格/秒
SEED_CFG = {
    "720": dict(batch=21, chunk=108, enc_tile=512, enc_ov=64, dec_tile=384, dec_ov=48),
    "1080": dict(batch=13, chunk=60, enc_tile=384, enc_ov=48, dec_tile=384, dec_ov=48),
}
SEED_CFG["720up"] = SEED_CFG["720"]  # 第一步就是 720p 修復


class Paused(Exception):
    pass


class Blocked(RuntimeError):
    """Windows 智慧應用程式控制偶爾擋住 DLL；重跑通常就會過。"""


BLOCK_MARKS = ("應用程式控制原則已封鎖", "WinError 4551", "Application Control policy has blocked")
BLOCK_RETRIES = 3


def want_pause():
    """按 P 或出現「暫停」檔案 -> True"""
    while msvcrt.kbhit():
        if msvcrt.getwch().lower() == "p":
            return True
    return os.path.exists(PAUSE_FLAG)


def status_line(text):
    """在同一行更新進度。整行縮到視窗寬度以內：太長會折成兩行，舊字清不掉，看起來會重複。"""
    import shutil as _sh
    width = max(_sh.get_terminal_size((120, 30)).columns - 1, 20)
    text += "   （按 P 暫停）"
    if _w(text) > width:
        text = text.replace("   （按 P 暫停）", "  P=暫停")
    if _w(text) > width:
        text = text.replace("  P=暫停", "")
    while _w(text) > width:
        text = text[:-1]
    sys.stdout.write("\r" + text + "\x1b[K")
    sys.stdout.flush()


def fmt_t(sec):
    sec = int(sec)
    return f"{sec // 3600}時{sec % 3600 // 60:02d}分" if sec >= 3600 else f"{sec // 60}分{sec % 60:02d}秒"


# ---------------- 工作狀態 ----------------

def job_dir_for(inp, mode):
    import hashlib
    stem = os.path.splitext(os.path.basename(inp))[0]
    ascii_stem = re.sub(r"[^A-Za-z0-9_-]", "", stem)[:30] or "video"
    h = hashlib.sha1(os.path.abspath(inp).lower().encode("utf-8")).hexdigest()[:8]
    return os.path.join(WORK, f"{ascii_stem}_{h}_{mode}")


def segments(jd):
    """已完成的段落，依起點排序：[(start, end, path)]"""
    segs = []
    for p in glob.glob(os.path.join(jd, "seg_*.mp4")):
        m = re.match(r"seg_(\d+)_(\d+)\.mp4$", os.path.basename(p))
        if m:
            segs.append((int(m.group(1)), int(m.group(2)), p))
    return sorted(segs)


def done_frames(jd):
    n = 0
    for s, e, _ in segments(jd):
        if s != n:
            break
        n = e
    return n


def fsync_file(path):
    """確實寫進硬碟（突然斷電時，剛寫完的檔案才不會變成空的或半個）"""
    try:
        with open(path, "rb+") as f:
            os.fsync(f.fileno())
    except OSError:
        pass


def write_json(path, obj):
    """先寫暫存檔、寫進硬碟，再一次換上去：斷電也不會留下寫一半的 job.json"""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path):
    """讀 job.json；壞掉的話改讀上次沒換上去的暫存檔。都讀不到就丟出錯誤。"""
    for p in (path, path + ".tmp"):
        try:
            with open(p, encoding="utf-8") as f:
                j = json.load(f)
            if isinstance(j, dict) and "input" in j and "mode" in j:
                if p != path:
                    os.replace(p, path)  # 用暫存檔把壞掉的換回來
                return j
        except (OSError, ValueError):
            continue
    raise ValueError(f"進度檔讀不到：{path}")


def update_job(jd, **fields):
    """只改 job.json 裡指定的欄位（其他欄位，例如已花時間，保持檔案裡最新的值）"""
    jf = os.path.join(jd, "job.json")
    j = read_json(jf)
    j.update(fields)
    write_json(jf, j)
    return j


def load_or_create_job(inp, mode):
    jd = job_dir_for(inp, mode)
    jf = os.path.join(jd, "job.json")
    if os.path.exists(jf) or os.path.exists(jf + ".tmp"):
        try:
            return jd, read_json(jf)
        except ValueError:
            print("  進度檔壞掉了，重新分析影片（已完成的段落會保留）…", flush=True)
    print("  分析影片中…", flush=True)
    w, h, rate, fps, n = enhance.probe(inp)
    if n <= 0:
        raise RuntimeError("讀不到影片畫格，檔案可能壞了")
    os.makedirs(jd, exist_ok=True)
    job = {"input": os.path.abspath(inp), "mode": mode, "w": w, "h": h, "rate": rate, "fps": fps, "frames": n}
    write_json(jf, job)
    return jd, job


_clock = {}  # 目前這支影片的計時：jd、之前已花的秒數 prev、這次開始時間 t


def start_clock(jd, job):
    _clock.update(jd=jd, prev=float(job.get("spent", 0)), t=time.time())


def clock_text():
    """進度列用：「已進行 這次（總共 之前+這次）」"""
    if not _clock:
        return ""
    this = time.time() - _clock["t"]
    if _clock["prev"] >= 1:
        return f"已進行 {fmt_t(this)}（總共 {fmt_t(_clock['prev'] + this)}）"
    return f"已進行 {fmt_t(this)}"


def save_clock():
    """把「之前 + 這次」花的時間寫回 job.json，下次接續時讀回來。"""
    if not _clock or not os.path.isdir(_clock["jd"]):
        return
    _clock["saved"] = time.time()
    try:
        update_job(_clock["jd"], spent=_clock["prev"] + time.time() - _clock["t"])
    except Exception:
        pass  # 記時間失敗不影響修復


def tick_clock():
    """修復途中呼叫：每分鐘把時間存一次，不小心關掉最多少算 1 分鐘"""
    if _clock and time.time() - _clock.get("saved", _clock["t"]) >= 60:
        save_clock()


def out_size(job, mode):
    """這一步要輸出的大小（720up 的第一步是 720p）"""
    short = 1080 if mode in ("fast", "1080") else 720
    return enhance.target_size(job["w"], job["h"], str(short))


def final_size(job, mode):
    """最後成品的大小"""
    return enhance.target_size(job["w"], job["h"], "720" if mode == "720" else "1080")


def encoder_cmd(w, h, rate, out):
    return [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", rate,
            "-i", "-", "-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", str(CQ), "-b:v", "0",
            "-pix_fmt", "yuv420p", "-an", out]


def decoder(inp, start, w, h):
    """從第 start 格開始輸出 RGB 原始畫格（逐格精準，不靠 seek）"""
    vf = f"select=gte(n\\,{start})" if start else "null"
    return subprocess.Popen([FFMPEG, "-v", "error", "-i", inp, "-map", "0:v:0", "-vf", vf,
                             "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                            stdout=subprocess.PIPE, bufsize=w * h * 3 * 4)


# ---------------- 快速模式：Real-ESRGAN ----------------

_models = {}  # 降噪強度 -> 已載入的 Real-ESRGAN 模型


def run_fast(jd, job, denoise=0.5):
    import numpy as np, torch
    dev = torch.device("cuda")
    if denoise not in _models:
        torch.backends.cudnn.benchmark = True
        _models[denoise] = enhance.load_model(denoise, dev)
    model = _models[denoise]
    w, h, n = job["w"], job["h"], job["frames"]
    tw, th = out_size(job, "fast")
    start = done_frames(jd)
    dec = decoder(job["input"], start, w, h)
    fsize, bs = w * h * 3, enhance.batch_for(w, h)
    q_in = queue.Queue(maxsize=4)
    stop = threading.Event()

    def reader():
        while not stop.is_set():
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

    threading.Thread(target=reader, daemon=True).start()
    pos, enc, seg_start, t0, tmp = start, None, start, time.time(), None
    try:
        while True:
            if want_pause():
                raise Paused
            batch = q_in.get()
            if batch is None:
                break
            y = enhance.run_frames(model, batch, tw, th, dev)
            i = 0
            while i < len(y):
                if enc is None:
                    seg_start = pos
                    tmp = os.path.join(jd, "writing.mp4")
                    enc = subprocess.Popen(encoder_cmd(tw, th, job["rate"], tmp), stdin=subprocess.PIPE)
                take = min(len(y) - i, FAST_SEG - (pos - seg_start))
                enc.stdin.write(y[i:i + take].tobytes())
                i += take
                pos += take
                if pos - seg_start >= FAST_SEG:
                    finish_segment(enc, tmp, jd, seg_start, pos)
                    enc = None
            tick_clock()
            sp = (pos - start) / max(time.time() - t0, 1e-6)
            status_line(f"  {pos}/{n} 格  {sp:.1f} 格/秒  {clock_text()}  剩約 {fmt_t((n - pos) / max(sp, 1e-6))}")
        if enc is not None:
            finish_segment(enc, tmp, jd, seg_start, pos)
            enc = None
        print()
    finally:
        stop.set()
        if enc is not None:  # 暫停時，沒寫完的這段丟掉
            enc.stdin.close(); enc.wait()
            try: os.remove(tmp)
            except OSError: pass
        dec.kill()
    if pos < n:
        # 實際解出的格數比預估少（少數檔案會這樣），以實際為準
        job["frames"] = pos
        update_job(jd, frames=pos)


def finish_segment(enc, tmp, jd, s, e):
    enc.stdin.close()
    if enc.wait():
        raise RuntimeError("影片編碼失敗（NVENC）")
    fsync_file(tmp)
    os.replace(tmp, os.path.join(jd, f"seg_{s:06d}_{e:06d}.mp4"))
    save_clock()


# ---------------- 高畫質模式：SeedVR2 ----------------

def pngs_in(run_dir):
    return sorted(glob.glob(os.path.join(run_dir, "out", "**", "*.png"), recursive=True))


PNG_END = b"\x00\x00\x00\x00IEND\xaeB`\x82"  # 完整 PNG 檔的最後 12 個位元組


def png_ok(path):
    """PNG 有沒有完整寫完（斷電時可能只寫了一半，或整個是空的）"""
    try:
        size = os.path.getsize(path)
        if size < 100:
            return False
        with open(path, "rb") as f:
            if f.read(8) != b"\x89PNG\r\n\x1a\n":
                return False
            f.seek(-12, os.SEEK_END)
            return f.read(12) == PNG_END
    except OSError:
        return False


def good_pngs(files):
    """從頭開始連續完整的那些；碰到第一張壞的就停（後面的重做）"""
    out = []
    for p in files:
        if not png_ok(p):
            break
        out.append(p)
    return out


def salvage_run(jd, job, finished):
    """把 SeedVR2 已輸出的 PNG 打包成一段 seg，然後刪掉暫存。
    會逐張檢查 PNG 是否完整，只保留從頭連續完整的部分；打包失敗就放棄這批（重做），不會卡住。"""
    run_dir = os.path.join(jd, "run")
    if not os.path.isdir(run_dir):
        return
    try:
        with open(os.path.join(run_dir, "start.txt")) as f:
            start = int(f.read().strip())
    except (OSError, ValueError):
        print("  上次的暫存不完整，這部分重做。", flush=True)
        shutil.rmtree(run_dir, ignore_errors=True)
        return
    all_files = pngs_in(run_dir)
    files = good_pngs(all_files)
    if not finished and len(files) == len(all_files) and files:
        files = files[:-1]  # 被中斷時最後一張可能還在寫，保險起見重做
    elif len(files) < len(all_files) - 1:
        print(f"  有 {len(all_files) - len(files)} 張畫面沒寫完整（可能是突然斷電），從那裡重做。", flush=True)
    if files and start == done_frames(jd):
        lst = os.path.join(run_dir, "list.txt")
        with open(lst, "w", encoding="utf-8") as f:
            for p in files:
                f.write("file '" + p.replace("\\", "/").replace("'", "'\\''") + "'\n")
        e = start + len(files)
        tmp = os.path.join(jd, "writing.mp4")
        r = subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "concat", "-safe", "0", "-r", job["rate"], "-i", lst,
                            "-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", str(CQ), "-b:v", "0",
                            "-pix_fmt", "yuv420p", "-an", tmp])
        if r.returncode:
            # 不要卡死：這批放棄，從上一個存檔點重做
            print(f"  ⚠ 第 {start}～{e} 格打包失敗，這部分會重做。", flush=True)
            try: os.remove(tmp)
            except OSError: pass
        else:
            fsync_file(tmp)
            os.replace(tmp, os.path.join(jd, f"seg_{start:06d}_{e:06d}.mp4"))
            save_clock()
            print(f"  已儲存進度：第 {start}～{e} 格")
    shutil.rmtree(run_dir, ignore_errors=True)


def run_seedvr2(jd, job):
    mode, n = job["mode"], job["frames"]
    salvage_run(jd, job, finished=False)  # 上次被關掉視窗時留下的
    start = done_frames(jd)
    if start >= n:
        return
    run_dir = os.path.join(jd, "run")
    os.makedirs(os.path.join(run_dir, "out"), exist_ok=True)
    with open(os.path.join(run_dir, "start.txt"), "w") as f:
        f.write(str(start))

    # 1) 剩下的部分先轉成一個近乎無損的小檔（原解析度，很快），SeedVR2 從頭讀就好，不必 seek
    src = os.path.join(run_dir, "src.mp4")
    print(f"  準備第 {start} 格之後的畫面…", flush=True)
    vf = f"select=gte(n\\,{start})" if start else "null"
    subprocess.run([FFMPEG, "-v", "error", "-y", "-i", job["input"], "-map", "0:v:0", "-vf", vf,
                    "-fps_mode", "passthrough", "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "8", "-pix_fmt", "yuv420p", "-an", src], check=True)

    # 2) SeedVR2（8GB 顯存設定：3B FP8、BlockSwap 32、VAE 分塊）
    tw, th = out_size(job, mode)
    c = SEED_CFG[mode]
    cmd = [sys.executable, "-s", os.path.join(SEEDVR2_DIR, "inference_cli.py"), src,
           "--output", os.path.join(run_dir, "out"), "--output_format", "png",
           "--model_dir", SEEDVR2_MODELS, "--dit_model", "seedvr2_ema_3b_fp8_e4m3fn.safetensors",
           "--resolution", str(min(tw, th)),
           "--batch_size", str(c["batch"]), "--uniform_batch_size", "--chunk_size", str(c["chunk"]),
           "--temporal_overlap", str(SEED_OVERLAP),
           "--blocks_to_swap", "32", "--dit_offload_device", "cpu", "--vae_offload_device", "cpu",
           "--tensor_offload_device", "cpu", "--cache_dit", "--cache_vae",
           "--vae_encode_tiled", "--vae_encode_tile_size", str(c["enc_tile"]),
           "--vae_encode_tile_overlap", str(c["enc_ov"]),
           "--vae_decode_tiled", "--vae_decode_tile_size", str(c["dec_tile"]),
           "--vae_decode_tile_overlap", str(c["dec_ov"]), "--color_correction", "lab"]
    log = open(os.path.join(jd, "seedvr2_log.txt"), "a", encoding="utf-8", errors="replace")
    log.write(f"\n===== {time.ctime()} 從第 {start} 格開始 =====\n")
    p = subprocess.Popen(cmd, cwd=SEEDVR2_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", bufsize=1,
                         env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"})
    stage = {"txt": "載入模型"}
    names = {"Encoding batch": "編碼", "Upscaling batch": "修復", "Decoding batch": "解碼"}

    def pump():
        for l in p.stdout:
            log.write(l); log.flush()
            if any(k in l for k in BLOCK_MARKS):
                stage["blocked"] = True
            m = re.search(r"Chunk (\d+)/(\d+)", l)
            if m:
                stage["chunk"] = f"第 {m.group(1)}/{m.group(2)} 段"
            for k, v in names.items():
                m = re.search(k + r" (\d+)/(\d+)", l)
                if m:
                    stage["txt"] = f"{stage.get('chunk', '')} {v} {m.group(1)}/{m.group(2)}".strip()

    threading.Thread(target=pump, daemon=True).start()

    t0, last_cnt, last_t, paused = time.time(), 0, time.time(), False
    print("  啟動 SeedVR2…（開機後第一次較慢）", flush=True)
    try:
        while p.poll() is None:
            time.sleep(1)
            if want_pause():
                paused = True
                break
            tick_clock()
            cnt = len(pngs_in(run_dir))
            if cnt != last_cnt:
                last_cnt, last_t = cnt, time.time()
            pos = start + cnt
            if cnt:
                sp = cnt / (last_t - t0)
                eta = f"剩約 {fmt_t((n - pos) / max(sp, 1e-6))}"
            else:
                eta = "剩餘時間計算中"
            status_line(f"  {pos}/{n} 格  [{stage['txt']}]  {clock_text()}  {eta}")
    finally:
        if p.poll() is None:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
            p.wait()
        print()
        time.sleep(0.5)
        log.close()
    ok = p.returncode == 0 and not paused
    salvage_run(jd, job, finished=ok)
    if paused:
        raise Paused
    got = done_frames(jd)
    if not ok and stage.get("blocked"):
        raise Blocked("SeedVR2 被 Windows 智慧應用程式控制擋住")
    if not ok or got == start:
        raise RuntimeError(f"SeedVR2 中途出錯，詳細內容在 {os.path.join(jd, 'seedvr2_log.txt')}")
    if got < n:  # 實際解出的格數比預估少，以實際為準
        job["frames"] = got
        update_job(jd, frames=got)


# ---------------- 合併 ----------------

def final_path(job):
    base = os.path.splitext(job["input"])[0]
    return f"{base}_修復_{MODE_NAME[job['mode']]}.mp4"


def merge(jd, job):
    if done_frames(jd) < job["frames"]:
        raise RuntimeError(f"只完成 {done_frames(jd)}/{job['frames']} 格，還不能合併")
    segs = segments(jd)
    lst = os.path.join(jd, "segs.txt")
    with open(lst, "w", encoding="utf-8") as f:
        for _, _, p in segs:
            f.write("file '" + p.replace("\\", "/").replace("'", "'\\''") + "'\n")
    out = final_path(job)
    tmp = os.path.join(jd, "final.mp4")
    base = [FFMPEG, "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-i", job["input"],
            "-map", "0:v", "-map", "1:a?", "-c:v", "copy"]
    tail = ["-movflags", "+faststart", tmp]  # 不用 -shortest：音軌若比畫面短一點，畫面不能被切掉
    if subprocess.run(base + ["-c:a", "copy"] + tail).returncode:
        print("  原始音軌無法直接放進 mp4，改轉成 AAC…")
        subprocess.run(base + ["-c:a", "aac", "-b:a", "192k"] + tail, check=True)
    os.replace(tmp, out)
    shutil.rmtree(jd, ignore_errors=True)
    return out


# ---------------- 主程式 ----------------

def process(inp, mode):
    jd, job = load_or_create_job(inp, mode)
    tw, th = out_size(job, mode)
    d = done_frames(jd)
    start_clock(jd, job)
    prev = _clock["prev"]
    print(f"  {job['w']}x{job['h']} → {tw}x{th}，共 {job['frames']} 格"
          + (f"，已完成 {d} 格（{d * 100 // job['frames']}%），接著做" if d else ""), flush=True)
    if prev >= 1:
        print(f"  先前已經花了 {fmt_t(prev)}", flush=True)
    try:
        out = _process_run(inp, mode, jd, job, d)
    except BaseException:
        save_clock()  # 暫停／中斷／出錯：把這次花的時間也記下來
        raise
    this = time.time() - _clock["t"]
    _clock.clear()
    print(f"  完成 → {out}")
    print(f"  這支總共花了 {fmt_t(prev + this)}（這次 {fmt_t(this)}）")
    return prev


def _process_run(inp, mode, jd, job, d):
    if d < job["frames"]:
        if mode != "fast" and not ai_installed():
            raise RuntimeError("沒有安裝 AI 影片修復（SeedVR2），這支做不下去。請雙擊「安裝.bat」加裝。")
        run = run_fast if mode == "fast" else run_seedvr2
        for attempt in range(1, BLOCK_RETRIES + 1):
            try:
                run(jd, job)
                break
            except Blocked:
                if attempt == BLOCK_RETRIES:
                    raise RuntimeError(f"被 Windows 智慧應用程式控制擋住，試了 {BLOCK_RETRIES} 次都失敗。"
                                       "稍後雙擊「繼續修復.bat」再試一次。")
                print(f"  被 Windows 智慧應用程式控制擋住，5 秒後自動重試（第 {attempt}/{BLOCK_RETRIES - 1} 次）…",
                      flush=True)
                time.sleep(5)
                job = load_or_create_job(inp, mode)[1]
    return merge(jd, job)


def pending_jobs():
    """未完成的工作：[{input, mode, frames, done, spent, jd}]，依影片名稱排序"""
    jobs = []
    jfs = {os.path.join(os.path.dirname(p), "job.json")
           for p in glob.glob(os.path.join(WORK, "*", "job.json*"))}  # 含只剩暫存檔的
    for jf in sorted(jfs):
        try:
            j = read_json(jf)
            jd = os.path.dirname(jf)
            jobs.append(dict(input=j["input"], mode=j["mode"], frames=int(j.get("frames", 0)),
                             done=done_frames(jd), spent=float(j.get("spent", 0)), jd=jd))
        except Exception:
            continue  # 壞掉的進度檔就略過
    return sorted(jobs, key=lambda j: (os.path.basename(j["input"]).lower(), j["mode"]))


# ---------------- 「繼續修復」選單 ----------------

RED, REV, DIM, RESET = "\x1b[31m", "\x1b[7m", "\x1b[90m", "\x1b[0m"


def _w(s):
    """字串在終端機上的寬度（中文字佔 2 格）"""
    import unicodedata
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)


def _pad(s, width):
    """補空白到指定寬度；太長就截斷加 …"""
    if _w(s) > width:
        while _w(s) > width - 1:
            s = s[:-1]
        s += "…"
    return s + " " * (width - _w(s))


def job_line(j):
    name = os.path.splitext(os.path.basename(j["input"]))[0]
    pct = j["done"] * 100 // j["frames"] if j["frames"] else 0
    line = (_pad(name, 26) + "  " + _pad(MODE_NAME.get(j["mode"], j["mode"]), 11)
            + "  " + _pad(f"進度 {pct}%（{j['done']}/{j['frames']} 格）", 26)
            + f"  已花 {fmt_t(j['spent'])}")
    if not os.path.exists(j["input"]):
        line += "  （找不到原始影片）"
    return line


def _read_key():
    """回傳 'up' / 'down' / 'enter' / 'esc' 或其他字元"""
    c = msvcrt.getwch()
    if c in ("\x00", "\xe0"):
        c2 = msvcrt.getwch()
        return {"H": "up", "P": "down"}.get(c2, "")
    if c == "\r":
        return "enter"
    if c == "\x1b":
        return "esc"
    if c == "\x03":
        raise KeyboardInterrupt
    return c


def choose(title, items, hint="用 ↑↓ 選擇，Enter 確定，Esc 離開"):
    """方向鍵選單。items = [(文字, 顏色)]；回傳選到的索引，按 Esc 回傳 None"""
    sel = 0
    while True:
        out = ["\x1b[2J\x1b[H", title, f"{DIM}{hint}{RESET}", ""]
        for i, (text, color) in enumerate(items):
            if i == sel:
                out.append(f" {color}{REV}▶ {text} {RESET}")
            else:
                out.append(f" {color}  {text}{RESET}")
        sys.stdout.write("\n".join(out) + "\n")
        sys.stdout.flush()
        k = _read_key()
        if k == "up":
            sel = (sel - 1) % len(items)
        elif k == "down":
            sel = (sel + 1) % len(items)
        elif k == "enter":
            return sel
        elif k == "esc":
            return None


def confirm(msg):
    sys.stdout.write(f"\n{msg}（Y = 確定，N = 取消）")
    sys.stdout.flush()
    while True:
        k = _read_key()
        if k in ("y", "Y"):
            print("Y")
            return True
        if k in ("n", "N", "esc"):
            print("N")
            return False


def delete_menu():
    """刪除進度的子選單；刪完回到這裡，選「返回」或刪光了就回主選單"""
    while True:
        jobs = pending_jobs()
        if not jobs:
            return
        items = [(job_line(j), "") for j in jobs] + [("返回", "")]
        i = choose(f"{RED}刪除進度{RESET}（只刪做到一半的暫存檔，原始影片不會動）", items,
                   "用 ↑↓ 選擇，Enter 刪除，Esc 返回")
        if i is None or i == len(jobs):
            return
        j = jobs[i]
        name = os.path.basename(j["input"])
        pct = j["done"] * 100 // j["frames"] if j["frames"] else 0
        if confirm(f"確定刪除「{name}」［{MODE_NAME.get(j['mode'], j['mode'])}］的進度？"
                   f"已做的 {pct}% 會不見（原始影片不會動）。"):
            shutil.rmtree(j["jd"], ignore_errors=True)
            if os.path.exists(j["jd"]):
                print(f"{RED}有些檔案刪不掉，可能這支正在另一個視窗修復中。{RESET}按任意鍵繼續…")
                msvcrt.getwch()


def resume_menu():
    """「繼續修復」主選單：回傳要做的 [(input, mode)]，按 Esc 離開回傳 []"""
    os.system("")  # 讓舊式命令提示字元也能顯示顏色
    while True:
        jobs = pending_jobs()
        if not jobs:
            return []
        items = ([(f"全部繼續（{len(jobs)} 支）", "")] + [(job_line(j), "") for j in jobs]
                 + [("刪除進度…", RED)])
        i = choose("繼續修復：選一支接著做", items)
        if i is None:
            return []
        if i == 0:
            return [(j["input"], j["mode"]) for j in jobs]
        if i == len(items) - 1:
            delete_menu()
            continue
        j = jobs[i - 1]
        if not os.path.exists(j["input"]):
            print(f"\n{RED}找不到原始影片：{j['input']}{RESET}\n"
                  "請把影片放回原本的位置，或刪除這個進度。按任意鍵返回…")
            msvcrt.getwch()
            continue
        return [(j["input"], j["mode"])]


def check_gpu():
    import torch
    for attempt in range(3):
        try:
            if torch.cuda.is_available():
                torch.zeros(1, device="cuda").add_(1)
                return
        except Exception as e:
            print(e)
        time.sleep(2)
    sys.exit("無法使用 NVIDIA 顯卡（驅動太舊或有問題，或被其他程式佔用）。請先更新 NVIDIA 驅動再試。")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="*")
    ap.add_argument("--mode", choices=list(MODE_NAME))
    args = ap.parse_args()
    os.system("")  # 開啟終端機控制碼：顏色、清掉進度列殘字
    if os.path.exists(PAUSE_FLAG):
        os.remove(PAUSE_FLAG)

    if args.inputs:
        mode = args.mode
        if not mode and not ai_installed():
            print("修復方式：快速（Real-ESRGAN → 1080p）\n"
                  "（沒有安裝 AI 影片修復，所以只有快速模式。想加裝的話，雙擊「安裝.bat」。）")
            mode = "fast"
        elif not mode:
            print("選擇修復方式：\n"
                  "  1 = 快速（Real-ESRGAN → 1080p，幾分鐘到一小時）\n"
                  "  2 = 高畫質 720p（SeedVR2 AI 修復，會補細節，很慢，適合整晚跑）\n"
                  "  3 = 高畫質 1080p（SeedVR2 AI 修復，最好也最慢）")
            c = input("請選 1-3（直接 Enter = 1）：").strip() or "1"
            mode = {"1": "fast", "2": "720", "3": "1080"}.get(c, "fast")
        if mode != "fast" and not ai_installed():
            sys.exit("沒有安裝 AI 影片修復，不能用高畫質模式。想加裝的話，雙擊「安裝.bat」。")
        todo = [(i, mode) for i in args.inputs]
    else:
        if not pending_jobs():
            print("沒有未完成的工作。要修復影片，請把影片拖到「修復影片.bat」上。")
            return
        try:
            todo = resume_menu()
        except KeyboardInterrupt:
            todo = []
        sys.stdout.write("\x1b[2J\x1b[H")
        if not todo:
            print("已離開，沒有開始修復。" if pending_jobs() else "沒有未完成的工作了。")
            return
        print(f"接著做 {len(todo)} 支影片。")
        while msvcrt.kbhit():  # 清掉選單留下的按鍵，免得被當成「按 P 暫停」
            msvcrt.getwch()

    check_gpu()
    t0 = time.time()
    prev_total = 0.0  # 這些影片在先前幾次已經花掉的時間
    failed = []
    for inp, mode in todo:
        if not os.path.exists(inp):
            print(f"\n找不到 {inp}，跳過")
            continue
        if not args.inputs and not os.path.exists(os.path.join(job_dir_for(inp, mode), "job.json")):
            print(f"\n{os.path.basename(inp)} 的工作已被刪除，跳過")  # 續跑途中被手動刪掉的
            continue
        print(f"\n=== {os.path.basename(inp)}［{MODE_NAME[mode]}］===", flush=True)
        try:
            _clock.clear()
            prev_total += process(inp, mode)
        except Paused:
            print("\n已暫停，進度已保存。之後雙擊「繼續修復.bat」就會從這裡接著做。")
            return
        except KeyboardInterrupt:
            print("\n已中斷，進度已保存。之後雙擊「繼續修復.bat」就會接著做。")
            return
        except Exception as e:  # 單支影片出錯：記下來，繼續做下一支
            print(f"\n  ✗ 這支沒做完：{e}\n    已完成的部分有保存，之後雙擊「繼續修復.bat」會接著做。", flush=True)
            failed.append(os.path.basename(inp))
            prev_total += _clock.get("prev", 0)
    this = time.time() - t0
    spent = f"總共花了 {fmt_t(prev_total + this)}（這次 {fmt_t(this)}）"
    if failed:
        print(f"\n做完了，但有 {len(failed)} 支沒完成：" + "、".join(failed) + f"\n{spent}")
    else:
        print(f"\n全部完成，{spent}")


if __name__ == "__main__":
    main()
