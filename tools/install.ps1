# Agagu-Video4K 安裝程式
# 檢查電腦配置 → 說明需求與預估時間 → 使用者選擇並同意後才安裝。
# 所有東西都裝在本資料夾的 runtime\ 和 models\ 裡，不會動到電腦上其他的 Python。
# 測試用參數：-Choice fast|ai -Yes（不問問題直接裝）
#           -CheckOnly（只檢查配置，不安裝）
param([string]$Choice = "", [switch]$Yes, [switch]$CheckOnly)

$ErrorActionPreference = 'Continue'
$ProgressPreference = 'SilentlyContinue'
try { [Console]::OutputEncoding = [Text.Encoding]::UTF8 } catch {}
$Inv = [Globalization.CultureInfo]::InvariantCulture

$Root       = Split-Path -Parent $PSScriptRoot
$RT         = Join-Path $Root 'runtime'
$PyDir      = Join-Path $RT 'python'
$Py         = Join-Path $PyDir 'python.exe'
$DlDir      = Join-Path $RT 'downloads'
$SeedDir    = Join-Path $RT 'SeedVR2'
$SeedModels = Join-Path $Root 'models\SEEDVR2'
$Marker     = Join-Path $RT 'installed.json'

# ---- 版本固定（換版本前要重新實測）----
$PY_VER      = '3.12.10'
$PY_URL      = "https://www.python.org/ftp/python/$PY_VER/python-$PY_VER-embed-amd64.zip"
$GETPIP_URL  = 'https://bootstrap.pypa.io/get-pip.py'
$TORCH_INDEX = 'https://download.pytorch.org/whl/cu128'
$TORCH       = 'torch==2.11.0'
$TORCHVISION = 'torchvision==0.26.0'
$SEED_COMMIT = 'f7362118d67db1045f4374428a0f5c814c7d0b7a'   # ComfyUI-SeedVR2_VideoUpscaler v2.5.24
$SEED_URL    = "https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler/archive/$SEED_COMMIT.zip"
$HF          = 'https://huggingface.co/numz/SeedVR2_comfyUI/resolve/main'
$SEED_FILES  = @(
    @{ Name = 'seedvr2_ema_3b_fp8_e4m3fn.safetensors'; Sha = '3bf1e43ebedd570e7e7a0b1b60d6a02e105978f505c8128a241cde99a8240cff' },
    @{ Name = 'ema_vae_fp16.safetensors';              Sha = '20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1' }
)

# ---- 容量（2026-12 在 Windows 11 實測）----
$FAST_DL_GB   = 3.0    # 快速放大：下載量
$FAST_DISK_GB = 6.0    # 快速放大：裝好後佔用
$AI_DL_GB     = 4.0    # AI 修復：額外下載量
$AI_DISK_GB   = 4.5    # AI 修復：額外佔用
$WORK_GB      = 5.0    # 處理影片時的暫存空間（建議預留）

# ---- 時間估算基準：RTX 5070 Laptop 8GB（70W）實測 ----
$BASE_GPU = 'RTX 5070 Laptop（8GB）'

function Write-Title($t) { Write-Host ""; Write-Host "==== $t ====" -ForegroundColor Cyan }
function Write-Ok($t)    { Write-Host "  [OK] $t" -ForegroundColor Green }
function Write-Bad($t)   { Write-Host "  [X]  $t" -ForegroundColor Red }
function Write-Info($t)  { Write-Host "  $t" }
function Stop-Install($msg) {
    Write-Host ""
    Write-Host "安裝沒有完成：$msg" -ForegroundColor Red
    Write-Host "已經下載好的部分會保留，修正問題後再雙擊「安裝.bat」就會接著裝。"
    exit 1
}

# ======================= 偵測電腦配置 =======================

function Get-GuessCC($name) {
    if ($name -match 'RTX\s*50') { return 12.0 }
    if ($name -match 'RTX\s*40') { return 8.9 }
    if ($name -match 'RTX\s*30|RTX A\d') { return 8.6 }
    if ($name -match 'RTX\s*20|GTX\s*16|TITAN RTX') { return 7.5 }
    return 6.0
}

function Get-NvidiaGpu {
    $smi = Join-Path $env:SystemRoot 'System32\nvidia-smi.exe'
    if (-not (Test-Path $smi)) {
        $c = Get-Command nvidia-smi -ErrorAction SilentlyContinue
        if (-not $c) { return $null }
        $smi = $c.Source
    }
    $out = & $smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader,nounits 2>$null
    if ($LASTEXITCODE -ne 0 -or -not $out) {
        $out = & $smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits 2>$null
    }
    if (-not $out) { return $null }
    $f = @((@($out)[0]) -split ',' | ForEach-Object { $_.Trim() })
    $cc = 0.0
    if ($f.Count -ge 4) { [void][double]::TryParse($f[3], [Globalization.NumberStyles]::Float, $Inv, [ref]$cc) }
    if ($cc -le 0) { $cc = Get-GuessCC $f[0] }
    $drv = 0.0; [void][double]::TryParse($f[2], [Globalization.NumberStyles]::Float, $Inv, [ref]$drv)
    $vram = 0; [void][int]::TryParse($f[1], [ref]$vram)
    [pscustomobject]@{ Name = $f[0]; VramMB = $vram; Driver = $drv; DriverText = $f[2]; CC = $cc }
}

# 跟基準顯卡（RTX 5070 Laptop = 1.0）比的速度倍數，粗估。找不到就回傳 0。
function Get-SpeedFactor($name) {
    $laptop = $name -match 'Laptop|Mobile|Max-Q'
    $desk = @(
        @('5090', 3.5), @('4090', 3.0), @('5080', 2.3), @('4080', 2.0), @('5070\s*Ti', 1.9), @('4070\s*Ti', 1.6),
        @('3090', 1.5), @('5070', 1.5), @('3080', 1.3), @('4070', 1.3), @('5060\s*Ti', 1.1), @('4060\s*Ti', 1.0),
        @('3070', 1.0), @('5060', 0.95), @('4060', 0.85), @('3060\s*Ti', 0.85), @('3060', 0.7), @('3050', 0.4),
        @('2080', 0.8), @('2070', 0.65), @('2060', 0.5), @('1660', 0.3), @('1650', 0.2))
    $lap = @(
        @('5090', 2.0), @('4090', 1.8), @('5080', 1.6), @('4080', 1.4), @('5070\s*Ti', 1.2), @('5070', 1.0),
        @('4070', 0.9), @('3080', 0.9), @('5060', 0.85), @('4060', 0.8), @('3070', 0.75), @('3060', 0.6),
        @('4050', 0.6), @('2080', 0.6), @('2070', 0.5), @('2060', 0.4), @('3050', 0.35), @('1660', 0.25), @('1650', 0.15))
    $table = if ($laptop) { $lap } else { $desk }
    foreach ($row in $table) { if ($name -match $row[0]) { return [double]$row[1] } }
    return 0.0
}

$os64   = [Environment]::Is64BitOperatingSystem
$osVer  = [Environment]::OSVersion.Version
$ramGB  = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)
$drive  = (Split-Path -Qualifier $Root).TrimEnd(':')
$freeGB = 0
try { $freeGB = [math]::Round((Get-PSDrive $drive -ErrorAction Stop).Free / 1GB, 1) } catch {}
$gpu    = Get-NvidiaGpu
$allGpu = @(Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name }) -join '、'

$state = @{ fast = $false; ai = $false }
if (Test-Path $Marker) {
    try { $j = Get-Content $Marker -Raw -Encoding UTF8 | ConvertFrom-Json; $state.fast = [bool]$j.fast; $state.ai = [bool]$j.ai } catch {}
}

Clear-Host
Write-Host "Agagu-Video4K 安裝程式" -ForegroundColor Cyan
Write-Host "安裝位置：$Root"
Write-Host ""
Write-Host "這個工具有兩個部分："
Write-Host "  1. 快速放大（必裝）：Real-ESRGAN，把影片放大到 1080p 並變清晰。快，幾分鐘到一小時。"
Write-Host "  2. AI 影片修復（選裝）：SeedVR2 3B，會把模糊的地方重新畫出細節，效果好很多但非常慢（一支 5 分鐘影片要好幾個小時）。"
Write-Host "     AI 影片修復一定要先裝快速放大，不能單獨安裝。"

Write-Title "需要的環境"
Write-Host "  快速放大（最低需求）："
Write-Host "    - Windows 10／11 64 位元"
Write-Host "    - NVIDIA 顯卡：GTX 16 或 RTX 20 系列以上，顯示卡記憶體（VRAM）4GB 以上"
Write-Host "    - NVIDIA 驅動 570 版以上"
Write-Host "    - 記憶體（RAM）8GB 以上"
Write-Host ("    - 硬碟空間：安裝約 {0:0.#}GB，另外建議預留 {1:0}GB 給處理中的影片暫存" -f $FAST_DISK_GB, $WORK_GB)
Write-Host "    - 網路：安裝時要下載約 $FAST_DL_GB GB"
Write-Host "  AI 影片修復（最低需求，不符合就不能安裝）："
Write-Host "    - NVIDIA RTX 30 系列以上，VRAM 8GB 以上"
Write-Host "    - 記憶體（RAM）16GB 以上"
Write-Host ("    - 硬碟空間：再加約 {0:0.#}GB，網路再下載約 {1:0.#}GB" -f $AI_DISK_GB, $AI_DL_GB)
Write-Host "  建議配置（跑起來比較順）："
Write-Host "    - RTX 40／50 系列，VRAM 12GB 以上；RAM 32GB；裝在 SSD 上"
Write-Host "    - 筆電一定要插電，並開啟效能模式（用電池會慢很多）"
Write-Host "  不支援：AMD／Intel 顯卡、Mac。"

# ---- 逐項檢查 ----
Write-Title "你的電腦"
$fastFail = @(); $aiFail = @()

if ($os64 -and $osVer.Major -ge 10) { Write-Ok "Windows 64 位元（版本 $osVer）" }
else { Write-Bad "需要 Windows 10／11 64 位元"; $fastFail += '作業系統' }

if (-not $gpu) {
    Write-Bad "找不到 NVIDIA 顯卡（偵測到的顯示卡：$allGpu）"
    $fastFail += 'NVIDIA 顯卡'
} else {
    $vramGB = [math]::Round($gpu.VramMB / 1024, 1)
    if ($gpu.CC -ge 7.5) { Write-Ok "顯示卡：$($gpu.Name)" }
    else { Write-Bad "顯示卡：$($gpu.Name)（太舊，需要 GTX 16／RTX 20 系列以上）"; $fastFail += '顯示卡太舊' }
    if ($gpu.VramMB -ge 3900) { Write-Ok "顯示卡記憶體（VRAM）：$vramGB GB" }
    else { Write-Bad "顯示卡記憶體（VRAM）：$vramGB GB（至少要 4GB）"; $fastFail += 'VRAM 不足' }
    if ($gpu.Driver -ge 570) { Write-Ok "NVIDIA 驅動：$($gpu.DriverText)" }
    else { Write-Bad "NVIDIA 驅動：$($gpu.DriverText)（太舊，請到 NVIDIA 官網更新到 570 版以上，更新後再執行安裝）"; $fastFail += '驅動太舊' }
    if ($gpu.CC -lt 8.0) { $aiFail += '顯示卡要 RTX 30 系列以上' }
    if ($gpu.VramMB -lt 7900) { $aiFail += "VRAM 要 8GB 以上（你的是 $vramGB GB）" }
}
if ($ramGB -ge 7.5) { Write-Ok "記憶體（RAM）：$ramGB GB" }
else { Write-Bad "記憶體（RAM）：$ramGB GB（至少要 8GB）"; $fastFail += 'RAM 不足' }
if ($ramGB -lt 15) { $aiFail += "RAM 要 16GB 以上（你的是 $ramGB GB）" }

$needFast = if ($state.fast) { 0 } else { $FAST_DISK_GB }
$needAi   = if ($state.ai) { 0 } else { $AI_DISK_GB }
if ($freeGB -ge $needFast + $WORK_GB) { Write-Ok "$drive 磁碟可用空間：$freeGB GB" }
else { Write-Bad ("{0} 磁碟可用空間：{1} GB（快速放大至少要 {2:0.#}GB）" -f $drive, $freeGB, ($needFast + $WORK_GB)); $fastFail += '硬碟空間不足' }
if ($freeGB -lt $needFast + $needAi + $WORK_GB) { $aiFail += ("硬碟空間要 {0:0.#}GB 以上（你只有 {1} GB）" -f ($needFast + $needAi + $WORK_GB), $freeGB) }

$fastOk = $fastFail.Count -eq 0
$aiOk   = $fastOk -and $aiFail.Count -eq 0

Write-Title "結論"
if ($fastOk) { Write-Ok "快速放大：可以安裝" } else { Write-Bad "快速放大：這台電腦不能安裝（$($fastFail -join '、')）" }
if ($aiOk)   { Write-Ok "AI 影片修復：可以安裝" }
elseif (-not $fastOk) { Write-Bad "AI 影片修復：不能安裝（要先能裝快速放大）" }
else { Write-Bad "AI 影片修復：這台電腦跑不動，不能安裝（$($aiFail -join '；')）" }

# ---- 預估時間 ----
function Format-Dur($sec) {
    if ($sec -lt 5400) { return ("約 {0:0} 分鐘" -f [math]::Max(1, $sec / 60)) }
    return ("約 {0:0.#} 小時" -f ($sec / 3600))
}
if ($gpu -and $fastOk) {
    $factor = Get-SpeedFactor $gpu.Name
    Write-Title "處理一支 5 分鐘影片（30 格/秒，共 9000 格）大概要多久"
    if ($factor -gt 0) {
        Write-Info ("以作者的 $BASE_GPU 實測速度換算；你的顯卡大約是它的 {0:0.##} 倍速。" -f $factor)
    } else {
        $factor = 1.0
        Write-Info "沒有你這張顯卡的資料，下面直接列 $BASE_GPU 的實測時間，只能參考。"
    }
    Write-Info "這是粗估，實際可能快一倍或慢一倍（散熱、筆電功耗、影片內容都有影響）。"
    $frames = 9000
    # 快速放大：速度跟「原始影片」的像素數成反比（實測 480x270 約 40 格/秒）
    $fps270 = 40.0 * $factor
    $rows = @(@('480p 影片', (854 * 480)), @('720p 影片', (1280 * 720)), @('1080p 影片', (1920 * 1080)))
    Write-Host ""
    Write-Info "快速放大（輸出 1080p）："
    foreach ($r in $rows) {
        $fps = $fps270 * (480 * 270) / $r[1]
        Write-Info ("    原始是 {0,-9}：{1}" -f $r[0], (Format-Dur ($frames / $fps)))
    }
    Write-Info "AI 影片修復（時間主要看輸出大小，跟原始畫質關係不大）："
    if ($aiOk) {
        Write-Info ("    輸出 720p ：{0}" -f (Format-Dur ($frames / (0.4 * $factor))))
        Write-Info ("    輸出 1080p：{0}" -f (Format-Dur ($frames / (0.18 * $factor))))
        Write-Info "    可以隨時暫停、關機，下次從斷點接著做，適合整晚掛著跑。"
    } else {
        Write-Info "    你的電腦不能安裝，所以不列。"
    }
}

if (-not $fastOk) {
    Write-Host ""
    Write-Host "這台電腦不符合最低需求，沒有安裝任何東西。" -ForegroundColor Yellow
    exit 1
}
if ($CheckOnly) { exit 0 }

# ======================= 選擇要裝什麼 =======================

Write-Title "要安裝哪些？"
$plan = ''
if ($state.fast -and $state.ai) {
    Write-Host "  兩個都已經裝好了。"
    Write-Host "  1 = 重新檢查並修復安裝（檔案壞掉或被刪時用）"
    Write-Host "  0 = 離開"
    $map = @{ '1' = 'ai'; '0' = '' }
} elseif ($state.fast) {
    Write-Host "  快速放大已經裝好了。"
    if ($aiOk) { Write-Host "  1 = 加裝 AI 影片修復" } else { Write-Host "  （你的電腦不能加裝 AI 影片修復）" -ForegroundColor DarkGray }
    Write-Host "  2 = 重新檢查並修復快速放大"
    Write-Host "  0 = 離開"
    $map = @{ '2' = 'fast'; '0' = '' }
    if ($aiOk) { $map['1'] = 'ai' }
} else {
    Write-Host "  1 = 只裝快速放大"
    if ($aiOk) { Write-Host "  2 = 快速放大 ＋ AI 影片修復" }
    else { Write-Host "  2 = 快速放大 ＋ AI 影片修復（你的電腦不符合，不能選）" -ForegroundColor DarkGray }
    Write-Host "  0 = 取消"
    $map = @{ '1' = 'fast'; '0' = '' }
    if ($aiOk) { $map['2'] = 'ai' }
}

if ($Choice) {
    $plan = $Choice
} else {
    while ($true) {
        $c = (Read-Host "請輸入數字").Trim()
        if ($map.ContainsKey($c)) { $plan = $map[$c]; break }
        Write-Host "  請輸入上面列出的數字。"
    }
}
if (-not $plan) { Write-Host "已取消，沒有安裝任何東西。"; exit 0 }
if ($plan -eq 'ai' -and -not $aiOk) { Write-Host "你的電腦不符合 AI 影片修復的需求，不能安裝。" -ForegroundColor Red; exit 1 }

# ---- 說明並同意 ----
$doFast = $true   # 快速放大的步驟每次都跑：已裝好的會自動略過，順便檢查
$doAi   = $plan -eq 'ai'
$dl = 0.0; $disk = 0.0
if (-not $state.fast) { $dl += $FAST_DL_GB; $disk += $FAST_DISK_GB }
if ($doAi -and -not $state.ai) { $dl += $AI_DL_GB; $disk += $AI_DISK_GB }

Write-Title "即將安裝"
Write-Info "- Python $PY_VER 免安裝版（放在 runtime\python，不影響電腦上其他的 Python）"
Write-Info "- PyTorch 2.11（CUDA 12.8 版）和其他 Python 套件"
Write-Info "- Real-ESRGAN 模型（已經附在 models 資料夾，BSD-3 授權）"
if ($doAi) {
    Write-Info "- SeedVR2 程式（github.com/numz/ComfyUI-SeedVR2_VideoUpscaler，Apache-2.0 授權）"
    Write-Info "- SeedVR2 3B 模型與 VAE（ByteDance Seed，Apache-2.0 授權，放在 models\SEEDVR2）"
}
Write-Info ("下載量約 {0:0.#}GB，裝好後佔用約 {1:0.#}GB。" -f $dl, $disk)
Write-Info "安裝時會連線到：python.org、pypi.org、download.pytorch.org$(if ($doAi) { '、github.com、huggingface.co' })"
Write-Info "全部都裝在這個資料夾裡，不會改電腦設定；不想用了，把整個資料夾刪掉就好。"
Write-Info "網路斷掉或關掉視窗都沒關係，再雙擊「安裝.bat」會接著裝。"
if (-not $Yes) {
    while ($true) {
        $a = (Read-Host "同意以上內容並開始安裝？（Y = 同意，N = 取消）").Trim().ToUpper()
        if ($a -eq 'Y') { break }
        if ($a -eq 'N') { Write-Host "已取消，沒有安裝任何東西。"; exit 0 }
    }
}

# ======================= 安裝 =======================

function Get-File($url, $out) {
    if (Test-Path $out) { return }
    $part = "$out.part"
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $out) | Out-Null
    & curl.exe -L --fail --retry 5 --retry-delay 3 -C - -o $part $url
    if ($LASTEXITCODE -ne 0) {
        # 續傳失敗（例如伺服器不支援）就整個重抓一次
        Remove-Item $part -Force -ErrorAction SilentlyContinue
        & curl.exe -L --fail --retry 5 --retry-delay 3 -o $part $url
        if ($LASTEXITCODE -ne 0) { Stop-Install "下載失敗：$url（請檢查網路）" }
    }
    Move-Item $part $out -Force
}

function Invoke-Py([string[]]$argv, $what) {
    & $Py @argv
    if ($LASTEXITCODE -ne 0) {
        Stop-Install "$what 失敗。如果上面有「應用程式控制原則已封鎖」的字樣，是 Windows 智慧應用程式控制擋住了，通常重新執行就會過。"
    }
}

function Install-Python {
    if (Test-Path $Py) { Write-Ok "Python 已經在了"; return }
    Write-Title "安裝 Python $PY_VER"
    $zip = Join-Path $DlDir "python-$PY_VER-embed-amd64.zip"
    Get-File $PY_URL $zip
    Expand-Archive -Path $zip -DestinationPath $PyDir -Force
    $pth = Get-ChildItem $PyDir -Filter 'python*._pth' | Select-Object -First 1
    (Get-Content $pth.FullName) -replace '^#\s*import site', 'import site' | Set-Content $pth.FullName -Encoding Ascii
    $gp = Join-Path $DlDir 'get-pip.py'
    Get-File $GETPIP_URL $gp
    Invoke-Py @($gp, '--no-warn-script-location') '安裝 pip'
}

$PIP = @('-s', '-m', 'pip', 'install', '--no-cache-dir', '--no-warn-script-location', '--disable-pip-version-check')

function Install-Fast {
    Install-Python
    Write-Title "安裝 PyTorch（約 3GB，要等一陣子）"
    Invoke-Py ($PIP + @($TORCH, '--index-url', $TORCH_INDEX)) '安裝 PyTorch'
    Write-Title "安裝其他套件"
    Invoke-Py ($PIP + @('-r', (Join-Path $PSScriptRoot 'requirements-fast.txt'))) '安裝套件'
    Write-Title "檢查快速放大能不能用"
    Invoke-Py @('-s', (Join-Path $PSScriptRoot 'selftest.py'), 'fast') '自我檢查'
}

function Test-Sha($path, $sha) {
    Write-Info "檢查 $(Split-Path -Leaf $path) 是否完整…"
    return (Get-FileHash -Algorithm SHA256 $path).Hash.ToLower() -eq $sha
}

function Install-Ai {
    Write-Title "安裝 SeedVR2 程式"
    if (-not (Test-Path (Join-Path $SeedDir 'inference_cli.py'))) {
        $zip = Join-Path $DlDir "seedvr2-$SEED_COMMIT.zip"
        Get-File $SEED_URL $zip
        $tmp = Join-Path $RT 'seedvr2_tmp'
        Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
        Expand-Archive -Path $zip -DestinationPath $tmp -Force
        $inner = Get-ChildItem $tmp -Directory | Select-Object -First 1
        Remove-Item $SeedDir -Recurse -Force -ErrorAction SilentlyContinue
        Move-Item $inner.FullName $SeedDir
        Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
    } else { Write-Ok "SeedVR2 程式已經在了" }
    Invoke-Py ($PIP + @($TORCH, $TORCHVISION, '--index-url', $TORCH_INDEX)) '安裝 torchvision'
    Invoke-Py ($PIP + @('-r', (Join-Path $PSScriptRoot 'requirements-ai.txt'))) '安裝 SeedVR2 套件'

    Write-Title "下載 SeedVR2 模型（約 3.7GB）"
    New-Item -ItemType Directory -Force -Path $SeedModels | Out-Null
    foreach ($m in $SEED_FILES) {
        $out = Join-Path $SeedModels $m.Name
        if (Test-Path $out) {
            if (Test-Sha $out $m.Sha) { Write-Ok "$($m.Name) 已經在了"; continue }
            Write-Info "$($m.Name) 不完整，重新下載"
            Remove-Item $out -Force
        }
        Get-File "$HF/$($m.Name)" $out
        if (-not (Test-Sha $out $m.Sha)) {
            Remove-Item $out -Force
            Stop-Install "$($m.Name) 下載下來的內容不對（可能網路中斷），請再執行一次。"
        }
        Write-Ok $m.Name
    }
    Write-Title "檢查 AI 影片修復能不能用"
    Invoke-Py @('-s', (Join-Path $PSScriptRoot 'selftest.py'), 'ai') '自我檢查'
}

New-Item -ItemType Directory -Force -Path $RT | Out-Null
if (-not (Get-Command curl.exe -ErrorAction SilentlyContinue)) { Stop-Install "找不到 curl.exe（Windows 10 1803 以後才有），請先更新 Windows。" }

if ($doFast) { Install-Fast; $state.fast = $true; ($state | ConvertTo-Json) | Set-Content $Marker -Encoding UTF8 }
if ($doAi)   { Install-Ai;   $state.ai = $true;   ($state | ConvertTo-Json) | Set-Content $Marker -Encoding UTF8 }

Remove-Item $DlDir -Recurse -Force -ErrorAction SilentlyContinue   # 安裝檔用完就刪，省空間

Write-Host ""
Write-Host "安裝完成！" -ForegroundColor Green
Write-Host "  - 把影片拖到「修復影片.bat」上就會開始（可以一次拖好幾支）。"
Write-Host "  - 做到一半可以按 P 暫停或直接關掉視窗，之後雙擊「繼續修復.bat」接著做。"
if (-not $state.ai) { Write-Host "  - 之後想加裝 AI 影片修復，再雙擊「安裝.bat」就好。" }
exit 0
