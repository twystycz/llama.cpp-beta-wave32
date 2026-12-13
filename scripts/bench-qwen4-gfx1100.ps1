param(
    [string]$ModelPath = "Qwen4-35B-A3B-Heretic-SMX3_XL.gguf",
    [string]$DflashPath = "",
    [string]$BuildDir = "build-gfx1100",
    [string]$CCompiler = "clang",
    [string]$CxxCompiler = "clang++",
    [int]$ServerPort = 9931,
    [switch]$CheckIsa,
    [switch]$Ablate,
    [switch]$SkipParity,
    [switch]$DflashSweep
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $BuildDir)) {
    New-Item -ItemType Directory -Path $BuildDir | Out-Null
}

$killSwitches = @(
    "GGML_HIP_NO_NT",
    "GGML_HIP_NO_MOE_FUSE",
    "GGML_HIP_NO_GDN_VEC4",
    "GGML_HIP_NO_SPARSE_VEC",
    "GGML_HIP_NO_STATE_PAD"
)

function Clear-KillSwitches {
    foreach ($name in $script:killSwitches) {
        Remove-Item "Env:$name" -ErrorAction SilentlyContinue
    }
}

function Set-AllKillSwitches {
    foreach ($name in $script:killSwitches) {
        Set-Item "Env:$name" "1"
    }
}

function Resolve-Compiler([string]$name) {
    $cmd = Get-Command $name -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    if ($env:HIP_PATH) {
        $cand = Join-Path $env:HIP_PATH ("bin\" + $name + ".exe")
        if (Test-Path $cand) { return $cand }
    }
    return $name
}

function Parse-IsaLog([string]$logPath) {
    $lines = Get-Content $logPath -Encoding UTF8
    $records = [ordered]@{}
    $curFn = $null
    foreach ($line in $lines) {
        if ($line -match "-Rpass-analysis=kernel-resource-usage" -and
            ($line -match "function '([^']+)'" -or $line -match "in function ([^\s:]+)")) {
            $curFn = $Matches[1]
            if (-not $records.Contains($curFn)) {
                $records[$curFn] = [ordered]@{ VGPR = "-"; SGPR = "-"; LDS = "-"; Spill = "0" }
            }
        }
        if ($null -eq $curFn) { continue }
        if ($line -match "VGPRs?:\s*(\d+)") { $records[$curFn].VGPR = $Matches[1] }
        if ($line -match "SGPRs?:\s*(\d+)") { $records[$curFn].SGPR = $Matches[1] }
        if ($line -match "LDS(?:ByteSize)?:\s*(\d+)") { $records[$curFn].LDS = $Matches[1] }
        if ($line -match "(?:VGPRs?\s*Spill|ScratchSize(?:\s*\[[^\]]+\])?):\s*(\d+)") { $records[$curFn].Spill = $Matches[1] }
    }

    $hot = @("mul_mat_vec_q", "mmq_few", "gated_delta_net", "flash_attn_ext", "top_k", "rms_norm", "dsv4_hc")
    $matched = @()
    $spillCount = 0
    foreach ($fn in $records.Keys) {
        $r = $records[$fn]
        $sp = 0
        [void][int]::TryParse($r.Spill, [ref]$sp)
        $isHot = $false
        foreach ($h in $hot) { if ($fn -like "*$h*") { $isHot = $true; break } }
        if ($isHot -or $sp -gt 0) {
            if ($sp -gt 0) { $spillCount++ }
            $shortFn = if ($fn.Length -gt 72) { $fn.Substring(0, 72) } else { $fn }
            $matched += [PSCustomObject]@{ Kernel = $shortFn; VGPR = $r.VGPR; SGPR = $r.SGPR; LDS = $r.LDS; Spill = $r.Spill }
        }
    }
    Write-Host ("=== Kernel Resource Usage Summary ({0} matched of {1} kernels) ===" -f $matched.Count, $records.Count)
    $matched | Format-Table -AutoSize | Out-String | Write-Host
    Write-Host ("Non-zero spill kernels: {0}" -f $spillCount)
}

function Show-GraphDebugStats([string]$logPath) {
    if (-not (Test-Path $logPath)) { return }
    $txt = Get-Content $logPath -Raw -Encoding UTF8
    $replays = ([regex]::Matches($txt, "ggml_backend_cuda_graph_compute:\s+replaying\b")).Count
    $captures = ([regex]::Matches($txt, "ggml_backend_cuda_graph_compute:\s+capturing\b")).Count
    $fallbacks = ([regex]::Matches($txt, "ggml_backend_cuda_graph_compute:\s+direct fallback\b")).Count
    $buckets = [regex]::Matches($txt, "bucket=(-?\d+)") | ForEach-Object { $_.Groups[1].Value } | Sort-Object -Unique
    Write-Host ("hipGraph stats ({0}): replaying={1}, capturing={2}, direct_fallback={3}, buckets=[{4}]" -f $logPath, $replays, $captures, $fallbacks, ($buckets -join ","))
}

$resolvedCC = Resolve-Compiler $CCompiler
$resolvedCXX = Resolve-Compiler $CxxCompiler

$cmakeArgs = @(
    "-B", $BuildDir,
    "-G", "Ninja",
    "-DCMAKE_C_COMPILER=$resolvedCC",
    "-DCMAKE_CXX_COMPILER=$resolvedCXX",
    "-DGGML_HIP=ON",
    "-DGPU_TARGETS=gfx1100",
    "-DAMDGPU_TARGETS=gfx1100",
    "-DGGML_HIP_GRAPHS=ON",
    "-DGGML_HIP_EXPORT_METRICS=ON",
    "-DCMAKE_BUILD_TYPE=Release"
)
if ($CheckIsa) {
    $cmakeArgs += "-DCMAKE_HIP_FLAGS=-Rpass-analysis=kernel-resource-usage -save-temps"
}

& cmake @cmakeArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$jobs = [Environment]::ProcessorCount
$buildArgs = @(
    "--build", $BuildDir, "-j", $jobs, "--target",
    "test-qwen4-hip-kernels",
    "llama-bench",
    "llama-batched-bench",
    "llama-cli",
    "llama-server"
)
if ($CheckIsa) {
    $isaLog = Join-Path $BuildDir "build-isa.log"
    $prevEAP = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & cmake @buildArgs 2>&1 | Tee-Object -FilePath $isaLog
        $buildExit = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEAP
    }
    if ($buildExit -ne 0) { exit $buildExit }
    Parse-IsaLog $isaLog
} else {
    & cmake @buildArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$binDir = Join-Path $BuildDir "bin"
if (-not (Test-Path (Join-Path $binDir "test-qwen4-hip-kernels.exe"))) {
    $binDir = Join-Path $binDir "Release"
}

Clear-KillSwitches

Write-Host "=== 1. Numerical Verification (max_abs_err < 1e-3) ==="
& (Join-Path $binDir "test-qwen4-hip-kernels.exe")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if (-not $SkipParity) {
    Write-Host "=== 1b. Greedy (--temp 0) Token Parity Check: All ON vs All Kill-Switches ON ==="
    $parityPrompt = "Explain how RDNA 3 Wave32 scheduling interacts with Gated DeltaNet:"
    $onPath = Join-Path $BuildDir "parity-all-on.txt"
    $offPath = Join-Path $BuildDir "parity-all-off.txt"
    $cliExe = Join-Path $binDir "llama-cli.exe"

    Clear-KillSwitches
    (& $cliExe -m $ModelPath -st --temp 0 --seed 42 --no-display-prompt --no-perf --simple-io `
        --lazy-mode on -ot per_layer_token_embd=CPU -ctk q8_0 -ctv q8_0 -fa on -n 128 -p $parityPrompt | Out-String) -replace "`r`n", "`n" |
        Set-Content -Path $onPath -NoNewline -Encoding UTF8

    Set-AllKillSwitches
    try {
        (& $cliExe -m $ModelPath -st --temp 0 --seed 42 --no-display-prompt --no-perf --simple-io `
            --lazy-mode on -ot per_layer_token_embd=CPU -ctk q8_0 -ctv q8_0 -fa on -n 128 -p $parityPrompt | Out-String) -replace "`r`n", "`n" |
            Set-Content -Path $offPath -NoNewline -Encoding UTF8
    } finally {
        Clear-KillSwitches
    }

    $onText = Get-Content $onPath -Raw -Encoding UTF8
    $offText = Get-Content $offPath -Raw -Encoding UTF8
    if ($onText -ceq $offText) {
        Write-Host "[PASS] Greedy token parity exact match (128 tokens)"
    } else {
        Write-Host "[FAIL] Greedy token parity mismatch; inspect $onPath vs $offPath"
        exit 1
    }
}

Write-Host "=== 2. Core Prefill + Raw Decode (pp512, pp2048, tg256) ==="
& (Join-Path $binDir "llama-bench.exe") `
    -m $ModelPath `
    -p 512,2048 -n 256 -b 2048 -ub 2048 `
    -lzm on -ctk q8_0 -ctv q8_0 -fa 1 `
    -ot per_layer_token_embd=CPU

Write-Host "=== 3. Verify hipGraph Capture & Built-In MTP (n=2) Decode ==="
$mtpLog = Join-Path $BuildDir "mtp-graph-debug.log"
$prevGraphDebug = $env:GGML_CUDA_GRAPH_DEBUG
$prevEAP = $ErrorActionPreference
$env:GGML_CUDA_GRAPH_DEBUG = "1"
$ErrorActionPreference = "Continue"
try {
    & (Join-Path $binDir "llama-cli.exe") `
        -m $ModelPath -st `
        --lazy-mode on -ot per_layer_token_embd=CPU `
        -ctk q8_0 -ctv q8_0 -fa on `
        -ctkd f16 -ctvd f16 --ctx-checkpoints 0 `
        --spec-type draft-mtp --spec-draft-n-max 2 `
        -p "Explain RDNA 3 Wave32 scheduling:" -n 256 2> $mtpLog
    $mtpExit = $LASTEXITCODE
} finally {
    $env:GGML_CUDA_GRAPH_DEBUG = $prevGraphDebug
    $ErrorActionPreference = $prevEAP
}
if ($mtpExit -ne 0) { exit $mtpExit }
Show-GraphDebugStats $mtpLog

if ($Ablate) {
    Write-Host "=== 3b. Single-Feature Ablation Sweep (llama-bench CSV) ==="
    $ablateModes = @("all_on", "GGML_HIP_NO_NT", "GGML_HIP_NO_MOE_FUSE", "GGML_HIP_NO_GDN_VEC4", "GGML_HIP_NO_SPARSE_VEC", "GGML_HIP_NO_STATE_PAD", "all_off")
    $ablateRows = @()
    $baseTg = $null
    try {
        foreach ($mode in $ablateModes) {
            Clear-KillSwitches
            if ($mode -eq "all_off") {
                Set-AllKillSwitches
            } elseif ($mode -ne "all_on") {
                Set-Item "Env:$mode" "1"
            }
            $csvPath = Join-Path $BuildDir ("ablate-" + $mode + ".csv")
            & (Join-Path $binDir "llama-bench.exe") `
                -m $ModelPath -p 512,2048 -n 256 -b 2048 -ub 2048 `
                -lzm on -ctk q8_0 -ctv q8_0 -fa 1 `
                -ot per_layer_token_embd=CPU -o csv | Set-Content -Path $csvPath -Encoding UTF8

            $pp512 = 0.0; $pp2048 = 0.0; $tg256 = 0.0
            foreach ($r in (Import-Csv $csvPath)) {
                $np = [int]$r.n_prompt; $ng = [int]$r.n_gen; $ts = [double]$r.avg_ts
                if ($np -eq 512 -and $ng -eq 0) { $pp512 = $ts }
                elseif ($np -eq 2048 -and $ng -eq 0) { $pp2048 = $ts }
                elseif ($np -eq 0 -and $ng -eq 256) { $tg256 = $ts }
            }
            if ($mode -eq "all_on") { $baseTg = $tg256 }
            $delta = if ($null -ne $baseTg) { $tg256 - $baseTg } else { 0.0 }
            $ablateRows += [PSCustomObject]@{
                Mode = $mode
                "pp512 (t/s)" = ("{0:F2}" -f $pp512)
                "pp2048 (t/s)" = ("{0:F2}" -f $pp2048)
                "tg256 (t/s)" = ("{0:F2}" -f $tg256)
                "Delta tg256" = ("{0:+0.00;-0.00;+0.00}" -f $delta)
            }
        }
    } finally {
        Clear-KillSwitches
    }
    $ablateRows | Format-Table -AutoSize | Out-String | Write-Host
}

Write-Host "=== 4. Multi-Stream Throughput (-np 8) ==="
& (Join-Path $binDir "llama-batched-bench.exe") `
    -m $ModelPath -c 16384 -b 2048 -ub 512 `
    -npp 512 -ntg 128 -npl 8 `
    -lzm on -ctk q8_0 -ctv q8_0 -fa on `
    -ot per_layer_token_embd=CPU

Write-Host "=== 5. High-Context VRAM Ceiling Checks ==="
Write-Host "256K q8_0 (-d 262144 -ub 512):"
& (Join-Path $binDir "llama-bench.exe") -m $ModelPath -p 512 -n 128 -d 262144 -ub 512 -lzm on -ctk q8_0 -ctv q8_0 -fa 1 -ot per_layer_token_embd=CPU

Write-Host "512K q8_0 (-d 524288 -ub 512):"
& (Join-Path $binDir "llama-bench.exe") -m $ModelPath -p 512 -n 128 -d 524288 -ub 512 -lzm on -ctk q8_0 -ctv q8_0 -fa 1 -ot per_layer_token_embd=CPU

Write-Host "1M q4_0 (-d 1048576 -ub 256):"
& (Join-Path $binDir "llama-bench.exe") -m $ModelPath -p 512 -n 128 -d 1048576 -ub 256 -lzm on -ctk q4_0 -ctv q4_0 -fa 1 -ot per_layer_token_embd=CPU

if ($DflashPath -ne "") {
    Write-Host "=== 6. DFlash2 Block Verification ==="
    & (Join-Path $binDir "llama-cli.exe") `
        -m $ModelPath -md $DflashPath -st `
        --spec-type draft-dflash2 --spec-draft-n-max 8 `
        --lazy-mode on -ot per_layer_token_embd=CPU `
        -ctk q8_0 -ctv q8_0 -fa on `
        -p "Summarize the architecture of gated delta networks:" -n 256

    if ($Ablate -or $DflashSweep) {
        Write-Host "=== 6b. DFlash2 Server + speed-bench --spec-draft-p-min Sweep ==="
        $srvExe = Join-Path $binDir "llama-server.exe"
        $speedBenchPy = "tools/server/bench/speed-bench/speed_bench.py"
        foreach ($pmin in @("0.0", "0.2", "0.4")) {
            $srvLog = Join-Path $BuildDir ("server-dflash-pmin-" + $pmin + ".log")
            $srvOut = Join-Path $BuildDir ("server-dflash-pmin-" + $pmin + ".out")
            $sbJson = Join-Path $BuildDir ("speed-bench-pmin-" + $pmin + ".json")
            $prevGD = $env:GGML_CUDA_GRAPH_DEBUG
            $env:GGML_CUDA_GRAPH_DEBUG = "1"
            $proc = $null
            try {
                $srvArgs = @(
                    "-m", $ModelPath, "-md", $DflashPath,
                    "--host", "127.0.0.1", "--port", "$ServerPort",
                    "-ngl", "99", "-c", "8192", "--np", "1", "--temp", "0",
                    "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU",
                    "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on",
                    "--spec-type", "draft-dflash2", "--spec-draft-n-max", "8",
                    "--spec-draft-p-min", $pmin
                )
                $proc = Start-Process -FilePath $srvExe -ArgumentList $srvArgs -NoNewWindow -PassThru `
                    -RedirectStandardOutput $srvOut -RedirectStandardError $srvLog
            } finally {
                $env:GGML_CUDA_GRAPH_DEBUG = $prevGD
            }

            try {
                $healthUrl = "http://127.0.0.1:${ServerPort}/health"
                $deadline = (Get-Date).AddSeconds(180)
                $ready = $false
                while ((Get-Date) -lt $deadline) {
                    if ($proc.HasExited) {
                        throw "llama-server exited early for p_min=$pmin; check $srvLog"
                    }
                    try {
                        $resp = Invoke-WebRequest -Uri $healthUrl -UseBasicParsing -TimeoutSec 2
                        if ($resp.StatusCode -eq 200) { $ready = $true; break }
                    } catch {}
                    Start-Sleep -Seconds 1
                }
                if (-not $ready) {
                    throw "Timed out waiting for llama-server at $healthUrl"
                }

                & python $speedBenchPy `
                    --url ("http://127.0.0.1:" + $ServerPort) `
                    --bench qualitative --category coding --osl 512 --limit 4 `
                    --concurrency 1 --output $sbJson
            } finally {
                if ($proc -and -not $proc.HasExited) {
                    Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
                    $proc.WaitForExit()
                }
            }
            Write-Host "--- DFlash2 p_min=$pmin ---"
            Show-GraphDebugStats $srvLog
        }
    }
}
