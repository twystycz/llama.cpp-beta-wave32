param(
    [string]$ModelPath = "C:\Users\twist\.ollama\models\blobs\sha256-034db47f320f5afbd2ed29c09d27f0bd7707fd9a5adf9ee2ca13f5fdfb6fdb9d",
    [string]$BuildDir = "build-gfx1100",
    [int]$Repeats = 3
)

$ErrorActionPreference = "Stop"

$bench = Join-Path $BuildDir "bin\llama-bench.exe"
if (-not (Test-Path -LiteralPath $ModelPath)) {
    throw "Model not found: $ModelPath"
}
if (-not (Test-Path -LiteralPath $bench)) {
    throw "llama-bench not found: $bench"
}

$oldPath = $env:PATH
if ($env:HIP_PATH) {
    $env:PATH = (Join-Path $env:HIP_PATH "bin") + ";" + $env:PATH
}

$specEnv = @{}
foreach ($name in [Environment]::GetEnvironmentVariables("Process").Keys) {
    if ($name -like "LLAMA_ARG_SPEC_*") {
        $specEnv[$name] = [Environment]::GetEnvironmentVariable($name, "Process")
        [Environment]::SetEnvironmentVariable($name, $null, "Process")
    }
}

try {
    & $bench `
        -m $ModelPath `
        -p "512,2048" -n 0 -b 2048 -ub 2048 -r $Repeats `
        -lzm on -ctk q8_0 -ctv q8_0 -fa 1 `
        -ot per_layer_token_embd=CPU
    $benchExit = $LASTEXITCODE
} finally {
    foreach ($name in $specEnv.Keys) {
        [Environment]::SetEnvironmentVariable($name, $specEnv[$name], "Process")
    }
    $env:PATH = $oldPath
}

if ($benchExit -ne 0) {
    exit $benchExit
}
