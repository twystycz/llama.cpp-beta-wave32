#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${1:-Qwen4-35B-A3B-Heretic-SMX3_XL.gguf}"
DFLASH_PATH="${2:-}"
BUILD_DIR="${BUILD_DIR:-build-gfx1100}"
CHECK_ISA="${CHECK_ISA:-0}"
ABLATE="${ABLATE:-0}"
SKIP_PARITY="${SKIP_PARITY:-0}"
DFLASH_SWEEP="${DFLASH_SWEEP:-0}"
SERVER_PORT="${SERVER_PORT:-9931}"
C_COMPILER="${C_COMPILER:-}"
CXX_COMPILER="${CXX_COMPILER:-}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

mkdir -p "${BUILD_DIR}"

KILL_SWITCHES=(
    GGML_HIP_NO_NT
    GGML_HIP_NO_MOE_FUSE
    GGML_HIP_NO_GDN_VEC4
    GGML_HIP_NO_SPARSE_VEC
    GGML_HIP_NO_STATE_PAD
)

clear_kill_switches() {
    for v in "${KILL_SWITCHES[@]}"; do
        unset "${v}" || true
    done
}

set_all_kill_switches() {
    for v in "${KILL_SWITCHES[@]}"; do
        export "${v}=1"
    done
}

parse_isa_log() {
    local log_file="$1"
    "${PYTHON_BIN}" - "${log_file}" << 'PY'
import re, sys, pathlib

text = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
cur_fn = None
records = {}

def ensure(fn):
    return records.setdefault(fn, {"vgpr": "-", "sgpr": "-", "lds": "-", "spill": "0"})

for raw in text.splitlines():
    m_fn = re.search(r"function\s+'([^']+)'|in function\s+([^\s:]+)", raw)
    if "-Rpass-analysis=kernel-resource-usage" in raw and m_fn:
        cur_fn = m_fn.group(1) or m_fn.group(2)
        ensure(cur_fn)
    if cur_fn is None:
        continue
    rec = records[cur_fn]
    for pat, key in [
        (r"VGPRs?:\s*(\d+)", "vgpr"),
        (r"SGPRs?:\s*(\d+)", "sgpr"),
        (r"LDS(?:ByteSize)?:\s*(\d+)", "lds"),
        (r"(?:VGPRs?\s*Spill|ScratchSize(?:\s*\[[^\]]+\])?):\s*(\d+)", "spill"),
    ]:
        m = re.search(pat, raw)
        if m:
            rec[key] = m.group(1)

hot = ("mul_mat_vec_q", "mmq_few", "gated_delta_net", "flash_attn_ext", "top_k", "rms_norm", "dsv4_hc")
rows = []
for fn, rec in records.items():
    spill_val = int(rec["spill"]) if str(rec["spill"]).isdigit() else 0
    if any(h in fn for h in hot) or spill_val > 0:
        rows.append((fn[:72], rec["vgpr"], rec["sgpr"], rec["lds"], rec["spill"]))

print(f"=== Kernel Resource Usage Summary ({len(rows)} matched of {len(records)} kernels) ===")
print(f"{'Kernel':<72} {'VGPR':>6} {'SGPR':>6} {'LDS':>8} {'Spill':>7}")
print("-" * 103)
for fn, v, s, l, sp in rows:
    print(f"{fn:<72} {v:>6} {s:>6} {l:>8} {sp:>7}")
spills = [r for r in rows if str(r[4]).isdigit() and int(r[4]) > 0]
print(f"Non-zero spill kernels: {len(spills)}")
PY
}

print_graph_debug_stats() {
    local log_file="$1"
    "${PYTHON_BIN}" - "${log_file}" << 'PY'
import re, sys, pathlib
txt = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
replays = len(re.findall(r"ggml_backend_cuda_graph_compute:\s+replaying\b", txt))
captures = len(re.findall(r"ggml_backend_cuda_graph_compute:\s+capturing\b", txt))
fallbacks = len(re.findall(r"ggml_backend_cuda_graph_compute:\s+direct fallback\b", txt))
buckets = sorted(set(re.findall(r"bucket=(-?\d+)", txt)), key=lambda x: int(x))
print(f"hipGraph stats ({sys.argv[1]}): replaying={replays}, capturing={captures}, direct_fallback={fallbacks}, buckets={buckets}")
PY
}

EXTRA_CMAKE_ARGS=()
if [[ -n "${C_COMPILER}" ]]; then
    EXTRA_CMAKE_ARGS+=("-DCMAKE_C_COMPILER=${C_COMPILER}")
fi
if [[ -n "${CXX_COMPILER}" ]]; then
    EXTRA_CMAKE_ARGS+=("-DCMAKE_CXX_COMPILER=${CXX_COMPILER}")
fi
if [[ "${CHECK_ISA}" == "1" ]]; then
    EXTRA_CMAKE_ARGS+=(-DCMAKE_HIP_FLAGS="-Rpass-analysis=kernel-resource-usage -save-temps")
fi

cmake -B "${BUILD_DIR}" \
    -DGGML_HIP=ON \
    -DGPU_TARGETS=gfx1100 \
    -DAMDGPU_TARGETS=gfx1100 \
    -DGGML_HIP_GRAPHS=ON \
    -DGGML_HIP_EXPORT_METRICS=ON \
    -DCMAKE_BUILD_TYPE=Release \
    "${EXTRA_CMAKE_ARGS[@]}"

if [[ "${CHECK_ISA}" == "1" ]]; then
    ISA_LOG="${BUILD_DIR}/build-isa.log"
    cmake --build "${BUILD_DIR}" -j "$(nproc)" --target \
        test-qwen4-hip-kernels \
        llama-bench \
        llama-batched-bench \
        llama-cli \
        llama-server 2>&1 | tee "${ISA_LOG}"
    parse_isa_log "${ISA_LOG}"
else
    cmake --build "${BUILD_DIR}" -j "$(nproc)" --target \
        test-qwen4-hip-kernels \
        llama-bench \
        llama-batched-bench \
        llama-cli \
        llama-server
fi

clear_kill_switches

echo "=== 1. Numerical Verification (max_abs_err < 1e-3) ==="
"./${BUILD_DIR}/bin/test-qwen4-hip-kernels"

if [[ "${SKIP_PARITY}" != "1" ]]; then
    echo "=== 1b. Greedy (--temp 0) Token Parity Check: All ON vs All Kill-Switches ON ==="
    PARITY_PROMPT="Explain how RDNA 3 Wave32 scheduling interacts with Gated DeltaNet:"
    clear_kill_switches
    "./${BUILD_DIR}/bin/llama-cli" \
        -m "${MODEL_PATH}" -st --temp 0 --seed 42 \
        --no-display-prompt --no-perf --simple-io \
        --lazy-mode on -ot per_layer_token_embd=CPU \
        -ctk q8_0 -ctv q8_0 -fa on -n 128 -p "${PARITY_PROMPT}" \
        > "${BUILD_DIR}/parity-all-on.txt"
    set_all_kill_switches
    "./${BUILD_DIR}/bin/llama-cli" \
        -m "${MODEL_PATH}" -st --temp 0 --seed 42 \
        --no-display-prompt --no-perf --simple-io \
        --lazy-mode on -ot per_layer_token_embd=CPU \
        -ctk q8_0 -ctv q8_0 -fa on -n 128 -p "${PARITY_PROMPT}" \
        > "${BUILD_DIR}/parity-all-off.txt"
    clear_kill_switches

    if cmp -s "${BUILD_DIR}/parity-all-on.txt" "${BUILD_DIR}/parity-all-off.txt"; then
        echo "[PASS] Greedy token parity exact match (128 tokens)"
    else
        echo "[FAIL] Greedy token parity mismatch; inspect ${BUILD_DIR}/parity-all-on.txt vs parity-all-off.txt"
        diff -u "${BUILD_DIR}/parity-all-on.txt" "${BUILD_DIR}/parity-all-off.txt" | head -n 40 || true
        exit 1
    fi
fi

echo "=== 2. Core Prefill + Raw Decode (pp512, pp2048, tg256) ==="
"./${BUILD_DIR}/bin/llama-bench" \
    -m "${MODEL_PATH}" \
    -p 512,2048 -n 256 -b 2048 -ub 2048 \
    -lzm on -ctk q8_0 -ctv q8_0 -fa 1 \
    -ot per_layer_token_embd=CPU

echo "=== 3. Verify hipGraph Capture & Built-In MTP (n=2) Decode ==="
MTP_LOG="${BUILD_DIR}/mtp-graph-debug.log"
GGML_CUDA_GRAPH_DEBUG=1 "./${BUILD_DIR}/bin/llama-cli" \
    -m "${MODEL_PATH}" -st \
    --lazy-mode on -ot per_layer_token_embd=CPU \
    -ctk q8_0 -ctv q8_0 -fa on \
    -ctkd f16 -ctvd f16 --ctx-checkpoints 0 \
    --spec-type draft-mtp --spec-draft-n-max 2 \
    -p "Explain RDNA 3 Wave32 scheduling:" -n 256 2> "${MTP_LOG}"
print_graph_debug_stats "${MTP_LOG}"

if [[ "${ABLATE}" == "1" ]]; then
    echo "=== 3b. Single-Feature Ablation Sweep (llama-bench CSV) ==="
    ABLATE_MODES=(all_on GGML_HIP_NO_NT GGML_HIP_NO_MOE_FUSE GGML_HIP_NO_GDN_VEC4 GGML_HIP_NO_SPARSE_VEC GGML_HIP_NO_STATE_PAD all_off)
    for mode in "${ABLATE_MODES[@]}"; do
        clear_kill_switches
        if [[ "${mode}" == "all_off" ]]; then
            set_all_kill_switches
        elif [[ "${mode}" != "all_on" ]]; then
            export "${mode}=1"
        fi
        "./${BUILD_DIR}/bin/llama-bench" \
            -m "${MODEL_PATH}" -p 512,2048 -n 256 -b 2048 -ub 2048 \
            -lzm on -ctk q8_0 -ctv q8_0 -fa 1 \
            -ot per_layer_token_embd=CPU -o csv \
            > "${BUILD_DIR}/ablate-${mode}.csv"
    done
    clear_kill_switches
    "${PYTHON_BIN}" - "${BUILD_DIR}" "${ABLATE_MODES[@]}" << 'PY'
import csv, pathlib, sys
bdir = pathlib.Path(sys.argv[1])
modes = sys.argv[2:]
results = {}
for m in modes:
    pp512 = pp2048 = tg256 = None
    with (bdir / f"ablate-{m}.csv").open(newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            np, ng, ts = int(row["n_prompt"]), int(row["n_gen"]), float(row["avg_ts"])
            if np == 512 and ng == 0: pp512 = ts
            elif np == 2048 and ng == 0: pp2048 = ts
            elif np == 0 and ng == 256: tg256 = ts
    results[m] = (pp512, pp2048, tg256)
base_tg = results["all_on"][2] or 0.0
print(f"{'Mode':<24} {'pp512 (t/s)':>12} {'pp2048 (t/s)':>13} {'tg256 (t/s)':>12} {'Delta tg256':>13}")
print("-" * 78)
for m in modes:
    p5, p2, tg = results[m]
    delta = (tg - base_tg) if (tg is not None and base_tg) else 0.0
    print(f"{m:<24} {p5 or 0.0:>12.2f} {p2 or 0.0:>13.2f} {tg or 0.0:>12.2f} {delta:>+13.2f}")
PY
fi

echo "=== 4. Multi-Stream Throughput (-np 8) ==="
"./${BUILD_DIR}/bin/llama-batched-bench" \
    -m "${MODEL_PATH}" -c 16384 -b 2048 -ub 512 \
    -npp 512 -ntg 128 -npl 8 \
    -lzm on -ctk q8_0 -ctv q8_0 -fa on \
    -ot per_layer_token_embd=CPU

echo "=== 5. High-Context VRAM Ceiling Checks ==="
echo "256K q8_0 (-d 262144 -ub 512):"
"./${BUILD_DIR}/bin/llama-bench" -m "${MODEL_PATH}" -p 512 -n 128 -d 262144 -ub 512 -lzm on -ctk q8_0 -ctv q8_0 -fa 1 -ot per_layer_token_embd=CPU

echo "512K q8_0 (-d 524288 -ub 512):"
"./${BUILD_DIR}/bin/llama-bench" -m "${MODEL_PATH}" -p 512 -n 128 -d 524288 -ub 512 -lzm on -ctk q8_0 -ctv q8_0 -fa 1 -ot per_layer_token_embd=CPU

echo "1M q4_0 (-d 1048576 -ub 256):"
"./${BUILD_DIR}/bin/llama-bench" -m "${MODEL_PATH}" -p 512 -n 128 -d 1048576 -ub 256 -lzm on -ctk q4_0 -ctv q4_0 -fa 1 -ot per_layer_token_embd=CPU

if [[ -n "${DFLASH_PATH}" ]]; then
    echo "=== 6. DFlash2 Block Verification ==="
    "./${BUILD_DIR}/bin/llama-cli" \
        -m "${MODEL_PATH}" -md "${DFLASH_PATH}" -st \
        --spec-type draft-dflash2 --spec-draft-n-max 8 \
        --lazy-mode on -ot per_layer_token_embd=CPU \
        -ctk q8_0 -ctv q8_0 -fa on \
        -p "Summarize the architecture of gated delta networks:" -n 256

    if [[ "${ABLATE}" == "1" || "${DFLASH_SWEEP}" == "1" ]]; then
        echo "=== 6b. DFlash2 Server + speed-bench --spec-draft-p-min Sweep ==="
        for pmin in 0.0 0.2 0.4; do
            SRV_LOG="${BUILD_DIR}/server-dflash-pmin-${pmin}.log"
            SB_JSON="${BUILD_DIR}/speed-bench-pmin-${pmin}.json"
            GGML_CUDA_GRAPH_DEBUG=1 "./${BUILD_DIR}/bin/llama-server" \
                -m "${MODEL_PATH}" -md "${DFLASH_PATH}" \
                --host 127.0.0.1 --port "${SERVER_PORT}" \
                -ngl 99 -c 8192 --np 1 --temp 0 \
                --lazy-mode on -ot per_layer_token_embd=CPU \
                -ctk q8_0 -ctv q8_0 -fa on \
                --spec-type draft-dflash2 --spec-draft-n-max 8 \
                --spec-draft-p-min "${pmin}" \
                > /dev/null 2> "${SRV_LOG}" &
            SRV_PID=$!
            cleanup_srv() {
                if kill -0 "${SRV_PID}" 2>/dev/null; then
                    kill "${SRV_PID}" 2>/dev/null || true
                    wait "${SRV_PID}" 2>/dev/null || true
                fi
            }
            trap cleanup_srv EXIT

            "${PYTHON_BIN}" - "http://127.0.0.1:${SERVER_PORT}/health" << 'PY'
import sys, time, urllib.request
url = sys.argv[1]
deadline = time.time() + 180.0
while time.time() < deadline:
    try:
        with urllib.request.urlopen(url, timeout=2.0) as r:
            if r.status == 200:
                sys.exit(0)
    except Exception:
        pass
    time.sleep(1.0)
print(f"Timed out waiting for {url}", file=sys.stderr)
sys.exit(1)
PY
            "${PYTHON_BIN}" tools/server/bench/speed-bench/speed_bench.py \
                --url "http://127.0.0.1:${SERVER_PORT}" \
                --bench qualitative --category coding --osl 512 --limit 4 \
                --concurrency 1 --output "${SB_JSON}"
            cleanup_srv
            trap - EXIT

            echo "--- DFlash2 p_min=${pmin} ---"
            print_graph_debug_stats "${SRV_LOG}"
        done
    fi
fi
