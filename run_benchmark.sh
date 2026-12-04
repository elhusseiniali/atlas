#!/usr/bin/env bash
# Run every benchmark variant in sequence, detached from the terminal.
#
# Usage (from anywhere):
#   ./run_benchmark.sh      # starts in the background and returns at once
#   tail -f benchmark-results/suite-<timestamp>.log
#
# Stop: kill <suite PID> (printed at start and at the top of the log). The
# running variant stops its Atlas workers cleanly (allow a minute) and no
# further variants start. Do not use kill -9: it skips that cleanup and can
# leave vLLM holding the GPUs.
#
# Environment (optional):
#   VARIANTS          space-separated list and order of variants
#                     (default: baseline mtp mtp_async_prefix chunk_sweep
#                     fp8_kv); also available: mtp_flashinfer
#                     baseline_flashinfer
#   CHUNK_SWEEP_BASE  mtp or mtp_async_prefix (default: mtp)
#   GPU_PAIRS         GPU groups, one worker each (default: 0-1,2-3,4-5,
#                     leaving GPUs 6-7 and port 8003 to another user)
#   CHUNK_SIZES       chunk_sweep sizes, one per worker
#                     (default: 2048,8192,16384)
#
# Every variant in a suite uses the same GPU_PAIRS, so they compare like
# for like; do not compare runs made with different pairs.
#
# Each variant other than baseline compares its greedy outputs with the
# latest finished baseline run (fp8_kv: the latest finished mtp run), if
# one exists. A failed variant is logged and the suite moves on: variants are
# independent, and one unsupported setting (for example async scheduling
# with MTP) should not cancel the rest. Per-variant details stay in each
# run's events.log and worker-N/server.log.
set -uo pipefail

cd "$(dirname "$(readlink -f "$0")")"
RESULTS_DIR="${RESULTS_DIR:-benchmark-results}"
# Overridable so the suite logic can be tested without GPUs.
BENCHMARK_CMD="${BENCHMARK_CMD:-uv run python benchmark/benchmark.py}"
VARIANTS="${VARIANTS:-baseline mtp mtp_async_prefix chunk_sweep fp8_kv}"
CHUNK_SWEEP_BASE="${CHUNK_SWEEP_BASE:-mtp}"
GPU_PAIRS="${GPU_PAIRS:-0-1,2-3,4-5}"
CHUNK_SIZES="${CHUNK_SIZES:-2048,8192,16384}"

if [[ "${1:-}" != "--foreground" ]]; then
    mkdir -p "$RESULTS_DIR"
    log="$RESULTS_DIR/suite-$(date -u +%Y%m%dT%H%M%SZ).log"
    nohup "$0" --foreground >"$log" 2>&1 </dev/null &
    echo "Started the benchmark suite in the background (PID $!)."
    echo "Follow it:  tail -f $log"
    echo "Stop it:    kill $!"
    exit 0
fi

say() { echo "$(date '+%Y-%m-%d %H:%M:%S') | SUITE    | $*"; }

# Run directories are named <timestamp>-<variant>-tp<N>-<id>; "-mtp-tp"
# cannot match mtp_async_prefix runs.
newest_run() {  # newest run directory of a variant, finished or not
    ls -td "$RESULTS_DIR"/*-"$1"-tp[0-9]*-* 2>/dev/null | head -n 1
}

same_pairs() {  # did the run in $1 use GPU_PAIRS?
    uv run python -I -c '
import json, sys
recorded = json.load(open(sys.argv[1])).get("gpu_pairs")
wanted = [[int(g) for g in p.split("-")] for p in sys.argv[2].split(",")]
sys.exit(recorded != wanted)
' "$1/metadata.json" "$GPU_PAIRS" 2>/dev/null
}

finished_run() {  # newest finished run of a variant with the same pairs
    local dir
    for dir in $(ls -td "$RESULTS_DIR"/*-"$1"-tp[0-9]*-* 2>/dev/null); do
        # Runs that never reached the output check, or used another GPU
        # layout, are not valid references.
        if [[ -f "$dir/outputs.jsonl" ]] && same_pairs "$dir"; then
            echo "$dir"
            return
        fi
    done
}

child=""
stopping=0
on_stop() {
    stopping=1
    say "Stop requested: stopping the current variant and its workers" \
        "(this can take a minute); no further variants will start."
    if [[ -n "$child" ]]; then
        kill -TERM "$child" 2>/dev/null
    fi
}
trap on_stop TERM INT

say "Suite PID $$ (stop with: kill $$)"
say "Variants: $VARIANTS; GPU pairs: $GPU_PAIRS; chunk sweep base:" \
    "$CHUNK_SWEEP_BASE; chunk sizes: $CHUNK_SIZES"
summary=()
failed=0
for variant in $VARIANTS; do
    if ((stopping)); then
        summary+=("$variant: not started (suite stopped)")
        continue
    fi
    args=(--variant "$variant" --gpu-pairs "$GPU_PAIRS")
    if [[ "$variant" == chunk_sweep ]]; then
        args+=(--chunk-sweep-base "$CHUNK_SWEEP_BASE")
        args+=(--chunk-sizes "$CHUNK_SIZES")
    fi
    if [[ "$variant" != baseline ]]; then
        reference_variant=baseline
        [[ "$variant" == fp8_kv ]] && reference_variant=mtp
        reference="$(finished_run "$reference_variant")"
        if [[ -n "$reference" ]]; then
            args+=(--compare-outputs-with "$reference")
        else
            say "No finished $reference_variant run found; $variant runs" \
                "without the cross-run output comparison."
        fi
    fi
    say "===== Starting $variant: $BENCHMARK_CMD ${args[*]} ====="
    # Run in the background and wait, so a stop request is handled while
    # the variant runs instead of after it finishes.
    $BENCHMARK_CMD "${args[@]}" &
    child=$!
    while true; do
        wait "$child"
        status=$?
        # wait also returns when a trap fires; keep waiting for cleanup.
        kill -0 "$child" 2>/dev/null || break
    done
    child=""
    run_dir="$(newest_run "$variant")"
    if ((status == 0)); then
        say "Finished $variant: $run_dir"
        summary+=("$variant: ok ($run_dir)")
    else
        failed=1
        if [[ -n "$run_dir" ]]; then
            say "$variant exited with status $status; see $run_dir/events.log"
        else
            say "$variant exited with status $status before creating a" \
                "run directory; see its output above."
        fi
        summary+=("$variant: FAILED, status $status (${run_dir:-no run dir})")
    fi
done

say "===== Suite finished ====="
for line in "${summary[@]}"; do
    say "$line"
done
exit "$failed"
