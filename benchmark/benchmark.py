"""Benchmark Atlas-launched vLLM workers for one serving variant per run.

Atlas launches independent Qwen3.8-27B workers, one per NVLink GPU pair
(tensor parallelism 2, context 262,144), and this script measures
synthetic prompt processing and generation across prompt lengths and
concurrency levels. It writes raw records only; analysis and plots live
in ``benchmark.ipynb``.

The pairs are chosen with ``--gpu-pairs`` (default ``0-1,2-3,4-5``:
three workers on ports 8000-8002). GPUs 6-7 and port 8003 are left out by
default because another user's server holds them; pass
``--gpu-pairs 0-1,2-3,4-5,6-7`` once they are free. Worker N listens on
port ``8000 + N - 1``. Only compare runs that used the same pairs: the
number of busy pairs changes shared CPU, RAM and PCIe load.

Usage
-----
Run from the repository root, with the selected GPUs and ports free::

    uv run python benchmark/benchmark.py --variant baseline
    uv run python benchmark/benchmark.py --variant mtp \\
        --compare-outputs-with benchmark-results/<baseline run id>
    uv run python benchmark/benchmark.py --variant mtp_async_prefix \\
        --compare-outputs-with benchmark-results/<baseline run id>
    uv run python benchmark/benchmark.py --variant chunk_sweep \\
        --chunk-sweep-base mtp_async_prefix \\
        --compare-outputs-with benchmark-results/<baseline run id>
    uv run python benchmark/benchmark.py --variant fp8_kv \\
        --compare-outputs-with benchmark-results/<mtp run id>
    uv run python benchmark/benchmark.py --variant mtp_flashinfer \\
        --compare-outputs-with benchmark-results/<baseline run id>
    uv run python benchmark/benchmark.py --variant baseline_flashinfer \\
        --compare-outputs-with benchmark-results/<baseline run id>

Variants
--------
``baseline``
    No speculative decoding, 2,048-token chunks (vLLM 0.31's default on
    46 GB A40s), async scheduling and prefix caching off, default KV dtype.
``mtp``
    Baseline plus MTP speculative decoding with 3 draft tokens.
``mtp_async_prefix``
    ``mtp`` plus async scheduling and prefix caching.
``chunk_sweep``
    ``--chunk-sweep-base`` with one ``--chunk-sizes`` value per worker
    (default 2,048 / 8,192 / 16,384, matching the three default pairs);
    every worker runs the same cases (concurrency 1, 2).
``fp8_kv``
    ``mtp`` plus FP8 KV cache. Changes model outputs: serving comparison
    only, never for generating training data. vLLM's FLASH_ATTN backend
    cannot use an FP8 KV cache on Ampere, so this variant also switches
    vLLM to FLASHINFER.
``mtp_flashinfer``
    ``mtp`` with the FLASHINFER attention backend and the default KV
    dtype. Separates the backend's effect from FP8's in ``fp8_kv``.
``baseline_flashinfer``
    ``baseline`` with the FLASHINFER attention backend: whether the
    backend alone, without MTP, speeds up generation.

All other variants leave the attention backend to vLLM: FLASH_ATTN on
A40s, or FLASHINFER when the KV cache is FP8.

Progress
--------
The run is split into numbered phases, each announced in the log. tqdm
bars show startup (elapsed seconds per worker against the startup timeout,
not model-loading percent), warm-ups, measured trials and requests, and
the output check. A heartbeat summarising in-flight work is logged every
``HEARTBEAT_S`` seconds. Log lines go to the terminal and to the run's
``events.log``; Atlas's own lifecycle log stays in ``atlas.log``. When
stderr is not a terminal (for example under ``run_benchmark.sh``, which
uses ``nohup``), the bars are disabled so the log is not flooded with
redraws, and log lines carry overall trial and request counts instead.

Output layout
-------------
``benchmark-results/<run id>/``

- ``metadata.json``: settings, versions, hardware/toolchain snapshot,
  readiness probes, KV-cache capacity lines, case order.
- ``events.log``: this script's log.
- ``worker-N/config.py``, ``worker-N/server.log``: the one-worker Atlas
  config used to launch worker N and that launcher's full output.
- ``warmups.jsonl``: warm-up requests (not measured).
- ``requests.jsonl``: one record per measured request, appended as each
  finishes, so an interrupted run keeps everything completed so far.
- ``trials.jsonl``: one record per finished trial (one case on one worker).
- ``gpu.jsonl``: ``nvidia-smi`` samples of each active trial's GPU pair.
- ``<trial id>-before.prom`` / ``-after.prom``: raw ``/metrics`` snapshots.
- ``outputs.jsonl``, ``outputs-within-run.csv``,
  ``outputs-vs-reference.csv``: greedy output-check token IDs and their
  comparisons.

Gotchas
-------
- A launched process is not a ready model. Readiness requires
  ``/v1/models`` to list the model *and* a real completion to succeed.
- Every setting a variant changes is pinned explicitly, so edits to
  ``config.py`` (for example enabling prefix caching) cannot leak into a
  run. Only the model, dtype, quantization, memory utilization and API
  settings are inherited from its first worker.
- Each request carries a unique ``cache_salt``, so prefix caching gives no
  hits here; ``mtp_async_prefix`` measures its overhead, not its benefit.
- Generation rates count token IDs, not streamed chunks: with MTP a chunk
  carries several tokens, and counting chunks would understate speed.
- ``/metrics`` deltas include all traffic on a server. Workers are
  dedicated to this run; do not send them other requests meanwhile.
- Workers share CPU, RAM and PCIe, so results describe one GPU pair while
  the others are busy, not an isolated pair.
- Runs on different vLLM versions are not directly comparable; the
  version is recorded in ``metadata.json``.
- Greedy outputs can diverge after a near-tie even with identical
  settings; judge cross-run divergence against the within-run noise floor.

Failure handling
----------------
An occupied port aborts before anything is launched; the script never
replaces another server. On any failure, Ctrl-C, or ``kill <pid>``
(SIGTERM), completed records stay on disk and the script sends SIGTERM to
the Atlas launchers it started, which shut down their own vLLM workers.
SIGINT and SIGTERM are both handled explicitly, because background jobs
start with SIGINT ignored and Python's default SIGTERM skips cleanup.
Further stop signals are ignored once cleanup begins, so it cannot be
aborted half-way. Launchers run in their own session, so Ctrl-C reaches
only this script. A launcher that has not exited within
``STOP_TIMEOUT_S`` is reported, never killed. GPU processes owned by
anyone else are never touched, and the GPU preflight limit is never
lowered.
"""

import argparse
import asyncio
import copy
import csv
import importlib.metadata
import json
import os
import platform
import random
import signal
import socket
import subprocess
import sys
import time
import uuid
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import IO

import httpx
import numpy as np
from prometheus_client.parser import text_string_to_metric_families
from tqdm import tqdm
from transformers import AutoTokenizer

from atlas.cli import load_config
from atlas.log import configure_logging, logger
from atlas.schema import GPUConfig, WorkerConfig

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "benchmark-results"

# GPUs 6-7 and port 8003 are excluded by default: another user's server
# holds them, and sharing GPU 6 would skew that worker's results.
DEFAULT_GPU_PAIRS = "0-1,2-3,4-5"
FIRST_PORT = 8000
API_KEY = os.environ.get("ATLAS_BENCHMARK_API_KEY", "")
HEADERS = {"Authorization": f"Bearer {API_KEY}"} if API_KEY else {}
CONTEXT_LIMIT = 262_144
PROMPT_LENGTHS = [65536, 131072, CONTEXT_LIMIT - 512]
OUTPUT_LENGTHS = [512]
CONCURRENCIES = [1, 2, 4]
REPEATS = 1
REQUESTS_PER_TRIAL = 4  # Total per setting, not per slot.
WARMUP_REQUESTS = 2
REQUEST_TIMEOUT_S = 1800
STARTUP_TIMEOUT_S = 3600
STOP_TIMEOUT_S = 60
GPU_SAMPLE_INTERVAL_S = 1.0
HEARTBEAT_S = 30
SEED = 42
OUTPUT_CHECK_PROMPTS = 8
OUTPUT_CHECK_TOKENS = 256
TOTAL_PHASES = 8

PROMPT_POOL_TEXT = (
    "The system reads a document and records results. "
    "A benchmark measures latency, throughput, memory and concurrency. "
    "def calculate(value): return value * 7 + 13\n"
    "for index in range(100): print(index)\n"
    "Users send different questions, reports, numbers and source code. "
)
LOREM = (
    "Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do "
    "eiusmod tempor incididunt ut labore et dolore magna aliqua. Ut enim "
    "ad minim veniam, quis nostrud exercitation ullamco laboris nisi ut "
    "aliquip ex ea commodo consequat. Duis aute irure dolor in "
    "reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla "
    "pariatur. Excepteur sint occaecat cupidatat non proident, sunt in "
    "culpa qui officia deserunt mollit anim id est laborum."
)
KV_REPORT_MARKERS = ("kv cache memory", "kv cache size", "maximum concurrency")
SPEC_COUNTERS = (
    "vllm:spec_decode_num_drafts",
    "vllm:spec_decode_num_draft_tokens",
    "vllm:spec_decode_num_accepted_tokens",
)
HISTOGRAMS = (
    "vllm:request_prefill_time_seconds",
    "vllm:request_decode_time_seconds",
    "vllm:request_queue_time_seconds",
)

log = logger.bind(worker="benchmark")


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge settings, with ``override`` taking precedence.

    Parameters
    ----------
    base : dict
        Settings to start from; not modified.
    override : dict
        Settings to apply. Nested dictionaries merge key by key; any other
        value, including None, replaces the base value.

    Returns
    -------
    dict
        New merged dictionary sharing no nested objects with either input.
    """
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


# Every setting a variant may change is pinned here, so runs differ only
# as intended rather than through settings inherited from config.py.
# 2048 batched tokens is vLLM 0.31's default on these 46 GB A40s.
BASE_SETTINGS = {
    "scheduler": {
        "max_num_seqs": 6,
        "max_num_batched_tokens": 2048,
        "async_scheduling": False,
    },
    "cache": {"enable_prefix_caching": False, "cache_dtype": "auto"},
    "speculative": None,
    "attention_backend": None,
}
MTP = {"speculative": {"method": "mtp", "num_speculative_tokens": 3}}
FLASHINFER = {"attention_backend": "FLASHINFER"}
MTP_ASYNC_PREFIX = deep_merge(
    MTP,
    {
        "scheduler": {"async_scheduling": True},
        "cache": {"enable_prefix_caching": True},
    },
)
CHUNK_SWEEP_BASES = {"mtp": MTP, "mtp_async_prefix": MTP_ASYNC_PREFIX}
# One value per worker: vLLM 0.31's A40 default, the value most Qwen3.8
# recipes use, and an upper bound (32000 hung an Ampere card in one recipe).
DEFAULT_CHUNK_SIZES = "2048,8192,16384"


def build_variants(
    chunk_sweep_base: str, chunk_sizes: list[int]
) -> dict[str, dict]:
    """Return every variant definition.

    Parameters
    ----------
    chunk_sweep_base : str
        Key of `CHUNK_SWEEP_BASES` that the chunk sweep builds on.
    chunk_sizes : list[int]
        ``max_num_batched_tokens`` per worker for the chunk sweep; needs
        one value per worker when that variant runs.

    Returns
    -------
    dict[str, dict]
        Variant name to definition. ``settings`` applies to all workers;
        optional ``per_worker`` is one ``(label, overrides)`` pair per
        worker; ``dispatch`` is ``"queue"`` (shared case queue, the
        default) or ``"per_worker"`` (every worker runs every case);
        ``concurrencies`` optionally narrows the matrix; and
        ``changes_outputs`` marks lossy variants.
    """
    return {
        "baseline": {"settings": {}},
        "mtp": {"settings": MTP},
        "mtp_async_prefix": {"settings": MTP_ASYNC_PREFIX},
        "chunk_sweep": {
            "settings": CHUNK_SWEEP_BASES[chunk_sweep_base],
            "chunk_sweep_base": chunk_sweep_base,
            "dispatch": "per_worker",
            "concurrencies": [1, 2],
            "per_worker": [
                (
                    f"batched={tokens}",
                    {"scheduler": {"max_num_batched_tokens": tokens}},
                )
                for tokens in chunk_sizes
            ],
        },
        "fp8_kv": {
            "settings": deep_merge(MTP, {"cache": {"cache_dtype": "fp8"}}),
            "changes_outputs": True,
        },
        "mtp_flashinfer": {"settings": deep_merge(MTP, FLASHINFER)},
        "baseline_flashinfer": {"settings": FLASHINFER},
    }


@dataclass
class BenchWorker:
    """One Atlas-launched (or existing) vLLM server under test.

    Parameters
    ----------
    worker_id : str
        Identifier such as ``"worker-1"``, used in logs and records.
    label : str
        Variant label; differs per worker only in per-worker variants.
    gpu_devices : list[int]
        Physical GPU indices assigned to the worker.
    config : atlas.schema.WorkerConfig
        Validated configuration the worker is launched with.
    run_dir : pathlib.Path
        This worker's directory inside the run directory.
    process : subprocess.Popen, optional
        Owned Atlas launcher, set once launched; None in existing mode.
    log_handle : typing.IO, optional
        Open handle for ``server.log`` while the launcher runs.
    startup_started : float
        ``time.perf_counter()`` value when startup began.
    """

    worker_id: str
    label: str
    gpu_devices: list[int]
    config: WorkerConfig
    run_dir: Path
    process: subprocess.Popen | None = None
    log_handle: IO | None = None
    startup_started: float = 0.0

    @property
    def base_url(self) -> str:
        """str: Loopback URL of the worker's OpenAI-compatible server."""
        return f"http://127.0.0.1:{self.config.port}"

    @property
    def config_path(self) -> Path:
        """pathlib.Path: One-worker Atlas config used to launch it."""
        return self.run_dir / "config.py"

    @property
    def log_path(self) -> Path:
        """pathlib.Path: Full launcher and vLLM output."""
        return self.run_dir / "server.log"

    @property
    def log(self) -> object:
        """loguru.Logger: Logger bound to this worker's identifier."""
        return logger.bind(worker=self.worker_id)


class PromptBuilder:
    """Build exact-length, chat-framed synthetic prompts as token IDs.

    Loads only the tokenizer, not a second model (this may download
    tokenizer files). Prompts are framed with the model's chat template
    and ``enable_thinking=False`` and submitted as token IDs to
    ``/v1/completions``, so the server cannot add another template.

    Parameters
    ----------
    model : str
        Hugging Face model ID or local path whose tokenizer to load.
    """

    def __init__(self, model: str) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        marker = "ATLAS_BENCHMARK_BODY_37a02"
        prefix, suffix = self.frame(marker).split(marker)
        self.prefix_ids = self.encode(prefix)
        self.suffix_ids = self.encode(suffix)
        self.template_ending = suffix
        self.pool = np.array(self.encode(PROMPT_POOL_TEXT), dtype=np.int64)

    @property
    def framing_tokens(self) -> int:
        """int: Tokens the chat framing adds around a prompt body."""
        return len(self.prefix_ids) + len(self.suffix_ids)

    def frame(self, content: str) -> str:
        """Wrap text as a single user turn awaiting a non-thinking reply.

        Parameters
        ----------
        content : str
            User message text.

        Returns
        -------
        str
            Chat-template rendering ending with the generation prompt.
        """
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def encode(self, text: str) -> list[int]:
        """Tokenize text without adding special tokens.

        Parameters
        ----------
        text : str
            Text to tokenize.

        Returns
        -------
        list[int]
            Token IDs.
        """
        return self.tokenizer.encode(text, add_special_tokens=False)

    def exact(self, length: int, seed: int) -> list[int]:
        """Construct a chat-framed prompt of exactly ``length`` tokens.

        Parameters
        ----------
        length : int
            Total prompt tokens, including framing.
        seed : int
            Seed for repeatable sampling of body token IDs.

        Returns
        -------
        list[int]
            Prompt token IDs.

        Raises
        ------
        ValueError
            If ``length`` cannot hold the framing and at least one token.
        """
        body_length = length - self.framing_tokens
        if body_length < 1:
            raise ValueError(
                "Prompt length is shorter than the template overhead."
            )
        rng = np.random.default_rng(seed)
        body = rng.choice(self.pool, size=body_length).tolist()
        return self.prefix_ids + body + self.suffix_ids


@dataclass
class Run:
    """State shared by every phase of one benchmark run.

    Parameters
    ----------
    run_id : str
        Unique run identifier, also the run directory name.
    run_dir : pathlib.Path
        Directory receiving every artifact of this run.
    variant : str
        Variant name.
    dispatch : str
        ``"queue"`` or ``"per_worker"``; see `build_variants`.
    concurrencies : list[int]
        Concurrency levels in this run's matrix.
    server_mode : str
        ``"launch"`` (start owned workers) or ``"existing"``.
    model : str
        Served model name clients request.
    workers : list[BenchWorker]
        Workers under test.
    metadata : dict
        Contents of ``metadata.json``, rewritten as phases complete.
    prompts : PromptBuilder, optional
        Prompt builder, set once the tokenizer is loaded.
    request_bar : tqdm.tqdm, optional
        Measured-request progress bar while the matrix runs.
    active : dict
        In-flight trial state by trial ID, read by the heartbeat.
    total_trials, trials_done, total_requests, requests_done : int
        Matrix progress counters, logged so progress stays visible when
        the bars are disabled (output redirected to a file).
    """

    run_id: str
    run_dir: Path
    variant: str
    dispatch: str
    concurrencies: list[int]
    server_mode: str
    model: str
    workers: list[BenchWorker]
    metadata: dict
    prompts: PromptBuilder | None = None
    request_bar: tqdm | None = None
    active: dict = field(default_factory=dict)
    total_trials: int = 0
    trials_done: int = 0
    total_requests: int = 0
    requests_done: int = 0

    def save_metadata(self, reason: str) -> None:
        """Rewrite ``metadata.json`` and log the write.

        Parameters
        ----------
        reason : str
            What changed, for the log message.

        Returns
        -------
        None
            Overwrites ``metadata.json`` as a side effect.
        """
        path = self.run_dir / "metadata.json"
        path.write_text(json.dumps(self.metadata, indent=2))
        log.debug(f"Saved {reason} to {path}")

    def append_jsonl(self, name: str, row: dict) -> None:
        """Append one JSON record to a run file.

        Parameters
        ----------
        name : str
            File name inside the run directory.
        row : dict
            JSON-serializable record.

        Returns
        -------
        None
            Appends a line as a side effect.
        """
        with (self.run_dir / name).open("a") as handle:
            handle.write(json.dumps(row) + "\n")


def phase(number: int, title: str) -> None:
    """Announce the start of a numbered phase.

    Parameters
    ----------
    number : int
        One-based phase number.
    title : str
        What the phase does.

    Returns
    -------
    None
        Logs the announcement.
    """
    log.info(f"===== Phase {number}/{TOTAL_PHASES}: {title} =====")


def tqdm_console(message: str) -> None:
    """Print a log line above active tqdm bars instead of through them.

    Parameters
    ----------
    message : str
        Formatted log line, including its trailing newline.

    Returns
    -------
    None
        Writes to stderr as a side effect.
    """
    tqdm.write(message, end="", file=sys.stderr)


def progress_bar(**kwargs: object) -> tqdm:
    """Create a progress bar that disables itself when not on a terminal.

    Under ``nohup`` or any redirect to a file, each bar redraw would add
    a line to the log; the log lines carry the same progress instead.

    Parameters
    ----------
    **kwargs : object
        Arguments passed to `tqdm.tqdm`.

    Returns
    -------
    tqdm.tqdm
        Bar writing to stderr, disabled when stderr is not a TTY.
    """
    return tqdm(file=sys.stderr, disable=not sys.stderr.isatty(), **kwargs)


def command_snapshot(args: list[str]) -> str:
    """Capture a read-only command's output, including failures.

    Parameters
    ----------
    args : list[str]
        Program and arguments; no shell is used.

    Returns
    -------
    str
        Combined stdout and stderr, or an error description.
    """
    try:
        result = subprocess.run(
            args, capture_output=True, text=True, timeout=15, check=False
        )
        return result.stdout + result.stderr
    except (OSError, subprocess.TimeoutExpired) as exc:
        return str(exc)


# --------------------------------------------------------------------------
# Phase 1: configuration
# --------------------------------------------------------------------------


def parse_gpu_pairs(text: str) -> list[list[int]]:
    """Parse a GPU layout such as ``"0-1,2-3,4-5"``.

    Parameters
    ----------
    text : str
        Comma-separated groups of ``-``-separated physical GPU indices;
        each group becomes one tensor-parallel worker.

    Returns
    -------
    list[list[int]]
        GPU indices per worker, in order.

    Raises
    ------
    argparse.ArgumentTypeError
        If the text is malformed, a GPU repeats, or groups differ in
        size (runs must use one tensor-parallel size throughout).
    """
    try:
        pairs = [
            [int(gpu) for gpu in group.split("-")] for group in text.split(",")
        ]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected groups like 0-1,2-3; got {text!r}"
        ) from exc
    gpus = [gpu for pair in pairs for gpu in pair]
    if len(set(gpus)) != len(gpus) or min(gpus) < 0:
        raise argparse.ArgumentTypeError(f"invalid or repeated GPU: {text!r}")
    if len({len(pair) for pair in pairs}) != 1:
        raise argparse.ArgumentTypeError(
            f"all groups need the same number of GPUs: {text!r}"
        )
    return pairs


def parse_chunk_sizes(text: str) -> list[int]:
    """Parse comma-separated positive chunk sizes such as ``"2048,8192"``.

    Parameters
    ----------
    text : str
        Comma-separated ``max_num_batched_tokens`` values.

    Returns
    -------
    list[int]
        Chunk sizes, in worker order.

    Raises
    ------
    argparse.ArgumentTypeError
        If a value is not a positive integer.
    """
    try:
        sizes = [int(size) for size in text.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected integers like 2048,8192; got {text!r}"
        ) from exc
    if min(sizes) <= 0:
        raise argparse.ArgumentTypeError(f"sizes must be positive: {text!r}")
    return sizes


def build_workers(
    variant_name: str,
    variant: dict,
    run_dir: Path,
    gpu_pairs: list[list[int]],
) -> list[BenchWorker]:
    """Build one validated worker configuration per GPU pair.

    Parameters
    ----------
    variant_name : str
        Variant name, used as the label unless the variant sets
        per-worker labels.
    variant : dict
        Variant definition from `build_variants`.
    run_dir : pathlib.Path
        Run directory; each worker gets a subdirectory.
    gpu_pairs : list[list[int]]
        GPU indices per worker; worker N listens on ``FIRST_PORT + N - 1``.

    Returns
    -------
    list[BenchWorker]
        Workers in ``gpu_pairs`` order, with config files written.

    Raises
    ------
    ValueError
        If per-worker entries do not match the number of workers, or GPU
        or port assignments overlap.
    pydantic.ValidationError
        If a merged configuration is invalid.
    """
    per_worker = variant.get(
        "per_worker", [(variant_name, {})] * len(gpu_pairs)
    )
    if len(per_worker) != len(gpu_pairs):
        raise ValueError(
            f"{variant_name} needs one per-worker entry per GPU pair "
            f"({len(per_worker)} entries, {len(gpu_pairs)} pairs)."
        )
    source = load_config(ROOT / "config.py")[0].model_dump(mode="json")
    workers = []
    for index, (devices, (label, overrides)) in enumerate(
        zip(gpu_pairs, per_worker, strict=True)
    ):
        port = FIRST_PORT + index
        settings = deep_merge(
            deep_merge(BASE_SETTINGS, variant["settings"]), overrides
        )
        data = deep_merge(source, settings)
        data.update(
            gpu=GPUConfig(devices=devices).model_dump(mode="json"),
            port=port,
            max_model_len=CONTEXT_LIMIT,
        )
        worker = BenchWorker(
            worker_id=f"worker-{index + 1}",
            label=label,
            gpu_devices=devices,
            config=WorkerConfig.model_validate(data),
            run_dir=run_dir / f"worker-{index + 1}",
        )
        worker.run_dir.mkdir()
        worker.config_path.write_text(
            "from atlas.schema import WorkerConfig\n\n"
            "WORKERS = [WorkerConfig.model_validate("
            + repr(worker.config.model_dump(mode="json"))
            + ")]\n"
        )
        workers.append(worker)
    gpus = [gpu for w in workers for gpu in w.gpu_devices]
    if len(set(gpus)) != len(gpus):
        raise ValueError("Worker GPU assignments overlap.")
    if len({w.config.port for w in workers}) != len(workers):
        raise ValueError("Worker ports overlap.")
    return workers


def validate_matrix(concurrencies: list[int]) -> None:
    """Reject matrix settings that cannot run as specified.

    Parameters
    ----------
    concurrencies : list[int]
        Concurrency levels of this run.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If counts are non-positive, a prompt plus output exceeds the
        context limit, or the request budget does not divide evenly
        across every concurrency level.
    """
    if min(REPEATS, REQUESTS_PER_TRIAL, WARMUP_REQUESTS) < 1:
        raise ValueError(
            "Trial, request, and warm-up counts must be positive."
        )
    if any(n <= 0 for n in PROMPT_LENGTHS + OUTPUT_LENGTHS + concurrencies):
        raise ValueError(
            "Prompt/output lengths and concurrency must be positive."
        )
    if max(PROMPT_LENGTHS) + max(OUTPUT_LENGTHS) > CONTEXT_LIMIT:
        raise ValueError("Prompt plus output exceeds the context limit.")
    if any(REQUESTS_PER_TRIAL % c for c in concurrencies):
        raise ValueError("Request budget must divide evenly across slots.")


def package_versions() -> dict[str, str]:
    """Return installed versions of the packages that shape results.

    Returns
    -------
    dict[str, str]
        Package name to version, or ``"unavailable"``.
    """
    versions = {}
    for package in [
        "atlas",
        "vllm",
        "torch",
        "transformers",
        "httpx",
        "numpy",
    ]:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "unavailable"
    return versions


def configure_run(args: argparse.Namespace) -> Run:
    """Create the run directory, worker configs and initial metadata.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments.

    Returns
    -------
    Run
        Run state with workers configured but not launched.

    Raises
    ------
    ValueError
        If the variant or matrix is invalid.
    """
    variant = build_variants(args.chunk_sweep_base, args.chunk_sizes)[
        args.variant
    ]
    concurrencies = variant.get("concurrencies", CONCURRENCIES)
    validate_matrix(concurrencies)
    run_id = (
        datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        + f"-{args.variant}-tp{len(args.gpu_pairs[0])}-"
        + uuid.uuid4().hex[:8]
    )
    run_dir = RESULTS_DIR / run_id
    run_dir.mkdir(parents=True)
    # From here on, log lines also land in the run's events.log.
    configure_logging(
        level=args.log_level,
        log_file=run_dir / "events.log",
        console=tqdm_console,
    )
    workers = build_workers(args.variant, variant, run_dir, args.gpu_pairs)
    tp_size = workers[0].config.gpu.tensor_parallel_size
    metadata = {
        "run_id": run_id,
        "script": "benchmark/benchmark.py",
        "gpu_pairs": args.gpu_pairs,
        "ports": [w.config.port for w in workers],
        "server_mode": args.server_mode,
        "variant": args.variant,
        "variant_definition": variant,
        "dispatch": variant.get("dispatch", "queue"),
        "changes_outputs": variant.get("changes_outputs", False),
        "tensor_parallel_size": tp_size,
        "workers": [
            {
                "worker_id": w.worker_id,
                "label": w.label,
                "gpu_devices": w.gpu_devices,
                "base_url": w.base_url,
                "intended_worker": w.config.model_dump(mode="json"),
            }
            for w in workers
        ],
        "source_worker": load_config(ROOT / "config.py")[0].model_dump(
            mode="json"
        ),
        "python": sys.version,
        "platform": platform.platform(),
        "matrix": {
            "prompt_lengths": PROMPT_LENGTHS,
            "output_lengths": OUTPUT_LENGTHS,
            "concurrencies": concurrencies,
            "repeats": REPEATS,
            "requests_per_trial": REQUESTS_PER_TRIAL,
            "seed": SEED,
        },
        "request_settings": {
            "endpoint": "/v1/completions",
            "temperature": 0,
            "ignore_eos": True,
            "enable_thinking": False,
            "unique_cache_salt": True,
        },
        "versions": package_versions(),
    }
    run = Run(
        run_id=run_id,
        run_dir=run_dir,
        variant=args.variant,
        dispatch=metadata["dispatch"],
        concurrencies=concurrencies,
        server_mode=args.server_mode,
        model=workers[0].config.name,
        workers=workers,
        metadata=metadata,
    )
    run.save_metadata("initial metadata")
    return run


def describe_run(run: Run) -> None:
    """Log the run's location, settings and matrix.

    Parameters
    ----------
    run : Run
        Configured run.

    Returns
    -------
    None
        Logs a description of the run.
    """
    log.info(f"Run directory: {run.run_dir}")
    log.info(
        f"Variant={run.variant}; dispatch={run.dispatch}; "
        f"mode={run.server_mode}; vLLM="
        f"{run.metadata['versions']['vllm']}."
    )
    if run.metadata["changes_outputs"]:
        log.warning(
            "This variant changes model outputs; do not use it to "
            "generate training data."
        )
    for w in run.workers:
        c = w.config
        w.log.info(
            f"{w.label}: GPUs={w.gpu_devices}, endpoint={w.base_url}, "
            f"max_num_seqs={c.scheduler.max_num_seqs}, "
            f"max_num_batched_tokens={c.scheduler.max_num_batched_tokens}, "
            f"async_scheduling={c.scheduler.async_scheduling}, "
            f"prefix_caching={c.cache.enable_prefix_caching}, "
            f"kv_cache_dtype={c.cache.cache_dtype}, "
            f"speculative={c.speculative}; config={w.config_path}"
        )
    log.info(
        f"Matrix: prompts={PROMPT_LENGTHS}; outputs={OUTPUT_LENGTHS}; "
        f"concurrency={run.concurrencies}; repeats={REPEATS}; "
        f"requests per trial={REQUESTS_PER_TRIAL}; warm-ups per "
        f"worker={WARMUP_REQUESTS}."
    )


# --------------------------------------------------------------------------
# Phase 2: hardware and toolchain snapshot
# --------------------------------------------------------------------------


def record_hardware(run: Run) -> None:
    """Record GPU state and the CUDA toolchain without changing either.

    ``nvidia-smi`` reports the driver's CUDA capability, while FlashInfer
    JIT compilation uses the ``nvcc`` found on ``PATH``; both are saved.

    Parameters
    ----------
    run : Run
        Run whose metadata receives the snapshot.

    Returns
    -------
    None
        Updates ``metadata.json`` and logs GPU memory in use.
    """
    run.metadata["gpu_snapshot"] = command_snapshot(["nvidia-smi"])
    run.metadata["nvcc"] = command_snapshot(["nvcc", "--version"])
    run.metadata["cuda_home"] = os.environ.get("CUDA_HOME")
    run.metadata["path"] = os.environ.get("PATH")
    run.metadata["git_revision"] = command_snapshot(
        ["git", "rev-parse", "HEAD"]
    ).strip()
    run.save_metadata("hardware snapshot")
    memory = command_snapshot(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ]
    )
    for line in memory.strip().splitlines():
        log.info(f"GPU memory used/total (MiB): {line}")
    nvcc = run.metadata["nvcc"].strip().splitlines()
    log.info(
        f"nvcc: {nvcc[-1] if nvcc else 'not found'}; "
        f"CUDA_HOME={run.metadata['cuda_home']}"
    )


# --------------------------------------------------------------------------
# Phase 3: tokenizer
# --------------------------------------------------------------------------


def load_prompts(run: Run) -> None:
    """Load the tokenizer before launching, so its failures cost nothing.

    Parameters
    ----------
    run : Run
        Run receiving the prompt builder and tokenizer metadata.

    Returns
    -------
    None
        Sets ``run.prompts`` and updates ``metadata.json``.
    """
    model = run.workers[0].config.model
    log.info(f"Loading tokenizer for {model} (may download files)")
    run.prompts = PromptBuilder(model)
    run.metadata["tokenizer"] = {
        "model": model,
        "class": type(run.prompts.tokenizer).__name__,
        "template": run.prompts.tokenizer.chat_template,
        "framing_tokens": run.prompts.framing_tokens,
        "template_ending": run.prompts.template_ending,
    }
    run.save_metadata("tokenizer metadata")
    log.info(
        f"Tokenizer ready: {run.prompts.framing_tokens} framing tokens; "
        f"template ending {run.prompts.template_ending!r}."
    )


# --------------------------------------------------------------------------
# Phase 4: launch and readiness
# --------------------------------------------------------------------------


def check_ports_free(run: Run) -> None:
    """Refuse to launch if any worker port already accepts connections.

    Parameters
    ----------
    run : Run
        Run whose worker ports to check.

    Returns
    -------
    None

    Raises
    ------
    RuntimeError
        If a port is occupied; nothing has been launched at that point.
    """
    for w in run.workers:
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", w.config.port)) == 0:
                raise RuntimeError(
                    f"Port {w.config.port} is occupied; refusing to "
                    "replace another server."
                )


def launch_workers(run: Run) -> None:
    """Start one Atlas launcher per worker in its own session.

    Each launcher runs Atlas's GPU preflight check itself. A separate
    session keeps terminal Ctrl-C away from the launchers, so cleanup
    can stop them in order.

    Parameters
    ----------
    run : Run
        Run whose workers to launch.

    Returns
    -------
    None
        Sets each worker's process, log handle and startup timer.
    """
    for w in run.workers:
        w.startup_started = time.perf_counter()
        w.log_handle = w.log_path.open("a")
        w.process = subprocess.Popen(
            ["uv", "run", "atlas", "--config", str(w.config_path)],
            cwd=ROOT,
            stdout=w.log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        w.log.info(f"Launched Atlas PID {w.process.pid}; log={w.log_path}")


async def probe_worker(run: Run, w: BenchWorker, state: dict) -> dict:
    """Poll a worker until it lists the model and completes a request.

    Parameters
    ----------
    run : Run
        Run providing the served model name.
    w : BenchWorker
        Worker to probe.
    state : dict
        Mutable ``stage`` and ``last_error`` shown by the progress bar.

    Returns
    -------
    dict
        Model listing and readiness completion responses.

    Raises
    ------
    RuntimeError
        If the owned launcher exits.
    TimeoutError
        If the worker is not ready within `STARTUP_TIMEOUT_S`.
    """
    async with httpx.AsyncClient(
        base_url=w.base_url, headers=HEADERS, timeout=30, trust_env=False
    ) as client:
        while time.perf_counter() - w.startup_started < STARTUP_TIMEOUT_S:
            if w.process is not None and w.process.poll() is not None:
                raise RuntimeError(
                    f"{w.worker_id} launcher exited with code "
                    f"{w.process.returncode}; inspect {w.log_path}"
                )
            try:
                state["stage"] = "waiting for /v1/models"
                response = await client.get("/v1/models")
                response.raise_for_status()
                models = response.json()
                if run.model not in {item["id"] for item in models["data"]}:
                    raise ValueError(f"Expected {run.model}; got {models}")
                state["stage"] = "checking a real completion"
                response = await client.post(
                    "/v1/completions",
                    json={
                        "model": run.model,
                        "prompt": "Say hello.",
                        "max_tokens": 4,
                    },
                )
                response.raise_for_status()
                if not response.json().get("choices"):
                    raise ValueError("Readiness completion has no choices.")
                state["stage"] = "ready"
                return {
                    "models_response": models,
                    "readiness_probe": response.json(),
                }
            except (httpx.HTTPError, ValueError, KeyError) as exc:
                state["last_error"] = f"{type(exc).__name__}: {exc}"
                await asyncio.sleep(2)
    raise TimeoutError(
        f"{w.worker_id} not ready after {STARTUP_TIMEOUT_S}s: "
        f"{state['last_error']}; inspect {w.log_path}"
    )


async def track_startup(
    w: BenchWorker, state: dict, bar: tqdm, stop: asyncio.Event
) -> None:
    """Update a startup bar and log a periodic heartbeat until stopped.

    Parameters
    ----------
    w : BenchWorker
        Worker being started.
    state : dict
        Current readiness ``stage`` and ``last_error``.
    bar : tqdm.tqdm
        Bar counting elapsed seconds against the startup timeout.
    stop : asyncio.Event
        Set when readiness succeeds, fails or is cancelled.

    Returns
    -------
    None
    """
    next_heartbeat = HEARTBEAT_S
    while not stop.is_set():
        elapsed = time.perf_counter() - w.startup_started
        bar.n = min(elapsed, STARTUP_TIMEOUT_S)
        bar.set_postfix_str(state["stage"])
        if elapsed >= next_heartbeat:
            w.log.info(
                f"Still starting after {elapsed:.0f}s: {state['stage']}; "
                f"latest retry: {state['last_error']}"
            )
            next_heartbeat += HEARTBEAT_S
        with suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), timeout=0.5)


def capacity_reports(w: BenchWorker) -> list[str]:
    """Extract the KV-cache capacity lines vLLM logged at startup.

    Parameters
    ----------
    w : BenchWorker
        Worker whose ``server.log`` to scan.

    Returns
    -------
    list[str]
        Matching log lines; empty in existing mode.
    """
    if not w.log_path.exists():
        return []
    return [
        line
        for line in w.log_path.read_text(errors="replace").splitlines()
        if any(marker in line.lower() for marker in KV_REPORT_MARKERS)
    ]


async def await_ready(run: Run, w: BenchWorker, position: int) -> None:
    """Wait for one worker to become ready, showing a progress bar.

    Parameters
    ----------
    run : Run
        Run whose metadata receives the readiness record.
    w : BenchWorker
        Worker to wait for.
    position : int
        Terminal row of this worker's bar.

    Returns
    -------
    None
        Updates ``metadata.json``; the bar closes on any outcome.
    """
    state = {"stage": "waiting for /v1/models", "last_error": "none yet"}
    stop = asyncio.Event()
    bar = progress_bar(
        total=STARTUP_TIMEOUT_S,
        desc=f"{w.worker_id} startup",
        position=position,
        # tqdm prefixes a non-empty postfix with ", " itself.
        bar_format="{desc}: {bar:20} {n:.0f}/{total:.0f}s{postfix}",
        leave=True,
    )
    tracker = asyncio.create_task(track_startup(w, state, bar, stop))
    try:
        readiness = await probe_worker(run, w, state)
        elapsed = time.perf_counter() - w.startup_started
        reports = capacity_reports(w)
        record = next(
            r for r in run.metadata["workers"] if r["worker_id"] == w.worker_id
        )
        record.update(
            readiness,
            startup_to_ready_seconds=elapsed,
            cache_capacity_reports=reports,
        )
        run.save_metadata(f"{w.worker_id} readiness")
        w.log.info(f"Ready after {elapsed:.1f}s")
        for report in reports:
            w.log.info(f"Cache capacity | {report}")
    finally:
        stop.set()
        await tracker
        bar.close()


async def start_workers(run: Run) -> None:
    """Launch owned workers (or attach to existing ones) and await readiness.

    Parameters
    ----------
    run : Run
        Run whose workers to start.

    Returns
    -------
    None

    Raises
    ------
    RuntimeError
        If a port is occupied or a launcher exits.
    TimeoutError
        If a worker misses the startup deadline.
    """
    if run.server_mode == "launch":
        check_ports_free(run)
        launch_workers(run)
        log.info(
            "Startup bars count elapsed seconds against the "
            f"{STARTUP_TIMEOUT_S}s timeout, not loading progress. Full "
            "engine output is in each worker's server.log."
        )
    else:
        for w in run.workers:
            w.startup_started = time.perf_counter()
        log.info(
            "Existing mode: only readiness is checked; recorded settings "
            "are intended settings and must be verified manually."
        )
    tasks = [
        asyncio.create_task(await_ready(run, w, position))
        for position, w in enumerate(run.workers)
    ]
    try:
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    log.info("All workers are ready.")


# --------------------------------------------------------------------------
# Measurement helpers
# --------------------------------------------------------------------------


def worker_client(w: BenchWorker) -> httpx.AsyncClient:
    """Create a client routed exclusively to one worker.

    Parameters
    ----------
    w : BenchWorker
        Worker endpoint.

    Returns
    -------
    httpx.AsyncClient
        Unopened client; use it as an async context manager.
    """
    connections = max(CONCURRENCIES) + 4
    return httpx.AsyncClient(
        base_url=w.base_url,
        headers=HEADERS,
        timeout=REQUEST_TIMEOUT_S,
        limits=httpx.Limits(
            max_connections=connections,
            max_keepalive_connections=connections,
        ),
        trust_env=False,
    )


async def measure_request(  # noqa: PLR0912 - streaming state validation
    client: httpx.AsyncClient,
    model: str,
    prompt: list[int],
    output_tokens: int,
    request_id: str,
) -> dict:
    """Measure one streaming generation.

    TTFT runs from just before submission to the first streamed chunk
    with generated tokens, so it includes HTTP handling, queueing,
    prefill and initial generation. The decode rate counts token IDs
    after the first chunk over the time from first to last chunk.

    Parameters
    ----------
    client : httpx.AsyncClient
        Client for the worker under test.
    model : str
        Served model name.
    prompt : list[int]
        Exact prompt token IDs, prepared outside request timing.
    output_tokens : int
        Forced generation length via ``max_tokens`` and ``ignore_eos``.
    request_id : str
        Unique identifier, also used as the cache salt.

    Returns
    -------
    dict
        Timings, usage, chunk timings, finish reason, and any error.
        Network and protocol errors become failed records; cancellation
        propagates.
    """
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": output_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "return_token_ids": True,
        "cache_salt": request_id,
    }
    started = time.perf_counter()
    first = last = None
    first_chunk_tokens = generated = 0
    usage = finish_reason = error = None
    chunks = []
    done = False
    try:
        async with client.stream(
            "POST", "/v1/completions", json=payload
        ) as response:
            if response.status_code != httpx.codes.OK:
                body = (await response.aread()).decode(errors="replace")
                raise ValueError(f"HTTP {response.status_code}: {body[:2000]}")
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    done = True
                    break
                event = json.loads(data)
                if event.get("error"):
                    raise ValueError(str(event["error"]))
                if event.get("usage"):
                    usage = event["usage"]
                for choice in event.get("choices", []):
                    ids = choice.get("token_ids") or []
                    if ids:
                        now = time.perf_counter()
                        if first is None:
                            first, first_chunk_tokens = now, len(ids)
                        last = now
                        generated += len(ids)
                        chunks.append([now - started, len(ids)])
                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]
        if not done or first is None or usage is None:
            raise ValueError(
                "Incomplete stream, missing token IDs, or missing usage."
            )
        if usage["prompt_tokens"] != len(prompt):
            raise ValueError(
                "Server prompt count differs from constructed length."
            )
        if (
            usage["completion_tokens"] != generated
            or generated != output_tokens
        ):
            raise ValueError(
                "Returned token count differs from usage or forced length."
            )
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    ended = time.perf_counter()
    decode_seconds = last - first if first is not None else None
    ttft = first - started if first is not None else None
    return {
        "request_id": request_id,
        "success": error is None,
        "error": error,
        "prompt_tokens": usage["prompt_tokens"] if usage else len(prompt),
        "completion_tokens": (
            usage["completion_tokens"] if usage else generated
        ),
        "ttft_s": ttft,
        "latency_s": ended - started,
        "decode_s": decode_seconds,
        "first_chunk_tokens": first_chunk_tokens,
        "decode_tokens_s": (
            (generated - first_chunk_tokens) / decode_seconds
            if decode_seconds and decode_seconds > 0
            else None
        ),
        "effective_prompt_tokens_s": len(prompt) / ttft if ttft else None,
        "finish_reason": finish_reason,
        "chunks": chunks,
    }


async def metrics_snapshot(
    run: Run, client: httpx.AsyncClient, name: str
) -> dict:
    """Save a server metrics snapshot and return summed numeric samples.

    Parameters
    ----------
    run : Run
        Run directory owner.
    client : httpx.AsyncClient
        Client for the worker's ``/metrics`` endpoint.
    name : str
        Filename stem inside the run directory.

    Returns
    -------
    dict
        Sample name to value summed across labels, or empty on failure
        (the error is saved next to where the snapshot would be).
    """
    try:
        response = await client.get("/metrics", timeout=10)
        response.raise_for_status()
        (run.run_dir / f"{name}.prom").write_text(response.text)
        totals: dict[str, float] = {}
        for family in text_string_to_metric_families(response.text):
            for sample in family.samples:
                totals[sample.name] = totals.get(sample.name, 0) + sample.value
        return totals
    except (httpx.HTTPError, ValueError) as exc:
        (run.run_dir / f"{name}.metrics-error.txt").write_text(str(exc))
        log.warning(f"Metrics unavailable for {name}: {exc}")
        return {}


def metric_deltas(before: dict, after: dict) -> dict:
    """Derive per-trial server statistics from two metric snapshots.

    Parameters
    ----------
    before, after : dict
        Totals from `metrics_snapshot` around one trial; empty when a
        snapshot failed.

    Returns
    -------
    dict
        Mean and observation count for each histogram in `HISTOGRAMS`,
        speculative-decoding counter deltas, the acceptance rate (accepted
        divided by drafted tokens) and the mean acceptance length (tokens
        per decoding step, including the target model's own token).
        Values are None when a snapshot is missing or nothing was drafted.
    """
    both = bool(before and after)
    stats: dict[str, float | None] = {}
    for metric in HISTOGRAMS:
        delta_sum = after.get(metric + "_sum", 0) - before.get(
            metric + "_sum", 0
        )
        delta_count = after.get(metric + "_count", 0) - before.get(
            metric + "_count", 0
        )
        stats[metric + "_mean_s"] = (
            delta_sum / delta_count if delta_count > 0 else None
        )
        stats[metric + "_observations"] = delta_count if both else None
    for counter in SPEC_COUNTERS:
        sample = counter + "_total"
        stats[counter.removeprefix("vllm:")] = (
            after.get(sample, 0) - before.get(sample, 0) if both else None
        )
    drafts = stats["spec_decode_num_drafts"]
    draft_tokens = stats["spec_decode_num_draft_tokens"]
    accepted = stats["spec_decode_num_accepted_tokens"]
    stats["spec_acceptance_rate"] = (
        accepted / draft_tokens if draft_tokens else None
    )
    stats["spec_mean_acceptance_length"] = (
        1 + accepted / drafts if drafts else None
    )
    return stats


async def sample_gpus(
    run: Run, w: BenchWorker, trial_id: str, stop: asyncio.Event
) -> None:
    """Append read-only GPU samples for one worker's pair until stopped.

    Parameters
    ----------
    run : Run
        Run directory owner.
    w : BenchWorker
        Worker whose GPU pair to sample.
    trial_id : str
        Trial attached to each sample.
    stop : asyncio.Event
        Set at the end of the trial.

    Returns
    -------
    None
        Appends to ``gpu.jsonl``; unavailable readings keep their error.
    """
    command = [
        "nvidia-smi",
        "-i",
        ",".join(map(str, w.gpu_devices)),
        "--query-gpu=index,uuid,name,memory.used,memory.total,"
        "utilization.gpu,power.draw",
        "--format=csv,noheader,nounits",
    ]
    while not stop.is_set():
        output = await asyncio.to_thread(command_snapshot, command)
        run.append_jsonl(
            "gpu.jsonl",
            {
                "trial_id": trial_id,
                "worker_id": w.worker_id,
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "readings_csv": output,
            },
        )
        with suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), timeout=GPU_SAMPLE_INTERVAL_S)


# --------------------------------------------------------------------------
# Phase 5: warm-ups
# --------------------------------------------------------------------------


async def warmup_worker(run: Run, w: BenchWorker, bar: tqdm) -> None:
    """Send unmeasured warm-up requests to one worker.

    Parameters
    ----------
    run : Run
        Run providing prompts and the output file.
    w : BenchWorker
        Worker to warm up.
    bar : tqdm.tqdm
        Warm-up bar shared by all workers.

    Returns
    -------
    None
        Appends to ``warmups.jsonl``.

    Raises
    ------
    RuntimeError
        If a warm-up request fails.
    """
    length, output = min(PROMPT_LENGTHS), max(OUTPUT_LENGTHS)
    async with worker_client(w) as client:
        for index in range(WARMUP_REQUESTS):
            w.log.info(
                f"Warm-up {index + 1}/{WARMUP_REQUESTS}: prompt={length:,}, "
                f"output={output}"
            )
            prompt = await asyncio.to_thread(
                run.prompts.exact, length, SEED + index
            )
            row = await measure_request(
                client, run.model, prompt, output, f"warmup-{uuid.uuid4().hex}"
            )
            row.update(
                worker_id=w.worker_id,
                label=w.label,
                gpu_devices=w.gpu_devices,
                base_url=w.base_url,
            )
            run.append_jsonl("warmups.jsonl", row)
            bar.update(1)
            if not row["success"]:
                raise RuntimeError(
                    f"{w.worker_id} warm-up failed: {row['error']}"
                )
            w.log.info(
                f"Warm-up {index + 1} done: TTFT={row['ttft_s']:.1f}s, "
                f"latency={row['latency_s']:.1f}s"
            )


async def warm_up(run: Run) -> None:
    """Warm up every worker concurrently.

    Parameters
    ----------
    run : Run
        Run whose workers to warm up.

    Returns
    -------
    None

    Raises
    ------
    RuntimeError
        If any warm-up fails.
    """
    with progress_bar(
        total=len(run.workers) * WARMUP_REQUESTS,
        desc="Warm-ups (all workers)",
        unit="request",
    ) as bar:
        tasks = [
            asyncio.create_task(warmup_worker(run, w, bar))
            for w in run.workers
        ]
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    log.info("All warm-ups complete.")


# --------------------------------------------------------------------------
# Phase 6: measured matrix
# --------------------------------------------------------------------------


def record_request(run: Run, row: dict, index: int, count: int) -> None:
    """Persist a measured request and log its outcome.

    Parameters
    ----------
    run : Run
        Run providing the output file and request bar.
    row : dict
        Request record including its trial and worker identity.
    index : int
        Zero-based request index within the trial.
    count : int
        Request budget of the trial.

    Returns
    -------
    None
        Appends to ``requests.jsonl`` and advances the request bar.
    """
    run.append_jsonl("requests.jsonl", row)
    run.requests_done += 1
    if run.request_bar is not None:
        run.request_bar.update(1)
    worker_log = logger.bind(worker=row["worker_id"])
    ttft = row["ttft_s"]
    ttft_text = f"{ttft:.2f}s" if ttft is not None else "n/a"
    message = (
        f"{row['trial_id']}: request {index + 1}/{count} "
        f"{'succeeded' if row['success'] else 'FAILED'}; "
        f"TTFT={ttft_text}, latency={row['latency_s']:.2f}s "
        f"[{run.requests_done}/{run.total_requests} measured requests]"
    )
    if row["success"]:
        worker_log.info(message)
    else:
        worker_log.error(f"{message}; {row['error']}")


async def run_trial(
    run: Run,
    client: httpx.AsyncClient,
    case: tuple[int, int, int, int],
    case_index: int,
    w: BenchWorker,
) -> dict:
    """Run one finite closed-loop trial and persist its records.

    Prompt preparation and metric snapshots happen outside the trial
    timer. Cancellation stops every pending request and the GPU sampler.

    Parameters
    ----------
    run : Run
        Run state.
    client : httpx.AsyncClient
        Client for this worker, with a connection per load slot.
    case : tuple[int, int, int, int]
        Prompt length, output length, concurrency, and repeat index.
    case_index : int
        Seed offset; identical across workers, so per-worker variants see
        identical prompts.
    w : BenchWorker
        Worker running the trial exclusively.

    Returns
    -------
    dict
        Trial record, also appended to ``trials.jsonl``.
    """
    length, output, concurrency, repeat = case
    trial_id = f"{w.worker_id}-p{length}-o{output}-c{concurrency}-r{repeat}"
    count = REQUESTS_PER_TRIAL
    per_slot = count // concurrency
    w.log.info(
        f"Starting {trial_id} ({w.label}): prompt={length:,}, "
        f"output={output}, concurrency={concurrency}, requests={count}. "
        "Preparing prompts."
    )
    prompts = await asyncio.to_thread(
        lambda: [
            run.prompts.exact(length, SEED + case_index * 100_000 + i)
            for i in range(count)
        ]
    )
    before = await metrics_snapshot(run, client, trial_id + "-before")
    state = {"finished": 0, "count": count, "outstanding": set()}
    run.active[trial_id] = state
    stop = asyncio.Event()
    sampler = asyncio.create_task(sample_gpus(run, w, trial_id, stop))
    records = []

    async def slot(slot_index: int) -> None:
        for offset in range(per_slot):
            index = slot_index * per_slot + offset
            state["outstanding"].add(index)
            row = await measure_request(
                client,
                run.model,
                prompts[index],
                output,
                f"{run.run_id}-{trial_id}-{index}-{uuid.uuid4().hex}",
            )
            state["outstanding"].discard(index)
            state["finished"] += 1
            row.update(
                trial_id=trial_id,
                worker_id=w.worker_id,
                label=w.label,
                gpu_devices=w.gpu_devices,
                base_url=w.base_url,
                tensor_parallel_size=w.config.gpu.tensor_parallel_size,
                target_prompt_tokens=length,
                target_output_tokens=output,
                concurrency=concurrency,
                repeat=repeat,
                slot=slot_index,
            )
            records.append(row)
            record_request(run, row, index, count)

    started = time.perf_counter()
    tasks = [asyncio.create_task(slot(i)) for i in range(concurrency)]
    try:
        await asyncio.gather(*tasks)
        wall = time.perf_counter() - started
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        stop.set()
        await sampler
        run.active.pop(trial_id, None)
    after = await metrics_snapshot(run, client, trial_id + "-after")
    successful = [row for row in records if row["success"]]
    result = {
        "trial_id": trial_id,
        "worker_id": w.worker_id,
        "label": w.label,
        "gpu_devices": w.gpu_devices,
        "base_url": w.base_url,
        "tensor_parallel_size": w.config.gpu.tensor_parallel_size,
        "target_prompt_tokens": length,
        "target_output_tokens": output,
        "concurrency": concurrency,
        "repeat": repeat,
        "wall_s": wall,
        "successful": len(successful),
        "failed": count - len(successful),
        "aggregate_input_tokens_s": sum(r["prompt_tokens"] for r in successful)
        / wall,
        "aggregate_output_tokens_s": sum(
            r["completion_tokens"] for r in successful
        )
        / wall,
        **metric_deltas(before, after),
    }
    run.append_jsonl("trials.jsonl", result)
    acceptance = result["spec_acceptance_rate"]
    w.log.info(
        f"Finished {trial_id}: {result['successful']}/{count} successful, "
        f"wall={wall:.1f}s, output="
        f"{result['aggregate_output_tokens_s']:.1f} tok/s, input="
        f"{result['aggregate_input_tokens_s']:.0f} tok/s"
        + (
            f", MTP acceptance={acceptance:.2f} "
            f"({result['spec_mean_acceptance_length']:.2f} tokens/step)"
            if acceptance is not None
            else ""
        )
    )
    return result


async def consume_cases(
    run: Run, w: BenchWorker, queue: asyncio.Queue, trial_bar: tqdm
) -> None:
    """Run queued cases one at a time on one worker.

    Parameters
    ----------
    run : Run
        Run state.
    w : BenchWorker
        Worker taking cases.
    queue : asyncio.Queue
        Seeded ``(case_index, case)`` items; shared between workers in
        queue dispatch, private in per-worker dispatch.
    trial_bar : tqdm.tqdm
        Trial bar shared by all workers.

    Returns
    -------
    None
        Returns when the queue is empty.
    """
    async with worker_client(w) as client:
        while True:
            try:
                case_index, case = queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            await run_trial(run, client, case, case_index, w)
            run.trials_done += 1
            trial_bar.update(1)
            w.log.info(
                f"Trials completed: {run.trials_done}/{run.total_trials}"
            )
    w.log.info("No more cases for this worker.")


async def monitor_matrix(
    run: Run, started: float, stop: asyncio.Event
) -> None:
    """Log a heartbeat of in-flight trials until stopped.

    Parameters
    ----------
    run : Run
        Run whose active trials to report.
    started : float
        ``time.perf_counter()`` value when the matrix began.
    stop : asyncio.Event
        Set when the matrix finishes or is cancelled.

    Returns
    -------
    None
    """
    while not stop.is_set():
        with suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), timeout=HEARTBEAT_S)
        if stop.is_set():
            break
        active = "; ".join(
            f"{trial_id} {s['finished']}/{s['count']} done, "
            f"{len(s['outstanding'])} in flight"
            for trial_id, s in sorted(run.active.items())
        )
        log.info(
            f"Matrix running for {time.perf_counter() - started:.0f}s; "
            f"{run.trials_done}/{run.total_trials} trials and "
            f"{run.requests_done}/{run.total_requests} requests done; "
            f"active: {active or 'preparing next trials'}"
        )


def queue_cases(run: Run) -> tuple[dict[str, asyncio.Queue], int]:
    """Build the seeded case order and the per-worker case queues.

    Parameters
    ----------
    run : Run
        Run whose dispatch mode and matrix to use.

    Returns
    -------
    tuple[dict[str, asyncio.Queue], int]
        Queue for each worker ID (one shared queue in queue dispatch, a
        full private copy each in per-worker dispatch) and the total
        number of trials.
    """
    cases = [
        (length, output, concurrency, repeat)
        for length in PROMPT_LENGTHS
        for output in OUTPUT_LENGTHS
        for concurrency in run.concurrencies
        for repeat in range(REPEATS)
    ]
    random.Random(SEED).shuffle(cases)
    if run.dispatch == "queue":
        shared: asyncio.Queue = asyncio.Queue()
        queues = {w.worker_id: shared for w in run.workers}
        total_trials = len(cases)
    else:
        queues = {w.worker_id: asyncio.Queue() for w in run.workers}
        total_trials = len(cases) * len(run.workers)
    for queue in {id(q): q for q in queues.values()}.values():
        for case_index, case in enumerate(cases):
            queue.put_nowait((case_index, case))
    run.metadata["case_order"] = cases
    run.save_metadata("case order")
    return queues, total_trials


async def run_matrix(run: Run) -> None:
    """Run every measured case and record the matrix wall time.

    Parameters
    ----------
    run : Run
        Run state.

    Returns
    -------
    None
        Updates ``metadata.json`` with the matrix wall time.
    """
    queues, total_trials = queue_cases(run)
    run.total_trials = total_trials
    run.total_requests = total_trials * REQUESTS_PER_TRIAL
    log.info(
        f"Running {total_trials} trials / "
        f"{total_trials * REQUESTS_PER_TRIAL} measured requests across "
        f"{len(run.workers)} workers ({run.dispatch} dispatch)."
    )
    started = time.perf_counter()
    stop = asyncio.Event()
    with (
        progress_bar(
            total=total_trials, desc="Trials", unit="trial", position=0
        ) as tb,
        progress_bar(
            total=total_trials * REQUESTS_PER_TRIAL,
            desc="Measured requests",
            unit="request",
            position=1,
        ) as rb,
    ):
        run.request_bar = rb
        monitor = asyncio.create_task(monitor_matrix(run, started, stop))
        tasks = [
            asyncio.create_task(consume_cases(run, w, queues[w.worker_id], tb))
            for w in run.workers
        ]
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            stop.set()
            await monitor
            run.request_bar = None
    run.metadata["measured_matrix_wall_s"] = time.perf_counter() - started
    run.save_metadata("matrix wall time")
    log.info(
        f"Matrix complete in {run.metadata['measured_matrix_wall_s']:.1f}s."
    )


# --------------------------------------------------------------------------
# Phase 7: output check
# --------------------------------------------------------------------------


def output_check_prompt(prompts: PromptBuilder, index: int) -> list[int]:
    """Build a seeded, chat-framed lorem-ipsum prompt.

    Parameters
    ----------
    prompts : PromptBuilder
        Tokenizer wrapper.
    index : int
        Prompt number; sets the seed and the length (100 words per step),
        so prompt ``index`` is identical across runs.

    Returns
    -------
    list[int]
        Prompt token IDs.
    """
    rng = random.Random(SEED + index)
    words = LOREM.split()
    text = " ".join(rng.choice(words) for _ in range(100 * (index + 1)))
    framed = prompts.frame("Summarize this text, then continue it:\n\n" + text)
    return prompts.encode(framed)


async def greedy_outputs(run: Run, w: BenchWorker, bar: tqdm) -> list[dict]:
    """Generate greedy outputs for every check prompt on one worker.

    Parameters
    ----------
    run : Run
        Run state.
    w : BenchWorker
        Worker to query.
    bar : tqdm.tqdm
        Output-check bar shared by all workers.

    Returns
    -------
    list[dict]
        One record per prompt with generated token IDs and text.

    Raises
    ------
    httpx.HTTPError
        If a request fails.
    KeyError
        If a response lacks ``token_ids``.
    """
    rows = []
    async with worker_client(w) as client:
        for index in range(OUTPUT_CHECK_PROMPTS):
            response = await client.post(
                "/v1/completions",
                json={
                    "model": run.model,
                    "prompt": output_check_prompt(run.prompts, index),
                    "max_tokens": OUTPUT_CHECK_TOKENS,
                    "temperature": 0,
                    "ignore_eos": True,
                    "return_token_ids": True,
                    "cache_salt": f"{run.run_id}-output-{uuid.uuid4().hex}",
                },
            )
            response.raise_for_status()
            choice = response.json()["choices"][0]
            rows.append(
                {
                    "worker_id": w.worker_id,
                    "label": w.label,
                    "prompt_index": index,
                    "token_ids": choice["token_ids"],
                    "text": choice["text"],
                }
            )
            bar.update(1)
    return rows


def first_divergence(left: list[int], right: list[int]) -> int | None:
    """Return the index of the first differing token.

    Parameters
    ----------
    left, right : list[int]
        Generated token IDs to compare.

    Returns
    -------
    int or None
        First index where the sequences differ, or where the shorter one
        ends; None when they are identical.
    """
    for index, (a, b) in enumerate(zip(left, right, strict=False)):
        if a != b:
            return index
    return None if len(left) == len(right) else min(len(left), len(right))


def compare_outputs(
    rows: list[dict], reference: list[dict], match_worker: bool
) -> list[dict]:
    """Compare generated token IDs with reference outputs.

    Parameters
    ----------
    rows : list[dict]
        Records to check, as written to ``outputs.jsonl``.
    reference : list[dict]
        Records to compare against.
    match_worker : bool
        If True, pair records by worker and prompt (comparing runs);
        otherwise pair by prompt only (comparing workers within a run).

    Returns
    -------
    list[dict]
        One record per compared prompt with ``identical`` and
        ``first_divergence`` fields.
    """

    def key(row: dict) -> tuple:
        if match_worker:
            return (row["worker_id"], row["prompt_index"])
        return (row["prompt_index"],)

    expected = {key(row): row["token_ids"] for row in reference}
    comparison = []
    for row in rows:
        other = expected.get(key(row))
        if other is None:
            continue
        divergence = first_divergence(row["token_ids"], other)
        comparison.append(
            {
                "worker_id": row["worker_id"],
                "label": row["label"],
                "prompt_index": row["prompt_index"],
                "identical": divergence is None,
                "first_divergence": divergence,
            }
        )
    return comparison


def report_comparison(
    run: Run, comparison: list[dict], name: str, against: str
) -> None:
    """Save a comparison as CSV and log one summary line per worker.

    Parameters
    ----------
    run : Run
        Run directory owner.
    comparison : list[dict]
        Output of `compare_outputs`.
    name : str
        CSV file name inside the run directory.
    against : str
        Description of the reference, for the log.

    Returns
    -------
    None
        Writes the CSV and logs per-worker identical counts.
    """
    path = run.run_dir / name
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "worker_id",
                "label",
                "prompt_index",
                "identical",
                "first_divergence",
            ],
        )
        writer.writeheader()
        writer.writerows(comparison)
    for worker_id in sorted({row["worker_id"] for row in comparison}):
        rows = [row for row in comparison if row["worker_id"] == worker_id]
        divergences = [
            row["first_divergence"]
            for row in rows
            if row["first_divergence"] is not None
        ]
        logger.bind(worker=worker_id).info(
            f"vs {against}: {sum(row['identical'] for row in rows)}/"
            f"{len(rows)} identical; earliest divergence at token "
            f"{min(divergences) if divergences else 'n/a'}"
        )
    log.info(f"Wrote {path}")


async def check_outputs(run: Run, compare_with: Path | None) -> None:
    """Generate greedy outputs and compare them within and across runs.

    Parameters
    ----------
    run : Run
        Run state.
    compare_with : pathlib.Path, optional
        Earlier run directory with an ``outputs.jsonl`` to compare with.

    Returns
    -------
    None
        Writes ``outputs.jsonl`` and the comparison CSVs.
    """
    with progress_bar(
        total=len(run.workers) * OUTPUT_CHECK_PROMPTS,
        desc="Output check",
        unit="prompt",
    ) as bar:
        results = await asyncio.gather(
            *(greedy_outputs(run, w, bar) for w in run.workers)
        )
    rows = [row for worker_rows in results for row in worker_rows]
    path = run.run_dir / "outputs.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    log.info(f"Wrote greedy outputs: {path}")
    first = run.workers[0].worker_id
    report_comparison(
        run,
        compare_outputs(
            [row for row in rows if row["worker_id"] != first],
            [row for row in rows if row["worker_id"] == first],
            match_worker=False,
        ),
        "outputs-within-run.csv",
        f"{first} in this run",
    )
    if compare_with is not None:
        reference_path = compare_with / "outputs.jsonl"
        reference = [
            json.loads(line)
            for line in reference_path.read_text().splitlines()
        ]
        report_comparison(
            run,
            compare_outputs(rows, reference, match_worker=True),
            "outputs-vs-reference.csv",
            f"same worker in {compare_with.name}",
        )


# --------------------------------------------------------------------------
# Phase 8: shutdown
# --------------------------------------------------------------------------


def stop_owned_workers(run: Run) -> None:
    """Send SIGTERM to every owned Atlas launcher and wait for each.

    Atlas shuts down its own vLLM workers on SIGTERM. A launcher still
    running after `STOP_TIMEOUT_S` is reported, never killed.

    Parameters
    ----------
    run : Run
        Run whose owned launchers to stop.

    Returns
    -------
    None
        Closes each exited launcher's server log.
    """
    owned = [w for w in run.workers if w.process is not None]
    if not owned:
        log.info("No owned Atlas launchers to stop.")
        return
    for w in owned:
        if w.process.poll() is None:
            w.process.send_signal(signal.SIGTERM)
            w.log.info(f"Sent SIGTERM to Atlas PID {w.process.pid}")
    for w in progress_bar(iterable=owned, desc="Stopping workers"):
        try:
            w.process.wait(timeout=STOP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            w.log.error(
                f"PID {w.process.pid} has not exited after "
                f"{STOP_TIMEOUT_S}s; inspect {w.log_path} and atlas.log. "
                "It was not killed."
            )
            continue
        if w.log_handle is not None:
            w.log_handle.close()
        w.log.info(f"Atlas exited with code {w.process.returncode}")


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------


async def execute(run: Run, compare_with: Path | None) -> None:
    """Run phases 2-7 of the benchmark.

    Parameters
    ----------
    run : Run
        Configured run (phase 1 complete).
    compare_with : pathlib.Path, optional
        Earlier run directory for the cross-run output comparison.

    Returns
    -------
    None
    """
    phase(2, "Recording hardware and toolchain snapshot")
    record_hardware(run)
    phase(3, "Loading tokenizer")
    await asyncio.to_thread(load_prompts, run)
    phase(4, "Launching workers and waiting for readiness")
    await start_workers(run)
    phase(5, "Warming up workers")
    await warm_up(run)
    phase(6, "Running the measured matrix")
    await run_matrix(run)
    phase(7, "Checking greedy outputs")
    await check_outputs(run, compare_with)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns
    -------
    argparse.Namespace
        Parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark Atlas-launched Qwen3.8-27B workers, one per GPU "
            "pair, for one serving variant. See the module docstring for "
            "details."
        )
    )
    parser.add_argument(
        "--variant",
        required=True,
        choices=list(build_variants("mtp", [])),
        help="serving variant to measure",
    )
    parser.add_argument(
        "--gpu-pairs",
        type=parse_gpu_pairs,
        default=parse_gpu_pairs(DEFAULT_GPU_PAIRS),
        help=(
            "GPU groups, one worker each; worker N uses port "
            f"{FIRST_PORT}+N-1 (default: {DEFAULT_GPU_PAIRS})"
        ),
    )
    parser.add_argument(
        "--chunk-sweep-base",
        choices=list(CHUNK_SWEEP_BASES),
        default="mtp",
        help="settings the chunk sweep builds on (default: mtp)",
    )
    parser.add_argument(
        "--chunk-sizes",
        type=parse_chunk_sizes,
        default=parse_chunk_sizes(DEFAULT_CHUNK_SIZES),
        help=(
            "chunk_sweep max_num_batched_tokens, one per worker "
            f"(default: {DEFAULT_CHUNK_SIZES})"
        ),
    )
    parser.add_argument(
        "--compare-outputs-with",
        type=Path,
        default=None,
        help="earlier run directory to compare greedy outputs with",
    )
    parser.add_argument(
        "--server-mode",
        choices=["launch", "existing"],
        default="launch",
        help="launch owned workers (default) or use running servers",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="minimum log level to emit (default: INFO)",
    )
    args = parser.parse_args()
    if args.variant == "chunk_sweep" and len(args.chunk_sizes) != len(
        args.gpu_pairs
    ):
        parser.error(
            f"--chunk-sizes has {len(args.chunk_sizes)} values but "
            f"--gpu-pairs has {len(args.gpu_pairs)} workers; give one "
            "chunk size per worker"
        )
    if args.compare_outputs_with is not None:
        args.compare_outputs_with = args.compare_outputs_with.resolve()
        if not (args.compare_outputs_with / "outputs.jsonl").exists():
            parser.error(
                f"{args.compare_outputs_with} has no outputs.jsonl to "
                "compare with"
            )
    return args


def main() -> None:
    """Run one benchmark variant end to end, always cleaning up.

    Returns
    -------
    None
        Exits with status 1 on failure or 130 on interrupt.
    """
    args = parse_args()
    configure_logging(
        level=args.log_level, log_file=None, console=tqdm_console
    )
    phase(1, "Configuring workers")
    run = configure_run(args)
    describe_run(run)
    log.info(f"Benchmark PID {os.getpid()}; stop with: kill {os.getpid()}")
    # Background jobs (nohup, &) start with SIGINT ignored, and Python's
    # default SIGTERM exits without running cleanup. Route both to
    # KeyboardInterrupt so every way of stopping reaches the cleanup below.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    status = 0
    try:
        asyncio.run(execute(run, args.compare_outputs_with))
        log.info(f"Benchmark complete. Results: {run.run_dir}")
    except KeyboardInterrupt:
        log.warning(
            "Interrupted; completed records remain in "
            f"{run.run_dir}. Stopping owned workers."
        )
        status = 130
    except Exception:
        log.exception(
            "Benchmark failed; completed records remain in "
            f"{run.run_dir}. Stopping owned workers."
        )
        status = 1
    finally:
        # A repeated stop request must not abort cleanup half-way and
        # leave launchers holding GPUs.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        phase(8, "Stopping owned workers (further stop signals ignored)")
        stop_owned_workers(run)
    sys.exit(status)


if __name__ == "__main__":
    main()
