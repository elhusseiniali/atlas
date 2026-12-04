# Atlas

Atlas launches and supervises local vLLM server workers from a Python
configuration file. Define one or more workers in `config.py`, then start
them with:

```bash
uv run atlas
```

Atlas writes its own lifecycle events, including worker startup, shutdown, and
top-level failures, to `atlas.log`. It does not capture every vLLM engine log.

## Dependencies

Atlas targets vLLM **0.31.0**, pinned in `pyproject.toml` and `uv.lock`.
Install the tested dependency set with `uv sync --locked`. The launcher uses
the vLLM 0.31 server and parser modules under `vllm.entrypoints.launchers`;
older vLLM versions are not supported by this launcher.

Unset scheduler and cache settings defer to vLLM's defaults, which can change
between releases. Review effective startup settings and benchmark results
when upgrading. Explicit `False` values for chunked prefill, async scheduling,
and prefix caching are passed through as `--no-` flags.
The supplied Qwen configuration explicitly enables prefix caching, which
vLLM 0.31 supports for this hybrid model. This changes the effective behavior
from the earlier vLLM 0.27 configuration, where it was disabled by default.

## Configuring workers

`config.py` exports a `WORKERS` list. Each `WorkerConfig` becomes one vLLM
server process.

```python
from atlas.schema import APIConfig, CacheConfig, GPUConfig, WorkerConfig

WORKERS = [
    WorkerConfig(
        model="Qwen/Qwen3.8-27B",
        served_model_name="qwen3.8-27b",
        gpu=GPUConfig(devices=[0, 1]),
        gpu_memory_utilization=0.9,
        max_model_len=32768,
        cache=CacheConfig(enable_prefix_caching=True),
        api=APIConfig(
            reasoning_parser="qwen3",
            enable_auto_tool_choice=True,
            tool_call_parser="qwen3_coder",
        ),
    ),
]
```

The main settings are:

- `model`: Hugging Face model ID or local model path.
- `served_model_name`: name clients pass in API requests. Defaults to `model`.
- `gpu.devices`: physical GPU indices assigned to the worker.
- `gpu_memory_utilization`: fraction of each assigned GPU's memory vLLM may
  reserve; defaults to `0.9`.
- `max_model_len`: maximum context length. Omit it to use vLLM's default.
- `scheduler`, `cache`, and `api`: typed vLLM scheduling, KV-cache,
  and OpenAI endpoint settings.
- `speculative`: optional speculative decoding; disabled when omitted.
- `attention_backend`: optional attention kernel backend (`"FLASH_ATTN"`,
  `"FLASHINFER"`, or `"TRITON_ATTN"`). Omit it to let vLLM choose
  (`FLASH_ATTN` on A40s with the default KV cache). The backend affects speed,
  not what the model produces, apart from floating-point differences.

### Speculative decoding

Qwen3.8-27B ships a multi-token prediction (MTP) head in its checkpoint, which
vLLM can use to draft several tokens per step and verify them in one pass:

```python
from atlas.schema import SpeculativeConfig

WorkerConfig(
    ...,
    speculative=SpeculativeConfig(),  # method="mtp", num_speculative_tokens=3
)
```

`mtp` is the only supported method; it needs a checkpoint with an MTP head,
and vLLM rejects other models at startup. `num_speculative_tokens` defaults to
`3`, following the vLLM recipe for this model; larger values are not
automatically faster.

vLLM's default rejection sampling keeps the model's output distribution
unchanged, so this speeds up generation without changing what the model
produces (apart from floating-point differences). It does not speed up prompt
processing, and the MTP head uses some additional GPU memory, which reduces
KV-cache capacity.

Higher throughput alone does not prove the drafter is working. Compare the
`vllm:spec_decode_num_accepted_tokens_total` and
`vllm:spec_decode_num_draft_tokens_total` counters on the server's `/metrics`
endpoint before and after some traffic.

### GPU assignment and preflight check

Atlas sets `CUDA_VISIBLE_DEVICES` for each worker to the GPUs in
`GPUConfig(devices=[...])`. Tensor parallelism defaults to the number of
devices listed. If specified explicitly, `tensor_parallel_size` must equal the
number of devices. A physical GPU can be assigned to only one worker.

Before starting a worker, Atlas checks the assigned GPUs with `nvidia-smi`.
By default, it refuses to start when a GPU is already more than 50% occupied.
A GPU with some existing memory use at or below that limit produces a warning
but is allowed.

Configure the limit for an individual worker with
`max_used_memory_fraction`:

```python
gpu = GPUConfig(
    devices=[2, 3],
    max_used_memory_fraction=0.75,
)
```

The value must be greater than `0` and no greater than `1`. Setting it to
`1.0` disables this occupancy safeguard, but does not make an already-full GPU
usable by vLLM.

### Ports

An unspecified port is assigned automatically, starting at `8000`. Workers are
processed in `WORKERS` order; automatic ports skip any explicitly assigned
ports. Explicit duplicate ports are rejected before workers are launched.

For example, the following workers listen on ports `8000` and `8001`:

```python
WORKERS = [
    WorkerConfig(model="model-a", gpu=GPUConfig(devices=[0])),
    WorkerConfig(model="model-b", gpu=GPUConfig(devices=[1]), port=8001),
]
```

Set `host` or `port` on a worker when the defaults (`0.0.0.0` and automatic
assignment) are not appropriate.

## Verify a running server

Use the worker's `served_model_name` in OpenAI-compatible requests. For the
example Qwen worker above:

```bash
curl --fail-with-body --silent --show-error \
  http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "prompt": "Reply with exactly: Atlas is working.",
    "max_tokens": 16,
    "temperature": 0
  }'
```

A successful response contains `Atlas is working.` in its generated text.

## Benchmarking

`benchmark/benchmark.py` launches Atlas workers for one serving variant
(for example `baseline`, `mtp`, or `mtp_flashinfer`) and records prompt
processing and generation measurements across prompt lengths and
concurrency levels. `benchmark/benchmark.ipynb` analyzes and plots the
results. Install the extra analysis dependencies first:

```bash
uv sync --locked --group benchmark
```

Run the whole suite from the repository root. It starts in the background
and prints the suite PID and log path:

```bash
./run_benchmark.sh
tail -f benchmark-results/suite-<timestamp>.log
```

Or run a single variant:

```bash
uv run python benchmark/benchmark.py --variant baseline
```

The selected GPUs (`--gpu-pairs`, default `0-1,2-3,4-5`) and ports
`8000`-`8002` must be free; the benchmark aborts rather than replace a
running server. Results go to `benchmark-results/<run id>/`, which is not
committed. Stop a run with `kill <pid>`, not `kill -9`, so its workers
shut down cleanly and release the GPUs. Variants, output files, and
caveats are documented in the module docstring of `benchmark/benchmark.py`.

## Troubleshooting

### Multiple CUDA versions installed

A machine can have several CUDA toolkits installed. `nvidia-smi` reports the
CUDA version supported by the NVIDIA driver, while FlashInfer uses the `nvcc`
compiler found first on `PATH`; the two versions can differ.

For example, this machine reported CUDA 13 in `nvidia-smi`, but `/usr/bin/nvcc`
was CUDA 11.5. FlashInfer requires CUDA 12 or later, so its runtime kernel
compilation failed. Select the intended toolkit before starting Atlas:

```bash
export CUDA_HOME=/usr/local/cuda-13.1
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

nvcc --version
uv run atlas
```

Confirm that `nvcc --version` reports CUDA 12 or newer. Adjust
`/usr/local/cuda-13.1` to the CUDA toolkit you intend to use.
