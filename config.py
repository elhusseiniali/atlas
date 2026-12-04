"""atlas worker configuration.

Edit this file to describe the model(s) you want to serve, then run
``uv run atlas`` from this directory. Each `atlas.schema.WorkerConfig`
becomes one vLLM server worker on its own GPU set and port.
"""

from atlas.schema import (
    APIConfig,
    CacheConfig,
    GPUConfig,
    SpeculativeConfig,
    WorkerConfig,
)


def qwen_worker(devices: list[int]) -> WorkerConfig:
    """Build a Qwen3.8-27B worker on one NVLink GPU pair.

    Qwen3.8-27B is a 27B BF16 multimodal model. Its ~52 GiB of weights do
    not fit on one 46 GiB A40, so each worker shards it over two GPUs.
    MTP speculative decoding with the FlashInfer attention backend was the
    fastest lossless setting in benchmark.py (about 2.7x the baseline's
    generation speed); prefix caching is also lossless. The KV cache stays
    BF16, so outputs are suitable for generating training data.

    Parameters
    ----------
    devices : list[int]
        Physical GPU indices of one NVLink-connected pair.

    Returns
    -------
    atlas.schema.WorkerConfig
        Worker configuration for that pair.
    """
    return WorkerConfig(
        model="Qwen/Qwen3.8-27B",
        served_model_name="qwen3.8-27b",
        gpu=GPUConfig(devices=devices),
        gpu_memory_utilization=0.9,
        max_model_len=262144,
        attention_backend="FLASHINFER",
        speculative=SpeculativeConfig(),  # MTP, 3 draft tokens
        cache=CacheConfig(enable_prefix_caching=True),
        api=APIConfig(
            reasoning_parser="qwen3",
            enable_auto_tool_choice=True,
            tool_call_parser="qwen3_coder",
        ),
    )


# Ports are assigned from 8000 in this order: 8000 for GPUs 0-1, 8001 for
# GPUs 2-3, 8002 for GPUs 4-5. Each worker has its own prefix cache, so keep
# a conversation on one port.
WORKERS = [qwen_worker([0, 1]), qwen_worker([2, 3]), qwen_worker([4, 5])]
