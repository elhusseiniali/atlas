"""Tests for programmatic vLLM worker configuration and lifecycle."""

import builtins
import json

import pytest
from pydantic import ValidationError

from atlas import worker as worker_module
from atlas.schema import (
    APIConfig,
    CacheConfig,
    GPUConfig,
    SchedulerConfig,
    SpeculativeConfig,
    WorkerConfig,
)
from atlas.worker import Worker, build_vllm_args

_TENSOR_PARALLEL_SIZE = 2
_MAX_MODEL_LEN = 4096
_SPECULATIVE_TOKENS = 5


def test_build_vllm_args_uses_typed_serving_settings() -> None:
    """Translate supported Atlas settings without raw CLI fragments."""
    config = WorkerConfig(
        model="example/model",
        served_model_name="example",
        port=8000,
        gpu=GPUConfig(devices=[0, 1]),
        scheduler=SchedulerConfig(
            max_num_seqs=64,
            max_num_batched_tokens=8192,
            enable_chunked_prefill=True,
        ),
        cache=CacheConfig(enable_prefix_caching=True),
        api=APIConfig(
            reasoning_parser="qwen3",
            enable_auto_tool_choice=True,
            tool_call_parser="qwen3_coder",
        ),
    )

    assert build_vllm_args(config) == [
        "--model",
        "example/model",
        "--served-model-name",
        "example",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--tensor-parallel-size",
        "2",
        "--dtype",
        "auto",
        "--gpu-memory-utilization",
        "0.9",
        "--max-num-seqs",
        "64",
        "--max-num-batched-tokens",
        "8192",
        "--reasoning-parser",
        "qwen3",
        "--tool-call-parser",
        "qwen3_coder",
        "--enable-chunked-prefill",
        "--enable-prefix-caching",
        "--enable-auto-tool-choice",
    ]


def test_explicitly_disabled_flags_are_sent_as_no_flags() -> None:
    """Send ``--no-`` forms so vLLM's defaults are actually overridden."""
    config = WorkerConfig(
        model="example/model",
        port=8000,
        gpu=GPUConfig(devices=[0]),
        scheduler=SchedulerConfig(
            enable_chunked_prefill=False, async_scheduling=False
        ),
        cache=CacheConfig(enable_prefix_caching=False),
    )

    args = build_vllm_args(config)

    assert "--no-enable-chunked-prefill" in args
    assert "--no-async-scheduling" in args
    assert "--no-enable-prefix-caching" in args
    assert "--enable-chunked-prefill" not in args
    assert "--enable-prefix-caching" not in args


def test_unset_flags_defer_to_vllm() -> None:
    """Emit neither form when a three-state flag is left unset."""
    config = WorkerConfig(
        model="example/model", port=8000, gpu=GPUConfig(devices=[0])
    )

    args = build_vllm_args(config)

    for name in (
        "enable-chunked-prefill",
        "async-scheduling",
        "enable-prefix-caching",
    ):
        assert f"--{name}" not in args
        assert f"--no-{name}" not in args


def test_speculative_config_is_sent_as_one_json_argument() -> None:
    """Serialize speculative settings into vLLM's JSON flag."""
    config = WorkerConfig(
        model="example/model",
        port=8000,
        gpu=GPUConfig(devices=[0]),
        speculative=SpeculativeConfig(
            num_speculative_tokens=_SPECULATIVE_TOKENS
        ),
    )

    args = build_vllm_args(config)

    flag_index = args.index("--speculative-config")
    assert json.loads(args[flag_index + 1]) == {
        "method": "mtp",
        "num_speculative_tokens": _SPECULATIVE_TOKENS,
    }


def test_speculative_decoding_is_off_unless_configured() -> None:
    """Leave speculative decoding disabled when the field is unset."""
    config = WorkerConfig(
        model="example/model", port=8000, gpu=GPUConfig(devices=[0])
    )

    assert "--speculative-config" not in build_vllm_args(config)


def test_attention_backend_is_passed_when_set() -> None:
    """Forward an explicit attention backend to vLLM."""
    config = WorkerConfig(
        model="example/model",
        port=8000,
        gpu=GPUConfig(devices=[0]),
        attention_backend="FLASHINFER",
    )

    args = build_vllm_args(config)

    assert args[args.index("--attention-backend") + 1] == "FLASHINFER"


def test_attention_backend_defers_to_vllm_when_unset() -> None:
    """Let vLLM choose the backend unless one is configured."""
    config = WorkerConfig(
        model="example/model", port=8000, gpu=GPUConfig(devices=[0])
    )

    assert "--attention-backend" not in build_vllm_args(config)


def test_auto_tool_choice_requires_a_tool_call_parser() -> None:
    """Reject the unusable combination while it is still a config error."""
    with pytest.raises(ValidationError, match="requires tool_call_parser"):
        APIConfig(enable_auto_tool_choice=True)


def test_auto_tool_choice_is_accepted_with_a_parser() -> None:
    """Allow automatic tool choice once a parser is configured."""
    config = APIConfig(
        enable_auto_tool_choice=True, tool_call_parser="qwen3_coder"
    )

    assert config.tool_call_parser == "qwen3_coder"


@pytest.mark.parametrize("enabled", [None, True, False])
def test_build_vllm_args_parses_into_vllms_engine_model_field(
    enabled: bool | None,
) -> None:
    """Check the built arguments against vLLM's own server parser.

    vLLM's server parser exposes the model twice: as the optional
    positional ``model_tag``, and as ``--model``. Only ``--model``
    reaches ``ModelConfig`` and selects the weights that are loaded;
    ``model_tag`` is read solely by the ``vllm serve`` CLI wrapper,
    which copies it into ``model``. Atlas calls ``run_server`` directly
    and so bypasses that wrapper, meaning a bare positional would leave
    ``args.model`` at vLLM's default checkpoint while the server still
    advertised the configured ``served_model_name``.

    Comparing `atlas.worker.build_vllm_args` output against a literal
    argument list cannot catch that, since both sides would agree. This
    test parses the arguments instead, and is skipped when vLLM isn't
    installed (as in the GPU-free CI environment).
    """
    pytest.importorskip("vllm")

    from vllm.entrypoints.launchers.cli_args import (  # noqa: PLC0415
        make_arg_parser,
        validate_parsed_serve_args,
    )
    from vllm.utils.argparse_utils import (  # noqa: PLC0415
        FlexibleArgumentParser,
    )

    config = WorkerConfig(
        model="example/model",
        served_model_name="example",
        port=8000,
        gpu=GPUConfig(devices=[0, 1]),
        max_model_len=_MAX_MODEL_LEN,
        attention_backend="FLASHINFER",
        scheduler=SchedulerConfig(
            max_num_seqs=6,
            max_num_batched_tokens=8192,
            max_num_scheduled_tokens=4096,
            enable_chunked_prefill=enabled,
            async_scheduling=enabled,
            scheduling_policy="fcfs",
            stream_interval=2,
        ),
        cache=CacheConfig(
            enable_prefix_caching=enabled,
            kv_cache_memory_bytes=1_000_000,
            cache_dtype="auto",
        ),
        speculative=SpeculativeConfig(),
        api=APIConfig(
            reasoning_parser="qwen3",
            enable_auto_tool_choice=True,
            tool_call_parser="qwen3_coder",
        ),
    )

    parser = make_arg_parser(FlexibleArgumentParser(description="test"))
    args = parser.parse_args(build_vllm_args(config))
    validate_parsed_serve_args(args)

    assert args.model == "example/model"
    assert args.model_tag is None
    assert args.served_model_name == ["example"]
    assert args.tensor_parallel_size == _TENSOR_PARALLEL_SIZE
    assert args.max_model_len == _MAX_MODEL_LEN
    assert args.attention_backend == "FLASHINFER"
    assert args.max_num_seqs == 6  # noqa: PLR2004
    assert args.max_num_batched_tokens == 8192  # noqa: PLR2004
    assert args.max_num_scheduled_tokens == 4096  # noqa: PLR2004
    assert args.enable_chunked_prefill is enabled
    assert args.async_scheduling is enabled
    assert args.enable_prefix_caching is enabled
    assert args.scheduling_policy == "fcfs"
    assert args.stream_interval == 2  # noqa: PLR2004
    assert args.kv_cache_memory_bytes == 1_000_000  # noqa: PLR2004
    assert args.kv_cache_dtype == "auto"
    assert args.speculative_config == {
        "method": "mtp",
        "num_speculative_tokens": 3,
    }
    assert args.reasoning_parser == "qwen3"
    assert args.enable_auto_tool_choice is True
    assert args.tool_call_parser == "qwen3_coder"


def test_serve_worker_logs_startup_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Configure child logging and record an exception before re-raising."""
    calls: dict[str, object] = {}
    messages: list[tuple[str, str]] = []

    class BoundLogger:
        """Logger double that records lifecycle messages."""

        def info(self, message: str) -> None:
            messages.append(("info", message))

        def exception(self, message: str) -> None:
            messages.append(("exception", message))

    class Logger:
        """Logger double that binds one worker name."""

        def bind(self, **kwargs: object) -> BoundLogger:
            calls["worker"] = kwargs["worker"]
            return BoundLogger()

    def fail_uvloop_import(
        name: str,
        globals: object = None,
        locals: object = None,
        fromlist: tuple[object, ...] = (),
        level: int = 0,
    ) -> object:
        if name == "uvloop":
            raise ImportError("uvloop unavailable")
        return original_import(name, globals, locals, fromlist, level)

    def record_logging_configuration(**kwargs: object) -> None:
        calls["logging"] = kwargs

    original_import = builtins.__import__
    monkeypatch.setattr(worker_module, "logger", Logger())
    monkeypatch.setattr(
        worker_module,
        "configure_logging",
        record_logging_configuration,
    )
    monkeypatch.setattr(builtins, "__import__", fail_uvloop_import)
    config = WorkerConfig(
        model="example/model",
        served_model_name="example",
        port=8000,
        gpu=GPUConfig(devices=[0]),
    )

    with pytest.raises(ImportError, match="uvloop unavailable"):
        worker_module._serve_worker(config.model_dump(mode="json"))

    assert calls["logging"] == {"log_file": worker_module.DEFAULT_LOG_FILE}
    assert calls["worker"] == "example"
    assert messages == [
        ("info", "initializing vLLM server with CUDA_VISIBLE_DEVICES=0"),
        ("exception", "vLLM worker failed"),
    ]


def test_worker_spawns_process_without_importing_vllm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pass a serialized schema to a fresh spawned Python process."""
    calls: dict[str, object] = {}

    class Process:
        """Minimal spawned-process double."""

        exitcode = None

        def __init__(self, **kwargs: object) -> None:
            calls["process"] = kwargs

        def start(self) -> None:
            calls["started"] = True

        def is_alive(self) -> bool:
            return True

        def terminate(self) -> None:
            calls["terminated"] = True

        def join(self, timeout: float) -> None:
            calls["timeout"] = timeout

        def kill(self) -> None:
            calls["killed"] = True

    Context = type("Context", (), {"Process": Process})

    monkeypatch.setattr(
        "atlas.worker.multiprocessing.get_context", lambda method: Context()
    )
    worker = Worker(
        WorkerConfig(
            model="example/model", port=8000, gpu=GPUConfig(devices=[2])
        )
    )

    worker.start()

    assert calls["started"] is True
    assert calls["process"]["args"][0]["gpu"]["devices"] == [2]
    assert worker.is_alive() is True
