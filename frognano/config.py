from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from typing import Any

DEFAULT_MAX_TOKENS_PER_TURN = 8192

_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        expanded = _ENV_RE.sub(
            lambda match: os.environ.get(match.group(1)) or match.group(2) or "",
            value,
        )
        return os.path.expanduser(os.path.expandvars(expanded))
    if isinstance(value, list):
        return [_expand(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    return value


@dataclass(frozen=True)
class ModelConfig:
    name: str
    base_url: str
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = 0.6
    max_tokens_per_turn: int | None = DEFAULT_MAX_TOKENS_PER_TURN
    timeout_sec: int = 7200
    max_retries: int = 5
    parallel_tool_calls: bool = True
    extra_body: dict[str, Any] = field(default_factory=dict)
    reasoning_history_field: str = "reasoning_content"
    max_concurrent_requests: int | None = None

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ModelConfig":
        name = str(value.get("name") or "").strip()
        base_url = str(value.get("base_url") or "").strip()
        if not name or not base_url:
            raise ValueError("model.name and model.base_url are required")
        max_tokens = value.get("max_tokens_per_turn", DEFAULT_MAX_TOKENS_PER_TURN)
        reasoning_field = str(
            value.get("reasoning_history_field") or "reasoning_content"
        ).strip()
        if reasoning_field not in {"reasoning_content", "reasoning"}:
            raise ValueError(
                "model.reasoning_history_field must be reasoning_content or reasoning"
            )
        concurrency = value.get("max_concurrent_requests")
        if concurrency in ("", None):
            concurrency = None
        else:
            concurrency = int(concurrency)
            if concurrency <= 0:
                raise ValueError("model.max_concurrent_requests must be positive")
        return cls(
            name=name,
            base_url=base_url.rstrip("/"),
            api_key_env=str(value.get("api_key_env") or "OPENAI_API_KEY"),
            temperature=float(value.get("temperature", 0.6)),
            max_tokens_per_turn=(
                None if max_tokens in (None, 0, "0") else int(max_tokens)
            ),
            timeout_sec=int(value.get("timeout_sec", 7200)),
            max_retries=int(value.get("max_retries", 5)),
            parallel_tool_calls=bool(value.get("parallel_tool_calls", True)),
            extra_body=dict(value.get("extra_body") or {}),
            reasoning_history_field=reasoning_field,
            max_concurrent_requests=concurrency,
        )


@dataclass(frozen=True)
class KubernetesConfig:
    namespace: str = "default"
    context: str | None = None
    kubeconfig: str | None = None
    image_registry: str | None = None
    memory_limit: str | None = None
    pod_lifetime_sec: int | None = None
    service_account: str | None = None
    pull_secret: str | None = None
    automount_service_account_token: bool = False
    allow_privilege_escalation: bool = False
    pod_start_timeout_sec: int = 900
    keep_pods: bool = False
    labels: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "KubernetesConfig":
        config = cls(
            namespace=str(value.get("namespace") or "default"),
            context=value.get("context"),
            kubeconfig=value.get("kubeconfig"),
            image_registry=(
                str(value["image_registry"]).rstrip("/")
                if value.get("image_registry")
                else None
            ),
            memory_limit=_optional_string(value.get("memory_limit")),
            pod_lifetime_sec=(
                int(value["pod_lifetime_sec"])
                if value.get("pod_lifetime_sec") is not None
                else None
            ),
            service_account=value.get("service_account"),
            pull_secret=value.get("pull_secret"),
            automount_service_account_token=_bool(
                value.get("automount_service_account_token", False)
            ),
            allow_privilege_escalation=_bool(
                value.get("allow_privilege_escalation", False)
            ),
            pod_start_timeout_sec=int(value.get("pod_start_timeout_sec", 900)),
            keep_pods=bool(value.get("keep_pods", False)),
            labels={
                str(key): str(item)
                for key, item in dict(value.get("labels") or {}).items()
            },
        )
        if config.pod_lifetime_sec is not None and config.pod_lifetime_sec <= 0:
            raise ValueError("pod_lifetime_sec must be positive")
        return config


@dataclass(frozen=True)
class DockerConfig:
    """Settings for ``runtime: docker``, which runs each attempt in one local
    container through a docker-compatible CLI instead of a Kubernetes pod."""

    cli: str = "docker"
    network: str = "bridge"
    image_registry: str | None = None
    memory_limit: str | None = None
    container_lifetime_sec: int | None = None
    pull: str = "missing"
    allow_privilege_escalation: bool = False
    pids_limit: int | None = 4096
    start_timeout_sec: int = 900
    keep_containers: bool = False
    labels: dict[str, str] = field(default_factory=dict)

    @property
    def namespace(self) -> str:
        """Stands in for the Kubernetes namespace in shared runtime messages."""
        return "docker"

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "DockerConfig":
        pull = str(value.get("pull") or "missing").strip().lower()
        if pull not in {"always", "missing", "never"}:
            raise ValueError("docker.pull must be always, missing or never")
        network = str(value.get("network") or "bridge").strip()
        if network in {"host", "none"} or network.startswith("container:"):
            raise ValueError(
                "docker.network must be a bridge-type network; use "
                "agent_network_mode for isolation"
            )
        pids_limit = value.get("pids_limit", 4096)
        config = cls(
            cli=str(value.get("cli") or "docker").strip(),
            network=network,
            image_registry=(
                str(value["image_registry"]).rstrip("/")
                if value.get("image_registry")
                else None
            ),
            memory_limit=_optional_string(value.get("memory_limit")),
            container_lifetime_sec=(
                int(value["container_lifetime_sec"])
                if value.get("container_lifetime_sec") is not None
                else None
            ),
            pull=pull,
            allow_privilege_escalation=_bool(
                value.get("allow_privilege_escalation", False)
            ),
            pids_limit=None if pids_limit in (None, 0, "0") else int(pids_limit),
            start_timeout_sec=int(value.get("start_timeout_sec", 900)),
            keep_containers=_bool(value.get("keep_containers", False)),
            labels={
                str(key): str(item)
                for key, item in dict(value.get("labels") or {}).items()
            },
        )
        if not config.cli:
            raise ValueError("docker.cli must be non-empty")
        if (
            config.container_lifetime_sec is not None
            and config.container_lifetime_sec <= 0
        ):
            raise ValueError("container_lifetime_sec must be positive")
        if config.pids_limit is not None and config.pids_limit < 0:
            raise ValueError("pids_limit cannot be negative")
        if config.start_timeout_sec <= 0:
            raise ValueError("start_timeout_sec must be positive")
        return config


RUNTIMES = ("kubernetes", "docker")


@dataclass(frozen=True)
class WandbConfig:
    entity: str
    project: str
    base_url: str = "https://api.wandb.ai"
    api_key_env: str = "WANDB_API_KEY"
    name: str | None = None
    group: str | None = None
    run_id: str | None = None
    tags: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "WandbConfig":
        entity = str(value.get("entity") or "").strip()
        project = str(value.get("project") or "").strip()
        if not entity or not project:
            raise ValueError("wandb.entity and wandb.project are required")
        return cls(
            entity=entity,
            project=project,
            base_url=str(value.get("base_url") or "https://api.wandb.ai").rstrip("/"),
            api_key_env=str(value.get("api_key_env") or "WANDB_API_KEY"),
            name=_optional_string(value.get("name")),
            group=_optional_string(value.get("group")),
            run_id=_optional_string(value.get("run_id")),
            tags=tuple(str(tag) for tag in value.get("tags") or ()),
        )


@dataclass(frozen=True)
class EvalConfig:
    dataset: str
    output_dir: Path
    model: ModelConfig
    kubernetes: KubernetesConfig
    runtime: str = "kubernetes"
    docker: DockerConfig = field(default_factory=DockerConfig)
    image_digest_lock: Path | None = None
    task_ids: tuple[str, ...] = ()
    num_tasks: int | None = None
    seed: int = 42
    seeds_per_task: int = 1
    max_workers: int = 1
    max_workers_per_seed: int | None = None
    max_attempts: int = 2
    max_steps: int = 100
    max_context_tokens: int = 65536
    max_total_time_sec: int | None = None
    resume: bool = True
    resume_retry_error_contains: str | None = None
    cache_dir: Path = Path("~/.cache/frognano/harbor").expanduser()
    wandb: WandbConfig | None = None

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "EvalConfig":
        dataset = str(value.get("dataset") or "").strip()
        if not dataset:
            raise ValueError("dataset is required")
        num_tasks = value.get("num_tasks")
        max_workers_per_seed = value.get("max_workers_per_seed")
        max_total_time = value.get("max_total_time_sec")
        resume_retry_error_contains = value.get("resume_retry_error_contains")
        if resume_retry_error_contains is not None and (
            not isinstance(resume_retry_error_contains, str)
            or not resume_retry_error_contains.strip()
        ):
            raise ValueError("resume_retry_error_contains must be a non-empty string")
        wandb = value.get("wandb")
        config = cls(
            dataset=dataset,
            output_dir=Path(str(value.get("output_dir") or "eval-results")),
            model=ModelConfig.from_dict(dict(value.get("model") or {})),
            kubernetes=KubernetesConfig.from_dict(dict(value.get("kubernetes") or {})),
            runtime=str(value.get("runtime") or "kubernetes").strip().lower(),
            docker=DockerConfig.from_dict(dict(value.get("docker") or {})),
            image_digest_lock=(
                _resolve_image_digest_lock(str(value["image_digest_lock"]))
                if value.get("image_digest_lock")
                else None
            ),
            task_ids=tuple(str(item) for item in value.get("task_ids") or ()),
            num_tasks=None if num_tasks is None else int(num_tasks),
            seed=int(value.get("seed", 42)),
            seeds_per_task=int(value.get("seeds_per_task", 1)),
            max_workers=int(value.get("max_workers", 1)),
            max_workers_per_seed=(
                None if max_workers_per_seed is None else int(max_workers_per_seed)
            ),
            max_attempts=int(value.get("max_attempts", 2)),
            max_steps=int(value.get("max_steps", 100)),
            max_context_tokens=int(value.get("max_context_tokens", 65536)),
            max_total_time_sec=(
                None if max_total_time is None else int(max_total_time)
            ),
            resume=bool(value.get("resume", True)),
            resume_retry_error_contains=resume_retry_error_contains,
            cache_dir=Path(str(value.get("cache_dir") or "~/.cache/frognano/harbor")),
            wandb=(
                WandbConfig.from_dict(dict(wandb)) if isinstance(wandb, dict) else None
            ),
        )
        if config.runtime not in RUNTIMES:
            raise ValueError(f"runtime must be one of {', '.join(RUNTIMES)}")
        for name in (
            "seeds_per_task",
            "max_workers",
            "max_attempts",
            "max_steps",
        ):
            if getattr(config, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if config.max_workers_per_seed is not None:
            if config.max_workers_per_seed <= 0:
                raise ValueError("max_workers_per_seed must be positive")
            if config.max_workers_per_seed * config.seeds_per_task > config.max_workers:
                raise ValueError(
                    "max_workers must be at least "
                    "max_workers_per_seed * seeds_per_task"
                )
        if config.num_tasks is not None and config.num_tasks < 0:
            raise ValueError("num_tasks cannot be negative")
        if (
            config.max_total_time_sec is not None
            and not 60 <= config.max_total_time_sec <= 10800
        ):
            raise ValueError("max_total_time_sec must be between 60 and 10800")
        if config.resume_retry_error_contains is not None and not config.resume:
            raise ValueError("resume_retry_error_contains requires resume: true")
        return config

    @property
    def image_registry(self) -> str | None:
        """Image mirror of the selected runtime."""
        if self.runtime == "docker":
            return self.docker.image_registry
        return self.kubernetes.image_registry


def _bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"", "0", "false", "no", "off"}:
        return False
    raise ValueError(f"expected a boolean value, got {value!r}")


def _optional_string(value: Any) -> str | None:
    text = str(value or "").strip()
    return text or None


def _resolve_image_digest_lock(value: str) -> Path:
    path = Path(value)
    if path.is_file() or path.is_absolute() or path.parent != Path(".") or path.suffix:
        return path
    packaged = files("frognano.configs.eval.image_locks").joinpath(f"{value}.json")
    return Path(str(packaged)) if packaged.is_file() else path


def load_config(path: str | Path) -> EvalConfig:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required; install FrogNano") from exc
    raw = yaml.safe_load(_read_config(path))
    if not isinstance(raw, dict):
        raise ValueError("evaluation config must be a YAML object")
    return EvalConfig.from_dict(_expand(raw))


def _read_config(path: str | Path) -> str:
    candidate = Path(path)
    if candidate.is_file():
        return candidate.read_text(encoding="utf-8")
    name = str(path)
    if candidate.name == name:
        filename = name if name.endswith(".yaml") else f"{name}.yaml"
        packaged = files("frognano.configs.eval").joinpath(filename)
        if packaged.is_file():
            return packaged.read_text(encoding="utf-8")
    raise FileNotFoundError(f"evaluation config does not exist: {path}")
