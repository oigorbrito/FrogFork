"""Docker task execution runtime for single-machine evaluations.

``DockerTaskRuntime`` runs each task attempt in one local container through a
docker-compatible CLI (Docker Engine, Docker Desktop or Podman). It replaces
only the transport of :class:`KubernetesTaskRuntime`: creating the container,
running commands in it, isolating its network, recreating and removing it.
Command execution, repository detection, patch capture, grading and the GNU
coreutils and Python bootstrap are inherited unchanged.

The container gets the same protections as the fork's task pods where Docker
has an equivalent: ``NET_RAW`` dropped, ``no-new-privileges``, Docker's default
seccomp profile, no Kubernetes credentials, CPU and memory limits and a
lifetime. Docker has no portable per-container disk limit, so the 20G
``ephemeral-storage`` limit of the pod does not apply here.

``no-network`` tasks are disconnected from every container network after
setup and then probed with the same egress check as the Kubernetes runtime;
an attempt stops if any probe target is still reachable.
"""

from __future__ import annotations

import json
import logging
import math
import shutil
import subprocess
import time
from typing import Any

from frognano.config import DockerConfig
from frognano.runtimes.errors import CommandTimeoutError, PodExecutionError
from frognano.runtimes.kubernetes import KubernetesTaskRuntime, _pod_name, _run_label

# Extra time the host allows the docker CLI itself beyond a command's timeout.
_CLI_GRACE_SEC = 30
_CONTROL_TIMEOUT_SEC = 60
# Messages the docker and podman CLIs print when the container, not the
# command, is the problem. The wrapped command's own output never starts with
# these because the runtime's wrapper scripts print nothing before running.
_TRANSPORT_ERROR_PREFIXES = (
    "error response from daemon",
    "error: no such container",
    "error: can only create exec sessions on running containers",
    "cannot connect to the docker daemon",
    "error during connect",
)
_KEEPALIVE = 'trap "exit 0" TERM INT; sleep "$1" & wait "$!"'


class DockerTaskRuntime(KubernetesTaskRuntime):
    def __init__(
        self,
        task: dict[str, Any],
        config: DockerConfig,
        *,
        run_id: str,
        logger: logging.Logger | None = None,
    ) -> None:
        self.docker_config = config
        super().__init__(
            task, config, run_id=run_id, logger=logger  # type: ignore[arg-type]
        )

    # Transport -----------------------------------------------------------

    def _load_clients(self) -> None:
        cli = self.docker_config.cli
        resolved = shutil.which(cli)
        if resolved is None:
            raise RuntimeError(
                f"container CLI {cli!r} was not found; install Docker or set "
                "docker.cli to a docker-compatible CLI such as podman"
            )
        self._cli = resolved
        self.namespace = "docker"

    def _docker(
        self,
        arguments: list[str],
        *,
        timeout: float = _CONTROL_TIMEOUT_SEC,
        input_text: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        try:
            return subprocess.run(
                [self._cli, *arguments],
                input=input_text,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise PodExecutionError(
                f"{self.docker_config.cli} {arguments[0]} timed out after "
                f"{timeout:g}s"
            ) from exc
        except OSError as exc:
            raise PodExecutionError(
                f"could not run {self.docker_config.cli}: {exc}"
            ) from exc

    def _create_pod(self) -> None:
        from kubernetes.utils.quantity import parse_quantity

        resources = self.task.get("resources") or {}
        cpu = resources.get("cpu_limit", resources.get("cpu") or "0.5")
        memory = str(
            self.docker_config.memory_limit
            or resources.get("memory_limit")
            or resources.get("memory")
            or "8G"
        )
        memory_bytes = int(parse_quantity(_quantity(memory)))
        if memory_bytes <= 0:
            raise ValueError("memory_limit must be positive")
        lifetime = self.docker_config.container_lifetime_sec or (
            int(self.task["agent_timeout_sec"])
            + int(self.task["verifier_timeout_sec"])
            + 600
        )
        labels = {
            "app.kubernetes.io/name": "frognano-eval",
            "app.kubernetes.io/component": "leaf",
            "frognano-run": _run_label(self.pod_name),
            **self.docker_config.labels,
        }
        arguments = [
            "run",
            "--detach",
            "--name",
            self.pod_name,
            "--pull",
            self.docker_config.pull,
            "--network",
            self.docker_config.network,
            "--workdir",
            str(self.task["repo_path"]),
            "--memory",
            f"{memory_bytes}b",
            "--cap-drop",
            "NET_RAW",
            "--entrypoint",
            "/bin/sh",
        ]
        if cpu is not None:
            arguments += ["--cpus", str(_cpus(str(cpu)))]
        if not self.docker_config.allow_privilege_escalation:
            arguments += ["--security-opt", "no-new-privileges"]
        if self.docker_config.pids_limit:
            arguments += ["--pids-limit", str(self.docker_config.pids_limit)]
        for key, value in labels.items():
            arguments += ["--label", f"{key}={value}"]
        for key, value in dict(self.task.get("environment_env") or {}).items():
            arguments += ["--env", f"{key}={value}"]
        arguments += [
            str(self.task["docker_image"]),
            "-c",
            _KEEPALIVE,
            "frognano-keepalive",
            str(int(lifetime)),
        ]
        self.logger.info("Creating container %s", self.pod_name)
        result = self._docker(arguments, timeout=self.docker_config.start_timeout_sec)
        if result.returncode != 0:
            raise RuntimeError(
                f"could not start container {self.pod_name} "
                f"({result.returncode}): {result.stderr.strip()[-2000:]}"
            )
        deadline = time.monotonic() + self.docker_config.start_timeout_sec
        while True:
            state = self._inspect()
            status = str((state or {}).get("Status") or "")
            if status == "running":
                break
            if status in {"exited", "dead"} or state is None:
                raise RuntimeError(
                    f"container {self.pod_name} stopped before it was ready: "
                    f"{self._pod_status_detail()}"
                )
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"container {self.pod_name} did not become ready: "
                    f"{self._pod_status_detail()}"
                )
            time.sleep(1)
        self._bootstrap_executor()
        self._initialize()
        if self.task.get("agent_network_mode") == "no-network":
            self._enable_network_isolation()

    def _exec(
        self,
        command: list[str],
        *,
        timeout: float,
        operation: str,
        input_text: str | None = None,
    ) -> tuple[str, int]:
        if timeout <= 0:
            raise ValueError("command timeout must be positive")
        context = f"{operation} in container {self.pod_name}"
        arguments = ["exec"]
        if input_text is not None:
            arguments.append("--interactive")
        arguments += [self.pod_name, *command]
        try:
            completed = subprocess.run(
                [self._cli, *arguments],
                input=input_text,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout + _CLI_GRACE_SEC,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            output = _text(exc.output)
            raise CommandTimeoutError(
                f"{context} timed out after {timeout}s; "
                f"{self._pod_status_detail()}\nOutput:\n{output[-2000:]}",
                output=output,
            ) from exc
        except OSError as exc:
            raise PodExecutionError(f"{context} could not start: {exc}") from exc
        output = completed.stdout or ""
        if completed.returncode != 0 and _is_transport_error(output):
            raise PodExecutionError(
                f"{context} transport failed: {output.strip()[-2000:]}; "
                f"{self._pod_status_detail()}"
            )
        return output, completed.returncode

    def _inspect(self) -> dict[str, Any] | None:
        result = self._docker(["inspect", "--format", "{{json .State}}", self.pod_name])
        if result.returncode != 0:
            return None
        try:
            state = json.loads(result.stdout.strip() or "null")
        except json.JSONDecodeError:
            return None
        return state if isinstance(state, dict) else None

    def _pod_status_detail(self) -> str:
        try:
            state = self._inspect()
        except PodExecutionError as exc:
            return f"container status unavailable: {exc}"
        if state is None:
            return "container not found"
        detail = [f"status={state.get('Status')}"]
        for key in ("ExitCode", "OOMKilled", "Error"):
            if state.get(key) not in (None, "", 0, False):
                detail.append(f"{key}={state.get(key)}")
        return "container " + " ".join(detail)

    def _enable_network_isolation(self) -> None:
        result = self._docker(
            [
                "inspect",
                "--format",
                "{{json .NetworkSettings.Networks}}",
                self.pod_name,
            ]
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"could not list networks of container {self.pod_name}: "
                f"{result.stderr.strip()[-2000:]}"
            )
        try:
            networks = json.loads(result.stdout.strip() or "{}") or {}
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"unreadable network list for container {self.pod_name}"
            ) from exc
        for network in sorted(networks):
            disconnect = self._docker(
                ["network", "disconnect", "--force", network, self.pod_name]
            )
            if disconnect.returncode != 0:
                raise RuntimeError(
                    f"could not disconnect container {self.pod_name} from "
                    f"{network}: {disconnect.stderr.strip()[-2000:]}"
                )
        self._verify_network_isolation()

    def recreate(self, *, verifier: bool = False) -> None:
        if self.docker_config.keep_containers:
            self.logger.warning(
                "Removing container %s for recreation despite keep_containers; "
                "old execution must stop before replay",
                self.pod_name,
            )
        self._delete_resources()
        if self._inspect() is not None:
            raise TimeoutError(
                f"container {self.pod_name} was not removed for recovery"
            )
        self._recovery_count += 1
        self.pod_name = _pod_name(
            self._pod_prefix,
            str(self.task["instance_id"]),
            f"{self._run_id}-recovery-{self._recovery_count}",
        )
        self._network_policy_name = f"{self.pod_name}-deny-egress"
        self._verifier_mode = verifier
        self._create_pod()

    def close(self) -> None:
        if self.docker_config.keep_containers:
            self.logger.info("Keeping container %s", self.pod_name)
            return
        self._delete_resources()

    def _delete_resources(self, *, grace_period_seconds: int = 0) -> None:
        try:
            result = self._docker(["rm", "--force", self.pod_name])
        except PodExecutionError as exc:
            self.logger.warning("Failed to remove container: %s", exc)
            return
        if result.returncode != 0 and "no such container" not in (
            result.stderr.lower()
        ):
            self.logger.warning(
                "Failed to remove container %s: %s",
                self.pod_name,
                result.stderr.strip()[-2000:],
            )


def _is_transport_error(output: str) -> bool:
    first_line = output.lstrip().splitlines()[0].lower() if output.strip() else ""
    return first_line.startswith(_TRANSPORT_ERROR_PREFIXES)


def _quantity(value: str) -> str:
    """Accept Docker-style sizes (``8g``) as well as Kubernetes quantities."""
    text = value.strip()
    lowered = text.lower()
    for suffix, unit in (("gb", "G"), ("mb", "M"), ("kb", "K")):
        if lowered.endswith(suffix):
            text = text[: -len(suffix)] + unit
            break
    else:
        if lowered[-1:] in {"g", "m", "k"} and lowered[:-1].replace(".", "").isdigit():
            text = text[:-1] + text[-1].upper()
    if text[-1:] in {"G", "M", "K"} and text[:-1].replace(".", "").isdigit():
        return f"{text}i"
    return text


def _cpus(value: str) -> float:
    text = value.strip()
    cpus = float(text[:-1]) / 1000 if text.endswith("m") else float(text)
    if not math.isfinite(cpus) or cpus <= 0:
        raise ValueError(f"invalid CPU limit: {value!r}")
    return cpus


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


__all__ = ["DockerTaskRuntime"]
