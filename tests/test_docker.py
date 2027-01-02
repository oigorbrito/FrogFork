"""Docker runtime: container protections, transport and lifecycle.

Most tests drive a fake docker CLI that records its arguments and runs
``exec`` commands on the host. The tests marked ``real_docker`` use a real
daemon and run only when ``FROGNANO_DOCKER_TESTS=1`` is set.
"""

import json
import logging
import os
import shutil
import stat
import sys
from pathlib import Path

import pytest

from frognano import runner
from frognano.cli import build_parser
from frognano.config import DockerConfig, EvalConfig
from frognano.runtimes import docker as module
from frognano.runtimes.docker import DockerTaskRuntime, _cpus, _quantity
from frognano.runtimes.errors import CommandTimeoutError, PodExecutionError

FAKE_DOCKER = r"""
import json, os, subprocess, sys, time
from pathlib import Path

state = Path(os.environ["FAKE_DOCKER_STATE"])
state.mkdir(parents=True, exist_ok=True)
with open(state / "calls.jsonl", "a", encoding="utf-8") as log:
    log.write(json.dumps(sys.argv[1:]) + "\n")
args = sys.argv[1:]
mode = (state / "mode").read_text() if (state / "mode").exists() else ""
command = args[0]
if command == "run":
    name = args[args.index("--name") + 1]
    (state / f"{name}.running").write_text("")
    print("0123456789ab")
elif command == "inspect":
    name = args[-1]
    running = (state / f"{name}.running").exists()
    if not running:
        print(f"Error: No such object: {name}", file=sys.stderr)
        sys.exit(1)
    if ".State" in args[args.index("--format") + 1]:
        status = "exited" if mode == "exits" else "running"
        print(json.dumps({"Status": status, "ExitCode": 0}))
    else:
        print(json.dumps({"bridge": {}, "extra": {}}))
elif command == "network":
    if mode == "disconnect-fails":
        print("Error response from daemon: not connected", file=sys.stderr)
        sys.exit(1)
elif command == "rm":
    name = args[-1]
    if mode == "rm-keeps":
        sys.exit(0)
    target = state / f"{name}.running"
    if not target.exists():
        print(f"Error response from daemon: No such container: {name}", file=sys.stderr)
        sys.exit(1)
    target.unlink()
elif command == "exec":
    if mode == "gone":
        print("Error response from daemon: container x is not running")
        sys.exit(1)
    rest = args[1:]
    if rest and rest[0] == "--interactive":
        rest = rest[1:]
    if mode == "hang":
        time.sleep(30)
    completed = subprocess.run(rest[1:], stdin=sys.stdin)
    sys.exit(completed.returncode)
else:
    sys.exit(2)
"""


@pytest.fixture
def fake_cli(tmp_path, monkeypatch):
    state = tmp_path / "docker-state"
    cli = tmp_path / "bin" / "docker"
    cli.parent.mkdir()
    cli.write_text(f"#!{sys.executable}\n{FAKE_DOCKER}", encoding="utf-8")
    cli.chmod(cli.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("FAKE_DOCKER_STATE", str(state))
    return SimpleCli(cli, state)


class SimpleCli:
    def __init__(self, path: Path, state: Path) -> None:
        self.path = path
        self.state = state

    def calls(self, command=None):
        log = self.state / "calls.jsonl"
        if not log.exists():
            return []
        calls = [json.loads(line) for line in log.read_text().splitlines()]
        return [call for call in calls if command is None or call[0] == command]

    def mode(self, value: str) -> None:
        self.state.mkdir(parents=True, exist_ok=True)
        (self.state / "mode").write_text(value)


def _task(**overrides):
    task = {
        "instance_id": "demo__task-1",
        "docker_image": "example:1",
        "repo_path": "/workspace/project",
        "agent_timeout_sec": 600,
        "verifier_timeout_sec": 300,
        "resources": {"cpu": "0.5", "memory": "8G"},
        "environment_env": {"LANG": "C.UTF-8"},
    }
    task.update(overrides)
    return task


def _runtime(fake_cli, tmp_path, config=None, **task):
    runtime = object.__new__(DockerTaskRuntime)
    runtime.docker_config = config or DockerConfig(cli=str(fake_cli.path))
    runtime.config = runtime.docker_config
    runtime.task = _task(**task)
    runtime.namespace = "docker"
    runtime.pod_name = "frognano-demo-task-1"
    runtime.logger = logging.getLogger(__name__)
    runtime._pod_prefix = "frognano"
    runtime._run_id = "0-1-abc"
    runtime._recovery_count = 0
    runtime._verifier_mode = False
    runtime._network_policy_name = "unused"
    runtime._command_output_root = str(tmp_path / "commands")
    runtime._load_clients()
    return runtime


def _created(runtime):
    runtime._bootstrap_executor = lambda: None
    runtime._initialize = lambda: None
    runtime._verify_network_isolation = lambda: runtime.__dict__.setdefault(
        "verified", True
    )
    runtime._create_pod()


def _option(arguments, flag):
    return [arguments[i + 1] for i, value in enumerate(arguments) if value == flag]


# Container protections -------------------------------------------------------


def test_container_gets_pod_protections_and_limits(fake_cli, tmp_path) -> None:
    runtime = _runtime(fake_cli, tmp_path)

    _created(runtime)

    (run,) = fake_cli.calls("run")
    assert _option(run, "--cap-drop") == ["NET_RAW"]
    assert _option(run, "--security-opt") == ["no-new-privileges"]
    assert _option(run, "--memory") == [f"{8 * 1024**3}b"]
    assert _option(run, "--cpus") == ["0.5"]
    assert _option(run, "--pids-limit") == ["4096"]
    assert _option(run, "--network") == ["bridge"]
    assert _option(run, "--pull") == ["missing"]
    assert _option(run, "--workdir") == ["/workspace/project"]
    assert _option(run, "--env") == ["LANG=C.UTF-8"]
    assert "frognano-run=" + module._run_label(runtime.pod_name) in _option(
        run, "--label"
    )
    assert "--privileged" not in run
    # Image, keepalive script and a lifetime of agent + verifier + 600 s.
    image = run.index("example:1")
    assert run[image + 1 :] == [
        "-c",
        module._KEEPALIVE,
        "frognano-keepalive",
        str(600 + 300 + 600),
    ]


def test_privilege_escalation_and_pid_limit_can_be_opted_out(
    fake_cli, tmp_path
) -> None:
    config = DockerConfig(
        cli=str(fake_cli.path),
        allow_privilege_escalation=True,
        pids_limit=None,
        container_lifetime_sec=120,
        memory_limit="2g",
    )
    runtime = _runtime(fake_cli, tmp_path, config, resources={"cpu_limit": None})

    _created(runtime)

    (run,) = fake_cli.calls("run")
    assert "--security-opt" not in run
    assert "--pids-limit" not in run
    assert "--cpus" not in run
    assert _option(run, "--memory") == [f"{2 * 1024**3}b"]
    assert run[-1] == "120"


def test_container_that_stops_before_ready_is_reported(fake_cli, tmp_path) -> None:
    fake_cli.mode("exits")
    runtime = _runtime(fake_cli, tmp_path)

    with pytest.raises(RuntimeError, match="stopped before it was ready"):
        _created(runtime)


def test_missing_cli_is_reported(tmp_path) -> None:
    runtime = object.__new__(DockerTaskRuntime)
    runtime.docker_config = DockerConfig(cli=str(tmp_path / "no-docker"))

    with pytest.raises(RuntimeError, match="was not found"):
        runtime._load_clients()


# Network isolation ------------------------------------------------------------


def test_no_network_task_is_disconnected_and_verified(fake_cli, tmp_path) -> None:
    runtime = _runtime(fake_cli, tmp_path, agent_network_mode="no-network")

    _created(runtime)

    disconnects = fake_cli.calls("network")
    assert sorted(call[3] for call in disconnects) == ["bridge", "extra"]
    assert all(call[:3] == ["network", "disconnect", "--force"] for call in disconnects)
    assert runtime.verified is True


def test_public_task_keeps_its_network(fake_cli, tmp_path) -> None:
    runtime = _runtime(fake_cli, tmp_path, agent_network_mode="public")

    _created(runtime)

    assert fake_cli.calls("network") == []
    assert "verified" not in runtime.__dict__


def test_failed_disconnect_stops_the_attempt(fake_cli, tmp_path) -> None:
    runtime = _runtime(fake_cli, tmp_path, agent_network_mode="no-network")
    fake_cli.mode("disconnect-fails")

    with pytest.raises(RuntimeError, match="could not disconnect"):
        _created(runtime)


# Transport --------------------------------------------------------------------


def test_exec_returns_combined_output_and_exit_code(fake_cli, tmp_path) -> None:
    runtime = _runtime(fake_cli, tmp_path)

    output, code = runtime._exec(
        ["/bin/sh", "-c", "printf out; printf err >&2; exit 3"],
        timeout=10,
        operation="test",
    )

    assert (output, code) == ("outerr", 3)


def test_exec_passes_input_interactively(fake_cli, tmp_path) -> None:
    runtime = _runtime(fake_cli, tmp_path)

    output, code = runtime._exec(
        ["/bin/sh", "-c", "cat"], timeout=10, operation="test", input_text="payload"
    )

    assert (output, code) == ("payload", 0)
    assert fake_cli.calls("exec")[-1][1] == "--interactive"


def test_exec_reports_a_gone_container_as_transport_failure(fake_cli, tmp_path) -> None:
    runtime = _runtime(fake_cli, tmp_path)
    fake_cli.mode("gone")

    with pytest.raises(PodExecutionError, match="transport failed"):
        runtime._exec(["true"], timeout=10, operation="test")


def test_exec_times_out(fake_cli, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(module, "_CLI_GRACE_SEC", 0.5)
    runtime = _runtime(fake_cli, tmp_path)
    fake_cli.mode("hang")

    with pytest.raises(CommandTimeoutError, match="timed out"):
        runtime._exec(["true"], timeout=0.5, operation="test")


def test_exec_rejects_non_positive_timeout(fake_cli, tmp_path) -> None:
    runtime = _runtime(fake_cli, tmp_path)

    with pytest.raises(ValueError, match="positive"):
        runtime._exec(["true"], timeout=0, operation="test")


@pytest.mark.skipif(shutil.which("sha256sum") is None, reason="needs coreutils")
def test_file_backed_commands_and_copies_work_over_docker_exec(
    fake_cli, tmp_path
) -> None:
    runtime = _runtime(fake_cli, tmp_path)
    workdir = tmp_path / "repo"
    workdir.mkdir()

    output, code = runtime.run(
        "printf 'hello\\n'; pwd; exit 4", timeout=30, workdir=str(workdir)
    )
    source = tmp_path / "source.txt"
    source.write_text("copied\n")
    destination = tmp_path / "inside" / "copy.txt"
    runtime.copy_to_container(source, str(destination))

    assert (output, code) == (f"hello\n{workdir}\n", 4)
    assert destination.read_text() == "copied\n"


# Lifecycle ----------------------------------------------------------------------


def test_recreate_removes_the_old_container_and_starts_a_new_one(
    fake_cli, tmp_path
) -> None:
    runtime = _runtime(fake_cli, tmp_path)
    _created(runtime)
    old = runtime.pod_name

    runtime.recreate(verifier=True)

    assert fake_cli.calls("rm") == [["rm", "--force", old]]
    assert runtime.pod_name != old
    assert runtime._verifier_mode is True
    assert [call[call.index("--name") + 1] for call in fake_cli.calls("run")] == [
        old,
        runtime.pod_name,
    ]


def test_recreate_refuses_while_the_old_container_exists(fake_cli, tmp_path) -> None:
    runtime = _runtime(fake_cli, tmp_path)
    _created(runtime)
    fake_cli.mode("rm-keeps")

    with pytest.raises(TimeoutError, match="was not removed"):
        runtime.recreate()


def test_close_removes_the_container_unless_kept(fake_cli, tmp_path, caplog) -> None:
    runtime = _runtime(fake_cli, tmp_path)
    _created(runtime)

    runtime.close()
    runtime.close()

    assert len(fake_cli.calls("rm")) == 2
    assert "Failed to remove" not in caplog.text

    kept = _runtime(
        fake_cli, tmp_path, DockerConfig(cli=str(fake_cli.path), keep_containers=True)
    )
    kept.close()
    assert len(fake_cli.calls("rm")) == 2


def test_status_detail_describes_missing_container(fake_cli, tmp_path) -> None:
    runtime = _runtime(fake_cli, tmp_path)

    assert runtime._pod_status_detail() == "container not found"


# Helpers and configuration ------------------------------------------------------


@pytest.mark.parametrize(
    "value, expected",
    [("8G", "8Gi"), ("8g", "8Gi"), ("512m", "512Mi"), ("2GB", "2Gi"), ("4Gi", "4Gi")],
)
def test_memory_sizes_accept_docker_and_kubernetes_forms(value, expected) -> None:
    assert _quantity(value) == expected


@pytest.mark.parametrize("value, expected", [("0.5", 0.5), ("2", 2.0), ("500m", 0.5)])
def test_cpu_limits_accept_kubernetes_forms(value, expected) -> None:
    assert _cpus(value) == expected


def test_cpu_limit_must_be_positive() -> None:
    with pytest.raises(ValueError, match="CPU"):
        _cpus("0")


@pytest.mark.parametrize(
    "values, message",
    [
        ({"pull": "sometimes"}, "docker.pull"),
        ({"network": "host"}, "bridge-type"),
        ({"network": "none"}, "bridge-type"),
        ({"network": "container:other"}, "bridge-type"),
        ({"container_lifetime_sec": 0}, "container_lifetime_sec"),
        ({"start_timeout_sec": 0}, "start_timeout_sec"),
        ({"pids_limit": -1}, "pids_limit"),
        ({"cli": " "}, "docker.cli"),
    ],
)
def test_docker_config_rejects_unsafe_or_invalid_values(values, message) -> None:
    with pytest.raises(ValueError, match=message):
        DockerConfig.from_dict(values)


def _eval_config(**values):
    return EvalConfig.from_dict(
        {
            "dataset": "swebench-verified",
            "model": {"name": "m", "base_url": "http://m/v1"},
            **values,
        }
    )


def test_eval_config_selects_docker_and_its_registry() -> None:
    config = _eval_config(
        runtime="docker",
        docker={"image_registry": "mirror.local:5000/", "labels": {"team": "x"}},
        kubernetes={"image_registry": "cluster.mirror"},
    )

    assert config.runtime == "docker"
    assert config.image_registry == "mirror.local:5000"
    assert config.docker.labels == {"team": "x"}
    assert _eval_config().image_registry is None
    assert _eval_config(kubernetes={"image_registry": "k"}).image_registry == "k"


def test_eval_config_rejects_unknown_runtime() -> None:
    with pytest.raises(ValueError, match="runtime must be one of"):
        _eval_config(runtime="vm")


def test_runner_builds_the_selected_runtime(monkeypatch) -> None:
    built = []
    monkeypatch.setattr(
        runner,
        "DockerTaskRuntime",
        lambda task, config, run_id: built.append(("docker", config)) or "d",
    )
    monkeypatch.setattr(
        runner,
        "KubernetesTaskRuntime",
        lambda task, config, run_id: built.append(("kubernetes", config)) or "k",
    )

    docker = runner._create_runtime(_eval_config(runtime="docker"), {}, run_id="r")
    cluster = runner._create_runtime(_eval_config(), {}, run_id="r")

    assert (docker, cluster) == ("d", "k")
    assert [kind for kind, _ in built] == ["docker", "kubernetes"]
    assert isinstance(built[0][1], DockerConfig)


def test_cli_accepts_runtime_override() -> None:
    args = build_parser().parse_args(
        ["run", "--config", "swebench-verified", "--runtime", "docker"]
    )

    assert args.runtime == "docker"


def test_cli_runtime_and_registry_overrides_reach_docker(monkeypatch, tmp_path) -> None:
    from frognano import cli

    config_path = tmp_path / "eval.yaml"
    config_path.write_text(
        "dataset: swebench-verified\n"
        "model: {name: m, base_url: 'http://m/v1'}\n"
        "kubernetes: {image_registry: cluster.mirror}\n"
    )
    seen = []
    monkeypatch.setattr(
        cli,
        "run_evaluation",
        lambda config: seen.append(config) or {"jobs_failed": 0},
    )

    code = cli.main(
        [
            "run",
            "--config",
            str(config_path),
            "--runtime",
            "docker",
            "--image-registry",
            "local.mirror/",
        ]
    )

    assert code == 0
    assert seen[0].runtime == "docker"
    assert seen[0].docker.image_registry == "local.mirror"
    assert seen[0].kubernetes.image_registry == "cluster.mirror"


# Real daemon (opt-in) -------------------------------------------------------------

real_docker = pytest.mark.skipif(
    os.environ.get("FROGNANO_DOCKER_TESTS") != "1" or shutil.which("docker") is None,
    reason="set FROGNANO_DOCKER_TESTS=1 with a running Docker daemon",
)
_REAL_IMAGE = os.environ.get("FROGNANO_DOCKER_TEST_IMAGE", "python:3.12-slim")


def _real_task(mode: str) -> dict:
    return {
        "instance_id": f"real-docker-{mode}",
        "docker_image": _REAL_IMAGE,
        "repo_path": "/work",
        "agent_timeout_sec": 600,
        "verifier_timeout_sec": 300,
        "agent_network_mode": mode,
        "resources": {"cpu": "1", "memory": "1G"},
    }


@real_docker
def test_real_container_drops_net_raw_and_privilege_escalation() -> None:
    runtime = DockerTaskRuntime(_real_task("public"), DockerConfig(), run_id="t1")
    try:
        output, code = runtime.run(
            "grep -E '^(CapBnd|NoNewPrivs):' /proc/self/status", workdir="/"
        )
    finally:
        runtime.close()

    assert code == 0, output
    fields = dict(line.split(":\t") for line in output.strip().splitlines())
    assert fields["NoNewPrivs"].strip() == "1"
    net_raw = 1 << 13
    assert int(fields["CapBnd"].strip(), 16) & net_raw == 0


@real_docker
def test_real_no_network_container_blocks_egress_and_runs_leaf_tools() -> None:
    from frognano.harness.leaf.environment import LeafEnvironment

    runtime = DockerTaskRuntime(_real_task("no-network"), DockerConfig(), run_id="t2")
    try:
        environment = LeafEnvironment(runtime)
        written = environment.execute(
            "Write", {"file_path": "hello.py", "content": "print('hi')\n"}
        )
        ran = environment.execute("Bash", {"command": "python3 hello.py"})
        probe, code = runtime.run(
            "timeout 5 bash -c 'exec 3<>/dev/tcp/1.1.1.1/443' && echo open "
            "|| echo blocked",
            workdir="/",
        )
    finally:
        runtime.close()

    assert "Wrote hello.py" in written
    assert ran.startswith("Exit code: 0\nSTDOUT:\nhi\n"), ran
    assert probe.strip().endswith("blocked"), probe
