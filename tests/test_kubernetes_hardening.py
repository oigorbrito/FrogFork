"""Pod hardening, network isolation and cleanup of the Kubernetes runtime."""

import logging
import socket
import subprocess
from types import SimpleNamespace

import pytest
from kubernetes import client
from kubernetes.client.exceptions import ApiException

from frognano.config import KubernetesConfig
from frognano.runtimes import kubernetes as module
from frognano.runtimes.kubernetes import (
    _EGRESS_PROBE,
    KubernetesTaskRuntime,
    _run_label,
)


def _pod_runtime(config):
    runtime = object.__new__(KubernetesTaskRuntime)
    runtime._client_module = client
    runtime.config = config
    runtime.namespace = "default"
    runtime.pod_name = "hardened"
    runtime.logger = logging.getLogger(__name__)
    runtime.task = {
        "docker_image": "example:1",
        "repo_path": "/workspace/project",
        "agent_timeout_sec": 60,
        "verifier_timeout_sec": 60,
        "resources": {"cpu": "1", "memory": "1G"},
    }
    pods = []
    runtime._core = SimpleNamespace(
        create_namespaced_pod=lambda namespace, pod: pods.append(pod),
        read_namespaced_pod=lambda *args: SimpleNamespace(
            status=SimpleNamespace(phase="Running")
        ),
    )
    runtime._bootstrap_executor = lambda: None
    runtime._initialize = lambda: None
    return runtime, pods


def _api_error(status):
    return ApiException(status=status, reason="test")


def test_pod_does_not_mount_cluster_token_and_blocks_privilege_escalation():
    runtime, pods = _pod_runtime(KubernetesConfig())

    runtime._create_pod()

    spec = pods[0].spec
    assert spec.automount_service_account_token is False
    security = spec.containers[0].security_context
    assert security.privileged is False
    assert security.allow_privilege_escalation is False
    assert security.capabilities.drop == ["NET_RAW"]
    assert security.seccomp_profile.type == "RuntimeDefault"


def test_pod_hardening_can_be_relaxed_explicitly():
    runtime, pods = _pod_runtime(
        KubernetesConfig.from_dict(
            {
                "automount_service_account_token": "true",
                "allow_privilege_escalation": True,
                "service_account": "runner",
            }
        )
    )

    runtime._create_pod()

    spec = pods[0].spec
    assert spec.automount_service_account_token is True
    assert spec.service_account_name == "runner"
    assert spec.containers[0].security_context.allow_privilege_escalation is True


def test_pod_body_sent_to_the_api_server_carries_the_hardening():
    runtime, pods = _pod_runtime(KubernetesConfig())
    runtime._create_pod()

    body = client.ApiClient().sanitize_for_serialization(pods[0])

    assert body["spec"]["automountServiceAccountToken"] is False
    assert body["spec"]["containers"][0]["securityContext"] == {
        "allowPrivilegeEscalation": False,
        "capabilities": {"drop": ["NET_RAW"]},
        "privileged": False,
        "seccompProfile": {"type": "RuntimeDefault"},
    }


def test_create_pod_enables_isolation_only_for_no_network_tasks():
    events = []
    for mode in ("public", "no-network"):
        runtime, _ = _pod_runtime(KubernetesConfig())
        runtime.task["agent_network_mode"] = mode
        runtime._enable_network_isolation = lambda mode=mode: events.append(mode)
        runtime._create_pod()

    assert events == ["no-network"]


def _policy_runtime(create):
    runtime = object.__new__(KubernetesTaskRuntime)
    runtime._client_module = client
    runtime.namespace = "default"
    runtime.pod_name = "pod"
    runtime._network_policy_name = "pod-deny-egress"
    runtime._networking = SimpleNamespace(create_namespaced_network_policy=create)
    verified = []
    runtime._verify_network_isolation = lambda: verified.append(True)
    return runtime, verified


def test_network_policy_denies_all_egress_and_is_verified():
    policies = []
    runtime, verified = _policy_runtime(
        lambda namespace, policy: policies.append(policy)
    )

    runtime._enable_network_isolation()

    spec = policies[0].spec
    assert spec.policy_types == ["Egress"]
    assert spec.egress == []
    assert spec.pod_selector.match_labels["frognano-run"] == _run_label("pod")
    assert verified == [True]


@pytest.mark.parametrize("status", [409, 403])
def test_existing_policy_is_reused_but_other_errors_fail(status):
    def create(namespace, policy):
        raise _api_error(status)

    runtime, verified = _policy_runtime(create)

    if status == 409:
        runtime._enable_network_isolation()
        assert verified == [True]
    else:
        with pytest.raises(ApiException):
            runtime._enable_network_isolation()
        assert verified == []


def _isolation_runtime(monkeypatch, outputs):
    runtime = object.__new__(KubernetesTaskRuntime)
    runtime.namespace = "default"
    runtime.pod_name = "pod"
    runtime._network_policy_name = "pod-deny-egress"
    calls = []

    def execute(command, *, timeout, operation):
        calls.append(command)
        assert command == ["/bin/bash", "-c", _EGRESS_PROBE]
        return outputs[min(len(calls), len(outputs)) - 1]

    runtime._exec = execute
    clock = {"now": 0.0}
    monkeypatch.setattr(module.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(
        module.time,
        "sleep",
        lambda seconds: clock.__setitem__("now", clock["now"] + seconds),
    )
    return runtime, calls


def test_isolation_check_waits_until_egress_is_blocked(monkeypatch):
    runtime, calls = _isolation_runtime(
        monkeypatch,
        [("egress open: 1.1.1.1:443\n", 1), ("egress blocked\n", 0)],
    )

    runtime._verify_network_isolation()

    assert len(calls) == 2


def test_isolation_check_fails_when_the_policy_is_not_enforced(monkeypatch):
    runtime, calls = _isolation_runtime(
        monkeypatch, [("egress open: 10.0.0.1:443\n", 1)]
    )

    with pytest.raises(RuntimeError, match="may not enforce NetworkPolicy"):
        runtime._verify_network_isolation()
    assert len(calls) > 2


@pytest.mark.parametrize(
    "output",
    [("bash: not found\n", 127), ("", 0), ("egress open: x\n", 2)],
)
def test_isolation_probe_errors_are_not_isolation(monkeypatch, output):
    runtime, _ = _isolation_runtime(monkeypatch, [output])

    with pytest.raises(RuntimeError, match="network isolation check failed"):
        runtime._verify_network_isolation()


def _run_probe(*targets):
    return subprocess.run(
        ["/bin/bash", "-c", _EGRESS_PROBE, "frognano-egress", *targets],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )


def test_egress_probe_reports_a_reachable_target():
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        port = server.getsockname()[1]

        result = _run_probe(f"127.0.0.1:{port}")

    assert result.returncode == 1
    assert result.stdout == f"egress open: 127.0.0.1:{port}\n"


def test_egress_probe_reports_blocked_when_no_connection_succeeds():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        closed_port = probe.getsockname()[1]

    result = _run_probe(f"127.0.0.1:{closed_port}", "192.0.2.1:9")

    assert result.returncode == 0, result.stderr
    assert result.stdout == "egress blocked\n"


@pytest.mark.parametrize("policy_status", [None, 404, 500])
@pytest.mark.parametrize("pod_status", [None, 404, 500])
def test_delete_resources_ignores_missing_and_logs_other_errors(
    policy_status, pod_status, caplog
):
    runtime = object.__new__(KubernetesTaskRuntime)
    runtime._client_module = client
    runtime.namespace = "default"
    runtime.pod_name = "pod"
    runtime._network_policy_name = "pod-deny-egress"
    runtime.logger = logging.getLogger(__name__)
    deleted = []

    def delete_policy(name, namespace, body):
        deleted.append(("policy", name))
        if policy_status:
            raise _api_error(policy_status)

    def delete_pod(name, namespace, body):
        deleted.append(("pod", name, body.grace_period_seconds))
        if pod_status:
            raise _api_error(pod_status)

    runtime._networking = SimpleNamespace(
        delete_namespaced_network_policy=delete_policy
    )
    runtime._core = SimpleNamespace(delete_namespaced_pod=delete_pod)

    with caplog.at_level(logging.WARNING):
        runtime._delete_resources(grace_period_seconds=3)

    assert deleted == [("policy", "pod-deny-egress"), ("pod", "pod", 3)]
    assert ("Failed to delete network policy" in caplog.text) == (policy_status == 500)
    assert ("Failed to delete pod" in caplog.text) == (pod_status == 500)


@pytest.mark.parametrize("keep_pods", [False, True])
def test_close_deletes_resources_unless_pods_are_kept(keep_pods):
    runtime = object.__new__(KubernetesTaskRuntime)
    runtime.config = KubernetesConfig(keep_pods=keep_pods)
    runtime.pod_name = "pod"
    runtime.logger = logging.getLogger(__name__)
    calls = []
    runtime._delete_resources = lambda **kwargs: calls.append(kwargs)

    runtime.close()

    assert calls == ([] if keep_pods else [{}])


def test_failed_pod_creation_cleans_up(monkeypatch):
    events = []

    def load(self):
        self._core = None

    def create(self):
        raise RuntimeError("bootstrap failed")

    monkeypatch.setattr(KubernetesTaskRuntime, "_load_clients", load)
    monkeypatch.setattr(KubernetesTaskRuntime, "_create_pod", create)
    monkeypatch.setattr(
        KubernetesTaskRuntime, "close", lambda self: events.append(self.pod_name)
    )

    with pytest.raises(RuntimeError, match="bootstrap failed"):
        KubernetesTaskRuntime(
            {"instance_id": "task-1"}, KubernetesConfig(), run_id="run"
        )

    assert len(events) == 1


@pytest.mark.parametrize("mode", ["kubeconfig", "incluster", "fallback"])
def test_load_clients_selects_cluster_credentials(monkeypatch, mode):
    from kubernetes import config as kube_config

    calls = []
    monkeypatch.setattr(
        kube_config,
        "load_kube_config",
        lambda **kwargs: calls.append(("kubeconfig", kwargs)),
    )

    def incluster():
        calls.append(("incluster", {}))
        if mode == "fallback":
            raise kube_config.ConfigException("not in a cluster")

    monkeypatch.setattr(kube_config, "load_incluster_config", incluster)
    runtime = object.__new__(KubernetesTaskRuntime)
    runtime.config = KubernetesConfig(
        kubeconfig="/tmp/kubeconfig" if mode == "kubeconfig" else None,
        context="ctx",
    )

    runtime._load_clients()

    if mode == "kubeconfig":
        assert calls == [
            ("kubeconfig", {"config_file": "/tmp/kubeconfig", "context": "ctx"})
        ]
    elif mode == "incluster":
        assert calls == [("incluster", {})]
    else:
        assert calls == [("incluster", {}), ("kubeconfig", {"context": "ctx"})]
    assert isinstance(runtime._core, client.CoreV1Api)
    assert isinstance(runtime._networking, client.NetworkingV1Api)
