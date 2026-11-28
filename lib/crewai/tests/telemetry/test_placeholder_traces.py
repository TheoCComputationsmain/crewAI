"""A run with no login uploads its trace to this machine's temporary AMP account.

AMP is faked behind every `PlusAPI` request (create the account, grant the
upload, mint the sign-in link); spans go to an in-memory exporter. The account
store is a real `placeholder.enc`, in a directory of the test's own.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from crewai.events.listeners.tracing import utils as tracing_utils
from crewai.events.listeners.tracing.utils import (
    set_suppress_tracing_messages,
    set_tui_mode,
)
from crewai.telemetry.tracing.ephemeral import ephemeral_tracing, trace_consent
from crewai.telemetry.tracing.grants import GrantSpanExporter
from crewai_core import eval_handshake
from crewai_core.auth import placeholder as placeholder_module
from crewai_core.runtime_env import CODING_AGENT_ENV_MARKERS, GENERIC_AGENT_ENV_VARS
from crewai_core.token_manager import TokenManager
import httpx
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
import pytest


AMP = "https://amp.test"
ORG = "0f3c2a5e-7d4b-4c1e-9a8f-1b2c3d4e5f60"
PLACEHOLDERS = "/crewai_plus/api/v1/placeholder_accounts"
GRANTS = "/crewai_plus/api/v1/tracing/grants"
SIGN_IN_LINKS = "/crewai_plus/api/v1/tracing/sign_in_links"
SIGN_IN_URL = f"{AMP}/trace_sign_in?code=one-time"
EXPIRES = datetime.now(timezone.utc).replace(microsecond=0) + timedelta(days=7)


def created(token: str) -> httpx.Response:
    return httpx.Response(
        201,
        json={
            "token": token,
            "organization_uuid": ORG,
            "expires_at": EXPIRES.isoformat().replace("+00:00", "Z"),
            "claim_url": f"{AMP}/claim?code=for-{token}",
        },
    )


class FakeAMP:
    """AMP's routes a trace upload touches, answering from scripts; every request kept."""

    def __init__(self) -> None:
        self.placeholders: list[httpx.Response | Exception] = []
        self.grant_statuses: list[int] = []
        self.sign_in: httpx.Response | Exception = httpx.Response(
            201, json={"url": SIGN_IN_URL}
        )
        self.requests: list[httpx.Request] = []
        self.exported = InMemorySpanExporter()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path == PLACEHOLDERS:
            answer = self.placeholders.pop(0)
        elif path == SIGN_IN_LINKS:
            answer = self.sign_in
        elif path == GRANTS:
            answer = self._grant(request)
        else:
            raise AssertionError(f"unexpected request {request.method} {request.url}")
        if isinstance(answer, Exception):
            raise answer
        return answer

    def _grant(self, request: httpx.Request) -> httpx.Response:
        status = self.grant_statuses.pop(0) if self.grant_statuses else 200
        if status != 200:
            return httpx.Response(status, json={"error": "refused"})
        execution_uuid = json.loads(request.content)["execution_uuid"]
        signed = "Authorization" in request.headers
        return httpx.Response(
            200,
            json={
                "token": "grant-token",
                "collector_url": "https://collector.test/v1/traces",
                "execution_uuid": execution_uuid,
                "tier": "authenticated" if signed else "ephemeral",
                "expires_at": (
                    datetime.now(timezone.utc) + timedelta(minutes=15)
                ).isoformat(),
                "trace_url": f"{AMP}/crewai_plus/otel_traces/{execution_uuid}",
            },
        )

    def to(self, path: str) -> list[httpx.Request]:
        return [request for request in self.requests if request.url.path == path]

    def bearers(self, path: str) -> list[str | None]:
        return [request.headers.get("Authorization") for request in self.to(path)]


@pytest.fixture
def credentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / "credentials"
    directory.mkdir()
    monkeypatch.setattr(
        TokenManager, "_get_secure_storage_path", staticmethod(lambda: directory)
    )
    return directory


@pytest.fixture
def amp(monkeypatch: pytest.MonkeyPatch, credentials: Path) -> FakeAMP:
    """No login, no coding agent, no terminal (CI), with AMP faked."""
    fake = FakeAMP()
    real_client = httpx.Client
    monkeypatch.setattr("crewai_core.plus_api._MACHINE_TRANSPORT_ENV", {})
    monkeypatch.setattr("crewai_core.plus_api._os_proxies", dict)
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kwargs: real_client(transport=httpx.MockTransport(fake), **kwargs),
    )
    monkeypatch.setenv("CREWAI_PLUS_URL", AMP)
    monkeypatch.setenv("CREWAI_DISABLE_TELEMETRY", "true")
    monkeypatch.setenv("OTEL_SDK_DISABLED", "false")
    for name in (
        "CREWAI_USER_PAT",
        "CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN",
        "CREWAI_EVAL_AWAITING_RUN",
        "CREWAI_DMN",
        *(var for _, env_vars in CODING_AGENT_ENV_MARKERS for var in env_vars),
        *GENERIC_AGENT_ENV_VARS,
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("crewai.telemetry.tracing.grants.get_auth_token", lambda: None)
    monkeypatch.setattr(
        placeholder_module.sys, "stdin", SimpleNamespace(isatty=lambda: False)
    )
    monkeypatch.setattr(tracing_utils, "_is_interactive_terminal", lambda: False)
    monkeypatch.setattr(
        GrantSpanExporter, "_exporter", staticmethod(lambda grant: fake.exported)
    )
    return fake


@pytest.fixture
def coding_agent(amp: FakeAMP, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLAUDECODE", "1")


def save_placeholder(token: str) -> None:
    TokenManager(file_path="placeholder.enc").save_tokens(
        json.dumps(
            {
                "token": token,
                "organization_uuid": ORG,
                "expires_at": EXPIRES.isoformat(),
                "claim_url": f"{AMP}/claim?code=for-{token}",
                "origin": AMP,
            }
        ),
        int(EXPIRES.timestamp()),
    )


def saved_token() -> str | None:
    saved = placeholder_module.saved_placeholder(AMP)
    return saved.token if saved else None


def run_and_share(execution_uuid: str | None = None) -> str:
    """A run whose trace upload was approved; its execution id."""
    execution_uuid = execution_uuid or str(uuid4())
    with trace_consent(lambda: True), ephemeral_tracing(execution_uuid) as session:
        session.get_tracer().start_span("execute flow").end()
    return execution_uuid


def flat(text: str) -> str:
    return " ".join(text.split())


@pytest.mark.usefixtures("coding_agent")
def test_no_login_creates_an_account_uploads_to_it_and_prints_its_sign_in_link(
    amp, capsys
):
    amp.placeholders = [created("pat_new")]

    execution_uuid = run_and_share()

    [creation] = amp.to(PLACEHOLDERS)
    assert json.loads(creation.content) == {
        "source": "trace",
        "coding_agent": "claude_code",
    }
    assert "Authorization" not in creation.headers
    assert amp.bearers(GRANTS) == ["Bearer pat_new"]
    assert amp.to(GRANTS)[0].headers["X-Crewai-Organization-Id"] == ORG
    assert amp.exported.get_finished_spans()
    [link] = amp.to(SIGN_IN_LINKS)
    assert link.headers["Authorization"] == "Bearer pat_new"
    assert json.loads(link.content) == {"execution_uuid": execution_uuid}
    captured = capsys.readouterr()
    assert f"View traces: {SIGN_IN_URL}" in captured.err.splitlines()
    assert "View traces:" not in captured.out
    # The one-time creation message, unchanged, with the claim link.
    assert (
        f"Created a temporary CrewAI account for this project; it expires on "
        f"{EXPIRES.date().isoformat()}." in flat(captured.err)
    )
    assert (
        f"Keep it by signing up at {AMP}/claim?code=for-pat_new, or run "
        "`crewai login` to use your own account instead." in flat(captured.err)
    )
    assert saved_token() == "pat_new"


def test_a_saved_account_is_reused_without_creating_another(amp, capsys):
    save_placeholder("pat_saved")

    run_and_share()

    assert amp.to(PLACEHOLDERS) == []
    assert amp.bearers(GRANTS) == ["Bearer pat_saved"]
    assert amp.bearers(SIGN_IN_LINKS) == ["Bearer pat_saved"]
    captured = capsys.readouterr()
    assert f"View traces: {SIGN_IN_URL}" in captured.err.splitlines()
    assert "Created a temporary CrewAI account" not in captured.err + captured.out


@pytest.mark.usefixtures("coding_agent")
@pytest.mark.parametrize(
    "refusal",
    [
        httpx.Response(429, json={"error": "placeholder_limit_reached"}),
        httpx.Response(503, json={"error": "placeholder_accounts_disabled"}),
        httpx.Response(403, json={"error": "placeholder_accounts_blocked"}),
        httpx.ConnectError("connection refused"),
    ],
    ids=["429", "503", "403", "network"],
)
def test_no_account_created_uploads_nothing_and_says_nothing(amp, capsys, refusal):
    amp.placeholders = [refusal]

    run_and_share()

    assert len(amp.to(PLACEHOLDERS)) == 1
    assert amp.to(GRANTS) == []  # no anonymous upload instead
    assert amp.exported.get_finished_spans() == ()
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""
    assert saved_token() is None


def test_ci_creates_no_account_and_uploads_nothing(amp, capsys):
    run_and_share()

    assert amp.requests == []
    assert amp.exported.get_finished_spans() == ()
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""


def test_a_person_at_a_terminal_gets_an_account_too(amp, monkeypatch):
    monkeypatch.setattr(
        placeholder_module.sys, "stdin", SimpleNamespace(isatty=lambda: True)
    )
    amp.placeholders = [created("pat_terminal")]

    run_and_share()

    assert json.loads(amp.to(PLACEHOLDERS)[0].content)["source"] == "trace"
    assert amp.bearers(GRANTS) == ["Bearer pat_terminal"]


@pytest.mark.usefixtures("coding_agent")
def test_a_saved_account_amp_refuses_is_replaced_once(amp, capsys):
    save_placeholder("pat_expired")
    amp.grant_statuses = [401]
    amp.placeholders = [created("pat_new")]

    run_and_share()

    assert amp.bearers(GRANTS) == ["Bearer pat_expired", "Bearer pat_new"]
    assert len(amp.to(PLACEHOLDERS)) == 1
    assert amp.exported.get_finished_spans()
    assert saved_token() == "pat_new"
    assert f"View traces: {SIGN_IN_URL}" in capsys.readouterr().err.splitlines()


@pytest.mark.usefixtures("coding_agent")
def test_a_second_refusal_stops_without_a_loop(amp, capsys):
    save_placeholder("pat_expired")
    amp.grant_statuses = [401, 401]
    amp.placeholders = [created("pat_new")]

    run_and_share()

    assert amp.bearers(GRANTS) == ["Bearer pat_expired", "Bearer pat_new"]
    assert len(amp.to(PLACEHOLDERS)) == 1
    assert amp.exported.get_finished_spans() == ()
    assert "View traces:" not in capsys.readouterr().err


@pytest.mark.usefixtures("coding_agent")
def test_a_new_account_amp_refuses_is_not_replaced(amp):
    amp.placeholders = [created("pat_new")]
    amp.grant_statuses = [401]

    run_and_share()

    assert len(amp.to(PLACEHOLDERS)) == 1
    assert amp.bearers(GRANTS) == ["Bearer pat_new"]
    assert amp.exported.get_finished_spans() == ()


def test_a_saved_account_refused_for_another_reason_is_kept(amp):
    save_placeholder("pat_saved")
    amp.grant_statuses = [503]

    run_and_share()

    assert amp.to(PLACEHOLDERS) == []
    assert amp.exported.get_finished_spans() == ()
    assert saved_token() == "pat_saved"


@pytest.mark.parametrize(
    "sign_in",
    [
        httpx.Response(403, json={"error": "not_a_placeholder"}),
        httpx.Response(201, json={"url": "https://elsewhere.test/trace_sign_in"}),
        httpx.Response(201, json={"url": f"{AMP}/x\x1b[31m"}),
        httpx.Response(201, text="not json"),
        httpx.ConnectError("connection refused"),
    ],
    ids=["refused", "other-origin", "control-characters", "not-json", "network"],
)
def test_no_usable_sign_in_link_prints_nothing_after_the_upload(
    amp, capsys, sign_in
):
    save_placeholder("pat_saved")
    amp.sign_in = sign_in

    run_and_share()

    assert amp.exported.get_finished_spans()
    assert "View traces:" not in capsys.readouterr().err


@pytest.mark.parametrize("quiet", ["messages", "tui"])
def test_where_tracing_messages_are_silenced_no_link_is_minted_or_printed(
    amp, capsys, monkeypatch, quiet
):
    amp.placeholders = [created("pat_new")]
    monkeypatch.setenv("CLAUDECODE", "1")
    if quiet == "messages":
        set_suppress_tracing_messages(True)
    else:
        set_tui_mode(True)
    try:
        run_and_share()
    finally:
        set_suppress_tracing_messages(False)
        set_tui_mode(False)

    assert amp.bearers(GRANTS) == ["Bearer pat_new"]
    assert amp.to(SIGN_IN_LINKS) == []
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""


@pytest.mark.usefixtures("coding_agent")
def test_a_logged_in_first_run_still_uploads_anonymously(amp, monkeypatch):
    """The first run is buffered even with a login; its upload stays as it was:
    neither the login nor a temporary account goes with it."""
    monkeypatch.setenv("CREWAI_USER_PAT", "synthetic-pat")

    run_and_share()

    assert amp.to(PLACEHOLDERS) == []
    assert amp.bearers(GRANTS) == [None]
    assert amp.exported.get_finished_spans()


@pytest.mark.usefixtures("coding_agent")
def test_a_run_crewai_eval_started_keeps_the_anonymous_upload_it_is_graded_from(
    amp, capsys, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        eval_handshake, "awaiting_dir", lambda: tmp_path / "eval-awaiting"
    )

    with eval_handshake.awaiting_evaluation():
        execution_uuid = run_and_share()

    assert amp.to(PLACEHOLDERS) == []
    assert amp.bearers(GRANTS) == [None]
    assert amp.to(SIGN_IN_LINKS) == []
    assert amp.exported.get_finished_spans()
    assert (
        f"View traces: {AMP}/crewai_plus/otel_traces/{execution_uuid}"
        in capsys.readouterr().err.splitlines()
    )
