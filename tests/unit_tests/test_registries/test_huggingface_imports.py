from __future__ import annotations

import itertools
import json
import pickle
from typing import TYPE_CHECKING, Any, NamedTuple

from pytest import fixture, mark, raises
from wandb.apis.public.api import Api
from wandb.apis.public.registries import HuggingFaceImport, HuggingFaceImportError
from wandb.errors.errors import CommError
from wandb.sdk.artifacts._generated import RegistryHuggingFaceImportFragment
from wandb.sdk.artifacts._generated.registry_hugging_face_import import (
    RegistryHuggingFaceImportRegistryHuggingFaceImport,
)
from wandb.sdk.artifacts.exceptions import WaitTimeoutError
from wandb.sdk.lib.service.service_connection import WandbApiFailedError
from wandb.sdk.mailbox import MailboxClosedError

if TYPE_CHECKING:
    from unittest.mock import MagicMock

    from pytest_mock import MockerFixture


def import_fragment_dict(
    state: str = "RUNNING",
    phase: str | None = "DOWNLOADING",
    events: list[dict[str, Any]] | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    fragment: dict[str, Any] = {
        "__typename": "RegistryHuggingFaceImport",
        "id": "aW1wb3J0OjEyMw==",
        "state": state,
        "phase": phase,
        "errorCode": None,
        "errorMessage": None,
        "stats": None,
        "createdAt": "2026-01-01T00:00:00Z",
        "terminalAt": None,
        "hfRepoId": "org/model",
        "hfRequestedRevision": "main",
        "hfResolvedRevision": None,
        "entity": {"name": "my-team"},
        "project": {"name": "huggingface-imports"},
        "registryProject": {"name": "wandb-registry-my-registry"},
        "registryCollectionName": "my-collection",
        "artifact": None,
        "artifactRef": None,
        "registryRef": None,
        "events": {"edges": [{"node": e} for e in (events or [])]},
    }
    fragment.update(overrides)
    return fragment


def event(event_id: str, name: str = "progress", message: str | None = None) -> dict:
    return {
        "id": event_id,
        "time": "2026-01-01T00:00:00Z",
        "name": name,
        "message": message,
    }


class GQLStub(NamedTuple):
    """A GraphQL stub: `calls` records (query, variables); `payloads` is the
    response queue. An Exception payload is raised instead of parsed."""

    calls: list
    payloads: list


@fixture
def gql(service_api: MagicMock) -> GQLStub:
    stub = GQLStub(calls=[], payloads=[])

    def side_effect(query, variables=None, timeout=None, *, parse=json.loads, **kwargs):
        stub.calls.append((query, variables))
        payload = stub.payloads.pop(0)
        if isinstance(payload, BaseException):
            raise payload
        return parse(json.dumps(payload))

    service_api.execute_graphql.side_effect = side_effect
    return stub


@fixture
def service_api(mocker: MockerFixture) -> MagicMock:
    from wandb.apis.public.service_api import ServiceApi

    return mocker.Mock(spec=ServiceApi, _timeout=19)


@fixture
def api(service_api: MagicMock) -> Api:
    api = Api.__new__(Api)
    api._service_api = service_api
    api.settings = {"organization": "acme"}
    api._default_entity = "my-team"
    return api


class TestCheckHuggingFaceSource:
    def test_sends_variables_and_parses(self, api, service_api, gql):
        gql.payloads.append(
            {
                "organization": {
                    "registryHuggingFaceSource": {
                        "status": "OK",
                        "message": "ready",
                        "resolvedRevision": "abc123",
                        "sizeBytes": 42,
                        "files": [
                            {"path": "model.safetensors", "sizeBytes": 40},
                            {"path": "config.json", "sizeBytes": 2},
                        ],
                    }
                }
            }
        )

        source = api.check_huggingface_source(
            "org/model",
            revision="main",
            organization="acme",
            entity="my-team",
            token_secret_name="hf-token",
        )

        _, variables = gql.calls[0]
        assert variables == {
            "organization": "acme",
            "hfRepoId": "org/model",
            "hfRevision": "main",
            "hfTokenSecretName": "hf-token",
            "entityName": "my-team",
        }
        assert source.ok
        assert source.status == "OK"
        assert source.resolved_revision == "abc123"
        assert source.size_bytes == 42
        assert [f.path for f in source.files] == ["model.safetensors", "config.json"]

    def test_null_organization_raises(self, api, service_api, gql):
        gql.payloads.append({"organization": None})

        with raises(CommError, match="acme"):
            api.check_huggingface_source("org/model", organization="acme")


def make_import(service_api: MagicMock, **overrides: Any) -> HuggingFaceImport:
    fragment = RegistryHuggingFaceImportRegistryHuggingFaceImport.model_validate(
        import_fragment_dict(**overrides)
    )
    return HuggingFaceImport(service_api, fragment)


class TestWait:
    @mark.parametrize("poll_interval", [0, -1])
    def test_invalid_poll_interval(self, service_api, poll_interval):
        with raises(ValueError, match="poll_interval must be positive"):
            make_import(service_api).wait(poll_interval=poll_interval)

    def test_running_to_succeeded(self, service_api, gql, mocker: MockerFixture):
        mocker.patch("time.sleep")
        mocker.patch("time.monotonic")
        termlog = mocker.patch("wandb.apis.public.registries.huggingface.termlog")
        imp = HuggingFaceImport(
            service_api,
            RegistryHuggingFaceImportFragment.model_validate(import_fragment_dict()),
        )
        assert imp.events == []
        gql.payloads.extend(
            [
                # refresh() -> still RUNNING, with a new event
                {
                    "registryHuggingFaceImport": import_fragment_dict(
                        events=[event("e1", "started"), event("e2", "halfway")]
                    )
                },
                # refresh() -> SUCCEEDED
                {
                    "registryHuggingFaceImport": import_fragment_dict(
                        state="SUCCEEDED",
                        phase=None,
                        terminalAt="2026-01-01T00:01:00Z",
                        events=[event("e1", "started"), event("e2", "halfway")],
                    )
                },
            ]
        )

        assert imp.wait() is imp

        messages = [str(c.args[0]) for c in termlog.call_args_list]
        assert sum("DOWNLOADING" in m for m in messages) == 1
        assert sum("e2" not in m and "started" in m for m in messages) == 1
        assert sum("halfway" in m for m in messages) == 1

    def test_failed_raises(self, service_api, mocker: MockerFixture):
        mocker.patch("wandb.apis.public.registries.huggingface.termlog")
        imp = make_import(
            service_api,
            state="FAILED",
            errorCode="HF_TOKEN_INVALID",
            errorMessage="bad token",
        )

        with raises(HuggingFaceImportError, match="bad token") as exc_info:
            imp.wait()

        assert exc_info.value.state == "FAILED"
        assert exc_info.value.error_code == "HF_TOKEN_INVALID"
        restored = pickle.loads(pickle.dumps(exc_info.value))
        assert isinstance(restored, HuggingFaceImportError)
        assert restored.import_id == imp.id
        assert restored.state == "FAILED"
        assert restored.error_code == "HF_TOKEN_INVALID"
        assert restored.error_message == "bad token"
        assert str(restored) == str(exc_info.value)

    def test_timeout(self, service_api, gql, mocker: MockerFixture):
        mocker.patch("time.sleep")
        mocker.patch("time.monotonic", side_effect=itertools.count(0, 10))
        mocker.patch("wandb.apis.public.registries.huggingface.termlog")
        imp = make_import(service_api)
        gql.payloads.append({"registryHuggingFaceImport": import_fragment_dict()})

        with raises(WaitTimeoutError):
            imp.wait(timeout=15.0)

    def test_poll_uses_remaining_budget(self, service_api, gql, mocker: MockerFixture):
        mocker.patch("time.sleep")
        mocker.patch("time.monotonic", side_effect=[0.0, 0.0, 0.75, 0.9])
        mocker.patch("wandb.apis.public.registries.huggingface.termlog")
        imp = make_import(service_api)
        gql.payloads.append(
            {"registryHuggingFaceImport": import_fragment_dict(state="SUCCEEDED")}
        )

        assert imp.wait(timeout=1.0, poll_interval=0.5) is imp
        assert service_api.execute_graphql.call_args.kwargs["timeout"] == 0.25

    @mark.parametrize("timeout", [1.0, 5.0])
    def test_short_wait_polls_immediately(
        self, service_api, gql, timeout, mocker: MockerFixture
    ):
        sleep = mocker.patch("time.sleep")
        mocker.patch("time.monotonic", return_value=0.0)
        imp = make_import(service_api)
        gql.payloads.append(
            {"registryHuggingFaceImport": import_fragment_dict(state="SUCCEEDED")}
        )

        assert imp.wait(timeout=timeout) is imp
        sleep.assert_not_called()
        assert service_api.execute_graphql.call_args.kwargs["timeout"] == timeout

    @mark.parametrize("state", ["SUCCEEDED", "FAILED", "STOPPED"])
    def test_terminal_response_just_after_deadline(
        self, service_api, gql, state, mocker: MockerFixture
    ):
        mocker.patch("time.monotonic", side_effect=[0.0, 0.0, 0.0, 1.01])
        mocker.patch("wandb.apis.public.registries.huggingface.termlog")
        imp = make_import(service_api)
        gql.payloads.append(
            {"registryHuggingFaceImport": import_fragment_dict(state=state)}
        )

        if state == "SUCCEEDED":
            assert imp.wait(timeout=1.0) is imp
        else:
            with raises(HuggingFaceImportError) as exc:
                imp.wait(timeout=1.0)
            assert exc.value.state == state
        assert len(gql.calls) == 1

    @mark.parametrize("wake", [1.0, 11.0])
    def test_no_refresh_after_deadline(self, service_api, wake, mocker: MockerFixture):
        sleep = mocker.patch("time.sleep")
        mocker.patch("time.monotonic", side_effect=[0.0, 0.0, wake])
        mocker.patch("wandb.apis.public.registries.huggingface.termlog")
        imp = make_import(service_api)

        with raises(WaitTimeoutError):
            imp.wait(timeout=1.0, poll_interval=0.5)

        sleep.assert_called_once_with(0.5)
        service_api.execute_graphql.assert_not_called()

    def test_keyboard_interrupt(self, service_api, mocker: MockerFixture):
        mocker.patch("time.sleep", side_effect=KeyboardInterrupt)
        mocker.patch("time.monotonic")
        termlog = mocker.patch("wandb.apis.public.registries.huggingface.termlog")
        imp = make_import(service_api)

        with raises(KeyboardInterrupt):
            imp.wait()

        messages = [str(c.args[0]) for c in termlog.call_args_list]
        assert any("huggingface_import" in m and "still running" in m for m in messages)

    def test_comm_error_logs_resume_hint(self, service_api, gql, mocker: MockerFixture):
        mocker.patch("time.sleep")
        mocker.patch("time.monotonic")
        termlog = mocker.patch("wandb.apis.public.registries.huggingface.termlog")
        imp = make_import(service_api)
        gql.payloads.append(CommError("connection lost"))

        with raises(CommError, match="connection lost"):
            imp.wait()

        messages = [str(c.args[0]) for c in termlog.call_args_list]
        assert any("huggingface_import" in m and "Lost contact" in m for m in messages)

    def test_plain_fragment_loads_events(self, service_api, gql, mocker: MockerFixture):
        mocker.patch("time.sleep")
        mocker.patch("time.monotonic")
        termlog = mocker.patch("wandb.apis.public.registries.huggingface.termlog")
        imp = HuggingFaceImport(
            service_api,
            RegistryHuggingFaceImportFragment.model_validate(
                import_fragment_dict(state="SUCCEEDED", phase=None)
            ),
        )
        assert imp.events == []
        gql.payloads.append(
            {
                "registryHuggingFaceImport": import_fragment_dict(
                    state="SUCCEEDED",
                    phase=None,
                    events=[event("e1", "done", "all files imported")],
                )
            }
        )

        mocker.patch("time.monotonic", side_effect=[0.0, 0.25, 0.5])
        assert imp.wait(timeout=1.0) is imp

        assert service_api.execute_graphql.call_args.kwargs["timeout"] == 0.75
        assert len(gql.calls) == 1
        messages = [str(c.args[0]) for c in termlog.call_args_list]
        assert any("all files imported" in m for m in messages)

    def test_done_single_import_no_refresh(self, service_api, mocker: MockerFixture):
        mocker.patch("wandb.apis.public.registries.huggingface.termlog")
        imp = make_import(service_api, state="SUCCEEDED", phase=None)

        assert imp.wait() is imp

        service_api.execute_graphql.assert_not_called()

    def test_plain_fragment_timeout_no_refresh(
        self, service_api, mocker: MockerFixture
    ):
        mocker.patch("time.sleep")
        mocker.patch("time.monotonic", side_effect=itertools.count(0, 10))
        mocker.patch("wandb.apis.public.registries.huggingface.termlog")
        imp = HuggingFaceImport(
            service_api,
            RegistryHuggingFaceImportFragment.model_validate(import_fragment_dict()),
        )
        assert imp.events == []

        with raises(WaitTimeoutError):
            imp.wait(timeout=0)

        service_api.execute_graphql.assert_not_called()

    def test_done_plain_fragment_expired_deadline(
        self, service_api, mocker: MockerFixture
    ):
        mocker.patch("time.sleep")
        mocker.patch("time.monotonic", side_effect=itertools.count(0, 10))
        mocker.patch("wandb.apis.public.registries.huggingface.termlog")
        imp = HuggingFaceImport(
            service_api,
            RegistryHuggingFaceImportFragment.model_validate(
                import_fragment_dict(state="SUCCEEDED", phase=None)
            ),
        )
        assert imp.events == []

        assert imp.wait(timeout=0) is imp

        service_api.execute_graphql.assert_not_called()

    @mark.parametrize("state", ["SUCCEEDED", "FAILED"])
    @mark.parametrize(
        "debug,error",
        [
            ("false", WandbApiFailedError),
            ("true", WandbApiFailedError),
            ("true", MailboxClosedError),
        ],
    )
    def test_done_plain_fragment_refresh_fails(
        self, service_api, gql, state, debug, error, monkeypatch, mocker: MockerFixture
    ):
        monkeypatch.setenv("WANDB_DEBUG", debug)
        mocker.patch("time.sleep")
        mocker.patch("time.monotonic")
        mocker.patch("wandb.apis.public.registries.huggingface.termlog")
        imp = HuggingFaceImport(
            service_api,
            RegistryHuggingFaceImportFragment.model_validate(
                import_fragment_dict(state=state, phase=None)
            ),
        )
        assert imp.events == []
        gql.payloads.append(error("connection lost"))

        if state == "FAILED":
            with raises(HuggingFaceImportError):
                imp.wait()
        else:
            assert imp.wait() is imp

        assert len(gql.calls) == 1


class TestHuggingFaceImports:
    def test_paginates(self, api, service_api, gql):
        gql.payloads.extend(
            [
                {
                    "organization": {
                        "registryHuggingFaceImports": {
                            "pageInfo": {"hasNextPage": True, "endCursor": "c1"},
                            "edges": [
                                {"node": import_fragment_dict(id="aW1wb3J0OjE=")}
                            ],
                        }
                    }
                },
                {
                    "organization": {
                        "registryHuggingFaceImports": {
                            "pageInfo": {"hasNextPage": False, "endCursor": "c2"},
                            "edges": [
                                {"node": import_fragment_dict(id="aW1wb3J0OjI=")}
                            ],
                        }
                    }
                },
            ]
        )

        imports = api.huggingface_imports(
            "acme", states=["RUNNING"], include_deleted=True, per_page=1
        )
        results = list(imports)

        assert [i.id for i in results] == ["aW1wb3J0OjE=", "aW1wb3J0OjI="]
        assert all(i.events == [] for i in results)
        _, vars1 = gql.calls[0]
        _, vars2 = gql.calls[1]
        assert vars1["states"] == ["RUNNING"]
        assert vars1["includeDeleted"] is True
        assert vars1["perPage"] == 1
        assert vars2["cursor"] == "c1"

    def test_failed_list_result_loads_details_once(self, api, gql):
        failed = import_fragment_dict(
            state="FAILED", errorCode="HF_TOKEN_INVALID", errorMessage="bad token"
        )
        row = {
            k: v
            for k, v in failed.items()
            if k not in ("events", "errorCode", "errorMessage")
        }
        gql.payloads.extend(
            [
                {
                    "organization": {
                        "registryHuggingFaceImports": {
                            "pageInfo": {"hasNextPage": False, "endCursor": None},
                            "edges": [{"node": row}],
                        }
                    }
                },
                {"registryHuggingFaceImport": failed},
            ]
        )

        imp = next(api.huggingface_imports("acme"))
        assert len(gql.calls) == 1
        assert "errorCode" not in gql.calls[0][0]
        assert "errorMessage" not in gql.calls[0][0]
        assert imp.error_code == "HF_TOKEN_INVALID"
        assert imp.error_message == "bad token"
        with raises(HuggingFaceImportError, match="bad token"):
            imp.wait()
        assert len(gql.calls) == 2
