# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Authorization at the model-import HTTP boundary."""

from __future__ import annotations

from unittest.mock import ANY, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auto_ontology.server import owners
from auto_ontology.server.model_interchange import router as model_router

_USER_HEADER = "x-auto-ontology-user-id"


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    app.include_router(model_router.router, prefix="/api")
    return TestClient(app)


def test_a_viewer_cannot_run_a_replacing_import(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(owners.postgres_dal, "get_user_role", lambda _user_id: "viewer")
    apply = MagicMock(return_value={})
    monkeypatch.setattr(model_router.service, "import_model", apply)

    response = client.post(
        "/api/model/import?replace=true",
        content=b"model",
        headers={_USER_HEADER: "viewer-1"},
    )

    assert response.status_code == 403
    apply.assert_not_called()


def test_an_admin_can_run_a_replacing_import(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(owners.postgres_dal, "get_user_role", lambda _user_id: "admin")
    apply = MagicMock(return_value={"replace": True})
    monkeypatch.setattr(model_router.service, "import_model", apply)

    response = client.post(
        "/api/model/import?replace=true",
        content=b"model",
        headers={_USER_HEADER: "admin-1"},
    )

    assert response.status_code == 200
    apply.assert_called_once_with(
        "model", replace=True, embed=True, user_id="admin-1", authorize=ANY
    )


def test_a_viewer_can_still_run_an_additive_import(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(owners.postgres_dal, "get_user_role", lambda _user_id: "viewer")
    apply = MagicMock(return_value={"replace": False})
    monkeypatch.setattr(model_router.service, "import_model", apply)

    response = client.post(
        "/api/model/import?replace=false",
        content=b"model",
        headers={_USER_HEADER: "viewer-1"},
    )

    assert response.status_code == 200
    apply.assert_called_once_with(
        "model", replace=False, embed=True, user_id="viewer-1", authorize=ANY
    )


# --------------------------------------------------------------------------
# A reference ontology that cannot be stored is a client error
# --------------------------------------------------------------------------

_REFERENCE_TERMS = """
    - id: acme.LegalEntity
      name: Legal Entity
      attributes:
        - id: acme.LegalName
          name: Legal Name
        - id: acme.TaxId
          name: Tax Id
    - id: acme.Contract
      name: Contract
"""


def _reference_yaml(name: str = "acme-core", terms: str = _REFERENCE_TERMS) -> bytes:
    return (
        f"reference_ontology:\n  name: '{name}'\n  version: 1.0.0\n  terms:{terms}"
    ).encode()


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        pytest.param(_reference_yaml(name=" "), "name", id="blank-ontology-name"),
        pytest.param(
            _reference_yaml(
                terms=_REFERENCE_TERMS.replace("id: acme.Contract", "id: ''")
            ),
            "id",
            id="blank-term-id",
        ),
        pytest.param(
            _reference_yaml(terms=_REFERENCE_TERMS.replace("name: Tax Id", "name: ''")),
            "name",
            id="blank-attribute-name",
        ),
        pytest.param(
            _reference_yaml(
                terms=_REFERENCE_TERMS.replace("acme.Contract", "acme.LegalEntity")
            ),
            "acme.LegalEntity",
            id="duplicate-term-id",
        ),
        pytest.param(
            _reference_yaml(
                terms=_REFERENCE_TERMS.replace("acme.TaxId", "acme.LegalName")
            ),
            "acme.LegalName",
            id="duplicate-attribute-id",
        ),
        pytest.param(
            _reference_yaml(
                terms=_REFERENCE_TERMS.replace("name: Contract", "name: Legal Entity")
            ),
            "Legal Entity",
            id="duplicate-term-name",
        ),
        pytest.param(
            _reference_yaml(
                terms=_REFERENCE_TERMS.replace("name: Tax Id", "name: Legal Name")
            ),
            "Legal Name",
            id="duplicate-attribute-name",
        ),
    ],
)
def test_a_clashing_reference_ontology_is_refused_with_a_clear_error(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    body: bytes,
    expected: str,
) -> None:
    """The import names the problem and answers 422, never a server error.

    These are found before anything is written, so the refusal needs no
    database and leaves nothing behind.
    """
    monkeypatch.setattr(owners.postgres_dal, "get_user_role", lambda _user_id: "admin")

    response = client.post(
        "/api/model/import?replace=true&embed=false",
        content=body,
        headers={_USER_HEADER: "admin-1"},
    )

    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert isinstance(detail, str)
    assert expected in detail


def test_a_reference_term_without_an_id_is_refused_with_a_clear_error(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing field fails when the document is read, and is still a 422."""
    monkeypatch.setattr(owners.postgres_dal, "get_user_role", lambda _user_id: "admin")

    response = client.post(
        "/api/model/import?replace=true&embed=false",
        content=_reference_yaml(terms="\n    - name: No Id\n"),
        headers={_USER_HEADER: "admin-1"},
    )

    assert response.status_code == 422, response.text
    assert "id" in str(response.json()["detail"])


def test_two_live_matches_in_one_ontology_are_refused_with_a_clear_error(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A term holds one suggested-or-certified match per reference ontology.

    The document is refused before anything is read or written, so the refusal
    needs no database.
    """
    monkeypatch.setattr(owners.postgres_dal, "get_user_role", lambda _user_id: "admin")
    body = b"""
semantic_layer:
  terms:
    - id: t-1
      name: Client
      matches:
        - {ontology: acme-core, version: 1.0.0, id: acme.LegalEntity, status: certified}
        - {ontology: acme-core, version: 1.0.0, id: acme.Contract, status: suggested}
        - {ontology: acme-core, version: 1.0.0, id: acme.Invoice, status: rejected}
"""

    response = client.post(
        "/api/model/import?replace=true&embed=false",
        content=body,
        headers={_USER_HEADER: "admin-1"},
    )

    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert isinstance(detail, str)
    assert "acme.LegalEntity" in detail and "acme.Contract" in detail
    assert "acme.Invoice" not in detail


# --------------------------------------------------------------------------
# What a non-replacing import may write without catalog-wide edit permission
# --------------------------------------------------------------------------

_SUGGESTED_ONLY = b"""
semantic_layer:
  terms:
    - id: t-1
      name: Client
      matches:
        - {ontology: acme-core, id: acme.LegalEntity, status: suggested}
"""


def _decided(status: str, *, on_attribute: bool = False) -> bytes:
    match = f"{{ontology: acme-core, id: acme.LegalEntity, status: {status}}}"
    if on_attribute:
        return f"""
semantic_layer:
  terms:
    - id: t-1
      name: Client
      columns_attributes:
        - id: a-1
          name: name
          column_id: c-1
          matches:
            - {match}
""".encode()
    return f"""
semantic_layer:
  terms:
    - id: t-1
      name: Client
      matches:
        - {match}
""".encode()


@pytest.fixture
def applied(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Replaces the store write; the document is still read and checked for real."""
    apply = MagicMock(return_value={})
    monkeypatch.setattr(model_router.service.dal, "apply_import_model", apply)
    return apply


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(_reference_yaml(), id="reference-ontology"),
        pytest.param(_decided("certified"), id="certified-term-match"),
        pytest.param(_decided("rejected"), id="rejected-term-match"),
        pytest.param(
            _decided("certified", on_attribute=True), id="certified-attribute-match"
        ),
    ],
)
def test_a_viewer_cannot_import_shared_vocabulary_or_decisions_even_without_replace(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    applied: MagicMock,
    body: bytes,
) -> None:
    """A reference ontology is shared by every database, and a certified or
    rejected match is a person's decision: either needs catalog-wide edit."""
    monkeypatch.setattr(owners.postgres_dal, "get_user_role", lambda _user_id: "viewer")

    response = client.post(
        "/api/model/import?replace=false&embed=false",
        content=body,
        headers={_USER_HEADER: "viewer-1"},
    )

    assert response.status_code == 403, response.text
    assert response.json()["detail"] == "You do not have permission to edit this"
    applied.assert_not_called()


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(_reference_yaml(), id="reference-ontology"),
        pytest.param(_decided("certified"), id="certified-term-match"),
        pytest.param(_decided("rejected"), id="rejected-term-match"),
    ],
)
def test_an_editor_can_import_shared_vocabulary_and_decisions_without_replace(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    applied: MagicMock,
    body: bytes,
) -> None:
    monkeypatch.setattr(owners.postgres_dal, "get_user_role", lambda _user_id: "admin")

    response = client.post(
        "/api/model/import?replace=false&embed=false",
        content=body,
        headers={_USER_HEADER: "admin-1"},
    )

    assert response.status_code == 200, response.text
    applied.assert_called_once_with(
        ANY, replace=False, embed_buffer=None, user_id="admin-1"
    )


def test_a_viewer_can_still_import_suggested_matches_without_replace(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    applied: MagicMock,
) -> None:
    monkeypatch.setattr(owners.postgres_dal, "get_user_role", lambda _user_id: "viewer")

    response = client.post(
        "/api/model/import?replace=false&embed=false",
        content=_SUGGESTED_ONLY,
        headers={_USER_HEADER: "viewer-1"},
    )

    assert response.status_code == 200, response.text
    applied.assert_called_once_with(
        ANY, replace=False, embed_buffer=None, user_id="viewer-1"
    )


def test_a_viewer_can_still_import_a_plain_database_model_without_replace(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    applied: MagicMock,
) -> None:
    monkeypatch.setattr(owners.postgres_dal, "get_user_role", lambda _user_id: "viewer")

    response = client.post(
        "/api/model/import?replace=false&embed=false",
        content=b"semantic_layer:\n  terms:\n    - id: t-1\n      name: Client\n",
        headers={_USER_HEADER: "viewer-1"},
    )

    assert response.status_code == 200, response.text
    applied.assert_called_once()
