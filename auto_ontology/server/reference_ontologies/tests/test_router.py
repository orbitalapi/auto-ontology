# SPDX-FileCopyrightText: Copyright (c) 2026, COPYRIGHT-OWNER-TBC
# SPDX-License-Identifier: Apache-2.0

"""The HTTP routes for reference ontologies and the matches people decide on.

Run against Postgres: each test builds a small catalog under a unique prefix
(one database, two tables, a term per table with an attribute per column),
imports a reference ontology under the same prefix, and removes all of it
afterwards. The model and the embedding endpoint are never called: the
re-embed after a decision is replaced, and so is the vector store.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auto_ontology.server import owners
from auto_ontology.server.reference_ontologies import matching
from auto_ontology.server.reference_ontologies import router as reference_router
from auto_ontology.server.reference_ontologies import service

_USER_HEADER = "x-auto-ontology-user-id"

ADMIN = {_USER_HEADER: "admin-1"}
VIEWER = {_USER_HEADER: "viewer-1"}
#: A viewer by role, but a member of the admin group that owns ``World.client``.
MEMBER = {_USER_HEADER: "member-1"}

_ROLES = {"admin-1": "admin", "viewer-1": "viewer", "member-1": "viewer"}
_OWNER_GROUP = "group-owners"


@pytest.fixture(autouse=True)
def _store_ready() -> None:
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    from auto_ontology.dal.session import store

    try:
        store().query_read("SELECT 1 FROM term__reference_term LIMIT 1")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"auto_ontology schema unavailable (alembic upgrade head): {exc}")


@pytest.fixture(autouse=True)
def _people(monkeypatch: pytest.MonkeyPatch) -> None:
    """Three callers: an admin, a viewer, and a viewer in the owner group."""
    monkeypatch.setattr(
        owners.postgres_dal, "get_user_role", lambda user_id: _ROLES.get(user_id)
    )
    monkeypatch.setattr(
        owners.groups_dal,
        "get_group",
        lambda group_id: (
            {"id": _OWNER_GROUP, "role": "admin", "users": [{"id": "member-1"}]}
            if group_id == _OWNER_GROUP
            else None
        ),
    )


@pytest.fixture(autouse=True)
def refresh(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Replaces the re-embed a decision triggers; no embedding endpoint is called."""
    mock = MagicMock(return_value=0)
    monkeypatch.setattr(service, "refresh_reference_vocabulary", mock)
    return mock


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    app.include_router(reference_router.router, prefix="/api")
    return TestClient(app)


class World:
    """A database with two terms, and a reference ontology, under one prefix."""

    def __init__(self, prefix: str) -> None:
        from auto_ontology.dal import schema as s

        self.prefix = prefix
        self.database_name = f"{prefix}-crm"
        self.database = self._add(s.catalog_database, name=self.database_name)
        self.schema = self._add(
            s.catalog_schema, database_id=self.database, name="public"
        )
        self.client, self.client_table, self.client_attributes = self._term(
            "Client", ("name", "tax_id")
        )
        self.invoice, self.invoice_table, self.invoice_attributes = self._term(
            "Invoice", ("total",)
        )
        self.ontology_name = f"{prefix}-acme"
        self._import_ontology()

    # -- building ---------------------------------------------------------

    def _add(self, table: Any, **values: Any) -> str:
        from auto_ontology.dal.session import store

        return store().query_write(
            table.insert().values(**values).returning(table.c.id)
        )[0]["id"]

    def _link(self, table: Any, **values: Any) -> None:
        from auto_ontology.dal.session import store

        store().query_write(table.insert().values(**values))

    def _term(
        self, label: str, columns: tuple[str, ...]
    ) -> tuple[str, str, dict[str, str]]:
        from auto_ontology.dal import schema as s

        table = self._add(
            s.catalog_table, schema_id=self.schema, name=f"{label.lower()}s"
        )
        name = f"{label} {self.prefix}"
        term = self._add(s.term, name=name, description=f"A {label.lower()}.")
        self._link(s.table__term, table_id=table, term_id=term)
        attributes: dict[str, str] = {}
        for position, column in enumerate(columns, start=1):
            column_id = self._add(
                s.catalog_column,
                table_id=table,
                name=column,
                ordinal_position=position,
            )
            attribute = self._add(
                s.column_attribute,
                name=column,
                source_column=column,
                term_name=name,
                table_id=table,
            )
            self._link(
                s.column__has_attribute, column_id=column_id, attribute_id=attribute
            )
            self._link(s.column_attribute__term, attribute_id=attribute, term_id=term)
            attributes[column] = attribute
        return term, table, attributes

    def _import_ontology(self) -> None:
        from auto_ontology.dal import model_interchange as mi
        from auto_ontology.dal import reference_ontologies as ro
        from auto_ontology.server.model_interchange.schemas import (
            AutoOntologyModelDocument,
        )

        mi.apply_import_model(
            AutoOntologyModelDocument.model_validate(
                {
                    "reference_ontology": {
                        "name": self.ontology_name,
                        "version": "2.1.0",
                        "description": "Acme's core business vocabulary",
                        "terms": _ACME,
                    }
                }
            ),
            replace=True,
        )
        ontology = ro.fetch_reference_ontology(self.ontology_name)
        assert ontology is not None
        self.ontology = ontology["id"]
        terms = ro.fetch_reference_terms(self.ontology)
        self.ref = {term["imported_id"]: term["id"] for term in terms}
        self.ref_attr = {
            attribute["imported_id"]: attribute["id"]
            for term in terms
            for attribute in term["attributes"]
        }

    def own_client_by_group(self) -> None:
        from auto_ontology.dal import schema as s
        from auto_ontology.dal.session import store

        store().query_write(
            s.term.update()
            .where(s.term.c.id == self.client)
            .values(owner_id=_OWNER_GROUP)
        )

    # -- reading ----------------------------------------------------------

    def term_matches(self, term_id: str | None = None) -> dict[str, str]:
        """Reference term id -> status, for one discovered term."""
        from auto_ontology.dal.reference_matches import fetch_term_matches

        return {
            row["reference_term_id"]: row["status"]
            for row in fetch_term_matches(term_id or self.client)
        }

    def attribute_matches(self, attribute_id: str) -> dict[str, str]:
        from auto_ontology.dal.reference_matches import fetch_attribute_matches

        return {
            row["reference_attribute_id"]: row["status"]
            for row in fetch_attribute_matches(attribute_id)
        }

    # -- writing, as the match step would ---------------------------------

    def suggest(self, term_id: str, reference_term_id: str) -> None:
        from auto_ontology.dal.reference_matches import replace_suggested_term_match

        assert replace_suggested_term_match(term_id, self.ontology, reference_term_id)

    def suggest_attribute(self, attribute_id: str, reference_attribute_id: str) -> None:
        from auto_ontology.dal.reference_matches import (
            replace_suggested_attribute_matches,
        )

        assert replace_suggested_attribute_matches(
            [attribute_id], self.ontology, {attribute_id: reference_attribute_id}
        )

    def cleanup(self) -> None:
        from auto_ontology.dal import schema as s
        from auto_ontology.dal.session import store

        store().query_write(
            s.reference_ontology.delete().where(
                s.reference_ontology.c.name.like(f"{self.prefix}%")
            )
        )
        store().query_write(
            s.column_attribute.delete().where(
                s.column_attribute.c.term_name.like(f"%{self.prefix}")
            )
        )
        store().query_write(
            s.term.delete().where(s.term.c.name.like(f"%{self.prefix}"))
        )
        store().query_write(
            s.catalog_database.delete().where(
                s.catalog_database.c.name.like(f"{self.prefix}%")
            )
        )


_ACME = [
    {
        "id": "acme.LegalEntity",
        "name": "Legal Entity",
        "description": "A person or organisation that can enter a contract.",
        "synonyms": ["Counterparty"],
        "attributes": [
            {
                "id": "acme.LegalName",
                "name": "Legal Name",
                "datatype": "text",
                "required": True,
            },
            {"id": "acme.TaxId", "name": "Tax Id"},
        ],
    },
    {
        "id": "acme.Contract",
        "name": "Contract",
        "description": "An agreement between legal entities.",
    },
    {"id": "acme.Invoice", "name": "Invoice", "description": "A bill."},
]


@pytest.fixture
def world() -> Iterator[World]:
    w = World(f"rr-{uuid.uuid4().hex[:8]}")
    yield w
    w.cleanup()


def _refreshed(refresh: MagicMock) -> list[tuple[list[str], list[str]]]:
    """(term ids, attribute ids) for each re-embed asked for, in order."""
    return [(list(call.args[0]), list(call.args[1])) for call in refresh.call_args_list]


def _term_url(world: World, *rest: str) -> str:
    return "/".join(["/api/terms", world.client, "reference-matches", *rest])


def _attribute_url(world: World, *rest: str) -> str:
    return "/".join(
        [
            "/api/terms",
            world.client,
            "column-attributes",
            world.client_attributes["name"],
            "reference-matches",
            *rest,
        ]
    )


# --------------------------------------------------------------------------
# Reading reference ontologies
# --------------------------------------------------------------------------


def test_the_list_names_each_ontology_with_its_term_count(
    client: TestClient, world: World
) -> None:
    response = client.get("/api/reference-ontologies", headers=VIEWER)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["count"] == len(body["data"])
    [ours] = [row for row in body["data"] if row["id"] == world.ontology]
    assert {key: ours[key] for key in ours if key != "revision"} == {
        "id": world.ontology,
        "name": world.ontology_name,
        "version": "2.1.0",
        "description": "Acme's core business vocabulary",
        "term_count": 3,
    }
    assert isinstance(ours["revision"], int)


def test_one_ontology_is_read_by_id(client: TestClient, world: World) -> None:
    response = client.get(f"/api/reference-ontologies/{world.ontology}")

    assert response.status_code == 200, response.text
    data = response.json()["data"]
    assert data["name"] == world.ontology_name
    assert data["version"] == "2.1.0"
    assert data["term_count"] == 3


def test_an_ontologys_terms_come_by_name_in_pages_with_their_attributes(
    client: TestClient, world: World
) -> None:
    first = client.get(f"/api/reference-ontologies/{world.ontology}/terms?limit=2")
    rest = client.get(
        f"/api/reference-ontologies/{world.ontology}/terms?skip=2&limit=2"
    )
    everything = client.get(f"/api/reference-ontologies/{world.ontology}/terms")

    assert first.status_code == 200, first.text
    page = first.json()
    assert (page["count"], page["total"]) == (2, 3)
    assert [term["name"] for term in page["data"]] == ["Contract", "Invoice"]
    assert [term["name"] for term in rest.json()["data"]] == ["Legal Entity"]
    assert rest.json()["total"] == 3
    assert everything.json()["count"] == everything.json()["total"] == 3

    [legal_entity] = rest.json()["data"]
    assert legal_entity == {
        "id": world.ref["acme.LegalEntity"],
        "imported_id": "acme.LegalEntity",
        "name": "Legal Entity",
        "description": "A person or organisation that can enter a contract.",
        "synonyms": ["Counterparty"],
        "attributes": [
            {
                "id": world.ref_attr["acme.LegalName"],
                "imported_id": "acme.LegalName",
                "reference_term_id": world.ref["acme.LegalEntity"],
                "name": "Legal Name",
                # The import stores what a document leaves out as empty.
                "description": "",
                "datatype": "text",
                "required": True,
            },
            {
                "id": world.ref_attr["acme.TaxId"],
                "imported_id": "acme.TaxId",
                "reference_term_id": world.ref["acme.LegalEntity"],
                "name": "Tax Id",
                "description": "",
                "datatype": "",
                "required": False,
            },
        ],
    }


def test_coverage_counts_matches_per_reference_term_and_for_one_database(
    client: TestClient, world: World
) -> None:
    world.suggest(world.client, world.ref["acme.LegalEntity"])
    client.post(
        _term_url(world, world.ref["acme.LegalEntity"], "certify"), headers=ADMIN
    )
    world.suggest(world.invoice, world.ref["acme.Invoice"])

    everywhere = client.get(f"/api/reference-ontologies/{world.ontology}/coverage")
    one_database = client.get(
        f"/api/reference-ontologies/{world.ontology}/coverage",
        params={"database_name": world.database_name},
    )

    assert everywhere.status_code == 200, everywhere.text
    data = everywhere.json()["data"]
    assert data["ontology_id"] == world.ontology
    assert data["database"] is None
    by_name = {row["name"]: row for row in data["terms"]}
    assert by_name["Legal Entity"] == {
        "reference_term_id": world.ref["acme.LegalEntity"],
        "imported_id": "acme.LegalEntity",
        "name": "Legal Entity",
        "certified": 1,
        "suggested": 0,
        "rejected": 0,
    }
    assert (by_name["Invoice"]["suggested"], by_name["Contract"]["certified"]) == (1, 0)
    assert one_database.json()["data"]["database"] == {
        "database_name": world.database_name,
        "terms": 2,
        "certified": 1,
        "suggested": 1,
        "unmatched": 0,
    }


def test_coverage_for_an_unknown_database_is_a_404(
    client: TestClient, world: World
) -> None:
    response = client.get(
        f"/api/reference-ontologies/{world.ontology}/coverage",
        params={"database_name": f"{world.prefix}-nowhere"},
    )

    assert response.status_code == 404
    assert "nowhere" in response.json()["detail"]


@pytest.mark.parametrize(
    ("method", "suffix"),
    [
        ("get", ""),
        ("get", "/terms"),
        ("get", "/coverage"),
        ("delete", ""),
        ("post", "/embeddings"),
    ],
)
def test_an_unknown_ontology_is_a_404(
    client: TestClient, world: World, method: str, suffix: str
) -> None:
    response = client.request(
        method, f"/api/reference-ontologies/no-such-ontology{suffix}", headers=ADMIN
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Reference ontology not found"


# --------------------------------------------------------------------------
# A term's matches
# --------------------------------------------------------------------------


def test_a_terms_matches_name_the_reference_term_and_its_ontology(
    client: TestClient, world: World
) -> None:
    world.suggest(world.client, world.ref["acme.LegalEntity"])

    response = client.get(_term_url(world), headers=VIEWER)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["count"] == 1
    [match] = body["data"]
    assert {key: match[key] for key in match if key not in {"created", "modified"}} == {
        "term_id": world.client,
        "reference_term_id": world.ref["acme.LegalEntity"],
        "reference_term_imported_id": "acme.LegalEntity",
        "reference_term_name": "Legal Entity",
        "reference_term_description": (
            "A person or organisation that can enter a contract."
        ),
        "reference_ontology_id": world.ontology,
        "reference_ontology_name": world.ontology_name,
        "reference_ontology_version": "2.1.0",
        "status": "suggested",
        "created_by": None,
        "modified_by": None,
    }


def test_the_matches_of_an_unknown_term_are_a_404(
    client: TestClient, world: World
) -> None:
    response = client.get("/api/terms/no-such-term/reference-matches")

    assert response.status_code == 404
    assert response.json()["detail"] == "Term not found"


def test_setting_a_match_by_hand_certifies_it_and_records_who(
    client: TestClient, world: World, refresh: MagicMock
) -> None:
    response = client.post(
        _term_url(world),
        json={"reference_term_id": world.ref["acme.LegalEntity"]},
        headers=ADMIN,
    )

    assert response.status_code == 200, response.text
    [match] = response.json()["data"]
    assert match["status"] == "certified"
    assert match["reference_term_name"] == "Legal Entity"
    assert (match["created_by"], match["modified_by"]) == ("admin-1", "admin-1")
    assert world.term_matches() == {world.ref["acme.LegalEntity"]: "certified"}
    assert _refreshed(refresh) == [([world.client], [])]


def test_setting_a_second_match_in_one_ontology_replaces_the_first(
    client: TestClient, world: World
) -> None:
    for imported_id in ("acme.LegalEntity", "acme.Contract"):
        response = client.post(
            _term_url(world),
            json={"reference_term_id": world.ref[imported_id]},
            headers=ADMIN,
        )
        assert response.status_code == 200, response.text

    assert world.term_matches() == {world.ref["acme.Contract"]: "certified"}


def test_setting_a_match_to_an_unknown_reference_term_is_a_404(
    client: TestClient, world: World
) -> None:
    response = client.post(
        _term_url(world), json={"reference_term_id": "no-such"}, headers=ADMIN
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Reference term not found"
    assert world.term_matches() == {}


@pytest.mark.parametrize(
    ("method", "suffix"),
    [("post", ""), ("post", "/certify"), ("post", "/reject"), ("delete", "")],
)
def test_writing_the_match_of_an_unknown_term_is_a_404(
    client: TestClient, world: World, method: str, suffix: str
) -> None:
    reference = world.ref["acme.LegalEntity"]
    url = (
        "/api/terms/no-such-term/reference-matches"
        if method == "post" and not suffix
        else f"/api/terms/no-such-term/reference-matches/{reference}{suffix}"
    )

    response = client.request(
        method, url, json={"reference_term_id": reference}, headers=ADMIN
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Term not found"


def test_certifying_a_suggestion_records_who(
    client: TestClient, world: World, refresh: MagicMock
) -> None:
    world.suggest(world.client, world.ref["acme.LegalEntity"])

    response = client.post(
        _term_url(world, world.ref["acme.LegalEntity"], "certify"), headers=ADMIN
    )

    assert response.status_code == 200, response.text
    [match] = response.json()["data"]
    assert (match["status"], match["modified_by"]) == ("certified", "admin-1")
    assert _refreshed(refresh) == [([world.client], [])]


def test_certifying_with_no_match_is_a_404_and_over_a_rejection_a_409(
    client: TestClient, world: World
) -> None:
    reference = world.ref["acme.LegalEntity"]

    missing = client.post(_term_url(world, reference, "certify"), headers=ADMIN)
    client.post(_term_url(world, reference, "reject"), headers=ADMIN)
    rejected = client.post(_term_url(world, reference, "certify"), headers=ADMIN)

    assert missing.status_code == 404
    assert missing.json()["detail"] == "No match to this reference term"
    assert rejected.status_code == 409
    assert "rejected" in rejected.json()["detail"]
    assert world.term_matches() == {reference: "rejected"}


def test_certifying_a_certified_match_changes_nothing(
    client: TestClient, world: World
) -> None:
    reference = world.ref["acme.LegalEntity"]
    client.post(_term_url(world), json={"reference_term_id": reference}, headers=ADMIN)

    response = client.post(_term_url(world, reference, "certify"), headers=VIEWER)

    # A viewer may not certify; the route refuses before it reads the match.
    assert response.status_code == 403
    again = client.post(_term_url(world, reference, "certify"), headers=ADMIN)
    assert again.status_code == 200
    assert world.term_matches() == {reference: "certified"}


def test_rejecting_a_certified_match_re_embeds_the_term(
    client: TestClient, world: World, refresh: MagicMock
) -> None:
    reference = world.ref["acme.LegalEntity"]
    client.post(_term_url(world), json={"reference_term_id": reference}, headers=ADMIN)
    refresh.reset_mock()

    response = client.post(_term_url(world, reference, "reject"), headers=ADMIN)

    assert response.status_code == 200, response.text
    [match] = response.json()["data"]
    assert (match["status"], match["modified_by"]) == ("rejected", "admin-1")
    assert _refreshed(refresh) == [([world.client], [])]


def test_rejecting_a_suggestion_re_embeds_nothing(
    client: TestClient, world: World, refresh: MagicMock
) -> None:
    world.suggest(world.client, world.ref["acme.LegalEntity"])

    response = client.post(
        _term_url(world, world.ref["acme.LegalEntity"], "reject"), headers=ADMIN
    )

    assert response.status_code == 200, response.text
    refresh.assert_not_called()


def test_removing_a_match_deletes_it_and_a_second_remove_is_a_404(
    client: TestClient, world: World, refresh: MagicMock
) -> None:
    reference = world.ref["acme.LegalEntity"]
    client.post(_term_url(world), json={"reference_term_id": reference}, headers=ADMIN)
    refresh.reset_mock()

    removed = client.delete(_term_url(world, reference), headers=ADMIN)
    again = client.delete(_term_url(world, reference), headers=ADMIN)

    assert removed.status_code == 200, removed.text
    assert removed.json() == {"data": [], "count": 0}
    assert world.term_matches() == {}
    assert _refreshed(refresh) == [([world.client], [])]
    assert again.status_code == 404
    assert again.json()["detail"] == "No match to this reference term"


def test_a_rejection_that_is_removed_can_be_suggested_again(
    client: TestClient, world: World
) -> None:
    from auto_ontology.dal.reference_matches import (
        fetch_term_checks,
        record_term_check,
        replace_suggested_term_match,
    )

    reference = world.ref["acme.LegalEntity"]
    client.post(_term_url(world, reference, "reject"), headers=ADMIN)
    record_term_check(world.client, world.ontology, 1)
    # Still rejected: the step may not offer the pair.
    assert not replace_suggested_term_match(world.client, world.ontology, reference)

    response = client.delete(_term_url(world, reference), headers=ADMIN)

    assert response.status_code == 200, response.text
    # The term is due a check again, and the pair is open to a suggestion.
    assert fetch_term_checks([world.client], world.ontology) == {}
    assert replace_suggested_term_match(world.client, world.ontology, reference)
    assert world.term_matches() == {reference: "suggested"}


def test_a_failed_re_embed_does_not_fail_the_decision(
    client: TestClient, world: World, refresh: MagicMock
) -> None:
    refresh.side_effect = RuntimeError("embedding endpoint is down")

    response = client.post(
        _term_url(world),
        json={"reference_term_id": world.ref["acme.LegalEntity"]},
        headers=ADMIN,
    )

    assert response.status_code == 200, response.text
    refresh.assert_called_once()
    assert world.term_matches() == {world.ref["acme.LegalEntity"]: "certified"}


# --------------------------------------------------------------------------
# Who may decide a term's match
# --------------------------------------------------------------------------


def _term_writes(world: World) -> list[tuple[str, str, dict[str, Any] | None]]:
    reference = world.ref["acme.LegalEntity"]
    return [
        ("post", _term_url(world), {"reference_term_id": reference}),
        ("post", _term_url(world, reference, "certify"), None),
        ("post", _term_url(world, reference, "reject"), None),
        ("delete", _term_url(world, reference), None),
    ]


@pytest.mark.parametrize("write", range(4), ids=["set", "certify", "reject", "remove"])
def test_a_viewer_cannot_decide_a_terms_match(
    client: TestClient, world: World, refresh: MagicMock, write: int
) -> None:
    world.suggest(world.client, world.ref["acme.LegalEntity"])
    method, url, body = _term_writes(world)[write]

    response = client.request(method, url, json=body, headers=VIEWER)

    assert response.status_code == 403
    assert response.json()["detail"] == "You do not have permission to edit this"
    assert world.term_matches() == {world.ref["acme.LegalEntity"]: "suggested"}
    refresh.assert_not_called()


@pytest.mark.parametrize("write", range(4), ids=["set", "certify", "reject", "remove"])
def test_a_member_of_the_terms_owner_group_can_decide_its_match(
    client: TestClient, world: World, write: int
) -> None:
    world.own_client_by_group()
    world.suggest(world.client, world.ref["acme.LegalEntity"])
    method, url, body = _term_writes(world)[write]

    response = client.request(method, url, json=body, headers=MEMBER)

    assert response.status_code == 200, response.text


def test_the_owner_group_grants_nothing_on_another_term(
    client: TestClient, world: World
) -> None:
    world.own_client_by_group()

    response = client.post(
        f"/api/terms/{world.invoice}/reference-matches",
        json={"reference_term_id": world.ref["acme.Invoice"]},
        headers=MEMBER,
    )

    assert response.status_code == 403
    assert world.term_matches(world.invoice) == {}


# --------------------------------------------------------------------------
# An attribute's matches
# --------------------------------------------------------------------------


def test_an_attributes_matches_name_the_reference_attribute_and_its_term(
    client: TestClient, world: World
) -> None:
    attribute = world.client_attributes["name"]
    world.suggest_attribute(attribute, world.ref_attr["acme.LegalName"])

    response = client.get(_attribute_url(world), headers=VIEWER)

    assert response.status_code == 200, response.text
    [match] = response.json()["data"]
    assert {key: match[key] for key in match if key not in {"created", "modified"}} == {
        "attribute_id": attribute,
        "reference_attribute_id": world.ref_attr["acme.LegalName"],
        "reference_attribute_imported_id": "acme.LegalName",
        "reference_attribute_name": "Legal Name",
        "reference_attribute_description": "",
        "reference_attribute_required": True,
        "reference_term_id": world.ref["acme.LegalEntity"],
        "reference_term_name": "Legal Entity",
        "reference_ontology_id": world.ontology,
        "reference_ontology_name": world.ontology_name,
        "reference_ontology_version": "2.1.0",
        "status": "suggested",
        "created_by": None,
        "modified_by": None,
    }


def test_an_attribute_walks_set_certify_reject_and_remove(
    client: TestClient, world: World, refresh: MagicMock
) -> None:
    attribute = world.client_attributes["name"]
    legal_name, tax_id = world.ref_attr["acme.LegalName"], world.ref_attr["acme.TaxId"]

    set_one = client.post(
        _attribute_url(world),
        json={"reference_attribute_id": legal_name},
        headers=ADMIN,
    )
    set_two = client.post(
        _attribute_url(world), json={"reference_attribute_id": tax_id}, headers=ADMIN
    )
    assert set_one.status_code == set_two.status_code == 200, set_two.text
    [match] = set_two.json()["data"]
    assert (match["status"], match["created_by"]) == ("certified", "admin-1")
    assert world.attribute_matches(attribute) == {tax_id: "certified"}
    assert _refreshed(refresh)[-1] == ([], [attribute])

    rejected = client.post(_attribute_url(world, tax_id, "reject"), headers=ADMIN)
    assert rejected.status_code == 200, rejected.text
    assert world.attribute_matches(attribute) == {tax_id: "rejected"}

    world.suggest_attribute(attribute, legal_name)
    certified = client.post(_attribute_url(world, legal_name, "certify"), headers=ADMIN)
    assert certified.status_code == 200, certified.text
    assert world.attribute_matches(attribute) == {
        tax_id: "rejected",
        legal_name: "certified",
    }

    removed = client.delete(_attribute_url(world, tax_id), headers=ADMIN)
    assert removed.status_code == 200, removed.text
    assert world.attribute_matches(attribute) == {legal_name: "certified"}
    assert client.delete(_attribute_url(world, tax_id), headers=ADMIN).status_code == (
        404
    )


def test_certifying_an_attribute_with_no_suggestion_is_a_404(
    client: TestClient, world: World
) -> None:
    response = client.post(
        _attribute_url(world, world.ref_attr["acme.LegalName"], "certify"),
        headers=ADMIN,
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "No match to this reference attribute"


def test_an_attribute_of_another_term_is_a_404(
    client: TestClient, world: World
) -> None:
    other = world.invoice_attributes["total"]

    read = client.get(
        f"/api/terms/{world.client}/column-attributes/{other}/reference-matches"
    )
    write = client.post(
        f"/api/terms/{world.client}/column-attributes/{other}/reference-matches",
        json={"reference_attribute_id": world.ref_attr["acme.LegalName"]},
        headers=ADMIN,
    )

    assert read.status_code == write.status_code == 404
    assert read.json()["detail"] == "ColumnAttribute not found"
    assert world.attribute_matches(other) == {}


def test_setting_an_attribute_match_to_an_unknown_reference_attribute_is_a_404(
    client: TestClient, world: World
) -> None:
    response = client.post(
        _attribute_url(world), json={"reference_attribute_id": "no-such"}, headers=ADMIN
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Reference attribute not found"


def _attribute_writes(world: World) -> list[tuple[str, str, dict[str, Any] | None]]:
    reference = world.ref_attr["acme.LegalName"]
    return [
        ("post", _attribute_url(world), {"reference_attribute_id": reference}),
        ("post", _attribute_url(world, reference, "certify"), None),
        ("post", _attribute_url(world, reference, "reject"), None),
        ("delete", _attribute_url(world, reference), None),
    ]


@pytest.mark.parametrize("write", range(4), ids=["set", "certify", "reject", "remove"])
def test_a_viewer_cannot_decide_an_attributes_match(
    client: TestClient, world: World, refresh: MagicMock, write: int
) -> None:
    attribute = world.client_attributes["name"]
    world.suggest_attribute(attribute, world.ref_attr["acme.LegalName"])
    method, url, body = _attribute_writes(world)[write]

    response = client.request(method, url, json=body, headers=VIEWER)

    assert response.status_code == 403
    assert world.attribute_matches(attribute) == {
        world.ref_attr["acme.LegalName"]: "suggested"
    }
    refresh.assert_not_called()


@pytest.mark.parametrize("write", range(4), ids=["set", "certify", "reject", "remove"])
def test_an_attribute_takes_the_permission_the_attribute_edit_route_does(
    client: TestClient, world: World, write: int
) -> None:
    """As ``PATCH /terms/{term_id}/column-attributes/{attr_id}``: the role decides.

    The owning term's owner group is not consulted for an attribute, there or
    here, so a viewer in that group is refused.
    """
    world.own_client_by_group()
    attribute = world.client_attributes["name"]
    world.suggest_attribute(attribute, world.ref_attr["acme.LegalName"])
    method, url, body = _attribute_writes(world)[write]

    refused = client.request(method, url, json=body, headers=MEMBER)
    allowed = client.request(method, url, json=body, headers=ADMIN)

    assert refused.status_code == 403
    assert allowed.status_code == 200, allowed.text


# --------------------------------------------------------------------------
# Where is this held
# --------------------------------------------------------------------------


def test_where_a_reference_term_is_held_lists_terms_with_their_tables(
    client: TestClient, world: World
) -> None:
    legal_entity = world.ref["acme.LegalEntity"]
    client.post(
        _term_url(world), json={"reference_term_id": legal_entity}, headers=ADMIN
    )
    world.suggest(world.invoice, legal_entity)

    everything = client.get(f"/api/reference-terms/{legal_entity}/matches")
    certified = client.get(
        f"/api/reference-terms/{legal_entity}/matches", params={"status": "certified"}
    )

    assert everything.status_code == 200, everything.text
    assert [row["term_id"] for row in everything.json()["data"]] == [
        world.client,
        world.invoice,
    ]
    assert certified.json() == {
        "count": 1,
        "data": [
            {
                "term_id": world.client,
                "term_name": f"Client {world.prefix}",
                "term_description": "A client.",
                "status": "certified",
                "database_names": [world.database_name],
                "tables": [
                    {
                        "table_id": world.client_table,
                        "table_name": "clients",
                        "schema_name": "public",
                        "database_id": world.database,
                        "database_name": world.database_name,
                    }
                ],
            }
        ],
    }


def test_where_a_reference_term_is_held_can_list_rejections(
    client: TestClient, world: World
) -> None:
    legal_entity = world.ref["acme.LegalEntity"]
    client.post(_term_url(world, legal_entity, "reject"), headers=ADMIN)

    default = client.get(f"/api/reference-terms/{legal_entity}/matches")
    rejected = client.get(
        f"/api/reference-terms/{legal_entity}/matches", params={"status": "rejected"}
    )

    assert default.json()["data"] == []
    assert [row["status"] for row in rejected.json()["data"]] == ["rejected"]


def test_where_a_reference_attribute_is_held_lists_attributes_with_their_columns(
    client: TestClient, world: World
) -> None:
    attribute = world.client_attributes["tax_id"]
    tax_id = world.ref_attr["acme.TaxId"]
    world.suggest_attribute(attribute, tax_id)

    response = client.get(f"/api/reference-attributes/{tax_id}/matches")

    assert response.status_code == 200, response.text
    [row] = response.json()["data"]
    assert {key: row[key] for key in row if key != "columns"} == {
        "attribute_id": attribute,
        "attribute_name": "tax_id",
        "term_id": world.client,
        "term_name": f"Client {world.prefix}",
        "status": "suggested",
    }
    [column] = row["columns"]
    assert {
        key: column[key]
        for key in ("column_name", "table_id", "table_name", "database_name")
    } == {
        "column_name": "tax_id",
        "table_id": world.client_table,
        "table_name": "clients",
        "database_name": world.database_name,
    }


@pytest.mark.parametrize("kind", ["reference-terms", "reference-attributes"])
def test_where_an_unknown_reference_is_held_is_a_404(
    client: TestClient, world: World, kind: str
) -> None:
    response = client.get(f"/api/{kind}/no-such/matches")

    assert response.status_code == 404


def test_an_unknown_status_filter_is_refused(client: TestClient, world: World) -> None:
    response = client.get(
        f"/api/reference-terms/{world.ref['acme.LegalEntity']}/matches",
        params={"status": "maybe"},
    )

    assert response.status_code == 422


# --------------------------------------------------------------------------
# Zone scoping
# --------------------------------------------------------------------------


@pytest.fixture
def only_invoices(world: World, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """A zone that grants the invoices table only; its id, as a zone list."""
    from auto_ontology.dal import users

    real = users.get_accessible_catalog_ids_for_zones
    zone = f"zone-{world.prefix}"

    def accessible(zone_ids: list[str]) -> dict[str, set[str]]:
        if list(zone_ids) == [zone]:
            return {
                "db_ids": {world.database},
                "schema_ids": {world.schema},
                "table_ids": {world.invoice_table},
            }
        return real(zone_ids)

    monkeypatch.setattr(users, "get_accessible_catalog_ids_for_zones", accessible)
    return [zone]


def test_a_term_outside_the_callers_zones_has_no_matches_to_read(
    world: World, only_invoices: list[str]
) -> None:
    world.suggest(world.client, world.ref["acme.LegalEntity"])

    assert service.term_matches(world.client, zone_ids=only_invoices) is None
    assert service.term_matches(world.invoice, zone_ids=only_invoices) == []
    assert len(service.term_matches(world.client) or []) == 1
    assert (
        service.attribute_matches(
            world.client, world.client_attributes["name"], zone_ids=only_invoices
        )
        is None
    )


def test_where_it_is_held_leaves_out_what_is_outside_the_callers_zones(
    world: World, only_invoices: list[str]
) -> None:
    legal_entity = world.ref["acme.LegalEntity"]
    world.suggest(world.client, legal_entity)
    world.suggest(world.invoice, legal_entity)
    world.suggest_attribute(
        world.client_attributes["tax_id"], world.ref_attr["acme.TaxId"]
    )

    terms = service.terms_matched_to(legal_entity, zone_ids=only_invoices)
    attributes = service.attributes_matched_to(
        world.ref_attr["acme.TaxId"], zone_ids=only_invoices
    )

    assert [row["term_id"] for row in terms or []] == [world.invoice]
    assert attributes == []
    assert len(service.terms_matched_to(legal_entity) or []) == 2


# --------------------------------------------------------------------------
# Deleting an ontology and rebuilding its vectors
# --------------------------------------------------------------------------


@pytest.fixture
def reference_vdb(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    vdb = MagicMock()
    monkeypatch.setattr(service, "get_reference_vdb", lambda: vdb)
    return vdb


def test_deleting_an_ontology_removes_its_terms_matches_and_vectors(
    client: TestClient, world: World, refresh: MagicMock, reference_vdb: MagicMock
) -> None:
    from auto_ontology.dal import reference_ontologies as ro

    client.post(
        _term_url(world),
        json={"reference_term_id": world.ref["acme.LegalEntity"]},
        headers=ADMIN,
    )
    world.suggest(world.invoice, world.ref["acme.Invoice"])
    world.suggest_attribute(
        world.client_attributes["name"], world.ref_attr["acme.LegalName"]
    )
    refresh.reset_mock()

    response = client.delete(
        f"/api/reference-ontologies/{world.ontology}", headers=ADMIN
    )

    assert response.status_code == 200, response.text
    assert response.json() == {"data": {"id": world.ontology}}
    assert ro.fetch_reference_ontology(world.ontology_name) is None
    assert ro.fetch_reference_terms(world.ontology) == []
    assert world.term_matches() == {}
    assert world.term_matches(world.invoice) == {}
    assert world.attribute_matches(world.client_attributes["name"]) == {}
    reference_vdb.delete_by_database.assert_called_once_with(world.ontology)
    # Only the term with a certified match had its search text changed.
    assert _refreshed(refresh) == [([world.client], [])]
    assert client.get(f"/api/reference-ontologies/{world.ontology}").status_code == 404


def test_a_viewer_cannot_delete_an_ontology(
    client: TestClient, world: World, reference_vdb: MagicMock
) -> None:
    from auto_ontology.dal import reference_ontologies as ro

    response = client.delete(
        f"/api/reference-ontologies/{world.ontology}", headers=VIEWER
    )

    assert response.status_code == 403
    assert ro.fetch_reference_ontology(world.ontology_name) is not None
    reference_vdb.delete_by_database.assert_not_called()


def test_a_failed_vector_delete_does_not_fail_the_ontology_delete(
    client: TestClient, world: World, reference_vdb: MagicMock
) -> None:
    reference_vdb.delete_by_database.side_effect = RuntimeError("vector store down")

    response = client.delete(
        f"/api/reference-ontologies/{world.ontology}", headers=ADMIN
    )

    assert response.status_code == 200, response.text


def test_rebuilding_vectors_without_an_embedding_key_is_a_503(
    client: TestClient, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.semantic import reference_vectors

    monkeypatch.setattr(reference_vectors, "resolve", lambda *_names: None)

    response = client.post(
        f"/api/reference-ontologies/{world.ontology}/embeddings", headers=ADMIN
    )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "No embedding API key is set, so reference terms cannot be embedded"
    )


def test_rebuilding_vectors_answers_how_many_were_written(
    client: TestClient, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    rebuild = MagicMock(return_value=3)
    monkeypatch.setattr(service, "embed_reference_ontology", rebuild)

    response = client.post(
        f"/api/reference-ontologies/{world.ontology}/embeddings", headers=ADMIN
    )

    assert response.status_code == 200, response.text
    assert response.json() == {"data": {"ontology_id": world.ontology, "written": 3}}
    rebuild.assert_called_once_with(world.ontology)


def test_a_viewer_cannot_rebuild_vectors(
    client: TestClient, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    rebuild = MagicMock(return_value=3)
    monkeypatch.setattr(service, "embed_reference_ontology", rebuild)

    response = client.post(
        f"/api/reference-ontologies/{world.ontology}/embeddings", headers=VIEWER
    )

    assert response.status_code == 403
    rebuild.assert_not_called()


# --------------------------------------------------------------------------
# Running the match step
# --------------------------------------------------------------------------


@pytest.fixture
def runner(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A fresh run state, and no ingestion service to ask about compilation."""
    monkeypatch.setattr(matching, "_state", matching.MatchRunState())
    monkeypatch.setattr(matching, "is_semantic_compilation_running", lambda: False)
    yield


def test_a_viewer_cannot_start_a_match_run(
    client: TestClient, runner: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = MagicMock()
    monkeypatch.setattr(matching, "match_reference_ontologies", run)

    response = client.post("/api/reference-matching/trigger", headers=VIEWER)

    assert response.status_code == 403
    run.assert_not_called()


def test_with_no_reference_ontology_a_run_ends_without_asking_the_model(
    client: TestClient, runner: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.semantic import reference_match

    model = MagicMock()
    monkeypatch.setattr(reference_match, "list_reference_ontologies", lambda: [])
    monkeypatch.setattr(reference_match, "get_llm_client", model)

    started = client.post(
        "/api/reference-matching/trigger",
        params={"database_name": "crm", "force": "true"},
        headers=ADMIN,
    )
    status = client.get("/api/reference-matching/status")

    assert started.status_code == 202, started.text
    assert started.json() == {"status": "accepted"}
    model.assert_not_called()
    data = status.json()["data"]
    assert (data["running"], data["database_name"], data["force"]) == (
        False,
        "crm",
        True,
    )
    assert data["summary"] == {
        "checked": 0,
        "suggested_terms": 0,
        "suggested_attributes": 0,
        "failed": 0,
    }
    assert data["error"] is None
    assert data["started_at"] is not None and data["finished_at"] is not None


def test_a_run_passes_its_scope_to_the_match_step(
    client: TestClient, runner: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.semantic.reference_match import ReferenceMatchSummary

    run = MagicMock(return_value=ReferenceMatchSummary(checked=2, suggested_terms=1))
    monkeypatch.setattr(matching, "match_reference_ontologies", run)

    response = client.post("/api/reference-matching/trigger", headers=ADMIN)

    assert response.status_code == 202
    run.assert_called_once_with(None, force=False)
    summary = client.get("/api/reference-matching/status").json()["data"]["summary"]
    assert (summary["checked"], summary["suggested_terms"]) == (2, 1)


def test_a_run_that_fails_reports_the_error(
    client: TestClient, runner: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        matching,
        "match_reference_ontologies",
        MagicMock(side_effect=RuntimeError("store went away")),
    )

    client.post("/api/reference-matching/trigger", headers=ADMIN)
    data = client.get("/api/reference-matching/status").json()["data"]

    assert data["running"] is False
    assert data["summary"] is None
    assert data["error"] == "store went away"


def test_a_run_is_refused_while_a_compilation_is_running(
    client: TestClient, runner: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = MagicMock()
    monkeypatch.setattr(matching, "match_reference_ontologies", run)
    monkeypatch.setattr(matching, "is_semantic_compilation_running", lambda: True)

    response = client.post("/api/reference-matching/trigger", headers=ADMIN)

    assert response.status_code == 409
    assert "compilation" in response.json()["detail"]
    run.assert_not_called()


def test_a_second_run_is_refused_while_one_is_running(
    client: TestClient, runner: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = MagicMock()
    monkeypatch.setattr(matching, "match_reference_ontologies", run)
    assert matching._state.begin(None, force=False)

    response = client.post("/api/reference-matching/trigger", headers=ADMIN)

    assert response.status_code == 409
    assert "already running" in response.json()["detail"]
    run.assert_not_called()


def test_the_status_before_any_run_is_idle(client: TestClient, runner: None) -> None:
    response = client.get("/api/reference-matching/status")

    assert response.status_code == 200
    assert response.json() == {
        "data": {
            "running": False,
            "database_name": None,
            "force": False,
            "started_at": None,
            "finished_at": None,
            "summary": None,
            "error": None,
        }
    }
