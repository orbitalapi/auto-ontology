# SPDX-FileCopyrightText: Copyright (c) 2026, COPYRIGHT-OWNER-TBC
# SPDX-License-Identifier: Apache-2.0

"""A certified match makes a discovered term findable by the reference name.

The store tests here run against Postgres with the embedding endpoint replaced:
:func:`vectors` embeds every row as a fixed vector and keeps what would have
been written to the vector store, so a test reads the text a term was embedded
with. Only certified matches count; suggested and rejected ones add nothing.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import MagicMock

import pandas as pd
import pytest

from auto_ontology.semantic import embed as embed_module
from auto_ontology.semantic import reference_vocabulary as rv
from auto_ontology.semantic.embed import SemanticEmbedder, _build_rows
from auto_ontology.semantic.tests.test_reference_match import (
    Term,
    World,
    _store_ready,
)


@pytest.fixture
def world() -> Iterator[World]:
    _store_ready()
    w = World(f"rv-{uuid.uuid4().hex[:8]}")
    yield w
    w.cleanup()


@dataclass
class Vectors:
    """What the refresh wrote, and the vector store it deleted from."""

    vdb: MagicMock = field(default_factory=MagicMock)
    rows: list[dict[str, Any]] = field(default_factory=list)

    def text_of(self, node_id: str) -> list[str]:
        return [row["text"] for row in self.rows if row["metadata"]["id"] == node_id]


@pytest.fixture
def vectors(monkeypatch: pytest.MonkeyPatch) -> Vectors:
    """The embedding endpoint and the vector store, replaced."""
    found = Vectors()

    def _embed(rows: list[dict[str, Any]], _params: Any) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {**row, "metadata": {**row["metadata"], "embedding": [0.5, 0.5]}}
                for row in rows
            ]
        )

    def _write(_vdb: Any, rows: list[dict[str, Any]]) -> int:
        found.rows.extend(rows)
        return len(rows)

    monkeypatch.setattr(embed_module, "batch_embed", _embed)
    monkeypatch.setattr(
        rv,
        "build_semantic_embedder",
        lambda database_name, *, reset: SemanticEmbedder(
            database_name=database_name, embed_params=MagicMock(), vdb=found.vdb
        ),
    )
    monkeypatch.setattr(rv, "write_embedded_rows", _write)
    return found


def _term_input(term: Term) -> dict[str, Any]:
    return {"id": term.id, "name": term.name, "description": "A client."}


def _attribute_input(term: Term, column: str) -> dict[str, Any]:
    return {
        "id": term.attributes[column],
        "name": column,
        "term_name": term.name,
        "source_column": column,
        "column_description": f"The {column}.",
    }


def _put(kind: str, discovered_id: str, reference_id: str, status: str) -> None:
    from sqlalchemy.dialects.postgresql import insert

    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    if kind == "term":
        link = s.term__reference_term
        keys = {"term_id": discovered_id, "reference_term_id": reference_id}
    else:
        link = s.column_attribute__reference_attribute
        keys = {"attribute_id": discovered_id, "reference_attribute_id": reference_id}
    store().query_write(
        insert(link)
        .values(**keys, status=status)
        .on_conflict_do_update(index_elements=list(keys), set_={"status": status})
    )


# --------------------------------------------------------------------------
# What is added to the embedded text
# --------------------------------------------------------------------------


@pytest.mark.parametrize("status", [None, "suggested", "rejected"])
def test_without_a_certified_match_the_rows_are_exactly_what_they_were(
    world: World, status: str | None
) -> None:
    ontology = world.ontology()
    client = world.database("crm").term("Client")
    legal_entity = ontology["acme.LegalEntity"]
    if status is not None:
        _put("term", client.id, legal_entity["id"], status)
        _put(
            "attribute",
            client.attributes["name"],
            legal_entity["attributes"][0]["id"],
            status,
        )
    term, attributes = _term_input(client), [_attribute_input(client, "name")]

    found_term, found_attributes = rv.with_reference_vocabulary(term, attributes)

    assert found_term == term
    assert found_attributes == attributes
    assert _build_rows("crm", found_term, found_attributes) == _build_rows(
        "crm", term, attributes
    )


def test_a_certified_term_match_adds_the_reference_name_and_synonyms(
    world: World,
) -> None:
    ontology = world.ontology()
    client = world.database("crm").term("Client")
    _put("term", client.id, ontology["acme.LegalEntity"]["id"], "certified")

    term, _ = rv.with_reference_vocabulary(_term_input(client), [])
    (row,) = _build_rows("crm", term, [])

    assert term["reference_terms"] == [
        {
            "name": "Legal Entity",
            "synonyms": ["Counterparty"],
            "ontology": world.ontology_name,
        }
    ]
    assert row["text"] == (
        f"Term: {client.name}. A client. Reference term: Legal Entity (Counterparty)."
    )


def test_a_certified_attribute_match_adds_the_reference_attribute(
    world: World,
) -> None:
    ontology = world.ontology()
    client = world.database("crm").term("Client")
    legal_name = ontology["acme.LegalEntity"]["attributes"][0]
    _put("attribute", client.attributes["name"], legal_name["id"], "certified")
    _put("attribute", client.attributes["id"], legal_name["id"], "suggested")

    _, attributes = rv.with_reference_vocabulary(
        {}, [_attribute_input(client, "name"), _attribute_input(client, "id")]
    )
    rows = _build_rows("crm", {}, attributes)

    assert [row["text"] for row in rows] == [
        f"ColumnAttribute: name of Term {client.name}. The name. "
        "Reference attribute: Legal Name of Legal Entity.",
        f"ColumnAttribute: id of Term {client.name}. The id.",
    ]


def test_the_embedder_adds_the_vocabulary_on_every_path(
    world: World, vectors: Vectors
) -> None:
    """Any re-embed of the term keeps the reference name, not only the refresh."""
    ontology = world.ontology()
    client = world.database("crm").term("Client")
    _put("term", client.id, ontology["acme.LegalEntity"]["id"], "certified")
    embedder = SemanticEmbedder("crm", MagicMock(), vectors.vdb)

    rows = embedder.embed_term_rows(_term_input(client), [])

    assert [row["text"] for row in rows] == [
        f"Term: {client.name}. A client. Reference term: Legal Entity (Counterparty)."
    ]


# --------------------------------------------------------------------------
# Keeping the vectors in step
# --------------------------------------------------------------------------


def _suggest(client: Term, ontology: dict[str, dict]) -> str:
    legal_entity = ontology["acme.LegalEntity"]["id"]
    _put("term", client.id, legal_entity, "suggested")
    return legal_entity


def test_certifying_a_suggestion_re_embeds_the_term_with_the_reference_name(
    world: World, vectors: Vectors
) -> None:
    from auto_ontology.server.reference_ontologies import service

    ontology = world.ontology()
    crm = world.database("crm")
    client = crm.term("Client")
    legal_entity = _suggest(client, ontology)

    assert service.certify_term_match(client.id, legal_entity, user_id="u1")

    vectors.vdb.delete_by_id.assert_called_once_with(client.id)
    assert vectors.text_of(client.id) == [
        f"Term: {client.name}. A client of the business. "
        "Reference term: Legal Entity (Counterparty)."
    ]
    assert vectors.rows[0]["metadata"]["database_name"] == crm.name


def test_certifying_nothing_re_embeds_nothing(world: World, vectors: Vectors) -> None:
    from auto_ontology.server.reference_ontologies import service

    ontology = world.ontology()
    client = world.database("crm").term("Client")

    assert not service.certify_term_match(client.id, ontology["acme.Contract"]["id"])

    assert vectors.rows == []
    vectors.vdb.delete_by_id.assert_not_called()


def test_rejecting_a_certified_match_re_embeds_the_term_without_it(
    world: World, vectors: Vectors
) -> None:
    from auto_ontology.server.reference_ontologies import service

    ontology = world.ontology()
    client = world.database("crm").term("Client")
    legal_entity = ontology["acme.LegalEntity"]["id"]
    service.set_term_match(client.id, legal_entity, user_id="u1")
    assert "Legal Entity" in vectors.text_of(client.id)[0]
    vectors.rows.clear()

    service.reject_term_match(client.id, legal_entity, user_id="u1")

    assert vectors.text_of(client.id) == [
        f"Term: {client.name}. A client of the business."
    ]


def test_rejecting_a_suggestion_re_embeds_nothing(
    world: World, vectors: Vectors
) -> None:
    from auto_ontology.server.reference_ontologies import service

    ontology = world.ontology()
    client = world.database("crm").term("Client")
    legal_entity = _suggest(client, ontology)

    service.reject_term_match(client.id, legal_entity)

    assert vectors.rows == []


def test_an_attribute_match_re_embeds_the_attribute_with_its_terms_synonyms(
    world: World, vectors: Vectors
) -> None:
    from auto_ontology.server.reference_ontologies import service

    ontology = world.ontology()
    client = world.database("crm").term("Client", synonyms=["Customer"])
    legal_name = ontology["acme.LegalEntity"]["attributes"][0]["id"]
    attribute = client.attributes["name"]

    service.set_attribute_match(attribute, legal_name, user_id="u1")

    vectors.vdb.delete_by_id.assert_called_once_with(attribute)
    assert vectors.text_of(attribute) == [
        f"ColumnAttribute: name of Term {client.name} (Customer). "
        "The name of the client. Reference attribute: Legal Name of Legal Entity."
    ]

    vectors.rows.clear()
    service.reject_attribute_match(attribute, legal_name)

    assert vectors.text_of(attribute) == [
        f"ColumnAttribute: name of Term {client.name} (Customer). "
        "The name of the client."
    ]


def test_a_failed_refresh_is_logged_and_the_decision_still_stands(
    world: World,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from auto_ontology.dal.reference_matches import fetch_term_matches
    from auto_ontology.server.reference_ontologies import service

    def _down(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("embedding endpoint down")

    monkeypatch.setattr(rv, "build_semantic_embedder", _down)
    ontology = world.ontology()
    client = world.database("crm").term("Client")
    legal_entity = _suggest(client, ontology)

    with caplog.at_level(logging.WARNING):
        assert service.certify_term_match(client.id, legal_entity)

    [match] = fetch_term_matches(client.id)
    assert match["status"] == "certified"
    assert "embedding endpoint down" in caplog.text


def test_a_term_in_two_databases_is_re_embedded_in_each(
    world: World, vectors: Vectors
) -> None:
    """The old vectors go by id in every database, so each gets a new one."""
    from auto_ontology.dal import schema as s
    from auto_ontology.server.reference_ontologies import service

    ontology = world.ontology()
    crm, billing = world.database("crm"), world.database("billing")
    client = crm.term("Client")
    other_table = world.add(s.catalog_table, schema_id=billing.schema, name="clients")
    world.link(s.table__term, table_id=other_table, term_id=client.id)

    service.set_term_match(client.id, ontology["acme.LegalEntity"]["id"])

    vectors.vdb.delete_by_id.assert_called_once_with(client.id)
    assert sorted(
        row["metadata"]["database_name"]
        for row in vectors.rows
        if row["metadata"]["id"] == client.id
    ) == sorted([crm.name, billing.name])


# --------------------------------------------------------------------------
# The reads the agent's output uses
# --------------------------------------------------------------------------


def test_only_certified_matches_are_read_for_terms_tables_and_attributes(
    world: World,
) -> None:
    from auto_ontology.dal.reference_matches import (
        fetch_certified_attribute_references,
        fetch_certified_table_references,
        fetch_certified_term_references,
    )

    ontology = world.ontology()
    crm = world.database("crm")
    client, account = crm.term("Client"), crm.term("Account")
    legal_entity = ontology["acme.LegalEntity"]
    legal_name = legal_entity["attributes"][0]["id"]
    _put("term", client.id, legal_entity["id"], "certified")
    _put("term", account.id, ontology["acme.Contract"]["id"], "suggested")
    _put("attribute", client.attributes["name"], legal_name, "certified")
    _put("attribute", account.attributes["name"], legal_name, "rejected")

    expected = [
        {
            "name": "Legal Entity",
            "synonyms": ["Counterparty"],
            "ontology": world.ontology_name,
        }
    ]
    assert fetch_certified_term_references([client.id, account.id]) == {
        client.id: expected
    }
    assert fetch_certified_table_references([client.table, account.table]) == {
        client.table: expected
    }
    assert fetch_certified_attribute_references(
        [client.attributes["name"], account.attributes["name"]]
    ) == {
        client.attributes["name"]: [
            {
                "name": "Legal Name",
                "reference_term_name": "Legal Entity",
                "ontology": world.ontology_name,
            }
        ]
    }
    assert fetch_certified_term_references([]) == {}
