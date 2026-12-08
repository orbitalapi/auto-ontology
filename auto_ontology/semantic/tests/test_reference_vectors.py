# SPDX-FileCopyrightText: Copyright (c) 2026, COPYRIGHT-OWNER-TBC
# SPDX-License-Identifier: Apache-2.0

"""Vectors for reference terms: written by the import, kept apart from the rest.

Run against Postgres with pgvector. The embedding endpoint is replaced by
:func:`_fake_embed`, which gives each text a vector of its own, so a search
with a term's text finds that term first. Every collection a test touches is
created under a name of its own and dropped afterwards.
"""

from __future__ import annotations

import os
import uuid
import zlib
from collections.abc import Iterator
from typing import Any

import psycopg
import pytest

import auto_ontology.vdb as vdb_module
from auto_ontology.semantic import reference_vectors as rv

_DIMENSIONS = 2048


def _vector(text: str) -> list[float]:
    vector = [0.0] * _DIMENSIONS
    vector[zlib.crc32(text.encode()) % _DIMENSIONS] = 1.0
    return vector


def _fake_embed(rows: list[dict], _params: Any, *, what: str) -> list[dict]:
    return [
        {**row, "metadata": {**row["metadata"], "embedding": _vector(row["text"])}}
        for row in rows
    ]


@pytest.fixture
def collections(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, str]]:
    """Every vector collection renamed to one only this test uses."""
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    from auto_ontology.infra.postgres import get_postgres_connection_string

    connection_string = get_postgres_connection_string()
    suffix = uuid.uuid4().hex[:8]
    names = {
        constant: f"t{suffix}_{constant.lower()}"
        for constant in (
            "REFERENCE_VDB_COLLECTION",
            "SEMANTIC_VDB_COLLECTION",
            "DATA_VDB_COLLECTION",
            "CONVERSATION_VDB_COLLECTION",
            "CONVERSATION_SEMANTIC_VDB_COLLECTION",
            "ONE_HOP_PATH_VDB_COLLECTION",
        )
    }
    for constant, name in names.items():
        monkeypatch.setattr(vdb_module, constant, name)
    # ``get_vdb`` defaults its collection when the module is imported.
    monkeypatch.setattr(
        vdb_module.get_vdb,
        "__kwdefaults__",
        {
            **vdb_module.get_vdb.__kwdefaults__,
            "collection_name": names["DATA_VDB_COLLECTION"],
        },
    )
    monkeypatch.setattr(rv, "embed_rows", _fake_embed)
    monkeypatch.setattr(rv, "resolve", lambda *_args: "key")
    from auto_ontology.server.model_interchange import embed as import_embed

    monkeypatch.setattr(import_embed, "resolve", lambda *_args: "key")
    try:
        yield names
    finally:
        with psycopg.connect(connection_string) as conn:
            for name in names.values():
                conn.execute(f'DROP TABLE IF EXISTS vdb."{name}"')


@pytest.fixture
def ontology() -> Iterator[str]:
    """A unique reference ontology name, and every ontology under it removed after."""
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    name = f"rv-{uuid.uuid4().hex[:8]}"
    yield name
    store().query_write(
        s.reference_ontology.delete().where(
            s.reference_ontology.c.name.like(f"{name}%")
        )
    )


_TERMS = [
    {
        "id": "acme.LegalEntity",
        "name": "Legal Entity",
        "description": "A person or organisation that can enter a contract.",
        "synonyms": ["Counterparty"],
    },
    {"id": "acme.Contract", "name": "Contract", "description": "An agreement."},
]


def _import(name: str, terms: list[dict], *, replace: bool = True) -> dict:
    """Import the ontology with embedding on, as the import route does."""
    from auto_ontology.dal import model_interchange as mi
    from auto_ontology.server.model_interchange import embed as import_embed
    from auto_ontology.server.model_interchange.schemas import (
        AutoOntologyModelDocument,
    )

    buffer = import_embed.ImportEmbedBuffer()
    summary = mi.apply_import_model(
        AutoOntologyModelDocument.model_validate(
            {"reference_ontology": {"name": name, "terms": terms}}
        ),
        replace=replace,
        embed_buffer=buffer,
    )
    summary["buffer"] = buffer
    summary["embeddings"] = import_embed.flush_import_embeddings(buffer)
    return summary


def _ids(name: str) -> dict[str, str]:
    """Reference term name -> row id."""
    from auto_ontology.dal import reference_ontologies as ro

    ontology = ro.fetch_reference_ontology(name)
    return {
        term["name"]: term["id"] for term in ro.fetch_reference_terms(ontology["id"])
    }


def _ontology_id(name: str) -> str:
    from auto_ontology.dal import reference_ontologies as ro

    return ro.fetch_reference_ontology(name)["id"]


def _search(name: str, text: str, top_k: int = 5) -> list[str]:
    return rv.search_reference_terms(
        vdb_module.get_reference_vdb(), _vector(text), _ontology_id(name), top_k
    )


def _text(term: dict) -> str:
    return rv.reference_term_text(
        term["name"], term.get("synonyms") or [], term.get("description") or ""
    )


def _stored_texts() -> dict[str, str]:
    """Row id -> text, for every vector in the reference collection."""
    from auto_ontology.infra.postgres import get_postgres_connection_string

    table = f'vdb."{vdb_module.REFERENCE_VDB_COLLECTION}"'
    with psycopg.connect(get_postgres_connection_string()) as conn:
        if conn.execute("SELECT to_regclass(%s)", (table,)).fetchone()[0] is None:
            return {}
        return {
            metadata["id"]: content
            for content, metadata in conn.execute(
                f'SELECT content, langchain_metadata FROM vdb."'
                f'{vdb_module.REFERENCE_VDB_COLLECTION}"'
            ).fetchall()
        }


def test_an_import_embeds_its_reference_terms(
    collections: dict[str, str], ontology: str
) -> None:
    summary = _import(ontology, _TERMS)

    ids = _ids(ontology)
    assert summary["embeddings"]["reference_rows"] == 2
    assert _stored_texts() == {
        ids["Legal Entity"]: _text(_TERMS[0]),
        ids["Contract"]: _text(_TERMS[1]),
    }
    assert _search(ontology, _text(_TERMS[0]))[0] == ids["Legal Entity"]
    # Nothing went to the collections the rest of the product searches.
    assert summary["buffer"].semantic_rows == []
    assert summary["buffer"].data_rows == []


def test_the_text_holds_the_name_synonyms_and_description() -> None:
    assert rv.reference_term_text(
        "Legal Entity", ["Counterparty", "Customer"], "Can sign."
    ) == ("Term: Legal Entity (Counterparty, Customer). Can sign.")


def test_a_search_covers_one_ontology(
    collections: dict[str, str], ontology: str
) -> None:
    other = f"{ontology}-other"
    _import(ontology, _TERMS)
    _import(other, _TERMS)

    found = _search(ontology, _text(_TERMS[0]))

    assert set(found) == set(_ids(ontology).values())
    assert not set(found) & set(_ids(other).values())


def test_a_changed_term_is_embedded_again_and_a_removed_one_loses_its_vector(
    collections: dict[str, str], ontology: str
) -> None:
    _import(ontology, _TERMS)
    contract_id = _ids(ontology)["Contract"]
    changed = {**_TERMS[0], "description": "Anyone who can sign."}

    summary = _import(ontology, [changed])

    ids = _ids(ontology)
    assert summary["embeddings"]["reference_rows"] == 1
    assert _stored_texts() == {ids["Legal Entity"]: _text(changed)}
    assert contract_id not in _search(ontology, _text(_TERMS[1]))


def test_an_unchanged_term_is_not_embedded_again(
    collections: dict[str, str], ontology: str
) -> None:
    _import(ontology, _TERMS)

    summary = _import(ontology, _TERMS)

    assert summary["buffer"].reference_rows == []
    assert summary["embeddings"]["reference_rows"] == 0


def test_an_import_without_embedding_writes_no_vector_until_rebuilt(
    collections: dict[str, str], ontology: str
) -> None:
    from auto_ontology.dal import model_interchange as mi
    from auto_ontology.dal import reference_ontologies as ro
    from auto_ontology.server.model_interchange.schemas import (
        AutoOntologyModelDocument,
    )

    mi.apply_import_model(
        AutoOntologyModelDocument.model_validate(
            {"reference_ontology": {"name": ontology, "terms": _TERMS}}
        ),
        replace=True,
    )
    assert _stored_texts() == {}
    revision = ro.fetch_reference_ontology(ontology)["revision"]

    written = rv.embed_reference_ontology(_ontology_id(ontology))

    assert written == 2
    assert set(_stored_texts()) == set(_ids(ontology).values())
    # The match step looks again at terms it checked without these vectors.
    assert ro.fetch_reference_ontology(ontology)["revision"] == revision + 1


def test_a_full_reset_leaves_reference_vectors_in_place(
    collections: dict[str, str], ontology: str
) -> None:
    """A reset clears what was compiled; a reference ontology is not compiled.

    The reset runs for real against this test's own collections, so the
    semantic vector it clears shows it ran. Its row deletes are rolled back,
    because a full reset would otherwise empty the shared test store.
    """
    from auto_ontology.dal import reset as r
    from auto_ontology.dal.session import write_transaction
    from auto_ontology.vdb.records import write_embedded_rows

    _import(ontology, _TERMS)
    semantic = vdb_module.get_semantic_vdb()
    semantic_row = {
        "text": "Term: Orders.",
        "metadata": {"id": "semantic-1", "label": "Term", "database_name": "shop"},
    }
    write_embedded_rows(semantic, _fake_embed([semantic_row], None, what="test"))
    before = _stored_texts()

    class _Rollback(Exception):
        pass

    with pytest.raises(_Rollback):
        with write_transaction():
            result = r.delete_all_data(None)
            raise _Rollback

    assert result.semantic_rows == 1
    assert _stored_texts() == before
    assert _search(ontology, _text(_TERMS[0]))[0] == _ids(ontology)["Legal Entity"]


def test_semantic_search_does_not_return_reference_terms(
    collections: dict[str, str], ontology: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The agent's retrieval reads the semantic collection, which holds none."""
    from auto_ontology.utils import retriever as retriever_mod
    from auto_ontology.utils.embedding import EmbedParams
    from auto_ontology.vdb.records import write_embedded_rows

    _import(ontology, _TERMS)
    semantic_row = {
        "text": "Term: Orders.",
        "metadata": {"id": "semantic-1", "label": "Term", "database_name": "shop"},
    }
    write_embedded_rows(
        vdb_module.get_semantic_vdb(), _fake_embed([semantic_row], None, what="test")
    )
    monkeypatch.setattr(
        retriever_mod,
        "embed_texts",
        lambda texts, *_args, **_kwargs: [_vector(_text(_TERMS[0]))],
    )
    retriever = retriever_mod.Retriever(
        vdb_module.get_semantic_vdb(), EmbedParams("m", "http://unused")
    )

    hits = retriever.query("legal entity", top_k=20)

    assert [hit["metadata"]["id"] for hit in hits] == ["semantic-1"]


def test_a_check_made_before_the_vectors_landed_is_due_again_after(
    collections: dict[str, str], ontology: str
) -> None:
    """The import commits, then writes the vectors.

    A match run between the two sees the new revision but no vectors to search,
    so it finds no candidates and records the term as checked. Writing the
    vectors moves the revision on again, so that term is checked once more.
    """
    from auto_ontology.dal import model_interchange as mi
    from auto_ontology.dal import reference_ontologies as ro
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.reference_matches import fetch_term_checks, record_term_check
    from auto_ontology.dal.session import store
    from auto_ontology.semantic.reference_match import is_due
    from auto_ontology.server.model_interchange import embed as import_embed
    from auto_ontology.server.model_interchange.schemas import (
        AutoOntologyModelDocument,
    )

    term_id = store().query_write(
        s.term.insert()
        .values(name=f"{ontology} Client", source="semantic")
        .returning(s.term.c.id)
    )[0]["id"]
    try:
        buffer = import_embed.ImportEmbedBuffer()
        mi.apply_import_model(
            AutoOntologyModelDocument.model_validate(
                {"reference_ontology": {"name": ontology, "terms": _TERMS}}
            ),
            replace=True,
            embed_buffer=buffer,
        )
        ontology_id = _ontology_id(ontology)
        committed = ro.fetch_reference_ontology(ontology)["revision"]
        assert _stored_texts() == {}
        record_term_check(term_id, ontology_id, committed)

        import_embed.flush_import_embeddings(buffer)

        assert set(_stored_texts()) == set(_ids(ontology).values())
        revision = ro.fetch_reference_ontology(ontology)["revision"]
        checked = fetch_term_checks([term_id], ontology_id)[term_id]
        assert is_due(checked, revision, force=False)
    finally:
        store().query_write(s.term.delete().where(s.term.c.id == term_id))


def test_removing_a_term_moves_the_revision_on_once_its_vector_is_gone(
    collections: dict[str, str], ontology: str
) -> None:
    """A removal alone writes no vector, but changes what a search can find."""
    from auto_ontology.dal import reference_ontologies as ro

    _import(ontology, _TERMS)
    before = ro.fetch_reference_ontology(ontology)["revision"]

    summary = _import(ontology, _TERMS[:1])

    assert summary["buffer"].reference_rows == []
    assert set(_stored_texts()) == set(_ids(ontology).values())
    # One for the import's change, one for the vector it then deleted.
    assert ro.fetch_reference_ontology(ontology)["revision"] == before + 2
