# SPDX-FileCopyrightText: Copyright (c) 2026, COPYRIGHT-OWNER-TBC
# SPDX-License-Identifier: Apache-2.0

"""Matching discovered terms and attributes to reference ones.

The pure tests feed hand-built rows to the rules the step follows. The store
tests run the step against Postgres with the model call and the vector search
replaced: the model by :class:`FakeModel`, which answers from a table of
discovered name -> reference name, and the search by one that offers every
term of the ontology. None of them says whether a real model matches well.
"""

from __future__ import annotations

import os
import re
import uuid
from collections.abc import Iterator
from typing import Any
from unittest.mock import MagicMock

import pytest

from auto_ontology.semantic import reference_match as rm
from auto_ontology.semantic.reference_match import (
    AttributeChoice,
    MATCH_TOP_K,
    ReferenceAttributeChoices,
    ReferenceTermChoice,
    chosen_attributes,
    chosen_candidate,
    exact_name_hits,
    is_due,
    merge_candidates,
    plan_attribute_matches,
)

# --------------------------------------------------------------------------
# Pure
# --------------------------------------------------------------------------


def test_an_answer_that_was_not_a_candidate_is_thrown_away() -> None:
    candidates = ["ref-a", "ref-b"]

    assert chosen_candidate(ReferenceTermChoice(candidate=3), candidates) is None
    assert chosen_candidate(ReferenceTermChoice(candidate=0), candidates) is None
    assert chosen_candidate(ReferenceTermChoice(candidate=-1), candidates) is None
    assert chosen_candidate(ReferenceTermChoice(candidate=2), candidates) == "ref-b"


def test_none_from_the_model_is_no_match() -> None:
    assert chosen_candidate(ReferenceTermChoice(candidate=None), ["ref-a"]) is None


def _attribute(attribute_id: str, name: str) -> dict[str, Any]:
    return {"id": attribute_id, "name": name}


_REFERENCE_TERM = {
    "id": "ref-party",
    "name": "Legal Entity",
    "attributes": [
        {"id": "ref-name", "name": "Legal Name"},
        {"id": "ref-tax", "name": "Tax Id"},
    ],
}


def test_attributes_are_only_matched_when_their_term_matched() -> None:
    attributes = [_attribute("a-name", "name"), _attribute("a-vat", "vat")]

    assert plan_attribute_matches(None, attributes, []) == []
    offers = plan_attribute_matches(_REFERENCE_TERM, attributes, [])
    assert [offer.attribute_id for offer in offers] == ["a-name", "a-vat"]
    assert offers[0].offered == ["ref-name", "ref-tax"]


def test_an_attribute_is_not_offered_what_it_rejected_nor_matched_once_certified() -> (
    None
):
    attributes = [_attribute("a-name", "name"), _attribute("a-vat", "vat")]
    rows = [
        {
            "attribute_id": "a-name",
            "reference_attribute_id": "ref-tax",
            "status": "rejected",
        },
        {
            "attribute_id": "a-vat",
            "reference_attribute_id": "ref-tax",
            "status": "certified",
        },
    ]

    offers = plan_attribute_matches(_REFERENCE_TERM, attributes, rows)

    assert [(o.attribute_id, o.offered) for o in offers] == [("a-name", ["ref-name"])]


def test_a_reference_term_without_attributes_offers_nothing() -> None:
    term = {**_REFERENCE_TERM, "attributes": []}

    assert plan_attribute_matches(term, [_attribute("a-name", "name")], []) == []


def test_attribute_answers_outside_what_was_offered_are_thrown_away() -> None:
    attributes = [_attribute("a-name", "name"), _attribute("a-vat", "vat")]
    rows = [
        {
            "attribute_id": "a-name",
            "reference_attribute_id": "ref-tax",
            "status": "rejected",
        }
    ]
    offers = plan_attribute_matches(_REFERENCE_TERM, attributes, rows)
    answer = ReferenceAttributeChoices(
        matches=[
            # a-name may not choose ref-tax (2): it rejected it.
            AttributeChoice(attribute=1, reference_attribute=2),
            AttributeChoice(attribute=2, reference_attribute=2),
            # No third attribute, and no fifth reference attribute.
            AttributeChoice(attribute=3, reference_attribute=1),
            AttributeChoice(attribute=2, reference_attribute=5),
        ]
    )

    assert chosen_attributes(answer, offers, _REFERENCE_TERM["attributes"]) == {
        "a-vat": "ref-tax"
    }


def test_none_for_an_attribute_is_no_match() -> None:
    offers = plan_attribute_matches(_REFERENCE_TERM, [_attribute("a-x", "x")], [])
    answer = ReferenceAttributeChoices(
        matches=[AttributeChoice(attribute=1, reference_attribute=None)]
    )

    assert chosen_attributes(answer, offers, _REFERENCE_TERM["attributes"]) == {}


_REFERENCE_TERMS = [
    {"id": "r1", "name": "Legal Entity", "synonyms": ["Counterparty", "Customer"]},
    {"id": "r2", "name": "Contract", "synonyms": []},
    {"id": "r3", "name": "customer account", "synonyms": None},
]


def test_exact_hits_compare_names_and_synonyms_without_case() -> None:
    assert exact_name_hits(["customer"], _REFERENCE_TERMS) == ["r1"]
    assert exact_name_hits(["Client", "CONTRACT"], _REFERENCE_TERMS) == ["r2"]
    assert exact_name_hits(["Customer Account"], _REFERENCE_TERMS) == ["r3"]
    assert exact_name_hits(["Invoice"], _REFERENCE_TERMS) == []


def test_candidates_put_exact_hits_first_and_drop_rejected_ones() -> None:
    merged = merge_candidates(
        exact=["r2", "r9"], nearest=["r1", "r2", "r3"], rejected={"r9", "r3"}
    )

    assert merged == ["r2", "r1"]


def test_candidates_are_capped_at_top_k() -> None:
    nearest = [f"r{i}" for i in range(MATCH_TOP_K + 4)]

    merged = merge_candidates(exact=["x"], nearest=nearest, rejected=set())

    assert len(merged) == MATCH_TOP_K
    assert merged[0] == "x"
    assert merged[1:] == nearest[: MATCH_TOP_K - 1]


@pytest.mark.parametrize(
    ("checked", "revision", "force", "due"),
    [
        pytest.param(None, 1, False, True, id="never-checked"),
        pytest.param(3, 3, False, False, id="checked-at-this-revision"),
        pytest.param(2, 3, False, True, id="ontology-moved-on"),
        pytest.param(3, 3, True, True, id="forced"),
    ],
)
def test_when_a_term_is_due_a_check(
    checked: int | None, revision: int, force: bool, due: bool
) -> None:
    assert is_due(checked, revision, force=force) is due


# --------------------------------------------------------------------------
# Store
# --------------------------------------------------------------------------


def _store_ready() -> None:
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    from auto_ontology.dal.session import store

    try:
        store().query_read("SELECT 1 FROM term__reference_term LIMIT 1")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"auto_ontology schema unavailable (alembic upgrade head): {exc}")


class Term:
    """A discovered term, its table, and an attribute per column."""

    def __init__(
        self, term_id: str, name: str, attributes: dict[str, str], table: str = ""
    ) -> None:
        self.id = term_id
        self.name = name
        #: column name -> attribute id
        self.attributes = attributes
        #: The id of the table the term represents.
        self.table = table


class Database:
    def __init__(self, world: "World", label: str) -> None:
        from auto_ontology.dal import schema as s

        self.world = world
        self.name = f"{world.prefix}-{label}"
        self.id = world.add(s.catalog_database, name=self.name)
        self.schema = world.add(s.catalog_schema, database_id=self.id, name="public")

    def term(
        self,
        label: str,
        columns: tuple[str, ...] = ("id", "name"),
        *,
        synonyms: list[str] | None = None,
    ) -> Term:
        from auto_ontology.dal import schema as s

        world = self.world
        table = world.add(
            s.catalog_table,
            schema_id=self.schema,
            name=f"{label.lower()}s",
            description=f"One row per {label.lower()}.",
        )
        name = f"{label} {world.prefix}"
        term_id = world.add(
            s.term,
            name=name,
            description=f"A {label.lower()} of the business.",
            synonyms=synonyms,
        )
        world.link(s.table__term, table_id=table, term_id=term_id)
        attributes: dict[str, str] = {}
        for position, column in enumerate(columns, start=1):
            column_id = world.add(
                s.catalog_column,
                table_id=table,
                name=column,
                ordinal_position=position,
                description=f"The {column} of the {label.lower()}.",
            )
            attribute = world.add(
                s.column_attribute,
                name=column,
                source_column=column,
                term_name=name,
                table_id=table,
            )
            world.link(
                s.column__has_attribute, column_id=column_id, attribute_id=attribute
            )
            world.link(
                s.column_attribute__term, attribute_id=attribute, term_id=term_id
            )
            attributes[column] = attribute
        return Term(term_id, name, attributes, table)


class World:
    def __init__(self, prefix: str) -> None:
        self.prefix = prefix
        self.ontology_name = f"{prefix}-acme"

    def add(self, table, **values: Any) -> str:
        from auto_ontology.dal.session import store

        return store().query_write(
            table.insert().values(**values).returning(table.c.id)
        )[0]["id"]

    def link(self, table, **values: Any) -> None:
        from auto_ontology.dal.session import store

        store().query_write(table.insert().values(**values))

    def database(self, label: str) -> Database:
        return Database(self, label)

    def ontology(
        self, terms: list[dict] | None = None, *, version: str = "1.0.0"
    ) -> dict[str, dict]:
        """Import the reference ontology; its terms by the id the document gave them."""
        from auto_ontology.dal import model_interchange as mi
        from auto_ontology.dal import reference_ontologies as ro
        from auto_ontology.server.model_interchange.schemas import (
            AutoOntologyModelDocument,
        )

        document = AutoOntologyModelDocument.model_validate(
            {
                "reference_ontology": {
                    "name": self.ontology_name,
                    "version": version,
                    "terms": _ACME if terms is None else terms,
                }
            }
        )
        self.last_import = mi.apply_import_model(document, replace=True)
        ontology = ro.fetch_reference_ontology(self.ontology_name)
        return {
            term["imported_id"]: term
            for term in ro.fetch_reference_terms(ontology["id"])
        }

    def ontology_terms(self) -> dict[str, dict]:
        from auto_ontology.dal import reference_ontologies as ro

        ontology = ro.fetch_reference_ontology(self.ontology_name)
        return {
            term["imported_id"]: term
            for term in ro.fetch_reference_terms(ontology["id"])
        }

    def cleanup(self) -> None:
        from auto_ontology.dal import schema as s
        from auto_ontology.dal.session import store

        store().query_write(
            s.reference_ontology.delete().where(
                s.reference_ontology.c.name.like(f"{self.prefix}%")
            )
        )
        store().query_write(
            s.catalog_database.delete().where(
                s.catalog_database.c.name.like(f"{self.prefix}%")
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


_ACME = [
    {
        "id": "acme.LegalEntity",
        "name": "Legal Entity",
        "description": "A person or organisation that can enter a contract.",
        "synonyms": ["Counterparty"],
        "attributes": [
            {"id": "acme.LegalName", "name": "Legal Name"},
            {"id": "acme.TaxId", "name": "Tax Id"},
        ],
    },
    {
        "id": "acme.Contract",
        "name": "Contract",
        "description": "An agreement between legal entities.",
        "attributes": [{"id": "acme.ContractDate", "name": "Contract Date"}],
    },
    {"id": "acme.Invoice", "name": "Invoice", "description": "A bill."},
]


class FakeModel:
    """Stands in for the structured-output model call.

    Answers from ``terms`` (discovered term name -> reference term name, or
    ``None``) and ``attributes`` (discovered attribute name -> reference
    attribute name), reading the numbers off the prompt it was shown. Every
    prompt is kept in ``prompts``.
    """

    def __init__(self) -> None:
        self.terms: dict[str, str | None] = {}
        self.attributes: dict[str, str | None] = {}
        self.prompts: list[str] = []
        self.fail = False

    def __call__(self, _llm: Any, messages: list, schema: type) -> Any:
        prompt = messages[-1].content
        self.prompts.append(prompt)
        if self.fail:
            return None
        if schema is ReferenceTermChoice:
            term = re.search(r"^Discovered term: (.+)$", prompt, re.M).group(1)
            wanted = self.terms.get(term)
            return ReferenceTermChoice(
                candidate=_number_of(prompt, "Candidates:", wanted)
            )
        discovered = _numbered(prompt, "Discovered attributes:")
        return ReferenceAttributeChoices(
            matches=[
                AttributeChoice(
                    attribute=number,
                    reference_attribute=_number_of(
                        prompt, "Reference attributes:", self.attributes.get(name)
                    ),
                )
                for number, name in discovered.items()
            ]
        )

    def candidates_shown(self, term: Term) -> list[str]:
        """The candidate names in the last prompt about *term*."""
        prompt = next(
            p for p in reversed(self.prompts) if f"Discovered term: {term.name}\n" in p
        )
        return list(_numbered(prompt, "Candidates:").values())

    def term_prompts(self) -> list[str]:
        return [p for p in self.prompts if p.startswith("Discovered term:")]


def _numbered(prompt: str, heading: str) -> dict[int, str]:
    """The ``N. name`` lines under *heading*, up to the next blank line."""
    section = prompt.split(heading, 1)[1].split("\n\n", 1)[0]
    found: dict[int, str] = {}
    for line in section.splitlines():
        match = re.match(r"^\s*(\d+)\. (.+?)(?: — .*)?$", line)
        if match:
            found[int(match.group(1))] = match.group(2).split(" (")[0]
    return found


def _number_of(prompt: str, heading: str, name: str | None) -> int | None:
    if name is None:
        return None
    for number, shown in _numbered(prompt, heading).items():
        if shown == name:
            return number
    return None


@pytest.fixture
def world() -> Iterator[World]:
    _store_ready()
    w = World(f"rm-{uuid.uuid4().hex[:8]}")
    yield w
    w.cleanup()


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> FakeModel:
    fake = FakeModel()
    monkeypatch.setattr(rm, "invoke_with_structured_output", fake)
    monkeypatch.setattr(rm, "get_llm_client", lambda **_kwargs: MagicMock())
    return fake


@pytest.fixture
def nearest(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """The vector search, replaced: every term of the ontology, by name."""
    from auto_ontology.dal.reference_ontologies import fetch_reference_terms

    def _all_terms(_term: dict, ontology_id: str, _context: Any) -> list[str]:
        return [term["id"] for term in fetch_reference_terms(ontology_id)]

    search = MagicMock(side_effect=_all_terms)
    monkeypatch.setattr(rm, "_nearest_reference_terms", search)
    return search


def _matches(term: Term) -> dict[str, str]:
    """Reference term name -> status, for one discovered term."""
    from auto_ontology.dal.reference_matches import fetch_term_matches

    return {
        row["reference_term_name"]: row["status"] for row in fetch_term_matches(term.id)
    }


def _attribute_matches(term: Term, column: str) -> dict[str, str]:
    from auto_ontology.dal.reference_matches import fetch_attribute_matches

    return {
        row["reference_attribute_name"]: row["status"]
        for row in fetch_attribute_matches(term.attributes[column])
    }


def _run(database: Database, *, force: bool = False) -> rm.ReferenceMatchSummary:
    return rm.match_reference_ontologies(database.name, force=force)


def test_two_terms_in_two_databases_can_match_the_same_reference_term(
    world: World, model: FakeModel, nearest: MagicMock
) -> None:
    ontology = world.ontology()
    crm, billing = world.database("crm"), world.database("billing")
    client = crm.term("Client")
    customer = billing.term("Customer")
    model.terms = {client.name: "Legal Entity", customer.name: "Legal Entity"}

    _run(crm)
    _run(billing)

    assert _matches(client) == {"Legal Entity": "suggested"}
    assert _matches(customer) == {"Legal Entity": "suggested"}

    from auto_ontology.dal.reference_matches import fetch_terms_matched_to

    found = fetch_terms_matched_to(ontology["acme.LegalEntity"]["id"])
    assert {(row["term_name"], tuple(row["database_names"])) for row in found} == {
        (client.name, (crm.name,)),
        (customer.name, (billing.name,)),
    }


def test_a_matched_term_has_its_attributes_matched(
    world: World, model: FakeModel, nearest: MagicMock
) -> None:
    world.ontology()
    crm = world.database("crm")
    client = crm.term("Client", ("id", "name", "vat_number"))
    model.terms = {client.name: "Legal Entity"}
    model.attributes = {"name": "Legal Name", "vat_number": "Tax Id"}

    summary = _run(crm)

    assert _attribute_matches(client, "name") == {"Legal Name": "suggested"}
    assert _attribute_matches(client, "vat_number") == {"Tax Id": "suggested"}
    assert _attribute_matches(client, "id") == {}
    assert summary.suggested_terms == 1
    assert summary.suggested_attributes == 2


def test_an_unmatched_term_has_no_attribute_call(
    world: World, model: FakeModel, nearest: MagicMock
) -> None:
    world.ontology()
    crm = world.database("crm")
    crm.term("Client")
    model.attributes = {"name": "Legal Name"}

    _run(crm)

    assert len(model.prompts) == 1
    assert model.prompts[0].startswith("Discovered term:")


def test_a_certified_match_survives_a_run_and_a_forced_run(
    world: World, model: FakeModel, nearest: MagicMock
) -> None:
    from auto_ontology.dal import reference_matches as matches

    ontology = world.ontology()
    crm = world.database("crm")
    client = crm.term("Client")
    matches.set_term_match(client.id, ontology["acme.Contract"]["id"], user_id="u1")
    model.terms = {client.name: "Legal Entity"}

    _run(crm)
    _run(crm, force=True)

    assert _matches(client) == {"Contract": "certified"}
    # A certified term is not asked about again: only its attributes are.
    assert model.term_prompts() == []


def test_a_rejected_match_is_not_proposed_again(
    world: World, model: FakeModel, nearest: MagicMock
) -> None:
    from auto_ontology.dal import reference_matches as matches

    ontology = world.ontology()
    crm = world.database("crm")
    client = crm.term("Client")
    model.terms = {client.name: "Legal Entity"}
    _run(crm)
    matches.reject_term_match(client.id, ontology["acme.LegalEntity"]["id"])

    _run(crm)

    assert "Legal Entity" not in model.candidates_shown(client)
    assert _matches(client) == {"Legal Entity": "rejected"}


def test_a_forced_recheck_replaces_or_removes_a_suggestion(
    world: World, model: FakeModel, nearest: MagicMock
) -> None:
    world.ontology()
    crm = world.database("crm")
    client = crm.term("Client")
    model.terms = {client.name: "Legal Entity"}
    model.attributes = {"name": "Legal Name"}
    _run(crm)
    assert _attribute_matches(client, "name") == {"Legal Name": "suggested"}

    model.terms = {client.name: "Contract"}
    _run(crm, force=True)
    assert _matches(client) == {"Contract": "suggested"}
    # Its attribute suggestion was made against Legal Entity, so it went too.
    assert _attribute_matches(client, "name") == {}

    model.terms = {client.name: None}
    _run(crm, force=True)
    assert _matches(client) == {}


def test_with_no_reference_ontology_nothing_is_asked(
    world: World, model: FakeModel, nearest: MagicMock
) -> None:
    from auto_ontology.dal.reference_ontologies import list_reference_ontologies

    assert list_reference_ontologies() == [], "another test left an ontology behind"
    crm = world.database("crm")
    crm.term("Client")

    summary = rm.match_reference_ontologies(crm.name)
    rm.match_reference_ontologies(None, force=True)

    assert model.prompts == []
    nearest.assert_not_called()
    assert summary.checked == 0


def test_a_second_run_with_nothing_changed_asks_nothing(
    world: World, model: FakeModel, nearest: MagicMock
) -> None:
    world.ontology()
    crm = world.database("crm")
    client = crm.term("Client")
    model.terms = {client.name: "Legal Entity"}
    _run(crm)
    asked = len(model.prompts)
    assert asked > 0

    _run(crm)
    assert len(model.prompts) == asked

    # A new version moves the ontology's revision on, so the term is due again.
    world.ontology(_ACME + [{"id": "acme.Party", "name": "Party"}], version="1.1.0")
    _run(crm)
    assert len(model.prompts) > asked


def test_a_failed_model_call_leaves_the_term_unchecked(
    world: World, model: FakeModel, nearest: MagicMock
) -> None:
    world.ontology()
    crm = world.database("crm")
    client = crm.term("Client")
    model.fail = True

    summary = _run(crm)
    assert summary.checked == 0
    assert _matches(client) == {}

    model.fail = False
    model.terms = {client.name: "Legal Entity"}
    _run(crm)
    assert _matches(client) == {"Legal Entity": "suggested"}


def test_a_term_with_no_candidates_is_checked_without_a_model_call(
    world: World, model: FakeModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rm, "_nearest_reference_terms", lambda *_args: [])
    world.ontology()
    crm = world.database("crm")
    crm.term("Client")

    first = _run(crm)
    second = _run(crm)

    assert model.prompts == []
    assert first.checked == 1
    assert second.checked == 0


def test_an_exact_synonym_is_a_candidate_without_any_vector_hit(
    world: World, model: FakeModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rm, "_nearest_reference_terms", lambda *_args: [])
    world.ontology()
    crm = world.database("crm")
    client = crm.term("Client", synonyms=["counterparty"])
    model.terms = {client.name: "Legal Entity"}

    _run(crm)

    assert model.candidates_shown(client) == ["Legal Entity"]
    assert _matches(client) == {"Legal Entity": "suggested"}


def test_matching_never_edits_the_discovered_term(
    world: World, model: FakeModel, nearest: MagicMock
) -> None:
    from sqlalchemy import select

    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    world.ontology()
    crm = world.database("crm")
    client = crm.term("Client")
    model.terms = {client.name: "Legal Entity"}
    query = select(s.term).where(s.term.c.id == client.id)
    before = store().query_read(query)

    _run(crm)

    assert store().query_read(query) == before


# --------------------------------------------------------------------------
# Matches set by a person
# --------------------------------------------------------------------------


def test_setting_a_match_by_hand_certifies_it(world: World) -> None:
    from auto_ontology.dal import reference_matches as matches

    ontology = world.ontology()
    client = world.database("crm").term("Client")

    matches.set_term_match(client.id, ontology["acme.LegalEntity"]["id"], user_id="u1")
    matches.set_attribute_match(
        client.attributes["name"],
        ontology["acme.LegalEntity"]["attributes"][0]["id"],
        user_id="u1",
    )

    [row] = matches.fetch_term_matches(client.id)
    assert row["status"] == "certified"
    assert row["created_by"] == "u1"
    assert row["reference_ontology_name"] == world.ontology_name
    assert row["reference_term_imported_id"] == "acme.LegalEntity"
    assert _attribute_matches(client, "name") == {"Legal Name": "certified"}


def test_certifying_and_rejecting_a_suggestion(
    world: World, model: FakeModel, nearest: MagicMock
) -> None:
    from auto_ontology.dal import reference_matches as matches

    ontology = world.ontology()
    crm = world.database("crm")
    client, account = crm.term("Client"), crm.term("Account")
    model.terms = {client.name: "Legal Entity", account.name: "Contract"}
    model.attributes = {"name": "Legal Name"}
    _run(crm)
    legal_entity, contract = (
        ontology["acme.LegalEntity"]["id"],
        ontology["acme.Contract"]["id"],
    )
    legal_name = ontology["acme.LegalEntity"]["attributes"][0]["id"]

    assert matches.certify_term_match(client.id, legal_entity, user_id="u2")
    assert matches.certify_attribute_match(
        client.attributes["name"], legal_name, user_id="u2"
    )
    # Nothing to certify: the pair was never suggested.
    assert not matches.certify_term_match(client.id, contract)
    matches.reject_term_match(account.id, contract, user_id="u2")

    assert _matches(client) == {"Legal Entity": "certified"}
    assert _attribute_matches(client, "name") == {"Legal Name": "certified"}
    [row] = matches.fetch_term_matches(account.id)
    assert (row["status"], row["modified_by"]) == ("rejected", "u2")


def test_a_term_holds_one_live_match_per_ontology(
    world: World, model: FakeModel, nearest: MagicMock
) -> None:
    from auto_ontology.dal import reference_matches as matches

    ontology = world.ontology()
    crm = world.database("crm")
    client = crm.term("Client")
    model.terms = {client.name: "Legal Entity"}
    _run(crm)

    matches.set_term_match(client.id, ontology["acme.Contract"]["id"])
    assert _matches(client) == {"Contract": "certified"}

    matches.set_term_match(client.id, ontology["acme.Invoice"]["id"])
    assert _matches(client) == {"Invoice": "certified"}

    matches.reject_term_match(client.id, ontology["acme.LegalEntity"]["id"])
    matches.reject_term_match(client.id, ontology["acme.Contract"]["id"])
    assert _matches(client) == {
        "Invoice": "certified",
        "Legal Entity": "rejected",
        "Contract": "rejected",
    }

    # The step writes no suggestion beside a certified match.
    from auto_ontology.dal.reference_ontologies import fetch_reference_ontology

    ontology_id = fetch_reference_ontology(world.ontology_name)["id"]
    assert not matches.replace_suggested_term_match(
        client.id, ontology_id, ontology["acme.Contract"]["id"]
    )
    assert _matches(client)["Invoice"] == "certified"
    assert list(_matches(client).values()).count("certified") == 1


def test_a_term_can_hold_a_live_match_in_each_ontology(world: World) -> None:
    from auto_ontology.dal import reference_matches as matches
    from auto_ontology.dal import reference_ontologies as ro

    first = world.ontology()
    world.ontology_name = f"{world.prefix}-other"
    second = world.ontology()
    client = world.database("crm").term("Client")

    matches.set_term_match(client.id, first["acme.LegalEntity"]["id"])
    matches.set_term_match(client.id, second["acme.Contract"]["id"])

    names = {
        (row["reference_ontology_name"], row["reference_term_name"])
        for row in matches.fetch_term_matches(client.id)
    }
    assert names == {
        (f"{world.prefix}-acme", "Legal Entity"),
        (f"{world.prefix}-other", "Contract"),
    }
    assert ro.fetch_reference_ontology(f"{world.prefix}-other") is not None


def test_an_unknown_id_is_a_lookup_error(world: World) -> None:
    from auto_ontology.dal import reference_matches as matches

    ontology = world.ontology()
    client = world.database("crm").term("Client")

    with pytest.raises(LookupError):
        matches.set_term_match(client.id, "no-such-reference-term")
    with pytest.raises(LookupError):
        matches.reject_term_match("no-such-term", ontology["acme.Contract"]["id"])


# --------------------------------------------------------------------------
# Matches follow what they link
# --------------------------------------------------------------------------


def test_removing_a_term_removes_its_matches(world: World) -> None:
    from sqlalchemy import select

    from auto_ontology.dal import reference_matches as matches
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    ontology = world.ontology()
    client = world.database("crm").term("Client")
    matches.set_term_match(client.id, ontology["acme.LegalEntity"]["id"])
    matches.set_attribute_match(
        client.attributes["name"], ontology["acme.LegalEntity"]["attributes"][0]["id"]
    )

    store().query_write(s.term.delete().where(s.term.c.id == client.id))
    store().query_write(
        s.column_attribute.delete().where(
            s.column_attribute.c.id == client.attributes["name"]
        )
    )

    assert matches.fetch_term_matches(client.id) == []
    assert matches.fetch_attribute_matches(client.attributes["name"]) == []
    assert (
        store().query_read(
            select(s.term__reference_term.c.term_id).where(
                s.term__reference_term.c.term_id == client.id
            )
        )
        == []
    )


def test_a_scoped_reset_removes_only_that_databases_matches(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.dal import reference_matches as matches
    from auto_ontology.dal import reference_ontologies as ro
    from auto_ontology.dal import reset as r

    for factory in (
        "get_data_vdb",
        "get_semantic_vdb",
        "get_conversation_vdb",
        "get_conversation_semantic_vdb",
        "get_one_hop_path_vdb",
    ):
        monkeypatch.setattr(r, factory, lambda: MagicMock())
    ontology = world.ontology()
    crm, billing = world.database("crm"), world.database("billing")
    client, customer = crm.term("Client"), billing.term("Customer")
    legal_entity = ontology["acme.LegalEntity"]
    for term in (client, customer):
        matches.set_term_match(term.id, legal_entity["id"])
        matches.set_attribute_match(
            term.attributes["name"], legal_entity["attributes"][0]["id"]
        )

    r.delete_all_data(crm.name)

    assert matches.fetch_term_matches(client.id) == []
    assert matches.fetch_attribute_matches(client.attributes["name"]) == []
    assert _matches(customer) == {"Legal Entity": "certified"}
    assert _attribute_matches(customer, "name") == {"Legal Name": "certified"}
    assert set(world.ontology_terms()) == set(ontology)
    assert ro.fetch_reference_ontology(world.ontology_name) is not None


def test_an_import_that_removes_a_reference_term_reports_its_certified_matches(
    world: World, model: FakeModel, nearest: MagicMock
) -> None:
    from auto_ontology.dal import reference_matches as matches

    ontology = world.ontology()
    crm = world.database("crm")
    client, account = crm.term("Client"), crm.term("Account")
    legal_entity = ontology["acme.LegalEntity"]
    tax_id = legal_entity["attributes"][1]
    matches.set_term_match(client.id, legal_entity["id"])
    matches.set_attribute_match(client.attributes["name"], tax_id["id"])
    # A suggestion goes too, but it was nobody's decision, so it is not listed.
    model.terms = {account.name: "Legal Entity"}
    _run(crm)
    assert _matches(account) == {"Legal Entity": "suggested"}

    world.ontology([term for term in _ACME if term["id"] != "acme.LegalEntity"])

    removed = world.last_import["reference_ontology"]["removed_certified_matches"]
    assert sorted(removed, key=lambda row: row["kind"]) == [
        {
            "kind": "attribute",
            "reference_ontology": world.ontology_name,
            "reference_id": "acme.TaxId",
            "reference_name": "Tax Id",
            "discovered_id": client.attributes["name"],
            "discovered_name": "name",
        },
        {
            "kind": "term",
            "reference_ontology": world.ontology_name,
            "reference_id": "acme.LegalEntity",
            "reference_name": "Legal Entity",
            "discovered_id": client.id,
            "discovered_name": client.name,
        },
    ]
    assert _matches(client) == {}
    assert _matches(account) == {}
    assert matches.fetch_attribute_matches(client.attributes["name"]) == []


def test_an_import_that_removes_one_reference_attribute_reports_its_match(
    world: World,
) -> None:
    from auto_ontology.dal import reference_matches as matches

    ontology = world.ontology()
    client = world.database("crm").term("Client")
    legal_entity = ontology["acme.LegalEntity"]
    matches.set_term_match(client.id, legal_entity["id"])
    matches.set_attribute_match(
        client.attributes["name"], legal_entity["attributes"][1]["id"]
    )
    terms = [dict(term) for term in _ACME]
    terms[0] = {**terms[0], "attributes": terms[0]["attributes"][:1]}

    world.ontology(terms)

    removed = world.last_import["reference_ontology"]["removed_certified_matches"]
    assert [(row["kind"], row["reference_id"]) for row in removed] == [
        ("attribute", "acme.TaxId")
    ]
    assert _matches(client) == {"Legal Entity": "certified"}


# --------------------------------------------------------------------------
# On demand
# --------------------------------------------------------------------------


def test_the_on_demand_run_covers_every_database(
    world: World, model: FakeModel, nearest: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Narrowed to this test's terms, since the store holds other databases too."""
    world.ontology()
    crm, billing = world.database("crm"), world.database("billing")
    client, customer = crm.term("Client"), billing.term("Customer")
    model.terms = {client.name: "Legal Entity", customer.name: "Legal Entity"}
    every_term = rm.fetch_terms_for_matching
    scopes: list[str | None] = []

    def _ours(database_name: str | None) -> list[dict]:
        scopes.append(database_name)
        return [
            term
            for term in every_term(database_name)
            if term["name"].endswith(world.prefix)
        ]

    monkeypatch.setattr(rm, "fetch_terms_for_matching", _ours)

    rm.match_reference_ontologies(None)

    assert scopes == [None]
    assert _matches(client) == {"Legal Entity": "suggested"}
    assert _matches(customer) == {"Legal Entity": "suggested"}


# --------------------------------------------------------------------------
# An import that removes suggestions
# --------------------------------------------------------------------------


def _export_without_matches(database: Database, *, keep_term_matches: bool = False):
    """The database's export with its matches taken out, as an older one reads.

    With *keep_term_matches*, only the attributes' matches are taken out.
    """
    from auto_ontology.dal import model_interchange as mi

    document = mi.assemble_export_document(
        mi.fetch_export_rows([database.id]),
        dialect_by_db_name={database.name: "postgres"},
        sql_column_resolver=lambda _sql, _database_name: [],
    )
    for term in document.semantic_layer.terms:
        if not keep_term_matches:
            term.matches = []
        for attribute in term.columns_attributes:
            attribute.matches = []
    return document


def test_suggestions_an_import_removes_come_back_on_the_next_run(
    world: World, model: FakeModel, nearest: MagicMock
) -> None:
    """A replacing import of a document with no matches removes the suggestions.

    The terms it carried must be looked at again, or the step would think them
    checked and never suggest anything for them again.
    """
    from auto_ontology.dal import model_interchange as mi

    world.ontology()
    crm = world.database("crm")
    client = crm.term("Client")
    model.terms = {client.name: "Legal Entity"}
    model.attributes = {"name": "Legal Name"}
    _run(crm)
    assert _matches(client) == {"Legal Entity": "suggested"}
    assert _attribute_matches(client, "name") == {"Legal Name": "suggested"}

    mi.apply_import_model(_export_without_matches(crm), replace=True)
    assert _matches(client) == {}
    assert _attribute_matches(client, "name") == {}

    summary = _run(crm)

    assert summary.checked == 1
    assert _matches(client) == {"Legal Entity": "suggested"}
    assert _attribute_matches(client, "name") == {"Legal Name": "suggested"}


def test_an_import_that_removes_only_an_attribute_suggestion_rechecks_its_term(
    world: World, model: FakeModel, nearest: MagicMock
) -> None:
    from auto_ontology.dal import model_interchange as mi
    from auto_ontology.dal import reference_matches as matches

    ontology = world.ontology()
    crm = world.database("crm")
    client = crm.term("Client")
    matches.set_term_match(client.id, ontology["acme.LegalEntity"]["id"])
    model.attributes = {"name": "Legal Name"}
    _run(crm)
    assert _attribute_matches(client, "name") == {"Legal Name": "suggested"}

    mi.apply_import_model(
        _export_without_matches(crm, keep_term_matches=True), replace=True
    )
    assert _attribute_matches(client, "name") == {}

    _run(crm)

    assert _matches(client) == {"Legal Entity": "certified"}
    assert _attribute_matches(client, "name") == {"Legal Name": "suggested"}


# --------------------------------------------------------------------------
# Where a reference term is held, across databases
# --------------------------------------------------------------------------


def _held(world: World):
    """Client (crm) certified, Customer (billing) suggested and Account (crm)
    rejected to Legal Entity; Invoice (crm) unmatched."""
    from auto_ontology.dal import reference_matches as matches

    ontology = world.ontology()
    crm, billing = world.database("crm"), world.database("billing")
    terms = {
        "client": crm.term("Client"),
        "customer": billing.term("Customer"),
        "account": crm.term("Account"),
        "invoice": crm.term("Invoice"),
    }
    legal_entity = ontology["acme.LegalEntity"]
    legal_name = legal_entity["attributes"][0]["id"]
    matches.set_term_match(terms["client"].id, legal_entity["id"])
    matches.set_attribute_match(terms["client"].attributes["name"], legal_name)
    _put_suggestion(terms["customer"].id, legal_entity["id"])
    _put_attribute_suggestion(terms["customer"].attributes["name"], legal_name)
    matches.reject_term_match(terms["account"].id, legal_entity["id"])
    return ontology, crm, billing, terms


def _put_suggestion(term_id: str, reference_term_id: str) -> None:
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    store().query_write(
        s.term__reference_term.insert().values(
            term_id=term_id, reference_term_id=reference_term_id, status="suggested"
        )
    )


def _put_attribute_suggestion(attribute_id: str, reference_attribute_id: str) -> None:
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    store().query_write(
        s.column_attribute__reference_attribute.insert().values(
            attribute_id=attribute_id,
            reference_attribute_id=reference_attribute_id,
            status="suggested",
        )
    )


def test_a_reference_term_is_found_in_every_database_with_its_tables(
    world: World,
) -> None:
    from auto_ontology.dal.reference_matches import MatchStatus, fetch_terms_matched_to

    ontology, crm, billing, terms = _held(world)
    legal_entity = ontology["acme.LegalEntity"]["id"]

    found = fetch_terms_matched_to(legal_entity)

    assert found == [
        {
            "term_id": terms["client"].id,
            "term_name": terms["client"].name,
            "term_description": "A client of the business.",
            "status": "certified",
            "database_names": [crm.name],
            "tables": [
                {
                    "table_id": terms["client"].table,
                    "table_name": "clients",
                    "schema_name": "public",
                    "database_id": crm.id,
                    "database_name": crm.name,
                }
            ],
        },
        {
            "term_id": terms["customer"].id,
            "term_name": terms["customer"].name,
            "term_description": "A customer of the business.",
            "status": "suggested",
            "database_names": [billing.name],
            "tables": [
                {
                    "table_id": terms["customer"].table,
                    "table_name": "customers",
                    "schema_name": "public",
                    "database_id": billing.id,
                    "database_name": billing.name,
                }
            ],
        },
    ]
    certified = fetch_terms_matched_to(legal_entity, (MatchStatus.CERTIFIED,))
    assert [row["term_id"] for row in certified] == [terms["client"].id]
    every = fetch_terms_matched_to(legal_entity, tuple(MatchStatus))
    assert {row["term_id"]: row["status"] for row in every} == {
        terms["client"].id: "certified",
        terms["customer"].id: "suggested",
        terms["account"].id: "rejected",
    }


def test_a_reference_attribute_is_found_with_its_columns(world: World) -> None:
    from auto_ontology.dal.reference_matches import (
        MatchStatus,
        fetch_attributes_matched_to,
    )

    ontology, crm, billing, terms = _held(world)
    legal_name = ontology["acme.LegalEntity"]["attributes"][0]["id"]

    found = fetch_attributes_matched_to(legal_name)

    assert [
        (
            row["attribute_id"],
            row["attribute_name"],
            row["term_id"],
            row["term_name"],
            row["status"],
            [
                (
                    c["database_name"],
                    c["schema_name"],
                    c["table_name"],
                    c["column_name"],
                )
                for c in row["columns"]
            ],
        )
        for row in found
    ] == [
        (
            terms["client"].attributes["name"],
            "name",
            terms["client"].id,
            terms["client"].name,
            "certified",
            [(crm.name, "public", "clients", "name")],
        ),
        (
            terms["customer"].attributes["name"],
            "name",
            terms["customer"].id,
            terms["customer"].name,
            "suggested",
            [(billing.name, "public", "customers", "name")],
        ),
    ]
    assert found[0]["columns"][0]["table_id"] == terms["client"].table
    certified = fetch_attributes_matched_to(legal_name, (MatchStatus.CERTIFIED,))
    assert [row["attribute_id"] for row in certified] == [
        terms["client"].attributes["name"]
    ]


def test_coverage_counts_matches_per_reference_term_and_per_database(
    world: World,
) -> None:
    from auto_ontology.dal.reference_matches import (
        fetch_database_coverage,
        fetch_reference_coverage,
    )
    from auto_ontology.dal.reference_ontologies import fetch_reference_ontology

    _, crm, billing, _ = _held(world)
    ontology_id = fetch_reference_ontology(world.ontology_name)["id"]

    coverage = fetch_reference_coverage(ontology_id)

    assert [
        (row["imported_id"], row["name"], row["certified"], row["suggested"])
        for row in coverage
    ] == [
        ("acme.Contract", "Contract", 0, 0),
        ("acme.Invoice", "Invoice", 0, 0),
        ("acme.LegalEntity", "Legal Entity", 1, 1),
    ]
    assert coverage[2]["rejected"] == 1
    assert fetch_database_coverage(ontology_id, crm.name) == {
        "terms": 3,
        "certified": 1,
        "suggested": 0,
        "unmatched": 2,
    }
    assert fetch_database_coverage(ontology_id, billing.name) == {
        "terms": 1,
        "certified": 0,
        "suggested": 1,
        "unmatched": 0,
    }


def test_the_scope_hides_terms_and_attributes_whose_tables_are_outside_it(
    world: World,
) -> None:
    """The route passes the caller's zones; a table outside them is never shown."""
    from auto_ontology.dal.reference_matches import (
        fetch_attributes_matched_to,
        fetch_database_coverage,
        fetch_reference_coverage,
        fetch_terms_matched_to,
    )
    from auto_ontology.dal.reference_ontologies import fetch_reference_ontology

    ontology, _, billing, terms = _held(world)
    legal_entity = ontology["acme.LegalEntity"]
    ontology_id = fetch_reference_ontology(world.ontology_name)["id"]
    scope = {
        "zone_ids": ["zone-crm"],
        "data_ids_by_zone": {
            "database_ids": set(),
            "schema_ids": set(),
            "table_ids": {terms["client"].table, terms["account"].table},
        },
    }

    assert [
        row["term_id"] for row in fetch_terms_matched_to(legal_entity["id"], **scope)
    ] == [terms["client"].id]
    assert [
        row["attribute_id"]
        for row in fetch_attributes_matched_to(
            legal_entity["attributes"][0]["id"], **scope
        )
    ] == [terms["client"].attributes["name"]]
    legal = next(
        row
        for row in fetch_reference_coverage(ontology_id, **scope)
        if row["imported_id"] == "acme.LegalEntity"
    )
    assert (legal["certified"], legal["suggested"], legal["rejected"]) == (1, 0, 1)
    assert fetch_database_coverage(ontology_id, billing.name, **scope)["terms"] == 0
    # No zones at all sees nothing, which is not the same as no scope.
    assert (
        fetch_terms_matched_to(
            legal_entity["id"],
            zone_ids=[],
            data_ids_by_zone={
                "database_ids": set(),
                "schema_ids": set(),
                "table_ids": set(),
            },
        )
        == []
    )
