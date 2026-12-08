# SPDX-FileCopyrightText: Copyright (c) 2026, COPYRIGHT-OWNER-TBC
# SPDX-License-Identifier: Apache-2.0

"""The checks a reference ontology passes before the import writes anything.

No database: these are the rules a document can break on its own. A document
that breaks one is refused with a message that names every problem, so the
person fixing it sees them all at once rather than one per attempt.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from auto_ontology.dal import model_interchange as mi
from auto_ontology.server.model_interchange.schemas import (
    AutoOntologyModelDocument,
    ModelReferenceOntology,
)


def _ontology(**overrides: Any) -> ModelReferenceOntology:
    raw: dict[str, Any] = {
        "name": "acme-core",
        "version": "2.1.0",
        "terms": [
            {
                "id": "acme.LegalEntity",
                "name": "Legal Entity",
                "attributes": [
                    {"id": "acme.LegalName", "name": "Legal Name"},
                    {"id": "acme.TaxId", "name": "Tax Id"},
                ],
            },
            {
                "id": "acme.Contract",
                "name": "Contract",
                "attributes": [{"id": "acme.ContractDate", "name": "Contract Date"}],
            },
        ],
    }
    raw.update(overrides)
    return ModelReferenceOntology.model_validate(raw)


def _refused(ontology: ModelReferenceOntology) -> str:
    with pytest.raises(mi.ModelImportValidationError) as raised:
        mi._validate_reference_ontology(ontology)
    return str(raised.value)


def test_a_well_formed_ontology_passes() -> None:
    mi._validate_reference_ontology(_ontology())


def test_an_ontology_needs_a_name() -> None:
    """The name is how a later import finds the same ontology."""
    assert "name" in _refused(_ontology(name="  "))


@pytest.mark.parametrize("field", ["id", "name"])
def test_a_term_needs_an_id_and_a_name(field: str) -> None:
    ontology = _ontology()
    setattr(ontology.terms[1], field, "")
    message = _refused(ontology)
    assert field in message
    assert "term" in message


@pytest.mark.parametrize("field", ["id", "name"])
def test_an_attribute_needs_an_id_and_a_name(field: str) -> None:
    ontology = _ontology()
    setattr(ontology.terms[0].attributes[1], field, " ")
    message = _refused(ontology)
    assert field in message
    assert "attribute" in message


def test_two_terms_cannot_share_an_id() -> None:
    """The id is how a later version finds the same term, so it must be unique."""
    ontology = _ontology()
    ontology.terms[1].id = "acme.LegalEntity"
    assert "acme.LegalEntity" in _refused(ontology)


def test_two_attributes_cannot_share_an_id_even_on_different_terms() -> None:
    """An attribute is found by its id across the whole ontology.

    That is what lets an attribute move to another term between versions and
    keep its identity, so two attributes on different terms still clash.
    """
    ontology = _ontology()
    ontology.terms[1].attributes[0].id = "acme.TaxId"
    assert "acme.TaxId" in _refused(ontology)


def test_a_term_and_an_attribute_cannot_share_an_id() -> None:
    """Ids are one namespace, so an id alone names one thing in the ontology."""
    ontology = _ontology()
    ontology.terms[1].attributes[0].id = "acme.LegalEntity"
    assert "acme.LegalEntity" in _refused(ontology)


def test_two_terms_cannot_share_a_name() -> None:
    ontology = _ontology()
    ontology.terms[1].name = "Legal Entity"
    assert "Legal Entity" in _refused(ontology)


def test_two_attributes_of_one_term_cannot_share_a_name() -> None:
    ontology = _ontology()
    ontology.terms[0].attributes[1].name = "Legal Name"
    assert "Legal Name" in _refused(ontology)


def test_attributes_of_different_terms_may_share_a_name() -> None:
    """Names are unique within a term, not across the ontology."""
    ontology = _ontology()
    ontology.terms[1].attributes[0].name = "Legal Name"
    mi._validate_reference_ontology(ontology)


def test_every_problem_is_reported_at_once() -> None:
    ontology = _ontology(name="")
    ontology.terms[1].id = "acme.LegalEntity"
    ontology.terms[0].attributes[1].name = "Legal Name"
    message = _refused(ontology)
    assert "name" in message
    assert "acme.LegalEntity" in message
    assert "Legal Name" in message


def test_an_unquoted_numeric_version_or_id_is_read_as_text() -> None:
    """YAML reads ``version: 2`` and ``id: 7`` as numbers.

    The document means them as labels, so they are kept as text rather than
    refused for being the wrong type.
    """
    ontology = ModelReferenceOntology.model_validate(
        {"name": "acme", "version": 2, "terms": [{"id": 7, "name": "Seven"}]}
    )
    assert ontology.version == "2"
    assert ontology.terms[0].id == "7"


def test_a_term_without_an_id_is_refused_when_the_document_is_read() -> None:
    with pytest.raises(ValidationError):
        ModelReferenceOntology.model_validate(
            {"name": "acme", "terms": [{"name": "No Id"}]}
        )


def test_a_document_may_hold_only_a_reference_ontology() -> None:
    document = AutoOntologyModelDocument.model_validate(
        {"reference_ontology": {"name": "acme"}}
    )
    assert document.reference_ontology is not None
    assert document.data_layer.databases == []
    assert document.semantic_layer.terms == []


def test_a_document_without_a_reference_ontology_has_none() -> None:
    assert AutoOntologyModelDocument().reference_ontology is None


def test_a_document_without_a_reference_ontology_dumps_without_the_key() -> None:
    """An export reads as it did before the section existed.

    The Ossie converter refuses any root key it does not know, so a null
    ``reference_ontology`` in the dump would break every Ossie export.
    """
    assert "reference_ontology" not in AutoOntologyModelDocument().model_dump()


def test_a_reference_ontology_survives_a_dump_and_reload() -> None:
    document = AutoOntologyModelDocument(reference_ontology=_ontology())
    reloaded = AutoOntologyModelDocument.model_validate(document.model_dump())
    assert reloaded.reference_ontology == document.reference_ontology
