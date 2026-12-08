# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the pure helpers in auto_ontology.semantic.embed."""

from __future__ import annotations

from auto_ontology.semantic.embed import _build_rows, _format_sample_values


def test_format_sample_values_handles_legacy_json_string_and_native_list() -> None:
    # Legacy Column nodes still store sample_values as a JSON string.
    assert _format_sample_values('["a", "b"]') == " Sample values: a, b."
    # Current writers store a native list.
    assert _format_sample_values(["a", "b"]) == " Sample values: a, b."


def test_format_sample_values_filters_long_values_and_handles_empty() -> None:
    long_value = "x" * 31
    assert _format_sample_values([long_value, "ok"]) == " Sample values: ok."
    assert _format_sample_values(None) == ""
    assert _format_sample_values([]) == ""
    assert _format_sample_values(["a", None, "b"]) == " Sample values: a, b."
    assert _format_sample_values('["a", null, "b"]') == " Sample values: a, b."


def _attr_text(**attr: object) -> str:
    base = {"id": "a1", "name": "Total", "term_name": "Order", "source_column": "t"}
    (row,) = _build_rows("shop", {}, [{**base, **attr}])
    return row["text"]


def test_the_columns_description_is_embedded_not_the_attributes() -> None:
    text = _attr_text(
        description="The long attribute description",
        column_description="Order total",
        sample_values="[10, 20]",
    )

    assert (
        text
        == "ColumnAttribute: Total of Term Order. Order total Sample values: 10, 20."
    )


def test_the_family_is_named_after_the_term() -> None:
    (row,) = _build_rows(
        "shop",
        {"synonyms": ["Purchase"]},
        [
            {
                "id": "a1",
                "name": "Total",
                "term_name": "Order",
                "column_description": "Order total",
                "family_prefix": "NEW_",
            }
        ],
    )

    assert row["text"] == (
        "ColumnAttribute: Total of Term Order (Purchase), family NEW_. Order total"
    )


def test_an_undocumented_column_embeds_its_name_and_samples() -> None:
    assert _attr_text(sample_values='["a"]') == (
        "ColumnAttribute: Total of Term Order.  Sample values: a."
    )


# ---------------------------------------------------------------------------
# Reference vocabulary
# ---------------------------------------------------------------------------
#
# A term or attribute with a certified match to a reference ontology is also
# embedded with the reference name, so a question in the reference vocabulary
# finds it. Without one, the text must stay exactly what it was: retrieval is
# benchmarked, and a deployment with no reference ontology must see no change.

_CLIENT = {
    "id": "t1",
    "name": "Client",
    "description": "A business that buys from us.",
    "synonyms": ["Customer"],
}
_CLIENT_NAME = {
    "id": "a1",
    "name": "Client Name",
    "term_name": "Client",
    "source_column": "name",
    "column_description": "The registered name.",
    "sample_values": '["Acme Ltd"]',
}


def test_an_unmatched_term_and_attribute_embed_exactly_as_before() -> None:
    """Pinned text, and the same rows whether the reference keys are absent or empty."""
    rows = _build_rows("crm", _CLIENT, [_CLIENT_NAME])

    assert [row["text"] for row in rows] == [
        "Term: Client. A business that buys from us.",
        "ColumnAttribute: Client Name of Term Client (Customer). "
        "The registered name. Sample values: Acme Ltd.",
    ]
    assert (
        _build_rows(
            "crm",
            {**_CLIENT, "reference_terms": []},
            [{**_CLIENT_NAME, "reference_attributes": []}],
        )
        == rows
    )


def test_a_certified_reference_term_is_added_to_the_terms_text() -> None:
    term = {
        **_CLIENT,
        "reference_terms": [
            {"name": "Legal Entity", "synonyms": ["Counterparty"], "ontology": "acme"}
        ],
    }

    (row,) = _build_rows("crm", term, [])

    assert row["text"] == (
        "Term: Client. A business that buys from us. "
        "Reference term: Legal Entity (Counterparty)."
    )
    # Only the text moves: what the row says about itself is unchanged.
    (plain,) = _build_rows("crm", _CLIENT, [])
    assert row["metadata"] == plain["metadata"]
    assert row["path"] == plain["path"]


def test_several_reference_terms_are_listed_once_each() -> None:
    term = {
        "id": "t1",
        "name": "Client",
        "reference_terms": [
            {"name": "Legal Entity", "synonyms": [], "ontology": "acme"},
            {"name": "Party", "synonyms": ["Counterparty"], "ontology": "fibo"},
            {"name": "Legal Entity", "synonyms": [], "ontology": "other"},
        ],
    }

    (row,) = _build_rows("crm", term, [])

    assert row["text"] == (
        "Term: Client. Reference terms: Legal Entity; Party (Counterparty)."
    )


def test_a_certified_reference_attribute_is_added_to_the_attributes_text() -> None:
    attribute = {
        **_CLIENT_NAME,
        "reference_attributes": [
            {
                "name": "Legal Name",
                "reference_term_name": "Legal Entity",
                "ontology": "acme",
            }
        ],
    }

    (row,) = _build_rows("crm", {"synonyms": ["Customer"]}, [attribute])

    assert row["text"] == (
        "ColumnAttribute: Client Name of Term Client (Customer). "
        "The registered name. Sample values: Acme Ltd. "
        "Reference attribute: Legal Name of Legal Entity."
    )
