from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from kicraft.design import component_qualification as qualification
from kicraft.design.capability_index import capabilities, component_qualification_digest, qualified_component
from kicraft.design.component_qualification import (
    Citation,
    ComponentBinding,
    ComponentQualifications,
    FactSection,
    QualificationReview,
    QualificationWithdrawal,
)
from kicraft.design.models import RecipeSelection
from kicraft.design.recipes.registry import expand_recipe, published_recipes
from kicraft.design.recipes.resolver import converter_electrical_candidates
from kicraft.parts_library.manifest import load_manifest, verify_content_hash

_LINEAGE = "ti-tps54331ddar-dda-no-vip"
_PORTS = {"input": "power", "gnd": "power", "output": "power"}
_CASES = ((12.0, 3.3, "tps54331-adjustable@5"), (18.0, 12.0, "tps54331-12v-1a@3"))


def _sha(text):
    return sha256(text.encode()).hexdigest()


def _published():
    return qualification.COMPONENT_QUALIFICATIONS.history(_LINEAGE)[0].proposal


def _binding(proposal):
    key = proposal.binding
    return key.order, key.symbol, key.footprint


@pytest.fixture
def pinned():
    # Admission mechanics only: these digest values do not claim independent
    # review of the real part or verification of the manufacturer's PDF bytes.
    proposal = _published()
    return replace(proposal, documents=tuple(
        replace(doc, sha256=_sha("test document bytes")) for doc in proposal.documents
    ))


def _review(proposal, reviewer="test independent reviewer"):
    return QualificationReview(
        proposal.lineage, proposal.version, proposal.digest(), reviewer,
        _sha("test review bytes"), _sha("test negative-control evidence bytes"),
    )


def _withdrawal(proposal):
    return QualificationWithdrawal(
        proposal.lineage, proposal.version, "test release authority", "test incorrect pin table",
        _sha("test withdrawal bytes"),
    )


def test_published_ti_facts_are_not_a_qualification_and_match_the_cad_bundle():
    proposal = _published()
    assert qualified_component(*_binding(proposal)) is None
    assert qualification.COMPONENT_QUALIFICATIONS.history(_LINEAGE)[0].status == "proposed"
    assert proposal.documents[0].revision == "SLVS839H" and proposal.documents[0].sha256 is None
    path = Path(__file__).resolve().parents[1] / "kicraft" / "parts_library" / proposal.binding.symbol.split(":")[0]
    manifest = load_manifest(path)
    assert (manifest.mpn.casefold(), f"sha256:{proposal.bundle_sha256}") == (
        proposal.binding.order, manifest.content_hash,
    )
    assert verify_content_hash(path, manifest)


def test_authority_is_separate_from_extraction_and_requires_pinned_sources(monkeypatch, pinned):
    unpinned = _published()
    same_actor = _review(pinned, reviewer=pinned.extractor.upper())
    for proposal, approvals in ((unpinned, (_review(unpinned),)), (pinned, (same_actor,)), (pinned, ())):
        ledger = ComponentQualifications((proposal,), trusted_reviews=approvals)
        monkeypatch.setattr(qualification, "COMPONENT_QUALIFICATIONS", ledger)
        assert ledger.history(_LINEAGE)[0].status == "proposed"
        assert qualified_component(*_binding(proposal)) is None
    with pytest.raises(ValueError, match="SHA-256"):
        replace(_review(pinned), negative_tests_sha256="")


def test_withdrawal_cannot_attach_facts_or_change_legacy_eligibility(monkeypatch, pinned):
    def entry():
        order, symbol, footprint = _binding(pinned)
        return next(row for row in capabilities() if row.kind == "part" and row.key == order
                    and (row.definition.symbol, row.definition.footprint) == (symbol, footprint))

    review = _review(pinned)
    withdrawal = _withdrawal(pinned)
    legacy = entry()
    live = ComponentQualifications((pinned,), trusted_reviews=(review,))
    monkeypatch.setattr(qualification, "COMPONENT_QUALIFICATIONS", live)
    accepted = entry()
    binding = _binding(pinned)
    live_digest = component_qualification_digest((binding,))
    assert accepted.qualified_component is pinned
    assert qualified_component(binding[0], binding[1], "not-the-approved-land") is None
    withdrawn = ComponentQualifications((pinned,), trusted_reviews=(review,), trusted_withdrawals=(withdrawal,))
    monkeypatch.setattr(qualification, "COMPONENT_QUALIFICATIONS", withdrawn)
    assert withdrawn.history(_LINEAGE)[0].status == "withdrawn"
    assert entry() == legacy
    assert qualified_component(*binding) is None
    assert component_qualification_digest((binding,)) != live_digest

    edited = replace(pinned, package=pinned.package + " changed")
    after_edit = ComponentQualifications((edited,), trusted_reviews=(_review(edited),), trusted_withdrawals=(withdrawal,))
    assert after_edit.history(_LINEAGE)[0].status == "withdrawn"
    assert after_edit.qualified(edited.binding) is None


@pytest.mark.parametrize("material_field", (
    "documents", "device_facts", "capabilities", "local_circuitry", "physical_obligations",
    "operating_limits", "bundle_sha256", "binding",
))
def test_material_change_cannot_reuse_same_version_review(pinned, material_field):
    original = getattr(pinned, material_field)
    if material_field == "documents":
        modified = (replace(original[0], revision="new revision"),)
    elif material_field == "bundle_sha256":
        modified = _sha("different CAD bundle")
    elif material_field == "binding":
        modified = replace(original, order="changed order")
    else:
        modified = replace(original, facts={**original.facts, "material_change": True})
    candidate = replace(pinned, **{material_field: modified})
    approval = _review(pinned)
    before = ComponentQualifications((pinned,), trusted_reviews=(approval,))
    after = ComponentQualifications((candidate,), trusted_reviews=(approval,))
    assert after.qualified(candidate.binding) is None
    assert after.dependency_digest((pinned.binding,)) != before.dependency_digest((pinned.binding,))


def test_new_version_supersedes_previous_binding_and_unrelated_versions_do_not_stale_receipts(pinned):
    review = _review(pinned)
    prior = ComponentQualifications((pinned,), trusted_reviews=(review,))
    v2 = replace(pinned, version=2, binding=replace(pinned.binding, footprint="replacement:land"))
    replacement = ComponentQualifications((pinned, v2), trusted_reviews=(review, _review(v2)))
    assert [row.status for row in replacement.history(_LINEAGE)] == ["qualified", "qualified"]
    assert replacement.qualified(pinned.binding) is None
    assert replacement.qualified(v2.binding) is v2
    assert prior.dependency_digest((pinned.binding,)) != replacement.dependency_digest((pinned.binding,))
    newer_pending = ComponentQualifications((pinned, replace(pinned, version=2)), trusted_reviews=(review,))
    assert newer_pending.qualified(pinned.binding) is None

    other = replace(v2, lineage="another-lineage", version=1)
    unrelated = ComponentQualifications((other, pinned), trusted_reviews=(review,))
    unknown = ComponentBinding("unknown-order", "unknown:symbol", "unknown:land")
    assert prior.dependency_digest((pinned.binding, unknown)) == unrelated.dependency_digest((unknown, pinned.binding, unknown))
    with pytest.raises(ValueError, match="multiple lineages"):
        ComponentQualifications((pinned, replace(pinned, lineage="duplicate")))
    with pytest.raises(ValueError, match="Duplicate"):
        ComponentQualifications((pinned, replace(pinned, package="same version different package")))
    with pytest.raises(ValueError, match="absent version"):
        ComponentQualifications((pinned,), trusted_reviews=(_review(v2),))


def test_published_facts_cannot_mutate_after_review(pinned):
    raw = {"pins": {"ground": "7"}, "ground_pins": ["7", "9"]}
    section = FactSection(raw, pinned.device_facts.citations)
    proposal = replace(pinned, device_facts=section)
    approval = _review(proposal)
    raw["pins"]["ground"] = "8"
    raw["ground_pins"].clear()
    ledger = ComponentQualifications((proposal,), trusted_reviews=(approval,))
    admitted = ledger.qualified(proposal.binding)
    assert admitted.device_facts.facts == {"pins": {"ground": "7"}, "ground_pins": ("7", "9")}
    with pytest.raises(TypeError):
        admitted.device_facts.facts["pins"]["ground"] = "8"
    with pytest.raises(ValueError, match="finite JSON"):
        replace(section, facts={"voltage": float("nan")})
    with pytest.raises(ValueError, match="absent document"):
        replace(proposal, device_facts=replace(section, citations=(Citation("missing", "§5"),)))


def _candidates(registrations, vin, vout, **kwargs):
    return converter_electrical_candidates(
        registrations, input_bounds_v=(vin, vin), output_v=vout, bound_ports=_PORTS, **kwargs,
    )


def _emitted_converter(recipe_id):
    expansion = expand_recipe(RecipeSelection(
        recipe=recipe_id, instance="buck", sheets={"power": "POWER"},
        port_bindings={"input": "VIN", "gnd": "GND", "output": "VOUT"},
    ))
    parts = {row.recipe_role: row for row in expansion.parts}
    nets = {(p.ref, p.pin): net.net_name for net in expansion.connections for p in net.endpoints}
    return parts, nets


def test_real_shared_device_does_not_collapse_the_distinct_circuit_contracts():
    proposal = _published()
    raw_binding = _binding(proposal)
    registrations = tuple(published_recipes())
    scoped_digests, feedback_orders = set(), set()
    for vin, vout, recipe_id in _CASES:
        assert recipe_id in {row.recipe for row in _candidates(registrations, vin, vout)}
        parts, nets = _emitted_converter(recipe_id)
        part = parts["converter"]
        assert (part.mpn.casefold(), part.symbol, part.footprint) == raw_binding
        assert {nets[part.ref, pin] for pin in proposal.physical_obligations.facts["ground_contacts"]} == {"GND"}
        assert nets[part.ref, "2"] == "VIN"
        assert nets[parts["bootstrap_cap"].ref, "1"] == nets[part.ref, "1"]
        assert nets[parts["bootstrap_cap"].ref, "2"] == nets[part.ref, "8"]
        assert nets[parts["feedback_top"].ref, "1"] == "VOUT"
        assert nets[parts["feedback_top"].ref, "2"] == nets[part.ref, "5"]
        feedback_orders.add(parts["feedback_top"].mpn)
        scoped_digests.add(component_qualification_digest(((part.mpn, part.symbol, part.footprint),)))
    assert len(feedback_orders) == 2
    assert scoped_digests == {component_qualification_digest((raw_binding,))}

    # A fixed support circuit with no order-code selector can still prove its active device.
    for vin, vout, recipe_id in _CASES:
        assert recipe_id in {row.recipe for row in _candidates(registrations, vin, vout, mandated_part=raw_binding[0])}
    assert not _candidates(registrations, 18, 12, mandated_part="FXL0630-150-M")
    assert not _candidates(registrations, 12, 12, mandated_part=raw_binding[0])


def test_device_review_cannot_replace_local_circuit_registrations(monkeypatch, pinned):
    ledger = ComponentQualifications((pinned,), trusted_reviews=(_review(pinned),))
    monkeypatch.setattr(qualification, "COMPONENT_QUALIFICATIONS", ledger)
    assert qualified_component(*_binding(pinned)) is pinned
    registrations = tuple(published_recipes())
    def uses_exact_binding(definition):
        return any(
            p.mpn and (p.mpn.casefold(), p.symbol, p.footprint) == _binding(pinned)
            for p in definition.parts
        )

    without_local_circuits = tuple(r for r in registrations if not uses_exact_binding(r.definition))
    for vin, vout, recipe_id in _CASES:
        assert any(row.recipe == recipe_id and uses_exact_binding(row)
                   for row in _candidates(registrations, vin, vout))
        assert not any(uses_exact_binding(row) for row in _candidates(without_local_circuits, vin, vout))
