"""Offline qualification of the passive pilot and adjacent library boundaries.

Run in a clean home. Catalog is opened by jlcparts in read-only mode. Retail
uses only unexpired records; unlike the normal online client it never refreshes.
A successful §9.26 commit alone is not a positive inventory receipt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .electrical_baseline import digest
from .electrical_offline import isolate
from kicraft.parts_library.inventory import AS_OF_ENV, observation_time
from kicraft.parts_library.lcsc_retail import frozen_observations

# Independent manufacturer/order and terminal expectations, not design inputs.
# Sources: Bourns 3296 wiring diagram, KEMET C0805C103J5GACTU specification,
# Kinghelm C2837587 drawing. No revision-controlled drawings are bundled.
EXPECTED = {
    "bnc": (
        "Kinghelm",
        "KH-BNC50-3511",
        "C2837587",
        "bnc-pcb-jack",
        "ANT-TH_KH-BNC50-3511",
        ("SIGNAL", "GND", "GND", "GND"),
    ),
    "trim_pot": (
        "BOURNS",
        "3296W-1-103LF",
        "C34846",
        "trim-pot-3296w-10k",
        "RES-ADJ-TH_3296W",
        ("IN", "OUT", "OUT"),
    ),
    "capacitor": (
        "KEMET",
        "C0805C103J5GACTU",
        "C2167597",
        "c0805c103j5gactu",
        "C_0805_2012Metric",
        ("OUT", "GND"),
    ),
}


# Exact manufacturer documents retrieved 2026-12-14. The manufacturer name on
# the Kinghelm drawing and its Shenzhen corporate name are tied to C2837587.
DRAWINGS = {
    "C2837587": (
        "Kinghelm KH-801-0038 B 2020-05-05",
        "b414b9bad0eb9abd18fef274311b805b80e8f0728c8ffffea2a88677030164c4",
    ),
    "C34846": (
        "Bourns 3296 REV 02/26",
        "8492a5d67ee2785d4716ec3131b8fa6f9aaef9fa9e9eff65999b1d1a50d9baef",
    ),
    "C2167597": (
        "KEMET C0805C103J5GACTU 2026-12-14",
        "4b7f07fa6aa3c3bf80b8e290c03c57c9ac766b9351c187631c5bb9d56f185640",
    ),
    "C76626": (
        "TDK C2012 commercial C0G 20150309",
        "22def52a5f8bb4f795d7017cd452cea9414faa4cc1256f48970a8926f92c516e",
    ),
}


def _expected(group):
    if group.role == "capacitor" and group.mpn == "C2012C0G1H103JT000N":
        return "TDK", group.mpn, "C76626", "kicad-standard", "C_0805_2012Metric", ("OUT", "GND")
    return EXPECTED[group.role]


def pilot_requests():
    from kicraft.design.models import CircuitRequirement

    return (
        CircuitRequirement(
            id="jack",
            sheet="MAIN",
            role="connector",
            family="bnc-connector",
            ports={"signal": "SIGNAL", "gnd": "GND"},
        ),
        CircuitRequirement(
            id="filter",
            sheet="MAIN",
            role="analog_block",
            family="adjustable-rc-lowpass",
            parameters={"capacitance_f": 1e-8, "capacitor_exact_part": "C0805C103J5GACTU"},
            ports={"input": "IN", "output": "OUT", "gnd": "GND"},
        ),
    )


def verify_expansion(artifact, roles):
    if sorted(g.role for g in artifact.groups) != sorted(roles) or artifact.no_connects:
        raise ValueError("incorrect component set or no-connects")
    expected = []
    for group in artifact.groups:
        _, mpn, _, bundle, footprint, nets = _expected(group)
        stock = bundle == "kicad-standard"
        if (group.quantity, group.mpn, group.symbol, group.footprint, group.accessories) != (
            1,
            mpn,
            "Device:C" if stock else f"{bundle}:{mpn}",
            f"Capacitor_SMD:{footprint}" if stock else f"{bundle}:{footprint}",
            (),
        ):
            raise ValueError(f"{group.role}: exact identity or multiplicity mismatch")
        expected.extend((group.role, 0, str(i), net) for i, net in enumerate(nets, 1))
    if sorted((p.role, p.index, p.pin, p.net) for p in artifact.pins) != sorted(expected):
        raise ValueError("contact or connection mismatch")
    if "capacitor" in roles:
        (calc,) = artifact.calculations
        if (
            calc.output != "minimum_cutoff_frequency"
            or not calc.chosen_value.endswith("Hz")
            or not math.isclose(
                float(calc.chosen_value[:-2]), 1 / (2 * math.pi * 10000 * 1e-8), rel_tol=1e-5
            )
        ):
            raise ValueError("unloaded nominal cutoff mismatch")


def stock_status(entry, age_s, max_age_s, floor):
    if entry is None or entry.get("stock") is None:
        return "missing"
    if age_s is None or age_s < 0 or age_s >= max_age_s:
        return "stale"
    return "insufficient" if entry["stock"] < floor else "available"


def receipt_key(*, implementation, assets, rules, stock, fabrication):
    return digest([implementation, assets, rules, stock, fabrication])


def assess(artifact, roles, root, retail):
    from kicraft.design import cli_app as cli, sourcing_policy, lowering
    from kicraft.design.models import BOM, BomPart
    from kicraft.parts_library import jlcparts, lcsc_retail, loader

    verify_expansion(artifact, roles)
    assets = {}
    purchases = []
    parts = []
    defects = []
    now = observation_time()
    stamp = jlcparts.db_path().stat().st_mtime if jlcparts.available() else None
    for group in artifact.groups:
        brand, mpn, code, bundle, footprint, nets = _expected(group)
        assets[code] = DRAWINGS[code]
        loaded = loader.find_part(bundle, root)
        if bundle == "kicad-standard":
            from kicraft.design.synthesis.parts_lookup import (
                resolve_footprint_library_path,
                resolve_symbol_library_path,
            )

            for f in (
                resolve_symbol_library_path("Device", project_root=root),
                resolve_footprint_library_path("Capacitor_SMD", project_root=root)
                / f"{footprint}.kicad_mod",
            ):
                assets[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
        elif loaded is None:
            defects.append(f"{bundle}: missing library bundle")
        else:
            path = loaded.dir
            for f in [
                path / "manifest.json",
                path / f"{bundle}.kicad_sym",
                path / f"{bundle}.pretty" / f"{footprint}.kicad_mod",
            ]:
                assets[str(f.relative_to(path.parent))] = (
                    hashlib.sha256(f.read_bytes()).hexdigest() if f.is_file() else None
                )
            manifest = json.loads((path / "manifest.json").read_text())
            if (
                manifest["mpn"],
                manifest["sourcing"]["lcsc"],
                manifest["symbol_name"],
                manifest["footprint_name"],
            ) != (mpn, code, mpn, footprint):
                defects.append(f"{bundle}: manifest identity mismatch")
        expected_pins = {str(i + 1) for i in range(len(nets))}
        pads = cli._footprint_pad_numbers(group.footprint, root)
        if pads != expected_pins:
            defects.append(f"{mpn}: pad set differs from reviewed contacts")
        parts.append(
            BomPart(
                ref=group.reference_prefix + "1",
                sheet="MAIN",
                mpn=group.mpn,
                value=group.value,
                symbol=group.symbol,
                footprint=group.footprint,
                lcsc=code,
                accessories=group.accessories,
            )
        )
        hit = jlcparts.lookup(code)
        row = retail.get(code)
        assembly = stock_status(
            hit,
            now - stamp if stamp else None,
            cli._DUMP_AGE_WARN_DAYS * 86400,
            cli._bom_stock_floor(),
        )
        storefront = stock_status(
            row,
            now - row["ts"] if row and row.get("ts") else None,
            lcsc_retail._TTL_S,
            max(int((row or {}).get("min_buy") or 1), lcsc_retail.retail_floor()),
        )
        catalog_brand = "Shenzhen Kinghelm Elec" if code == "C2837587" else brand
        if hit and (
            hit["model"] != mpn or (hit["brand"] or "").casefold() != catalog_brand.casefold()
        ):
            assembly = "identity_mismatch"
        if storefront == "available" and (
            row.get("schema_version") != 1
            or row.get("product_code") != code
            or row.get("product_model") != mpn
            or (row.get("manufacturer") or "").casefold() != brand.casefold()
        ):
            storefront = "identity_unverified"
        purchases.append(
            dict(
                manufacturer=brand,
                mpn=mpn,
                order=code,
                assembly=assembly,
                retail=storefront,
                catalog_timestamp=stamp,
                assembly_row=hit,
                retail_row=row,
            )
        )
    bom = BOM(parts=parts)
    for check in (
        cli._unresolved_symbols,
        cli._unresolved_footprints,
        cli._symbol_footprint_pin_mismatches,
    ):
        defects.extend(check(bom, root))
    for part in parts:
        if not defects:
            pins = {
                str(p["number"]) for p in cli.lookup_pins(part.symbol, project_root=root)["pins"]
            }
            if pins != cli._footprint_pad_numbers(part.footprint, root):
                defects.append(f"{part.mpn}: incomplete symbol contacts")
    receipts = []
    with frozen_observations(retail):
        errors, warnings = cli._resolve_bom_mpn_sourcing(bom, root, receipts)
    errors.extend(sourcing_policy.validate_bom_accessories(bom, None)[0])
    if any(
        (p.mpn, p.lcsc) != (q["mpn"], q["order"]) for p, q in zip(bom.parts, purchases, strict=True)
    ):
        errors.append("sourcing changed the reviewed identity")
    production = (
        not errors and len(receipts) == len(parts) and all(r["verdict"] == "pass" for r in receipts)
    )
    orderable = production and all(r["assembly"] == r["retail"] == "available" for r in purchases)
    rules = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in map(
            Path,
            (
                __file__,
                cli.__file__,
                sourcing_policy.__file__,
                lcsc_retail.__file__,
                jlcparts.__file__,
            ),
        )
    }
    key = receipt_key(
        implementation=[
            hashlib.sha256(Path(lowering.__file__).read_bytes()).hexdigest(),
            artifact.model_dump(mode="json"),
        ],
        assets=assets,
        rules=rules,
        stock=[purchases, receipts, cli._bom_stock_floor(), lcsc_retail.retail_floor()],
        fabrication=None,
    )
    from kicraft.design import part_identity

    approved = json.loads(Path(part_identity.__file__).with_name("filter_assets.json").read_text())
    for asset, value in assets.items():
        if approved.get(asset) != (list(value) if isinstance(value, tuple) else value):
            defects.append(f"{asset}: qualification changed")
    return dict(
        capability=artifact.lowerer_id,
        receipt=key,
        assets=assets,
        expansion="verified",
        electrical="failed" if defects else "verified",
        defects=defects,
        procurement="verified" if orderable else "not_qualified",
        orders=purchases,
        gate_9_26=dict(errors=errors, warnings=warnings, receipts=receipts),
        physical="no_profile_bound_reference_build",
        eligible=not defects and orderable,
    )


def verify_ladder(artifact, bits):
    """Walk from the MSB to the terminated LSB without relying on private net names."""
    groups = [(g.role, g.value, g.quantity) for g in artifact.groups]
    if sorted(groups) != [("branch", "20k", bits + 1), ("series", "10k", bits - 1)]:
        raise ValueError("incorrect ladder ratio or multiplicity")
    pins = {(p.role, p.index, p.pin): p.net for p in artifact.pins}
    if len(pins) != 4 * bits or len(pins) != len(artifact.pins) or artifact.no_connects:
        raise ValueError("missing or duplicated ladder contact")
    node = "OUT"
    visited = {"GND", *(f"D{i}" for i in range(bits))}
    for i in range(bits):
        if (
            node in visited
            or pins.get(("branch", i, "1")) != f"D{bits - 1 - i}"
            or pins.get(("branch", i, "2")) != node
        ):
            raise ValueError("shorted node or incorrect bit significance")
        visited.add(node)
        role = "series" if i < bits - 1 else "branch"
        index = i if role == "series" else bits
        if pins.get((role, index, "1")) != node:
            raise ValueError("disconnected ladder")
        node = pins[role, index, "2"]
    if node != "GND":
        raise ValueError("unterminated ladder")


def interface_evidence(root, retail):
    from kicraft.design import cli_app as cli, sourcing_policy
    from kicraft.design.models import BOM, RecipeSelection
    from kicraft.design.part_identity import reviewed_part
    from kicraft.design.recipes import expand_recipe, get_recipe

    definition = get_recipe("mcp6001-follower@2")
    expansion = expand_recipe(
        RecipeSelection(
            recipe=definition.recipe,
            instance="buffer",
            sheets={"power": "MAIN"},
            port_bindings={"vdd": "VDD", "gnd": "GND", "input": "IN", "output": "OUT"},
        )
    )
    roles = {p.ref: p.recipe_role for p in expansion.parts}
    wiring = sorted(
        (roles[p.ref], p.pin, net.net_name) for net in expansion.connections for p in net.endpoints
    )
    expected = sorted(
        [("amplifier", str(i), net) for i, net in enumerate(("OUT", "GND", "IN", "OUT", "VDD"), 1)]
        + [("decoupling", "1", "VDD"), ("decoupling", "2", "GND")]
    )
    if (
        wiring != expected
        or expansion.no_connect_pins
        or sorted(p.mpn for p in expansion.parts) != ["CL10B104KO8NNNC", "MCP6001T-I/OT"]
    ):
        raise ValueError("follower feedback, bypass or part identity changed")
    ports = {p.name: p for p in definition.ports}
    if ports["vdd"].supply_voltage_range_v != (1.8, 6.0):
        raise ValueError("follower supply envelope changed")
    bom = BOM(parts=expansion.parts)
    defects = [
        issue
        for check in (
            cli._unresolved_symbols,
            cli._unresolved_footprints,
            cli._symbol_footprint_pin_mismatches,
        )
        for issue in check(bom, root)
    ]
    receipts = []
    with frozen_observations(retail):
        errors, warnings = cli._resolve_bom_mpn_sourcing(bom, root, receipts)
    errors.extend(sourcing_policy.validate_bom_accessories(bom, None)[0])
    converter = reviewed_part("MAX31855KASA+")
    expected_pins = dict(
        ground="1",
        t_minus="2",
        t_plus="3",
        vcc="4",
        sck="5",
        chip_select="6",
        so="7",
        no_connect="8",
    )
    if converter.port_pins != expected_pins:
        raise ValueError("thermocouple contact map changed")
    symbol = cli.lookup_pins(converter.symbol, project_root=root)
    names = {p["number"]: p["name"] for p in symbol["pins"]}
    target = dict(
        zip("12345678", ("GND", "T-", "T+", "V_{CC}", "SCK", "~{CS}", "SO", "NC"), strict=True)
    )
    return {
        definition.recipe: dict(
            expansion="feedback_and_bypass_verified",
            defects=defects,
            gate_9_26=dict(errors=errors, warnings=warnings, receipts=receipts),
            source_documents=[s.model_dump() for s in definition.source_documents],
            reason="standalone feedback proof does not qualify a loaded circuit",
        ),
        converter.identity: dict(
            symbol_contacts=names,
            symbol_matches=names == target,
            pad_map_matches=cli._footprint_pad_numbers(converter.footprint, root) == set(target),
            order=converter.lcsc,
        ),
    }


def envelope():
    from kicraft.design.lowering import lower_requirement
    from kicraft.design.models import CircuitRequirement
    from kicraft.design.part_identity import reviewed_part

    jack, rc = pilot_requests()
    results = {}
    for label, req in [
        ("wrong_jack", jack.model_copy(update={"exact_part": "KH-BNC50-3510"})),
        (
            "wrong_dielectric_order",
            rc.model_copy(
                update={"parameters": dict(rc.parameters, capacitor_exact_part="C0805C103K5GACTU")}
            ),
        ),
        (
            "wrong_capacitance",
            rc.model_copy(update={"parameters": dict(rc.parameters, capacitance_f=11e-9)}),
        ),
        ("missing_return", rc.model_copy(update={"ports": {"input": "IN", "output": "OUT"}})),
    ]:
        try:
            lower_requirement(req)
        except ValueError as exc:
            results[label] = str(exc)
        else:
            raise ValueError(f"lowerer accepted {label}")
    for bits in (1, 2, 8, 32, 33):
        request = CircuitRequirement(
            id="ladder",
            sheet="MAIN",
            role="analog_block",
            family="r2r-ladder",
            parameters={"bits": bits, "r": 10000},
            ports={"digital_inputs": f"D0-D{bits - 1}", "analog_output": "OUT"},
        )
        try:
            artifact = lower_requirement(request)
        except ValueError as exc:
            if bits not in (1, 33):
                raise
            results[f"bits_{bits}"] = str(exc)
        else:
            if (
                bits in (1, 33)
                or [g.quantity for g in artifact.groups] != [bits - 1, bits + 1]
                or len(artifact.pins) != 4 * bits
            ):
                raise ValueError("ladder envelope or multiplicity mismatch")
            verify_ladder(artifact, bits)
            results[f"bits_{bits}"] = "expanded_generic_resistors_without_order_identity"
    converter = reviewed_part("MAX31855KASA+")
    limits = converter.operating_limits
    results["thermocouple"] = {
        str(v): limits["supply_min_v"] <= v <= limits["supply_max_v"]
        for v in (2.9, 3, 3.3, 3.6, 3.7)
    }
    return results


def breakout_envelope(root, retail):
    """Only qualify the combined passive breakout and the specific header size exercised."""
    from kicraft.design.models import IntentSlot, BOM
    from kicraft.server.reviewed_filter import assess_reviewed
    from kicraft.server.electrical_session import assets
    from .electrical_pilot import verify_breakout

    source = IntentSlot(
        goal="Direct contact fanout",
        obligations=[
            dict(
                kind="physical", original_obligation_id="jack", component_class="usb-c-receptacle"
            ),
            dict(kind="physical", original_obligation_id="carrier", component_class="pin-header"),
            dict(
                kind="quantitative",
                original_obligation_id="spacing",
                quantity="header pitch",
                relation="equal",
                value=2.54,
                unit="mm",
            ),
        ],
    )
    with frozen_observations(retail):
        result = assess_reviewed(source, root)
    if result.errors:
        return dict(eligible=False, reason="; ".join(result.errors))
    bom = BOM.model_validate_json(result.graph)
    verify_breakout(bom)
    return dict(
        eligible=True,
        reason=None,
        scope="passive direct breakout; 4 x 1x04 at 2.54 mm; floating shell",
        assets=assets(root, bom),
        stock=json.loads(result.stock),
        purchases=json.loads(result.receipts),
        physical="unverified",
        contacts=40,
        distinct_groups=16,
    )


def active_envelopes(root, retail):
    """Qualify only the exact compositions exercised, not arbitrary parameter ranges."""
    from kicraft.design.models import BOM, IntentSlot
    from kicraft.server.electrical_session import assets, graph_digest
    from kicraft.server.composition import resolve_composition
    from kicraft.server.reviewed_filter import assess_reviewed
    from .electrical_baseline import inventory

    results = []
    with frozen_observations(retail):
        for frozen, brief, req, _, shape in inventory():
            source = IntentSlot(
                goal=brief,
                form_factor={"shape": shape} if shape else None,
                **{key: req[key] for key in ("constraints", "obligations", "named_parts")},
            )
            row = dict(
                fixture=frozen["fixture_sha256"],
                eligible=False,
                physical="unverified",
                approval="not_observed",
            )
            try:
                selection = resolve_composition(source)
                if not selection.complete or not selection.contracts:
                    continue
                row["profiles"] = [contract.PROFILE for contract in selection.contracts]
                result = assess_reviewed(source, root)
                if result.errors:
                    raise ValueError("; ".join(result.errors))
                bom = BOM.model_validate_json(result.graph)
                proof = assets(root, bom)
            except ValueError as exc:
                row["errors"] = [str(exc).replace(str(root), "<project>")]
                results.append(row)
                continue
            results.append(row)
            row.update(
                eligible=True,
                versions=sorted(
                    {p.resolution_id for p in bom.parts if p.resolution_id}
                    | {m.recipe for m in bom.recipe_ownership}
                ),
                graph=graph_digest(bom.model_dump()),
                stock=json.loads(result.stock),
                assets=proof,
                purchases=json.loads(result.receipts),
            )
    return results


def matrix(root, retail):
    from kicraft.design.recipes import registered_recipes
    from kicraft.design.lowering import registered_lowerers, lower_requirement
    from kicraft.design.part_identity import reviewed_inventory

    rows = []
    for recipe in registered_recipes():
        d = recipe.definition
        rows.append(
            dict(
                kind="recipe",
                id=d.recipe,
                family=d.family,
                maturity=d.maturity,
                eligible=False,
                reason="no independent envelope receipt",
            )
        )
    for lowerer in registered_lowerers():
        rows.append(
            dict(
                kind="lowerer",
                id=lowerer.lowerer_id,
                families=sorted(lowerer.families),
                eligible=False,
                reason="no independent envelope receipt",
            )
        )
    for part in reviewed_inventory():
        rows.append(
            dict(
                kind="identity",
                id=part.identity,
                family=part.family,
                order=part.lcsc,
                eligible=False,
                reason="identity only"
                if not part.is_portable_candidate
                else "library pair is not a qualified circuit",
            )
        )
    for request, roles in zip(pilot_requests(), [("bnc",), ("trim_pot", "capacitor")], strict=True):
        artifact = lower_requirement(request)
        row = next(r for r in rows if r["kind"] == "lowerer" and r["id"] == artifact.lowerer_id)
        variants = [assess(artifact, roles, root, retail)]
        if request.family == "adjustable-rc-lowpass":
            alternate = request.model_copy(
                update={
                    "parameters": dict(
                        request.parameters, capacitor_exact_part="C2012C0G1H103JT000N"
                    )
                }
            )
            variants.append(assess(lower_requirement(alternate), roles, root, retail))
        row["variants"] = variants
        row["eligible"] = any(v["eligible"] for v in variants)
        row["reason"] = (
            None
            if row["eligible"]
            else "no variant passed identity, connectivity and both inventories"
        )
    for row in rows:
        if row["id"] == "r2r-ladder@1":
            row["reason"] = (
                "generic ladder lacks exact orders; precision pair requires a qualified host and buffer"
            )
        if row["id"] == "max31855kasa+":
            row["reason"] = (
                "identity and supply range only; no complete reviewed SPI and support-network expansion"
            )
    breakout = breakout_envelope(root, retail)
    for row in rows:
        if row["id"] in {"usb-c-breakout@1", "pin-header@1"}:
            row.update(breakout)
    evidence = interface_evidence(root, retail)
    for row in rows:
        row.update(evidence.get(row["id"], {}))
    compositions = active_envelopes(root, retail)
    for composition in compositions:
        if not composition["eligible"]:
            continue
        for row in rows:
            if row["id"] in composition["versions"]:
                row.setdefault("qualified_graphs", []).append(composition["graph"])
                if not row["eligible"]:
                    row.update(eligible=True, reason=None, scope="listed composition graphs only")
    return dict(matrix=rows, envelope=envelope(), compositions=compositions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--retail", type=Path)
    parser.add_argument("--as-of", type=float, help="original Unix observation time of archived stock")
    args = parser.parse_args()
    isolate()
    if args.catalog:
        os.environ["KICRAFT_JLCPARTS_DB"] = str(args.catalog.resolve(strict=True))
    if args.as_of is not None:
        os.environ[AS_OF_ENV] = str(args.as_of)
    retail = json.loads(args.retail.read_text()) if args.retail else {}
    with TemporaryDirectory() as tmp:
        result = matrix(Path(tmp), retail)
    result["inventory_as_of"] = observation_time() if AS_OF_ENV in os.environ else None
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
    print(
        {
            k: sum(r["kind"] == k for r in result["matrix"])
            for k in ("recipe", "lowerer", "identity")
        }
    )


if __name__ == "__main__":
    main()
