"""Audit engineering fact publication, not build success or electrical qualification.

From the checkout root: ``python -B -m kicraft.eval.engineering_inventory``.
The CLI uses the electrical evaluation network guard; it needs neither supplier
snapshots nor a project workspace.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


_EVIDENCE = "docs/plans/phase-g-2026-12-18/inventory.json"
_PHASE_A_PANEL = "docs/plans/phase-a-2026-12-18/panel.json"
_COMMAND = "KICRAFT_LLM_MODE=offline KICRAFT_LCSC_RETAIL=0 python -B -m kicraft.eval.engineering_inventory"
_PROJECTED_FIELDS = (
    "orders", "external_protocols", "supplies", "returns", "voltage_ranges",
    "reservations", "rated_output_current_a", "pass_through", "full_input_reservation_ports",
    "power_transfer", "support_network", "part_evidence", "capacity", "port_pins", "sources",
)


def _coverage(records):
    return {
        "records": len(records),
        "nonempty_projection_counts": {
            field: sum(bool(getattr(row, field)) for row in records) for field in _PROJECTED_FIELDS
        },
    }


def _supply_coverage(records):
    ports = reserved = complete = 0
    for row in records:
        if row.supplies:
            ports += len(row.supplies)
            count = sum(port in row.reservations for port in row.supplies)
            reserved += count
            complete += count == len(row.supplies)
    return {
        "projected_supply_ports": ports,
        "with_planning_reservation_a": reserved,
        "without_planning_reservation_a": ports - reserved,
        "records_with_all_projected_supplies_reserved": complete,
    }


def _history():
    data = (Path(__file__).resolve().parents[2] / _PHASE_A_PANEL).read_bytes()
    wanted = {"E1", "G8", "P1", "P3", "P6", "P7"}
    return {
        "artifact": _PHASE_A_PANEL,
        "sha256": sha256(data).hexdigest(),
        "scope": "Archived Phase A only; construction before sourcing, not rerun or counted as registry coverage.",
        "cases": {
            row["id"]: {**{key: row[key] for key in ("basis", "observed", "reason")},
                         "graph_sha256": row.get("graph_sha256")}
            for row in json.loads(data)["cases"] if row["id"] in wanted
        },
    }


def _witnesses(recipes, lowerers, converters):
    def recipe(key, *roles):
        row = recipes[key]
        definition = row.definition
        document = definition.source_documents[0]
        return row, {
            "recipe": key,
            "orders": row.orders,
            "selectable": row.selectable,
            "maturity": definition.maturity,
            "source_document": {"url": document.url, "revision": document.revision},
            "component_groups": {part.role: part.quantity for part in definition.parts if part.role in roles},
        }

    def lowerer(key):
        row = lowerers[key]
        build = row.definition.build
        return row, {
            "lowerer": key,
            "implementation": f"{build.__module__}:{build.__name__}",
            "exact_orders": row.orders,
            "required_ports": row.required,
            "parameter_choices": row.parameter_choices,
            "supply_ports": row.definition.supply_port_keys,
            "reference_ports": row.definition.reference_port_keys,
            "projected_port_reservations_a": row.reservations,
        }

    buck, regulated = recipe("ap63203-3v3@2", "converter", "inductor", "bootstrap_cap", "output_cap")
    buck_device, = buck.part_evidence
    regulated.update(
        screened_circuit=converters[buck.key],
        device_transfer=buck_device.power_transfer,
        missing="VIN-to-SW is not the circuit's input-to-output contract; no recipe input reservation or per-path efficiency/thermal envelope is published here.",
    )
    entry, pass_through = recipe("tps22918-usb-bench-entry@1", "entry_switch", "slew_cap")
    entry_device, = entry.part_evidence
    pass_through.update(
        recipe_pass_through=entry.pass_through, input_range_v=entry.voltage_ranges["input"],
        output_ceiling_a=entry.rated_output_current_a, input_reservation_a=entry.reservations["input"],
        device_transfer=entry_device.power_transfer,
        missing="The recipe declares pass-through; the bound device record has contacts but no power_transfer fact. One cannot be substituted for the other.",
    )
    dual, bipolar = lowerer("resine-isolated-dual-rail@1")
    dual_device, = dual.part_evidence
    bipolar.update(
        port_directions=dual.directions, projected_return_ports=dual.returns,
        device_transfer=dual_device.power_transfer,
        missing="Device paths and a fixed balanced-load profile do not describe a reusable allocation for independent signed loads. Input and output returns are distinct in the lowerer contract.",
    )
    bridge, multi_supply = recipe("ch340c-usb-uart@2", "bridge", "attach_switch", "vbus_clamp_bypass")
    multi_supply.update(input_ranges_v=bridge.voltage_ranges, reservations_a=bridge.reservations)
    bench, full_input = recipe("tps62162-usb-bench-buck@2", "converter", "input_cap", "output_cap")
    full_input.update(reservations_a=bench.reservations, full_input_floor_ports=bench.full_input_reservation_ports)
    _, distribution = lowerer("usb-a-power-only-distribution@1")
    distribution["missing"] = "The finite load_per_port_a parameter belongs to this construction; it is not a generic per-port reservation or transfer declaration."
    _, isolated_bus = lowerer("isolated-half-duplex-rs485@1")
    isolated_bus["artifact_evidence"] = "The builder emits host/field/transceiver local bypass constraints; these are not advertised as reusable pin resources by the lowerer registration."
    sensor, local_support = recipe("bme280-i2c@1", "core_bypass", "io_bypass", "sda_pullup", "scl_pullup")
    sensor_device, = sensor.part_evidence
    local_support.update(
        part_support_network=sensor_device.support_network,
        circuit_required_ports=sensor.required,
        circuit_reservations_a=sensor.reservations,
        other_constructor=lowerers["bme280-i2c-target@1"].key,
        missing="The part's address strap fact does not specify the circuit's two bypasses or its pull-ups. The recipe and lowerer are distinct constructor contracts, not interchangeable sensor support.",
    )
    mcu, pin_mux = recipe("esp32-s3-mini-1-minimal@2", "en_capacitor", "en_pullup", "boot_pullup", "reset_button")
    mcu_device, = mcu.part_evidence
    pin_mux.update(
        gpio_and_adc_capacity={kind: mcu.capacity[kind] for kind in ("gpio", "adc")},
        reset_bias_counts=Counter(pin.reset_bias for pin in mcu.definition.allocatable_pins),
        symbol=mcu_device.symbol, footprint=mcu_device.footprint,
        physical_rules={rule.kind: rule.parameters for rule in mcu.definition.placement_constraints
                        if rule.kind in {"antenna_keepout", "usb_differential_pair"}},
        missing="Counts share pads and are not additive; the keepout and pair rules are constraints, not placed or routed results.",
    )
    carrier, edge_resources = recipe("rp2040-castellated@1", "cast_left", "cast_right")
    edge_resources.update(edge_declarations=[edge.model_dump() for edge in carrier.definition.edges])
    return {
        "power_transfer": {"regulated": regulated, "series": pass_through, "bipolar": bipolar},
        "per_port_loads": {"two_input_ports": multi_supply, "full_input_floor": full_input,
                           "fixed_output_load_profile": distribution},
        "local_support": {"sensor": local_support, "isolated_bus": isolated_bus},
        "pin_and_physical_resources": {"pin_mux_and_routing_constraints": pin_mux, "edge_resources": edge_resources},
    }


def inventory() -> dict:
    """Project the current checked-in registries plus explicitly labeled Phase A evidence."""
    from kicraft.design.capability_index import capabilities
    from kicraft.design.lowering import registered_lowerers
    from kicraft.design.recipes.registry import published_recipes, registered_recipes
    from kicraft.design.recipes.resolver import converter_recipe_facts

    recipes, lowerers = {}, {}
    part_rows = []
    for row in capabilities():
        if row.kind == "recipe":
            recipes[row.key] = row
        elif row.kind == "lowerer":
            lowerers[row.key] = row
        else:
            part_rows.append(row)

    active = {row.definition.recipe for row in registered_recipes()}
    published = {row.definition.recipe for row in published_recipes()}
    registered = registered_lowerers()
    active_recipes = [recipes[key] for key in sorted(active)]
    active_defs = [row.definition for row in active_recipes]
    converters = {row.key: facts for row in active_recipes if row.definition.maturity == "production"
                  if (facts := converter_recipe_facts(row.definition)) is not None}
    return {
        "schema": "phase-g.engineering-inventory.v1",
        "reproduce": f"{_COMMAND} > {_EVIDENCE}",
        "sources": {
            "projection": "kicraft/design/capability_index.py:capabilities",
            "recipes": "kicraft/design/recipes/registry.py:registered_recipes,published_recipes",
            "lowerers": "kicraft/design/lowering.py:registered_lowerers",
            "parts": "kicraft/design/part_identity.py:reviewed_inventory",
            "screening": "kicraft/design/recipes/resolver.py:converter_recipe_facts",
        },
        "limits": [
            "Nonempty fields measure publication, not applicability, completeness, eligibility for a particular design or successful construction.",
            "Zero counts, empty structures and absent fields are not safety claims, failed hardware tests, zero loads, or evidence of physical impossibility.",
            "No new construction, pin-allocation trials, netlist or symbol-pin validation, sourcing, native builds, or hardware tests were run.",
            "Recipe and lowerer IDs are independently versioned; an overlapping ID is not an additional independent construction. Multiple library pairs can represent one exact device.",
            "Supply-port counts use the capability index's explicit and name-derived supply classification; they do not enumerate every physical input or output.",
        ],
        "registry": {
            "recipe_versions": len(recipes),
            "selectable_recipe_versions": len(active),
            "selectable_recipes_by_maturity": Counter(row.maturity for row in active_defs),
            "published_recipe_versions": len(published),
            "pinned_only_recipe_ids": sorted(recipes.keys() - active),
            "registered_lowerer_versions": len(registered),
            "registered_lowerer_family_bindings": sum(len(row.families) for row in registered),
            "recipe_lowerer_exact_id_overlap": len(recipes.keys() & lowerers.keys()),
            "part_records": len(part_rows),
            "part_identities": len({row.key for row in part_rows}),
            "portable_part_records": sum(row.selectable for row in part_rows),
            "identity_only_part_records": sum(not row.selectable for row in part_rows),
        },
        "coverage": {
            "reviewed_device_records": _coverage(part_rows),
            "selectable_recipe_versions": _coverage(active_recipes),
            "registered_lowerer_versions": _coverage(lowerers.values()),
            "selectable_recipe_supply_ports": _supply_coverage(active_recipes),
            "registered_lowerer_supply_ports": _supply_coverage(lowerers.values()),
            "recipe_physical_fields_on_selectable_versions": {
                "allocatable_pin_records": sum(bool(row.allocatable_pins) for row in active_defs),
                "fixed_port_pin_maps": sum(bool(row.fixed_port_pins) for row in active_defs),
                "placement_constraints": sum(bool(row.placement_constraints) for row in active_defs),
                "edge_declarations": sum(bool(row.edges) for row in active_defs),
            },
            "selectable_production_converter_screening_records": {
                "matching_screening_shape": len(converters),
                "with_input_range_output_choice_rating_and_topology": sum(
                    all(facts.values()) for facts in converters.values()
                ),
                "with_transfer_fact_on_a_bound_reviewed_device": sum(
                    any(part.power_transfer for part in recipes[key].part_evidence) for key in converters
                ),
            },
        },
        "versioned_witnesses": _witnesses(recipes, lowerers, converters),
        "historical_construction_controls": _history(),
    }


def _encode_metadata(value):
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    raise TypeError(f"Unexpected engineering metadata: {type(value).__name__}")


def main() -> None:
    from .electrical_offline import isolate

    isolate()
    # reviewed_inventory also reads a per-machine research cache. Only the
    # versioned library is reproducible on an independent checkout.
    with TemporaryDirectory() as root:
        os.environ["KICRAFT_RESEARCHED_RECORDS"] = str(Path(root) / "records.json")
        print(json.dumps(inventory(), default=_encode_metadata, indent=1, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
