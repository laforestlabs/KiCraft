"""Removable power enable for a bounded, non-backfed 5 V controller branch."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from kicraft.design.models import BOMAccessory

from .models import (
    RecipeComponentGroup as Group,
    RecipeDefinition,
    RecipeElectricalAssertion as Assertion,
    RecipeNoConnectSpec as NoConnect,
    RecipePinSpec as Pin,
    RecipePlacementConstraint as Placement,
    RecipePort as Port,
    RecipeSourceDocument as Source,
)

_INPUT_RANGE_V = (4.75, 5.25)
_MAX_LOAD_A = 0.30
_TI = "https://www.ti.com/lit/ds/symlink/tps2553.pdf"
_HEADER = "https://www.samtec.com/products/tsw-102-07-g-s"
_SHUNT = "https://www.lcsc.com/datasheet/C6680974.pdf"
_RESISTOR_SPEC = "https://yageogroup.com/component-documentation/download/specsheet/"
_CAP_SPECS = "https://jlcpcb.com/api/file/downloadByFileSystemAccessId/"


def _resistor(role: str, value: str, mpn: str) -> Group:
    return Group(role=role, reference_prefix="R", value=value, symbol="Device:R",
                 footprint="Resistor_SMD:R_0603_1608Metric", sheet_role="power",
                 mpn=mpn, datasheet=f"{_RESISTOR_SPEC}{mpn}")


CONTROLLER_BRANCH_ENABLE = RecipeDefinition(
    recipe="5v-controller-branch-enable@1",
    family="5v-controller-branch-enable",
    default_for_family=False,
    maturity="experimental",
    protected_aliases=("5v-controller-branch-enable",),
    required_sheet_roles=("power",),
    pass_through=True,
    # The bleeder may draw 5.4 mA; EN bias and switch bias use the other margin.
    supply_current_reservations_a={"input": 0.007},
    ports=(
        Port(name="input", direction="power", supply_voltage_range_v=_INPUT_RANGE_V),
        Port(name="output", direction="power"),
        Port(name="gnd", direction="power"),
    ),
    internal_nets=("enable", "ilim"),
    parts=(
        Group(role="switch", reference_prefix="U", value="TPS2553DBVR",
              symbol="tps2553dbvr:TPS2553DBVR", footprint="tps2553dbvr:SOT-23-6_DBV",
              sheet_role="power", mpn="TPS2553DBVR", datasheet=_TI),
        Group(role="enable_jumper", reference_prefix="JP", value="CONTROLLER ENABLE",
              symbol="Connector_Generic:Conn_01x02",
              footprint="Connector_PinHeader_2.54mm:PinHeader_1x02_P2.54mm_Vertical",
              sheet_role="power", mpn="TSW-102-07-G-S", datasheet=_HEADER,
              accessories=(BOMAccessory(mpn="SNT-100-BL-G", lcsc="C6680974", datasheet=_SHUNT),)),
        _resistor("enable_pulldown", "10k 1%", "RC0603FR-0710KL"),
        _resistor("limit_resistor", "49.9k 1%", "RC0603FR-0749K9L"),
        _resistor("output_bleed", "1k 1%", "RC0603FR-071KL"),
        Group(role="input_bypass", reference_prefix="C", value="2.2uF 25V X7R",
              symbol="Device:C", footprint="Capacitor_SMD:C_0603_1608Metric",
              sheet_role="power", mpn="GRM188Z71E225KE43D",
              datasheet=f"{_CAP_SPECS}8588932123391119360"),
        Group(role="output_bypass", reference_prefix="C", value="10uF 25V X7R",
              symbol="Device:C", footprint="Capacitor_SMD:C_1206_3216Metric",
              sheet_role="power", mpn="GRM31CR71E106KA12L",
              datasheet=f"{_CAP_SPECS}8588932779736240128"),
    ),
    pins=(
        *(Pin(role="switch", pin=pin, net=net) for pin, net in (
            ("1", "input"), ("2", "gnd"), ("3", "enable"), ("5", "ilim"), ("6", "output"),
        )),
        *(Pin(role=role, pin=pin, net=net) for role, first, second in (
            ("enable_jumper", "enable", "input"),
            ("enable_pulldown", "enable", "gnd"),
            ("limit_resistor", "ilim", "gnd"),
            ("output_bleed", "output", "gnd"),
            ("input_bypass", "input", "gnd"),
            ("output_bypass", "output", "gnd"),
        ) for pin, net in (("1", first), ("2", second))),
    ),
    no_connects=(NoConnect(role="switch", pin="4"),),  # unused open-drain fault indication
    placement_constraints=(
        Placement(kind="owned_pin_local", role="input_bypass", parameters={
            "anchor_role": "switch", "owner_pin": "1", "member_pin": "1",
            "max_mm": 3.0, "max_route_length_mm": 6.0, "min_route_width_mm": 0.25,
            "plane_owner_pin": "2", "plane_member_pin": "2", "plane_net": "gnd",
            "max_plane_via_mm": 3.0,
        }),
        Placement(kind="owned_bypass", role="output_bypass", parameters={
            "anchor_role": "switch", "power_net": "output", "ground_net": "gnd", "max_mm": 3.0,
        }),
    ),
    source_documents=(
        Source(url=_TI, title="Texas Instruments TPS2553 (DBV)", revision="SLVS841G",
               reviewed_date="2026-12-13", sections=("Table 5-1", "§§6.3–6.5", "§8.3", "§9.2.1.2.4", "§9.4")),
        Source(url=_HEADER, title="Samtec TSW 2.54 mm header", revision="current",
               reviewed_date="2026-12-13", sections=("TSW-102-07-G-S ordering and SNT mating",)),
        Source(url=_SHUNT, title="Samtec SNT removable shunt", revision="current",
               reviewed_date="2026-12-13", sections=("SNT-100-BL-G ordering",)),
    ),
    electrical_assertions=(
        Assertion(code="controller_branch_shunt_states", message=(
            "Fit the Samtec shunt to connect the 4.75–5.25 V input to active-high EN; remove it "
            "to pull EN to ground through 10 kΩ. The ±0.5 µA EN specification gives about 5 mV "
            "open, below 0.66 V. The 1 kΩ output resistor discharges local capacitance; this is "
            "not galvanic isolation, a timing guarantee, or protection against externally driven I/O.")),
        Assertion(code="controller_branch_current_bound", message=(
            "For the 49.9 kΩ, 1% ILIM test condition, TI lists 475–565 mA current limit over "
            "junction temperature. Budget at most 300 mA continuous downstream (exclusive of "
            "switch auxiliaries), ≤85°C ambient, and verify local startup capacitance, source droop, "
            "transient loads and layout. The 135 mΩ worst-case switch resistance drops about "
            "41 mV and dissipates 13 mW at 306 mA. This is not a short-circuit no-cycling claim.")),
        Assertion(code="controller_branch_no_backfeed", message=(
            "All controller supplies and pull-ups must be downstream; GPIO headers are for "
            "non-driving passive loads only, including while off. Any programmer must not source "
            "the target supply and must disconnect or be high-impedance before the shunt is removed.")),
        Assertion(code="pcb_release_hold", message=(
            "Verify the actual controller and programmer interface never back-powers the "
            "disabled rail; validate off-state and startup at the selected source, cable and load "
            "limits, and confirm on-board current path and temperature at the expected ambient.")),
    ),
)


# The graph predicates below intentionally qualify a specific electrical boundary, not a
# matching requirement name, net label, ownership manifest, or powered external interface.
_Pad = tuple[str, str]
_EXTERNAL_MODES = frozenset({"passive-load", "target-sense", "programmer-when-enabled"})
_LDO_PINS = {
    ("me6211c33m5g-n", "me6211c33:ME6211C33M5G-N",
     "me6211c33:SOT-23-5_L3.0-W1.7-P0.95-LS2.8-BL"): ("1", "2", "5", "3"),
    ("mcp1700t-3302e/tt", "Regulator_Linear:MCP1700x-330xxTT",
     "Package_TO_SOT_SMD:SOT-23"): ("3", "1", "2", None),
}


def _identity(part: Mapping[str, Any]) -> tuple[str, str, str]:
    return (str(part.get("mpn") or "").casefold(),
            str(part.get("symbol") or ""), str(part.get("footprint") or ""))


def _connector(ref: str, part: Mapping[str, Any]) -> bool:
    return (ref.startswith(("J", "P"))
            or str(part.get("symbol") or "").startswith("Connector")
            or str(part.get("footprint") or "").startswith("Connector"))


def qualified_controller_branch_enable(
    parts: Sequence[Mapping[str, Any]], pad_nets: Mapping[_Pad, str], *,
    input_net: str, output_net: str, ground_net: str,
    controller_supply_pad: _Pad, controller_ground_pad: _Pad,
    external_contacts: Mapping[_Pad, str], input_voltage_v: float, design_load_current_a: float,
    other_source_nets: Collection[str] = (),
) -> bool:
    """Prove the switch path and bounded isolation from the actual pad graph.

    The caller supplies the set of any other independently powered nets, the
    allowed modes at physical external contacts, and the voltage/load envelope.
    This cannot prove external equipment obeys those bounds, that a downstream
    regulator is stable or thermally adequate, or that physical tests passed.
    """
    if (
        not all((input_net, output_net, ground_net))
        or len({input_net, output_net, ground_net}) != 3
        or not _INPUT_RANGE_V[0] <= input_voltage_v <= _INPUT_RANGE_V[1]
        or not 0.0 < design_load_current_a <= _MAX_LOAD_A
        or controller_supply_pad[0] != controller_ground_pad[0]
        or pad_nets.get(controller_ground_pad) != ground_net
        or not _EXTERNAL_MODES.issuperset(external_contacts.values())
    ):
        return False
    by_ref = {str(part.get("ref") or ""): part for part in parts}
    if len(by_ref) != len(parts) or controller_supply_pad[0] not in by_ref:
        return False

    assembled_by_identity: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for ref, part in by_ref.items():
        if part.get("assembly", True):
            assembled_by_identity[_identity(part)].append(ref)
    refs_for_role = {
        group.role: assembled_by_identity[(group.mpn.casefold(), group.symbol, group.footprint)]
        for group in CONTROLLER_BRANCH_ENABLE.parts
    }
    switches = [ref for ref in refs_for_role["switch"]
                if (pad_nets.get((ref, "1")), pad_nets.get((ref, "2")), pad_nets.get((ref, "6")))
                == (input_net, ground_net, output_net)]
    if len(switches) != 1:
        return False
    switch = switches[0]
    enable, ilim = (pad_nets.get((switch, pin)) for pin in ("3", "5"))
    if (not enable or not ilim or len({input_net, output_net, ground_net, enable, ilim}) != 5
            or pad_nets.get((switch, "4"))):
        return False

    def matches_pair(role: str, first: str, second: str) -> tuple[str, ...]:
        return tuple(ref for ref in refs_for_role[role]
                     if {pad_nets.get((ref, "1")), pad_nets.get((ref, "2"))} == {first, second})

    jumpers = tuple(ref for ref in matches_pair("enable_jumper", enable, input_net)
                    if any(isinstance(accessory, Mapping)
                           and str(accessory.get("mpn") or "").casefold() == "snt-100-bl-g"
                           and accessory.get("lcsc") == "C6680974"
                           for accessory in by_ref[ref].get("accessories", ())))
    bias = matches_pair("enable_pulldown", enable, ground_net)
    limit = matches_pair("limit_resistor", ilim, ground_net)
    if not (len(jumpers) == len(bias) == len(limit) == 1
            and matches_pair("output_bleed", output_net, ground_net)
            and matches_pair("input_bypass", input_net, ground_net)
            and matches_pair("output_bypass", output_net, ground_net)):
        return False

    by_net: dict[str, set[_Pad]] = defaultdict(set)
    nets_by_ref: dict[str, set[str]] = defaultdict(set)
    for pad, net in pad_nets.items():
        if net and net != ground_net:
            by_net[net].add(pad)
            nets_by_ref[pad[0]].add(net)
    if ({ref for ref, _ in by_net[enable]} != {switch, jumpers[0], bias[0]}
            or len(by_net[enable]) != 3
            or {ref for ref, _ in by_net[ilim]} != {switch, limit[0]}
            or len(by_net[ilim]) != 2):
        return False

    vdd = pad_nets.get(controller_supply_pad)
    if not by_ref[controller_supply_pad[0]].get("assembly", True):
        return False
    if not vdd or vdd == ground_net:
        return False
    if vdd != output_net and not any(
        (pins := _LDO_PINS.get(_identity(part))) is not None
        and part.get("assembly", True)
        and (pad_nets.get((ref, pins[0])), pad_nets.get((ref, pins[1])), pad_nets.get((ref, pins[2])))
        == (output_net, ground_net, vdd)
        and (pins[3] is None or pad_nets.get((ref, pins[3])) == output_net)
        for ref, part in by_ref.items()
    ):
        return False

    # Treat each downstream part as a possible backfeed path between any two
    # non-ground contacts. This deliberately errs toward rejecting ambiguous paths.
    seen_nets: set[str] = set()
    seen_refs = {switch}
    contacts: set[_Pad] = set()
    forbidden_nets = {input_net, enable, ilim, *other_source_nets}
    pending = [output_net]
    while pending:
        net = pending.pop()
        if net in seen_nets:
            continue
        if net in forbidden_nets:
            return False
        seen_nets.add(net)
        for pad in by_net[net]:
            ref = pad[0]
            part = by_ref.get(ref)
            if part is None or str(part.get("symbol") or "").startswith(("Device:Battery", "Device:Solar_Cell")):
                return False
            if ref not in seen_refs:
                seen_refs.add(ref)
                pending.extend(other for other in nets_by_ref[ref] if other not in seen_nets)
            if _connector(ref, part):
                contacts.add(pad)
    return contacts == external_contacts.keys() and vdd in seen_nets
