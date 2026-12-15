"""Prove the restricted bench profile against the committed parts and nets.

This is composition evidence, not a measurement of power delivery, immunity,
thermal performance, or the eventual PCB copper.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from kicraft.design.bench_power import BENCH_FAMILY, BENCH_RECIPE, _validate_declared_envelope
from kicraft.design.lowering import verified_lowering
from kicraft.design.models import Architecture, BOM, BomPart, CircuitRequirement
from kicraft.design.qwiic import QWIIC_FAMILIES, resistance_bounds
from kicraft.design.recipes.registry import expand_recipe

from .fab_export import extract_lcsc_pin

_USB_RECIPE = "usb-c-usb2-device@2"
_MCU_RECIPE = "esp32-s3-mini-1-minimal@2"
# Vendor application, p. 5: nominal C1/C2, X7R 1206 fitted in this profile.
_CAPS = {
    "input_cap": ("CL31B106KBHNNNE", "C89632", 50.0, 0.60),
    "output_cap": ("EMK316BB7226ML-T", "C385906", 16.0, 0.50),
}


@dataclass(frozen=True)
class BenchPowerEvidence:
    terminal_ref: str
    converter_ref: str
    input_cap_ref: str
    output_cap_ref: str
    mcu_ref: str
    accessory_refs: tuple[str, ...]
    overhead_a: float


def _selected_pin(part: BomPart) -> str:
    from_note = extract_lcsc_pin(part.sourcing_note or "")
    if part.lcsc and from_note and part.lcsc != from_note:
        raise ValueError(f"{part.ref}: selected catalog ID conflicts with its sourcing pin")
    return part.lcsc or from_note or ""


def _require_identity(part: BomPart, mpn: str, sku: str, *, pinned: bool = False) -> None:
    selected = _selected_pin(part)
    if (not part.assembly or (part.mpn or "").casefold() != mpn.casefold()
            or (selected != sku if pinned else selected not in ("", sku))):
        raise ValueError(f"{part.ref}: expected fitted {mpn} ({sku}), got {part.mpn!r} ({selected or 'unpinned'})")


def _ohms_min(part: BomPart, catalog: dict) -> float:
    from .validation import _qwiic_catalog_mismatch, _qwiic_catalog_part, _resistance_ohms

    if not part.assembly or part.symbol != "Device:R" or not part.footprint.startswith("Resistor_SMD:R_"):
        raise ValueError(f"{part.ref}: expected a fitted discrete overhead resistor")
    bounds = resistance_bounds(part.value)
    selected = _selected_pin(part)
    if not selected:
        # The deterministically composed architecture probe runs before generic
        # sourcing. Use the planned tolerance here; once pinned, verify the SKU.
        return bounds[0]
    if selected not in catalog:
        catalog[selected] = _qwiic_catalog_part(selected)
    candidate, parameters = catalog[selected]
    if mismatch := _qwiic_catalog_mismatch(part, candidate, parameters, bounds):
        raise ValueError(f"{part.ref}: {mismatch}")
    nominal = _resistance_ohms(part.value)
    tolerance = parameters["attributes"]["Tolerance"].strip().removeprefix("±").removesuffix("%")
    return resistance_bounds(f"{nominal:g} {tolerance}%")[0]


def _review(architecture: Architecture, bom: BOM, *, transfer: bool) -> BenchPowerEvidence | None:
    contract = getattr(architecture, "bench_power_contract", None)
    if contract is None:
        if (any(getattr(row, "family", None) == BENCH_FAMILY
                for row in (getattr(architecture, "requirements", None) or ()))
                or any(getattr(row, "recipe", None) == BENCH_RECIPE
                       for row in (getattr(architecture, "recipe_selections", None) or ()))
                or any(getattr(part, "recipe_id", None) == BENCH_RECIPE for part in bom.parts)):
            raise ValueError("reviewed converter profile has no bounded bench contract; reconstruct architecture")
        return None

    from .validation import _has_trusted_recipe_topology_witness, check_qwiic_bus_contracts

    vin, supply, ground = contract.input_net, contract.supply_net, contract.reference_net
    if (len({vin, supply, ground}) != 3 or not {vin, supply, ground} <= set(architecture.power_nets)
            or architecture.rail_voltages.get(vin) != contract.nominal_v
            or architecture.rail_voltages.get(supply) != 3.3
            or architecture.rail_voltages.get(ground, 0.0) != 0.0):
        raise ValueError("raw input, 3V3 output and zero-volt return must be distinct typed rails")
    if not (
        contract.nominal_v == 24.0
        and 22.8 <= contract.steady_min_v <= contract.nominal_v <= contract.steady_max_v <= 25.2
        and contract.steady_max_v <= contract.peak_v <= 27.0
        and contract.connection_mode == "power_off"
        and contract.source_current_limit_a == 1.0
        and 15 <= contract.ambient_min_c <= contract.ambient_max_c <= 40
    ):
        raise ValueError("source must be regulated 24 V (22.8–25.2 V steady, 27 V peak), "
                         "limited to 1 A, with power-off connection at 15–40 °C")
    if not (contract.output_min_v == 3.05 and contract.output_max_v == 3.55):
        raise ValueError("the reviewed output acceptance target is 3.05–3.55 V")

    requirements = {r.id: r for r in architecture.requirements}
    source = requirements.get(contract.input_requirement)
    converter = requirements.get(contract.converter_requirement)
    if (source is None or source.role != "power_input" or source.family != "screw-terminal"
            or source.ports != {"positive": vin, "negative": ground}):
        raise ValueError("the source must own the polarized two-contact input terminal")
    if (converter is None or converter.role != "regulator" or converter.family != BENCH_FAMILY
            or converter.exact_part not in (None, "K7803M-1000R3")
            or converter.ports != {"input": vin, "gnd": ground, "output": supply}
            or converter.parameters.get("enable_control") or converter.parameters.get("reset_control")):
        raise ValueError("the enable-less SIP module must own VIN, 3V3 output and shared return")
    _validate_declared_envelope(architecture, contract, source, converter)

    parts = {p.ref: p for p in bom.parts}
    nets_by_pin: dict[tuple[str, str], list[str]] = defaultdict(list)
    for net in bom.connections:
        for endpoint in net.endpoints:
            nets_by_pin[endpoint.ref, endpoint.pin].append(net.net_name)
    no_connects = {(e.ref, e.pin) for e in bom.no_connect_pins}
    covered = set()

    def on(ref: str, pin: str, net: str) -> bool:
        return nets_by_pin.get((ref, pin)) == [net] and (ref, pin) not in no_connects

    def lower(requirement: CircuitRequirement, lowerer: str) -> dict[tuple[str, int], BomPart]:
        proof = verified_lowering(requirement, bom)
        if proof is None or proof[0].lowerer_id != lowerer:
            raise ValueError(f"{requirement.id}: {lowerer} fitted identity or contact graph does not match")
        covered.update(proof[1].values())
        return {key: parts[ref] for key, ref in proof[1].items()}

    def recipe(requirement: CircuitRequirement, recipe_id: str) -> dict[str, list[BomPart]]:
        matches = [s for s in architecture.recipe_selections if requirement.id in s.requirement_ids]
        if (len(matches) != 1 or matches[0].recipe != recipe_id
                or matches[0].requirement_ids != [requirement.id]):
            raise ValueError(f"{requirement.id}: expected one selected {recipe_id} owner")
        selection = matches[0]
        manifests = [row for row in bom.recipe_ownership
                     if (row.recipe, row.instance) == (recipe_id, selection.instance)]
        if len(manifests) != 1:
            raise ValueError(f"{requirement.id}: expected one fitted {recipe_id} manifest")
        manifest = manifests[0]
        if (manifest.requirement_ids != selection.requirement_ids
                or manifest.port_bindings != selection.port_bindings
                or manifest.pin_allocations != selection.pin_allocations
                or not _has_trusted_recipe_topology_witness(requirement, bom, None, manifest=manifest)):
            raise ValueError(f"{requirement.id}: {recipe_id} fitted identity, ownership or pin graph does not match")
        canonical = expand_recipe(selection)
        if (canonical.ownership.port_bindings != manifest.port_bindings
                or len(canonical.ownership.pins) != len(manifest.pins)):
            raise ValueError(f"{requirement.id}: {recipe_id} manifest does not match the selected recipe")
        refs = set(manifest.refs)
        if any(not parts[ref].assembly for ref in refs):
            raise ValueError(f"{requirement.id}: all {recipe_id} components must be fitted")
        expected = {(p.ref, p.pin): [p.net] for p in manifest.pins if p.net is not None}
        observed = {key: nets for key, nets in nets_by_pin.items() if key[0] in refs}
        if (observed != expected or {key for key in no_connects if key[0] in refs}
                != {(p.ref, p.pin) for p in manifest.pins if p.net is None}):
            raise ValueError(f"{requirement.id}: {recipe_id} has unexpected, duplicated or missing physical pin assignments")
        covered.update(refs)
        roles = defaultdict(list)
        for ref in manifest.refs:
            roles[parts[ref].recipe_role].append(parts[ref])
        return roles

    source_parts = lower(source, "screw-terminal@1")
    terminal = source_parts["connector", 0]
    _require_identity(terminal, "WJ126V-5.0-02P-14-00A", "C8404")
    # C8404: 18 A / 250 V, 14–26 AWG; the user's separate bench wiring
    # must be rated for the enforced 1 A limit, not for the terminal maximum.
    if len(source_parts) != 1 or not on(terminal.ref, "1", vin) or not on(terminal.ref, "2", ground):
        raise ValueError(f"{terminal.ref}: terminal must be 1=positive VIN and 2=common return")
    buck = recipe(converter, BENCH_RECIPE)
    (module,) = buck["converter"]
    _require_identity(module, "K7803M-1000R3", "C22749779", pinned=True)
    if (module.side == "back" or not all(on(module.ref, pin, net) for pin, net in
                                        (("1", vin), ("2", ground), ("3", supply)))):
        raise ValueError(f"{module.ref}: SIP-3 must be front mounted, 1=VIN, 2=return, 3=3V3")
    cap_refs = []
    for (role, (mpn, sku, rating, usable_fraction)), net, maximum in zip(
        _CAPS.items(), (vin, supply), (contract.peak_v, contract.output_max_v), strict=True,
    ):
        (cap,) = buck[role]
        _require_identity(cap, mpn, sku, pinned=True)
        if (cap.side == "back" or cap.symbol != "Device:C"
                or cap.footprint != "Capacitor_SMD:C_1206_3216Metric"
                or not on(cap.ref, "1", net) or not on(cap.ref, "2", ground)
                or maximum > rating * usable_fraction):
            raise ValueError(f"{cap.ref}: {role} needs the derated front 1206 MLCC on {net}/{ground}")
        cap_refs.append(cap.ref)
    unexpected_vin = sorted(key for key, nets in nets_by_pin.items()
                            if vin in nets and key not in {(terminal.ref, "1"), (module.ref, "1"), (cap_refs[0], "1")})
    if unexpected_vin:
        raise ValueError(f"unreviewed raw VIN contacts: {unexpected_vin}")
    if not transfer:
        return None

    if not (contract.rail_limit_a == 1.0 and 0.600 <= contract.mcu_reserve_a
            and 0 < contract.overhead_reserve_a <= 0.010
            and 0 <= contract.accessory_total_a <= 0.300
            and 0 <= contract.accessory_max_each_a <= 0.150
            and contract.accessory_total_a <= 2 * contract.accessory_max_each_a
            and 0 <= contract.added_capacitance_uf <= 100
            and contract.mcu_reserve_a + contract.overhead_reserve_a + contract.accessory_total_a <= 0.910 + 1e-9):
        raise ValueError("3V3 requires ≥600 mA MCU reserve, ≤10 mA overhead, ≤300 mA accessories "
                         "(≤150 mA each), ≤100 µF added, and at least 90 mA rail headroom")
    mcu_req = requirements.get(contract.mcu_requirement)
    if (mcu_req is None or mcu_req.role != "mcu_core" or mcu_req.family != "esp32-s3-module"
            or mcu_req.ports.get("vdd") != supply or mcu_req.ports.get("gnd") != ground):
        raise ValueError("one ESP32-S3 MINI controller must share the converter output and return")
    mcu_roles = recipe(mcu_req, _MCU_RECIPE)
    (mcu,) = mcu_roles["mcu"]
    _require_identity(mcu, "ESP32-S3-MINI-1-N8", "C2913206")
    if (not on(mcu.ref, "3", supply) or not on(mcu.ref, "1", ground)
            or not all(role in mcu_roles for role in ("bulk_decoupling", "local_decoupling", "reset_button"))
            or not mcu_roles.get("usb_dp_series") or not mcu_roles.get("usb_dm_series")):
        raise ValueError(f"{mcu.ref}: preserve actual supply/return, local bypass, CHIP_PU reset and native USB")

    accessories = [requirements.get(key) for key in contract.accessory_requirements]
    qwiic = [row for row in accessories if row and row.family in QWIIC_FAMILIES]
    gpio = [row for row in accessories if row and row.family == "pin-header"]
    if len(accessories) != 2 or len(qwiic) != 1 or len(gpio) != 1:
        raise ValueError("allocation requires exactly two accessory ports: Qwiic and six-way GPIO")
    qwiic_req, gpio_req = qwiic[0], gpio[0]
    qwiic_part = lower(qwiic_req, "qwiic-i2c-connector@1")["connector", 0]
    gpio_part = lower(gpio_req, "pin-header@1")["connector", 0]
    # JST SH rated 1 A at its specified wire; Amphenol BergStik rated 3 A.
    # Allow only these reviewed board contacts, not unknown cables/mates.
    _require_identity(qwiic_part, "SM04B-SRSS-TB(LF)(SN)", "C160404")
    _require_identity(gpio_part, "68000-406HLF", "C178289")
    gpio_nets = [gpio_req.ports.get(f"pin{pin}") for pin in range(1, 5)]
    (mcu_selection,) = [s for s in architecture.recipe_selections if mcu_req.id in s.requirement_ids]
    gpio_pads = {a.net: a.pin for a in mcu_selection.pin_allocations
                 if a.capability in {"gpio", "input", "output"}}
    if (not all(on(part.ref, pwr, supply) and on(part.ref, ret, ground)
                for part, pwr, ret in ((qwiic_part, "2", "1"), (gpio_part, "6", "5")))
            or len(set(gpio_nets)) != 4 or not all(
                net in gpio_pads and on(mcu.ref, gpio_pads[net], net)
                and on(gpio_part.ref, str(pin), net)
                for pin, net in enumerate(gpio_nets, 1)
            )):
        raise ValueError(f"{qwiic_part.ref}/{gpio_part.ref}: accessory contacts lack the shared 3V3/return or four MCU GPIOs")
    buses = [c for c in architecture.i2c_bus_contracts if qwiic_req.id in c.connector_requirements]
    if (len(buses) != 1 or buses[0].controller_requirement != mcu_req.id
            or (buses[0].supply_net, buses[0].reference_net, buses[0].rail_max_v)
            != (supply, ground, contract.output_max_v)):
        raise ValueError(f"{qwiic_part.ref}: missing Qwiic bus contract on the scoped MCU and rail")
    bus_check = check_qwiic_bus_contracts(architecture, bom)
    if not bus_check.ok:
        raise ValueError("Qwiic bus unproven: " + "; ".join(bus_check.offenders))

    status = [r for r in architecture.requirements if r.family == "status-led"]
    if (len(status) != 1 or status[0].ports.get("gnd") != ground
            or (drive := status[0].ports.get("drive")) not in gpio_pads
            or drive in gpio_nets or not on(mcu.ref, gpio_pads[drive], drive)):
        raise ValueError("status indication must be one current-limited MCU GPIO-to-return branch")
    status_parts = lower(status[0], "led-current-resistor@1")
    resistors = [*mcu_roles["en_pullup"], *mcu_roles["boot_pullup"], status_parts["resistor", 0]]
    for owner in buses[0].bias_owners:
        req = requirements.get(owner)
        if req is None or req.family != "i2c-pullups":
            raise ValueError(f"{owner}: only the reviewed passive bias pair fits this rail allocation")
        resistors.extend(lower(req, "i2c-pullups@1").values())
    # Budget both bias lines and both MCU strapping branches held low; use zero
    # LED Vf and worst-case fitted resistor tolerances with temperature reserve.
    catalog = {}
    overhead = sum(contract.output_max_v / _ohms_min(part, catalog) for part in resistors)
    if overhead > contract.overhead_reserve_a:
        raise ValueError(f"fitted bias and LED draw up to {overhead * 1000:.2f} mA, "
                         f"beyond the {contract.overhead_reserve_a * 1000:g} mA reserve")

    usb = [r for r in architecture.requirements if r.family == "usb-c-usb2-device"]
    if (len(usb) != 1 or usb[0].ports.get("gnd") != ground
            or not (vbus := usb[0].ports.get("vbus")) or vbus in {vin, supply, ground}
            or architecture.rail_voltages.get(vbus) != 5.0):
        raise ValueError("native programming USB VBUS must be a separate host-only 5 V domain")
    usb_roles = recipe(usb[0], _USB_RECIPE)
    (usb_connector,) = usb_roles["connector"]
    (esd,) = usb_roles["esd"]
    _require_identity(esd, "USBLC6-2SC6", "C7519")
    (bypass,) = usb_roles["vbus_clamp_bypass"]
    _require_identity(bypass, "CL10B104KB8NNNC", "C1591")
    if (bypass.symbol != "Device:C" or bypass.footprint != "Capacitor_SMD:C_0603_1608Metric"
            or bypass.value != "100nF 50V X7R, CL10B104KB8NNNC"
            or not on(bypass.ref, "1", vbus) or not on(bypass.ref, "2", ground)):
        raise ValueError("USB clamp requires its fitted 100 nF 50 V X7R 0603 bypass from VBUS to ground")
    expected_host = {
        (usb_connector.ref, "A4B9"), (usb_connector.ref, "B4A9"), (esd.ref, "5"), (bypass.ref, "1"),
    }
    if {key for key, nets in nets_by_pin.items() if vbus in nets} != expected_host:
        raise ValueError("USB VBUS must reach only the two receptacle contacts, clamp and its 100 nF bypass, never VIN or 3V3")
    # All permitted fitted paths have been re-proved above. No second source,
    # bridged VBUS path or unbudgeted active/passive branch is part of this scope.
    if extras := sorted(parts.keys() - covered):
        raise ValueError(f"unbudgeted fitted parts outside the scoped 3V3 circuit: {', '.join(extras)}")
    return BenchPowerEvidence(terminal.ref, module.ref, *cap_refs, mcu.ref,
                              (gpio_part.ref, qwiic_part.ref), overhead)


def bench_power_defects(architecture: Architecture, bom: BOM, *, transfer: bool) -> list[str]:
    """Return owner-specific input or whole-rail defects only for the bench profile."""
    try:
        _review(architecture, bom, transfer=transfer)
    except (KeyError, ValueError) as exc:
        code = "E_BENCH_POWER_TRANSFER" if transfer else "E_BENCH_POWER_INPUT"
        return [f"{code}: {exc}"]
    return []


def reviewed_bench_power(architecture: Architecture, bom: BOM) -> BenchPowerEvidence | None:
    """Return only evidence independently reproduced from a complete committed graph."""
    try:
        return _review(architecture, bom, transfer=True)
    except (KeyError, ValueError):
        return None


def bench_power_copper_refs(architecture: Architecture, bom: BOM) -> dict[str, str]:
    """Native contact identities reproduced from the bounded circuit, not placement hints."""
    proof = reviewed_bench_power(architecture, bom)
    if proof is None:
        raise ValueError("bounded bench copper requires a verified, fully wired source and load graph")
    gpio_ref, qwiic_ref = proof.accessory_refs
    return {"terminal": proof.terminal_ref, "module": proof.converter_ref,
            "input_cap": proof.input_cap_ref, "output_cap": proof.output_cap_ref,
            "mcu": proof.mcu_ref, "gpio": gpio_ref, "qwiic": qwiic_ref}
