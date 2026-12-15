"""Compiler-owned limits and bias selection for reviewed 3.3 V external I2C buses."""
from __future__ import annotations

from collections import Counter, defaultdict
import math
import re

from .models import Architecture, CircuitRequirement, I2CBusContract, StageDiagnostic

QWIIC_FAMILIES = frozenset({"qwiic-i2c-connector", "qwiic-receptacle", "qwiic-header"})
I2C_HEADER_PROTOCOL = "i2c"
QWIIC_RAIL_MAX_V = 3.55
STANDARD_RISE_S = 1e-6
TOTAL_CAPACITANCE_PF = 400.0
LOW_V = 0.4
MIN_SINK_A = 0.003


def is_i2c_bus_connector(requirement: CircuitRequirement) -> bool:
    return requirement.family in QWIIC_FAMILIES or any(
        obligation.kind == "external_interface" and obligation.protocol == I2C_HEADER_PROTOCOL
        for obligation in requirement.obligations
    )


class QwiicContractError(ValueError):
    def __init__(self, owner: CircuitRequirement, code: str, detail: str):
        super().__init__(f"{owner.id}: {detail}")
        self.diagnostic = StageDiagnostic(code=code, message=str(self), severity="repair_required",
                                          requirement_id=owner.id, sheet=owner.sheet)


def resistance_bounds(value: str) -> tuple[float, float]:
    """Initial tolerance plus 0.5 percentage-point temperature allowance."""
    from .synthesis.validation import _resistance_ohms

    nominal = _resistance_ohms(value)
    qualifiers = re.findall(r"(?:^|\s)(?:±|\+/-)?\s*(\d+(?:\.\d+)?)\s*%", value)
    if nominal is None or len(qualifiers) > 1:
        raise ValueError(f"ambiguous I2C pull-up resistance {value!r}")
    tolerance = float(qualifiers[0]) if qualifiers else 5.0
    if not 0 < tolerance <= 5:
        raise ValueError(f"unreviewed I2C pull-up tolerance {value!r}")
    fraction = (tolerance + 0.5) / 100
    return nominal * (1 - fraction), nominal * (1 + fraction)


def _device_pair(ports: dict[str, str]) -> tuple[set[str], set[str]]:
    return ({ports[key] for key in ("sda", "i2c_sda") if key in ports},
            {ports[key] for key in ("scl", "i2c_scl") if key in ports})


def derive_qwiic_contracts(architecture: Architecture) -> Architecture:
    """Derive the bus from selected contact owners before constructing any BOM."""
    from .architecture_intent import _reference_port_name, _supply_port_name
    from .lowering import lower_requirement
    from .recipes.registry import expand_recipe

    requirements = list(architecture.requirements)
    connectors = sorted((row for row in requirements if is_i2c_bus_connector(row)),
                        key=lambda row: row.id)
    if not connectors:
        return architecture if not architecture.i2c_bus_contracts else architecture.model_copy(
            update={"i2c_bus_contracts": []},
        )
    connector_ids = {row.id for row in connectors}
    by_id = {row.id: row for row in requirements}
    selections = defaultdict(list)
    for row in architecture.recipe_selections:
        for owner in row.requirement_ids:
            selections[owner].append(row)

    groups = defaultdict(list)
    domains = {}
    for connector in connectors:
        artifact = lower_requirement(connector)
        qwiic = connector.family in QWIIC_FAMILIES
        expected = "qwiic-i2c-connector@1" if qwiic else "pin-header@1"
        if artifact is None or artifact.lowerer_id != expected:
            raise QwiicContractError(connector, "qwiic_bus_bindings_invalid",
                                     "External I2C needs a reviewed connector")
        if qwiic:
            by_pin = {pin.pin: pin.net for pin in artifact.pins if pin.role == "connector"}
            sda, scl, supply, reference = (by_pin[pin] for pin in ("3", "4", "2", "1"))
        else:
            counts = Counter(pin.net for pin in artifact.pins if pin.role == "connector")
            matched = []
            for controller in requirements:
                if controller.role != "mcu_core":
                    continue
                data, clock = _device_pair(controller.ports)
                supplies = {net for port, net in controller.ports.items() if _supply_port_name(port)}
                returns = {net for port, net in controller.ports.items() if _reference_port_name(port)}
                if not all(len(nets) == 1 for nets in (data, clock, supplies, returns)):
                    continue
                domain = (*data, *clock, *supplies, *returns)
                if len(set(domain)) == 4 and all(counts[net] == 1 for net in domain):
                    matched.append(domain)
            if len(matched) != 1:
                raise QwiicContractError(
                    connector, "i2c_header_bus_bindings_invalid",
                    "Bind four distinct numbered contacts to one controller's actual SDA, SCL, "
                    "3.3 V supply and common return; pin numbers are not inferred from the net names.",
                )
            (sda, scl, supply, reference), = matched
        if (architecture.rail_voltages.get(supply) != 3.3 or reference not in architecture.power_nets
                or architecture.rail_voltages.get(reference, 0.0) != 0.0
                or {sda, scl} & {reference, *architecture.power_nets, *architecture.rail_voltages}):
            raise QwiicContractError(connector, "qwiic_bus_domain_conflict",
                                     "External I2C needs a 3.3 V domain, common return, and two signal nets")
        if (sda, scl) in domains and domains[sda, scl] != (supply, reference):
            raise QwiicContractError(connector, "qwiic_bus_domain_conflict",
                                     "ports sharing SDA and SCL cannot have different domains")
        domains[sda, scl] = supply, reference
        groups[sda, scl, supply, reference].append(connector)

    def check_parameters(owner, peers):
        policies = {row.parameters.get("pullup_policy", "board") for row in peers}
        if len(policies) != 1 or not policies <= {"board", "external"}:
            raise QwiicContractError(owner, "qwiic_bias_policy_conflict",
                                     "all ports on a bus need one board or external pull-up policy")
        if any(row.parameters.get("speed_hz", 100000) != 100000 for row in peers):
            raise QwiicContractError(owner, "qwiic_bus_speed_unreviewed",
                                     "This external I2C contract supports Standard-mode up to 100 kHz only")
        loads = {row.parameters["bus_capacitance_pf"] for row in peers
                 if "bus_capacitance_pf" in row.parameters}
        if any(isinstance(load, bool) or not isinstance(load, (int, float)) or not 10 <= load <= 400
               for load in loads) or len(loads) > 1:
            raise QwiicContractError(owner, "qwiic_bus_load_conflict",
                                     "declare one total per-line bus load from 10 to 400 pF")
        for row in peers:
            if any(
                re.search(r"\besd\b|\belectrostatic\b|\btvs\b", str(getattr(obligation, key, "")), re.I)
                for obligation in row.obligations
                for key in ("component_class", "protocol", "quantity", "feature")
            ):
                raise QwiicContractError(row, "qwiic_esd_unreviewed",
                                         "dedicated Qwiic protection was specified and is not reviewed here")
        return next(iter(policies)), next(iter(loads), None)

    expansions = {}
    artifacts = {}
    rows = []
    added = []
    for (sda, scl, supply, reference), peers in groups.items():
        owner = peers[0]
        policy, explicit_load = check_parameters(owner, peers)
        pair = {sda, scl}
        bias: dict[str, list[tuple[str, float, float]]] = {sda: [], scl: []}
        controllers = []
        targets = []

        def collect(req_id, value, nets):
            if not pair.intersection(nets):
                return
            if len(nets) != 2 or supply not in nets or len(pair.intersection(nets)) != 1:
                raise QwiicContractError(owner, "qwiic_bias_endpoint_conflict",
                                         f"{req_id!r} has a partial, ambiguous or wrong-rail bus resistor")
            line = next(iter(pair.intersection(nets)))
            try:
                bounds = resistance_bounds(value)
            except ValueError as exc:
                raise QwiicContractError(owner, "qwiic_bias_value_unreviewed", str(exc)) from exc
            bias[line].append((req_id, *bounds))

        for req in requirements:
            if not pair.intersection(req.ports.values()) or req.id in connector_ids:
                continue
            selected = selections[req.id]
            if len(selected) > 1:
                raise QwiicContractError(owner, "qwiic_bus_bindings_invalid",
                                         f"{req.id!r} has ambiguous selected bus ownership")
            sda_ports, scl_ports = _device_pair(req.ports)
            if (sda_ports or scl_ports) and req.family != "i2c-pullups":
                supplies = {net for port, net in req.ports.items() if _supply_port_name(port)}
                returns = {net for port, net in req.ports.items() if _reference_port_name(port)}
                if (sda_ports != {sda} or scl_ports != {scl}
                        or supplies != {supply} or returns != {reference}):
                    raise QwiicContractError(owner, "qwiic_bus_domain_conflict",
                                             f"{req.id!r} disagrees with the bus contacts or supply/return")
            if selected:
                (selection,) = selected
                if selection.instance not in expansions:
                    expansions[selection.instance] = expand_recipe(selection)
                expansion = expansions[selection.instance]
                nets_by_ref = defaultdict(set)
                for pin in expansion.ownership.pins:
                    if pin.net:
                        nets_by_ref[pin.ref].add(pin.net)
                for part in expansion.parts:
                    if part.symbol in {"Device:R", "Device:R_Small"}:
                        collect(req.id, part.value, nets_by_ref[part.ref])
                if req.role == "mcu_core" and sda_ports == {sda} and scl_ports == {scl}:
                    mcus = [part for part in expansion.parts if part.recipe_role == "mcu"]
                    if (len(mcus) != 1 or not {sda, scl, supply, reference} <= nets_by_ref[mcus[0].ref]):
                        raise QwiicContractError(owner, "qwiic_bus_controller_unproved",
                                                 f"{req.id!r} has no reviewed controller pin graph")
                    controllers.append(req.id)
                continue
            if req.id not in artifacts:
                artifacts[req.id] = lower_requirement(req)
            artifact = artifacts[req.id]
            if artifact:
                if artifact.lowerer_id == "bme280-i2c-target@1" and req.role == "sensor":
                    targets.append(req.id)
                nets_by_group = defaultdict(set)
                for pin in artifact.pins:
                    nets_by_group[pin.role, pin.index].add(pin.net)
                for group in artifact.groups:
                    if group.symbol in {"Device:R", "Device:R_Small"}:
                        for index in range(group.quantity):
                            collect(req.id, group.value, nets_by_group[group.role, index])

        external_target = None
        if owner.role == "power_input" and owner.family in QWIIC_FAMILIES:
            if (controllers or len(targets) != 1 or len(peers) != 1
                    or policy != "external" or explicit_load != 100
                    or {req.id for req in requirements if (pair | {supply}).intersection(req.ports.values())}
                    != {owner.id, targets[0]}):
                raise QwiicContractError(owner, "qwiic_bus_controller_unproved",
                                         "Host input needs one reviewed target and external 100 pF bus")
            controllers.append(owner.id)
            external_target = targets[0]
        elif targets:
            raise QwiicContractError(owner, "qwiic_bus_controller_unproved",
                                     "This target requires its reviewed host-powered inlet")
        if len(controllers) != 1:
            raise QwiicContractError(owner, "qwiic_bus_controller_unproved",
                                     "each bus needs one reviewed controller on its actual supply and return")
        cap = float(explicit_load if explicit_load is not None else TOTAL_CAPACITANCE_PF)
        if policy == "external" and any(bias.values()):
            raise QwiicContractError(owner, "qwiic_bias_policy_conflict",
                                     "external-only bias conflicts with fitted board pull-ups")
        if policy == "board" and not any(bias.values()):
            prefix = "qwiic_bias_"
            identifier = prefix + owner.id[:64 - len(prefix)]
            if identifier in by_id:
                raise QwiicContractError(owner, "qwiic_bias_owner_collision",
                                         f"compiler bias ID {identifier!r} is already in use")
            new = CircuitRequirement(
                id=identifier, sheet=owner.sheet, role="bus_interface", family="i2c-pullups",
                compiler_origin="qwiic_pullups", ports={"sda": sda, "scl": scl, "vdd": supply},
                functional_blocks=owner.functional_blocks,
                parameters={"speed_hz": 100000, "bus_capacitance_pf": cap, "voltage": 3.3,
                            "rail_max_v": QWIIC_RAIL_MAX_V},
            )
            artifact = lower_requirement(new)
            if artifact is None:
                raise QwiicContractError(owner, "qwiic_bias_value_unreviewed",
                                         "no reviewed pull-up pair meets the bus envelope")
            for index in range(artifact.groups[0].quantity):
                collect(identifier, artifact.groups[0].value,
                        {pin.net for pin in artifact.pins if pin.index == index})
            added.append(new)
            by_id[identifier] = new
        minimum = maximum = None
        if policy == "board":
            if not all(bias.values()):
                raise QwiicContractError(owner, "qwiic_bias_partial", "board bias is missing on one line")
            minimum = min(1 / math.fsum(1 / low for _, low, _ in pulls) for pulls in bias.values())
            maximum = max(1 / math.fsum(1 / high for _, _, high in pulls) for pulls in bias.values())
            if minimum < (QWIIC_RAIL_MAX_V - LOW_V) / MIN_SINK_A:
                raise QwiicContractError(owner, "qwiic_bias_too_strong",
                                         "parallel pull-ups exceed the 3 mA at 0.4 V sink budget")
            load_limit = math.floor(STANDARD_RISE_S / (0.8473 * maximum * 1e-12))
            if (explicit_load is not None and cap > load_limit) or load_limit < 10:
                raise QwiicContractError(owner, "qwiic_bias_too_weak",
                                         f"pull-up tolerance allows only {load_limit} pF per line")
            cap = min(cap, float(load_limit))
        rows.append(I2CBusContract(
            sda=sda, scl=scl, supply_net=supply, reference_net=reference,
            controller_requirement=controllers[0], connector_requirements=[row.id for row in peers],
            external_target_requirement=external_target,
            bias_owners=sorted({key for pulls in bias.values() for key, _, _ in pulls}),
            pullup_policy=policy, speed_hz=100000, capacitance_pf=cap, rail_max_v=QWIIC_RAIL_MAX_V,
            resistance_min_ohm=minimum, resistance_max_ohm=maximum,
        ))
    return architecture.model_copy(update={"requirements": [*requirements, *added],
                                           "i2c_bus_contracts": rows})
