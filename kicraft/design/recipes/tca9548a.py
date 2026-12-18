"""TCA9548APWR on one local 3.3 V I²C domain, with only one channel on at a time."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import fsum, isfinite

from kicraft.design.part_identity import reviewed_part
from kicraft.design.qwiic import LOW_V, MIN_SINK_A, STANDARD_RISE_S

from .models import (
    RecipeComponentGroup as Group,
    RecipeDefinition,
    RecipeElectricalAssertion as Assertion,
    RecipeExpansion,
    RecipeNoConnectSpec as NoConnect,
    RecipePinSpec as Pin,
    RecipePlacementConstraint as Placement,
    RecipePort as Port,
    RecipeSourceDocument as Source,
    ResolvedRecipeSelection,
)
from .registry import expand_static_definition

_SWITCH = reviewed_part("TCA9548APWR")
_SHEET = "bus_interface"
_ROLE = "switch"
_CHANNELS = tuple(range(2, 9))
_UPSTREAM_PORTS = ("vdd", "gnd", "sda", "scl")
_DOWNSTREAM_PORTS = tuple(f"s{letter}{channel}" for channel in range(8) for letter in ("d", "c"))
_PULLUPS = (("reset_pullup", "reset"), ("sda_pullup", "sda"), ("scl_pullup", "scl"))

SWITCH_ADDRESS = 0x70
SWITCH_SUPPLY_RANGE_V = (3.135, 3.465)
SWITCH_MAX_CLOCK_HZ = 100_000
SWITCH_MAX_CAPACITANCE_PF = 100.0
# TI SCPS207H §5.5, VCC 3–3.6 V, VO=0.4 V low-state RON, not the 12 Ω typical value.
SWITCH_ON_RESISTANCE_OHM = 30.0

TCA9548A_I2C_SWITCH = RecipeDefinition(
    recipe="tca9548a-i2c-switch@1",
    family="tca9548a-i2c-switch",
    exact_part="TCA9548APWR",
    default_for_family=True,
    maturity="production",
    protected_aliases=("TCA9548A",),
    required_sheet_roles=(_SHEET,),
    # Supply current plus both upstream pull-ups (target recipes budget their own).
    supply_current_reservations_a={"vdd": 0.002},
    parameter_defaults={"channels": 2},
    allowed_parameters={"channels": _CHANNELS},
    ports=(
        Port(name="vdd", direction="power", supply_voltage_range_v=SWITCH_SUPPLY_RANGE_V),
        Port(name="gnd", direction="power"),
        Port(name="sda", direction="bidirectional"),
        Port(name="scl", direction="bidirectional"),
        *(Port(name=port, direction="bidirectional", required=False) for port in _DOWNSTREAM_PORTS),
    ),
    internal_nets=("reset",),
    parts=(
        Group(
            role=_ROLE, reference_prefix="U", value="TCA9548APWR", mpn="TCA9548APWR",
            symbol=_SWITCH.symbol, footprint=_SWITCH.footprint, sheet_role=_SHEET,
            datasheet=_SWITCH.manufacturer_sources[0], sourcing_note=f"LCSC {_SWITCH.lcsc}",
        ),
        Group(
            role="bypass", reference_prefix="C", value="100nF", mpn="CL10B104KO8NNNC",
            symbol="Device:C", footprint="Capacitor_SMD:C_0603_1608Metric", sheet_role=_SHEET,
            sourcing_note="LCSC C66501",
        ),
        *(Group(
            role=role, reference_prefix="R", value="4.7k", mpn="RC0603FR-074K7L",
            symbol="Device:R", footprint="Resistor_SMD:R_0603_1608Metric", sheet_role=_SHEET,
        ) for role, _ in _PULLUPS),
    ),
    pins=(
        *(Pin(role=_ROLE, pin=_SWITCH.port_pins[port], net=port)
          for port in (*_UPSTREAM_PORTS, "reset", *_DOWNSTREAM_PORTS)),
        *(Pin(role=_ROLE, pin=_SWITCH.port_pins[bit], net="gnd") for bit in ("a0", "a1", "a2")),
        Pin(role="bypass", pin="1", net="vdd"),
        Pin(role="bypass", pin="2", net="gnd"),
        *(Pin(role=role, pin=pin, net=net) for role, signal in _PULLUPS
          for pin, net in (("1", "vdd"), ("2", signal))),
    ),
    placement_constraints=(Placement(kind="owned_pin_local", role="bypass", parameters={
        "anchor_role": _ROLE, "owner_pin": _SWITCH.port_pins["vdd"], "member_pin": "1",
        "max_mm": 3.0, "plane_owner_pin": _SWITCH.port_pins["gnd"], "plane_member_pin": "2",
        "plane_net": "gnd", "max_plane_via_mm": 3.0,
    }),),
    electrical_assertions=(
        Assertion(code="tca9548a_switch_control", message=(
            "A0/A1/A2 are grounded: the 7-bit control address is 0x70. Power-on and active-low "
            "RESET deselect every channel. Write a single control byte with STOP: 0x00 between "
            "channels, then 1 << channel for a populated channel. Never select multiple or unused "
            "channels. RESET is locally pulled high; recovery by asserting RESET is not exposed."
        )),
        Assertion(code="tca9548a_switch_domain", message=(
            "Use one shared regulated 3.3 V rail and return; no level translation, external cable "
            "or unpowered segment. Each populated downstream pair needs one or two strapped "
            "targets with their local pull-ups. Use at most 100 kHz and 100 pF per line across "
            "the complete selected path, including IC pins and wiring. Verify combined low-state "
            "pull-up current and allow for switch resistance on either side of the selected path."
        )),
    ),
    source_documents=(
        Source(
            url=_SWITCH.manufacturer_sources[0], title="TI TCA9548A data sheet",
            revision="SCPS207H, September 2024", reviewed_date="2026-12-18",
            sections=("§4 Table 4-1", "§5.3, §5.5–5.6", "§7.4–7.5", "§8.2, §8.4", "§11 PW"),
        ),
        Source(
            url=_SWITCH.manufacturer_sources[1], title="TI TCA9548A: Unused channels state",
            revision="TI E2E accepted answer", reviewed_date="2026-12-18",
        ),
    ),
)


def switch_ports(channels: object, bindings: Mapping[str, str]) -> tuple[str, ...]:
    """Validate the exact, electrically distinct port bindings for the selected contacts."""
    if type(channels) is not int or channels not in _CHANNELS:
        raise ValueError("channels must be an integer from 2 through 8")
    active = _DOWNSTREAM_PORTS[:2 * channels]
    expected = set(_UPSTREAM_PORTS + active)
    if bindings.keys() != expected:
        raise ValueError(
            f"switch requires explicit vdd/gnd and up- and downstream pairs for the first {channels} channels; "
            f"missing={sorted(expected - bindings.keys())}, unexpected={sorted(bindings.keys() - expected)}"
        )
    if (len(set(bindings.values())) != len(expected)
            or any(not net.strip() or net.startswith("__KICRAFT_RECIPE__") for net in bindings.values())):
        raise ValueError("switch power and signal ports must bind distinct nonempty external nets")
    return active


def expand_tca9548a_switch(resolved: ResolvedRecipeSelection) -> RecipeExpansion:
    definition = TCA9548A_I2C_SWITCH
    active = switch_ports(resolved.selection.parameters.get("channels"), resolved.selection.port_bindings)
    unused = set(_DOWNSTREAM_PORTS) - set(active)
    return expand_static_definition(definition.model_copy(update={
        "ports": tuple(port for port in definition.ports if port.name not in unused),
        "pins": tuple(pin for pin in definition.pins if pin.net not in unused),
        "no_connects": tuple(NoConnect(role=_ROLE, pin=_SWITCH.port_pins[port])
                             for port in _DOWNSTREAM_PORTS[len(active):]),
    }), resolved)


def check_switched_bias(
    name: str, upstream: Sequence[tuple[float, float]], downstream: Sequence[tuple[float, float]],
    voltage: float, *, capacitance_pf: float = SWITCH_MAX_CAPACITANCE_PF,
    speed_hz: int = SWITCH_MAX_CLOCK_HZ,
) -> None:
    """Check pull-up tolerance corners for one line of one selected switch path."""
    if not SWITCH_SUPPLY_RANGE_V[0] <= voltage <= SWITCH_SUPPLY_RANGE_V[1]:
        raise ValueError(f"{name}: switch requires the qualified 3.3 V rail.")
    if (type(speed_hz) is not int or not 0 < speed_hz <= SWITCH_MAX_CLOCK_HZ
            or isinstance(capacitance_pf, bool) or not 0 < capacitance_pf <= SWITCH_MAX_CAPACITANCE_PF):
        raise ValueError(f"{name}: selected path must be at most 100 kHz and 100 pF per line.")
    if not upstream or not downstream:
        raise ValueError(f"{name}: upstream and selected downstream lines each require local pull-ups.")
    for pulls in (upstream, downstream):
        if any(not 0 < low <= high or not isfinite(high) for low, high in pulls):
            raise ValueError(f"{name}: unproven pull-up resistance bounds.")
    # Use zero series resistance and the rail's high corner to upper-bound
    # sink current from both sides, even for a nominal 3.3 V binding.
    strong = fsum(1 / low for pulls in (upstream, downstream) for low, _ in pulls)
    if (SWITCH_SUPPLY_RANGE_V[1] - LOW_V) * strong > MIN_SINK_A:
        raise ValueError(f"{name}: selected path pull-ups exceed the combined 3 mA sink budget.")
    # Each segment must be able to rise on its own pulls, even with the entire
    # path capacitance and conservative series allowance. The switch's 30 Ω
    # low-state spec does not guarantee the high-going pulls stay in parallel.
    weak = max(1 / fsum(1 / high for _, high in pulls) for pulls in (upstream, downstream))
    if 0.8473 * capacitance_pf * 1e-12 * (weak + SWITCH_ON_RESISTANCE_OHM) > STANDARD_RISE_S:
        raise ValueError(f"{name}: selected path pull-ups cannot meet Standard-mode rise time.")
