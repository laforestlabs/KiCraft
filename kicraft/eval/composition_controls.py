"""Public, reviewed development inputs and matched-pair scoring for composition."""

from collections import Counter
from math import isclose


_ATTINY412 = "ATTINY412-SSN"
_ATTINY1614 = "ATTINY1614-SSNR"
_CH32 = "CH32V003F4P6"
_BUCK = "AP63203WU-7"
_EEPROM = "24LC256T-I/SN"


def _case(
    id, family, expected="construct", *, stop=None, pair=None, change=None,
    vin=3.3, controls=None, buttons=0, gpio_leds=0, rail_leds=0, eeproms=0,
    usb=False, vout=None, delivery=0, amps=None, regulators=0, bmes=0,
    sensor_location="onboard", edge_bank=None, units="A", wording="original",
):
    witness = dict(
        vin=vin, controls=controls, buttons=buttons, gpio_leds=gpio_leds, rail_leds=rail_leds,
        eeproms=eeproms, usb=usb, vout=vout, delivery=delivery, amps=amps,
        regulators=regulators, bmes=bmes, named=[],
    )
    if sensor_location != "onboard":
        witness["sensor_location"] = sensor_location
    if edge_bank:
        witness["edge_bank"] = edge_bank
    if units != "A":
        witness["units"] = units
    if wording != "original":
        witness["wording"] = wording
    obligations, services, duties, named = [], [], [], []

    def quantitative(key, quantity, value, unit, relation="equal"):
        limits = dict(zip(("minimum", "maximum"), value)) if relation == "range" else {"value": value}
        obligations.append(dict(kind="quantitative", original_obligation_id=key,
                                quantity=quantity, relation=relation, unit=unit, **limits))

    def demand(key, function, component, count, prose=None):
        if not count:
            return
        obligations.append(dict(kind="physical", original_obligation_id=key, component_class=component))
        services.append(dict(owner=key, function=function))
        if count > 1:
            obligations.append(dict(kind="quantity", original_obligation_id=f"{key}_count",
                                    subject=component, minimum=count))
        if prose:
            duties.append(prose)

    if isinstance(vin, list):
        quantitative("input_voltage", "input voltage", vin, "V", "range")
        input_text = f"{vin[0]:g}–{vin[1]:g} V regulated DC input"
    else:
        quantitative("input_voltage", "input voltage", vin, "V")
        input_text = f"{vin:g} V regulated DC input"
    if pair == "input-range":
        input_text += " (no hot plug, reverse polarity or surge)"
    demand("inlet", "dc_entry", "usb-c-receptacle" if usb else "screw-terminal", 1)
    duties.append(f"{input_text} via " + ("a power-only USB-C receptacle" if usb else "a screw terminal"))
    if vout is not None:
        quantitative("output_voltage", "output voltage", vout, "V")
    load_text = ""
    if amps is not None:
        current = amps * 1000 if units == "mA" else amps
        quantitative("load_current", "output current", current, units, "minimum")
        load_text = f" with at least {current:g} {units} external load"
    if regulators:
        text = (f"{vout:g} V regulator using {_BUCK}" if regulators == 1 else
                f"{regulators} independent {vout:g} V regulator branches using {_BUCK}, not paralleled")
        demand("regulator", "regulation", "voltage-regulator", regulators, text)
    if delivery:
        demand("delivery", "dc_delivery", "screw-terminal", delivery,
               f"{delivery} {vout:g} V output screw terminal(s){load_text}")
    demand("mcu", "controller", "microcontroller", bool(controls),
           f"{controls} controller with programming access")
    demand("buttons", "digital_input", "push-button", buttons,
           f"{buttons} separate momentary push-button input(s) on the controller")
    demand("logic_leds", "logic_indicator", "led-0603", gpio_leds,
           f"{gpio_leds} independently controlled 0603 indicator LED(s) on the controller")
    demand("rail_leds", "power_indicator", "led-0603", rail_leds,
           f"{rail_leds} independent 0603 power indicator LED(s) on the "
           + ("regulated output" if vout else "input rail"))
    demand("storage", "i2c_peripheral", "i2c-eeprom-256k", eeproms,
           f"{eeproms} independently addressable writable {_EEPROM} EEPROM(s) on the controller I2C bus")
    if bmes and sensor_location == "onboard":
        demand("environment", "i2c_peripheral", "bme280", bmes,
               f"{bmes} independently reachable BME280 environmental sensor(s) using I2C; legal segments allowed")
    if controls:
        named.append(controls)
    if eeproms:
        named.append(_EEPROM)
    if bmes:
        named.append("BME280")
    if regulators:
        named.append(_BUCK)
    source = dict(named_parts=named, services=services, obligations=obligations)
    if sensor_location == "offboard":
        obligations.append(dict(kind="external_interface", original_obligation_id="environment", protocol="i2c"))
        duties.append(f"{bmes} independently reachable BME280 environmental sensor off-board via I2C, powered from the board's 3.3 V rail")
        source["evidence"] = {"unknowns": [{
            "decision_id": "sensor_cable_loading", "subject": "I2C sensor cable",
            "reason": "missing", "text": "What is the maximum sensor cable length and capacitance, and will it run outside the enclosure?",
        }]}
    if edge_bank:
        requirement = (f"Group only the {delivery} regulated output terminals as a bank on the {edge_bank} PCB edge; "
                       "keep 1 mm clearance to other components and 3 mm free approach for wiring")
        duties.append(requirement)
        source["constraints"] = [requirement]
    source["goal"] = (
        "Feed the board from a screw-terminal connection to a regulated 5 V DC supply. "
        "Indicate input power with one 0603 LED."
        if wording == "paraphrase" else "Provide " + "; ".join(duties) + "."
    )
    case = dict(id=id, family=family, ancestry=family, input=source, expected=expected,
                witness_inputs=witness)
    if stop is not None:
        case["stop"] = stop
    if pair is not None:
        case.update(pair=pair, change=change)
    return case


def _direct_delivery(id, vin):
    # Phase A's direct/supply session inputs, without prescribing a circuit.
    owners = ("device_0", "device_1")
    return dict(
        id=id, family="direct delivery", ancestry="direct delivery", expected="construct",
        input=dict(
            goal=f"{vin:g} V input screw terminal with 1 dc_delivery",
            services=[dict(owner=owner, function=role)
                      for owner, role in zip(owners, ("dc_entry", "dc_delivery"))],
            obligations=[
                dict(kind="quantitative", original_obligation_id="volts", quantity="input voltage",
                     relation="equal", value=vin, unit="V"),
                *(dict(kind="physical", original_obligation_id=owner, component_class="screw-terminal")
                  for owner in owners),
            ],
        ),
        witness_inputs=dict(vin=vin, delivery=1, controls=None, buttons=0, gpio_leds=0,
                            rail_leds=0, eeproms=0, usb=False, vout=None, amps=None,
                            regulators=0, bmes=0),
        reviewed_profile=f"VIN: {vin:g} V from node_0_.positive",
    )


def public_cases() -> list[dict]:
    """The full Phase A panel and additional matched/limit development controls.

    Expectations describe the reviewed engineering request, not a known solver
    outcome. In particular a missing implementation is not a contradiction.
    """
    led = "rail indicator"
    gpio = "GPIO channels"
    storage = "I2C EEPROM"
    sensor = "I2C environment"
    power = "regulated delivery"
    fixed = dict(vout=3.3, delivery=1, regulators=1, amps=.25)
    dual = dict(vout=3.3, delivery=2, regulators=2)
    allocation = "no joint assignment"
    return [
        _case("L1", led, vin=5, rail_leds=1, pair="paraphrase", change="wording"),
        _case("L2", led, rail_leds=1),
        _case("L3", led, vin=5, rail_leds=1, usb=True),
        _case("L4", led, vin=5, rail_leds=3),
        _case("G1", gpio, controls=_ATTINY412, buttons=1),
        _case("G2", gpio, controls=_ATTINY412, gpio_leds=1),
        _case("G3", gpio, controls=_ATTINY1614, buttons=1, gpio_leds=1,
              pair="controller-family", change="controls"),
        _case("G4", gpio, controls=_CH32, buttons=1, gpio_leds=1,
              pair="controller-family", change="controls"),
        _case("G5", gpio, controls=_ATTINY412, buttons=5),
        _case("G6", gpio, controls=_ATTINY412, buttons=3, gpio_leds=2),
        _case("G7", gpio, "reject", stop=allocation, controls=_ATTINY412, buttons=3, gpio_leds=3),
        _case("G8", gpio, "reject", stop="no compatible controller provides {'input': 6}",
              controls=_ATTINY412, buttons=6),
        _case("I1", storage, controls=_ATTINY412, eeproms=1, pair="controller-twi", change="controls"),
        _case("I2", storage, vin=5, controls=_ATTINY412, eeproms=1),
        _case("I3", storage, controls=_ATTINY1614, eeproms=1, pair="controller-twi", change="controls"),
        _case("I4", storage, controls=_ATTINY412, eeproms=1, buttons=3),
        _case("I5", storage, "reject", stop=allocation, controls=_ATTINY412, eeproms=1, buttons=4),
        _case("I6", storage, controls=_ATTINY412, eeproms=2),
        _case("I7", storage, controls=_ATTINY1614, eeproms=2),
        _case("E1", sensor, controls=_ATTINY412, bmes=1, pair="sensor-location", change="sensor_location"),
        _case("E2", sensor, "construct_or_stop", stop="non-overlapping target addresses",
              controls=_ATTINY1614, bmes=4, pair="sensor-count", change="bmes"),
        _case("P1", power, vin=5, **fixed, pair="current-units", change="units"),
        _case("P2", power, vin=24, **fixed, rail_leds=1),
        _case("P3", power, vin=[21.6, 26.4], **fixed, rail_leds=1, pair="input-range", change="vin"),
        _case("P4", power, vin=5, **dual, pair="output-edge-bank", change="edge_bank"),
        # 0.99 A plus both indicator branches is below the reviewed 1 A ceiling.
        _case("P5", power, vin=5, vout=3.3, delivery=1, regulators=1, amps=.99, rail_leds=2),
        _case("P6", power, vin=5, vout=3.3, delivery=1, regulators=1, amps=1.0),
        _case("P7", power, "reject", stop="ceiling 1 A", vin=5, vout=3.3,
              delivery=1, regulators=1, amps=1.0, rail_leds=2),
        _case("L5", led, vin=5, rail_leds=1, wording="paraphrase", pair="paraphrase", change="wording"),
        _case("G9", gpio, controls=_ATTINY412, buttons=4),
        _case("E3", sensor, controls=_ATTINY1614, bmes=1, pair="sensor-count", change="bmes"),
        _case("E4", sensor, "clarify", stop="cable", controls=_ATTINY412, bmes=1,
              sensor_location="offboard", pair="sensor-location", change="sensor_location"),
        _case("P8", power, vin=5, **fixed, rail_leds=1, pair="input-range", change="vin"),
        _case("P9", power, vin=5, **fixed, units="mA", pair="current-units", change="units"),
        _case("P10", power, vin=5, **dual, edge_bank="right", pair="output-edge-bank", change="edge_bank"),
        _direct_delivery("D1", 5),
        _direct_delivery("D2", 12),
    ]


# Width, refdes, net names and unrelated implementation choices need not match.
# The predicates below consume inspected physical facts, not recipe/solver claims.
_PROGRAM_CONTACT = {_ATTINY412: "6", _ATTINY1614: "10", _CH32: "18"}
_TWI_CONTACTS = {_ATTINY412: ("4", "5"), _ATTINY1614: ("8", "9"), _CH32: ("11", "12")}
_PAIR_CHANGES = {
    "bmes", "vin", "controls", "sensor_location", "edge_bank", "units", "wording",
}


class _Unproved(ValueError):
    pass


def _require(ok, reason):
    if not ok:
        raise _Unproved(reason)


def _switched_memory_paths(witness, sda, scl):
    """Opt-in path predicate over independently extracted contact evidence."""
    from .composition_witness import _SWITCH, _SWITCH_CHANNELS, _SWITCH_UPSTREAM

    devices, rails = witness["devices"], witness["rails"]
    cpu, switch = devices["controller"], devices["i2c_switch"]
    supply, voltage = rails["input"]
    ground = rails["ground"]
    upstream = switch["signals"]
    _require(voltage == 3.3 and switch["order"] == _SWITCH and switch["address"] == "0x70"
             and switch["supply"] == supply and switch["return_net"] == ground
             and switch["straps"] == [ground] * 3 and switch["reset_pullup"] and switch["bypass"]
             and all(switch["selection"][key] is True for key in
                     ("one_hot", "all_off_between_channels", "stop_after_each_write"))
             and cpu["used_gpio"].get(sda) == ["SDA", upstream["SDA"]]
             and cpu["used_gpio"].get(scl) == ["SCL", upstream["SCL"]],
             "switch supply, selection or hardware controller path not proved")
    used = {supply, ground, upstream["SDA"], upstream["SCL"]}
    routes = devices["i2c_segments"]
    _require(len(used) == 4 and 2 <= len(routes) <= 8, "invalid upstream bus or channel count")
    for key, route in routes.items():
        channel = route["channel"]
        signals = route["signals"]
        bus = {signals["SDA"], signals["SCL"]}
        _require(type(channel) is int and 0 <= channel < len(routes) and key == f"channel-{channel}"
                 and route["controller_path"] == [cpu["ref"], sda, scl, switch["ref"],
                                                  *_SWITCH_UPSTREAM, *_SWITCH_CHANNELS[channel]]
                 and len(bus) == 2 and all(bus) and used.isdisjoint(bus),
                 "crossed, disconnected or shared switch channel")
        used.update(bus)
        for role in ("SDA", "SCL"):
            path = route["selected_path_pullups"][role]
            _require(path["refs"] == switch["pullups"][role]["refs"] + route["pullups"][role]["refs"]
                     and 0 < path["sink_current_upper_a"] <= .003 and 0 < path["rise_time_upper_s"] <= 1e-6
                     and route["speed_limit_hz"] == 100000 and route["capacitance_limit_pf"] == 100,
                     "selected path bias or operating limits not proved")
    for eep in devices["eeproms"]:
        route = routes[eep["segment"]]
        straps = eep["straps"]
        _require(len(straps) == 3 and set(straps) <= {supply, ground}
                 and int(eep["address"], 16) == 0x50 + sum((net == supply) << i for i, net in enumerate(straps))
                 and eep["bus"] == [route["signals"][role] for role in ("SDA", "SCL")]
                 and eep["pullups"] == [route["pullups"][role]["refs"] for role in ("SDA", "SCL")],
                 "EEPROM straps, selected bus or local pull-ups not proved")


def _program_and_peripherals(witness, requirements):
    devices = witness["devices"]
    cpu = devices["controller"]
    order = requirements["controls"]
    _require(cpu["order"] == order and cpu["program_pin"] == _PROGRAM_CONTACT[order]
             and cpu["header"] and cpu["decoupling"], "controller or programming/support contacts not preserved")
    if order == _CH32:
        _require(cpu.get("reset_pullup"), "CH32 reset support not established")
    allocated = cpu["used_gpio"]
    _require(cpu["program_pin"] not in allocated, "programming contact reused as a peripheral")
    buttons = devices.get("buttons", [])
    _require(len(buttons) == requirements["buttons"] and len({b['gpio'] for b in buttons}) == len(buttons)
             and all(b["pullup"] and allocated.get(b["gpio"]) == ["button", b["net"]] for b in buttons),
             "independent momentary input roles not preserved")
    eeproms = devices.get("eeproms", [])
    _require(len(eeproms) == requirements["eeproms"], "requested EEPROM count not preserved")
    if eeproms:
        sda, scl = _TWI_CONTACTS[order]
        switched = "i2c_switch" in devices
        if switched:
            _require(requirements.get("eeprom_path") == "selected-v1", "direct EEPROM bus required")
            _switched_memory_paths(witness, sda, scl)
        endpoints = set()
        for eep in eeproms:
            data, clock = eep["bus"]
            address = int(eep["address"], 16)
            _require(eep["order"] == _EEPROM and eep["wp"] == witness["rails"]["ground"]
                     and data != clock and (switched or (allocated.get(sda) == ["SDA", data]
                                                        and allocated.get(scl) == ["SCL", clock]))
                     and len(eep["pullups"]) == 2
                     and all(eep["pullups"]) and eep["bypass"] and 0x50 <= address <= 0x57
                     and (data, clock, address) not in endpoints,
                     "exact writable EEPROM or independent hardware SDA/SCL/address roles not preserved")
            endpoints.add((data, clock, address))


def _regulation(witness, requirements, supply, ground):
    devices, rails = witness["devices"], witness["rails"]
    expect = requirements["regulators"]
    if not expect:
        return {supply}
    outputs, voltage = rails["output"]
    converters = devices["converters"]
    outlets = {row["outlet"] for row in converters}
    _require(voltage == requirements["vout"] and len(set(outputs)) == len(outputs) == expect
             and len(converters) == expect and len(outlets) == requirements["delivery"]
             and devices["inlet"] not in outlets and {c["pins"][0] for c in converters} == set(outputs),
             "regulated output voltage or independently delivered terminal paths not preserved")
    for converter in converters:
        load, enable, vin, ret, switch, bootstrap = converter["pins"]
        _require(converter["order"] == _BUCK and converter["inductor"] and vin == enable == supply
                 and ret == ground and len({load, vin, ret, switch, bootstrap}) == 5,
                 "converter order, support or supply/return contacts do not match")
    return set(outputs)


def _common(witness, requirements):
    rails, devices = witness["rails"], witness["devices"]
    supply, voltage = rails["input"]
    ground = rails["ground"]
    requested = requirements["vin"]
    _require(devices["inlet"] and supply and ground and supply != ground
             and bool(devices.get("inlet_cc_resistors")) == requirements["usb"],
             "inlet type or supply/return path not preserved")
    if isinstance(requested, list):
        _require(rails["input_range_v"] == requested, "whole requested input range not established")
    else:
        _require(voltage == requested, "input voltage not preserved")
    if requirements["controls"]:
        _program_and_peripherals(witness, requirements)
    load = _regulation(witness, requirements, supply, ground)
    indicators = devices.get("indicators", [])
    rail_leds = [i for i in indicators if i["drive"] in load]
    gpio_leds = [i for i in indicators if i["drive"] not in load]
    _require(len(rail_leds) == requirements["rail_leds"] and len(gpio_leds) == requirements["gpio_leds"]
             and len({i["resistor"] for i in indicators if i["resistor"]}) == len(indicators),
             "indicator count, rail role or independent current limiters not preserved")
    if gpio_leds:
        drivers = Counter(net for role, net in devices["controller"]["used_gpio"].values() if role == "indicator")
        _require(drivers == Counter(i["drive"] for i in gpio_leds) and all(n == 1 for n in drivers.values()),
                 "independent GPIO output roles not preserved")
    if requirements["amps"] is not None:
        total = requirements["amps"] + sum(i["upper_ma"] for i in rail_leds) / 1000
        _require(isclose(witness["current_bound_a"], total, rel_tol=1e-9) and total <= 1,
                 "regulated external load and indicator current reservation not preserved")


def _sensors(witness, requirements):
    devices, rails = witness["devices"], witness["rails"]
    sensors = devices["sensors"]
    _require(len(sensors) == requirements["bmes"] == len({s['ref'] for s in sensors}),
             "requested number of independently reachable sensors not established")
    routes = devices["i2c_segments"]  # Segment -> independently checked controller/bus selection path.
    location = requirements.get("sensor_location", "onboard")
    endpoints = set()
    for sensor in sensors:
        segment = sensor["segment"]
        address = sensor["address"]
        roles = sensor["signals"]
        _require(sensor["order"] == "BME280" and sensor["protocol"] == "i2c"
                 and sensor["location"] == location
                 and sensor["supply_v"] == 3.3 and sensor["return"] == rails["ground"]
                 and roles["SDA"] and roles["SCL"] and roles["SDA"] != roles["SCL"],
                 "sensor exact order, physical location, roles or 3.3 V supply not preserved")
        _require(address in {"0x76", "0x77"} and (segment, address) not in endpoints
                 and routes[segment]["signals"] == roles and routes[segment]["controller_path"],
                 "BME280 address collision or segment not reachable from the controller")
        endpoints.add((segment, address))
    used = {key for key, _ in endpoints}
    _require(len({tuple(routes[key]["controller_path"]) for key in used}) == len(used),
             "multiple I2C segments reuse the same controller selection path")
    if location == "offboard":
        port = devices["sensor_port"]
        _require(port["signals"] == sensors[0]["signals"] and port["return"] == rails["ground"]
                 and port["supply"] == rails["input"][0] and port["ref"]
                 and 0 <= port["cable_capacitance_pf"] <= port["qualified_capacitance_pf"]
                 and port["protection_parts"], "remote connector, cable loading or protection unproved")


def _input_range(witness, requirements):
    lo, hi = requirements["vin"]
    for converter in witness["devices"]["converters"]:
        vmin, vmax = converter["operating_input_range_v"]
        # The brief excludes hot plug, surge and reverse polarity. For that
        # steady-state envelope each exposed contact/component must be rated.
        ratings = converter["input_contact_ratings_v"]
        dissipation = converter["worst_case_dissipation_w"]
        _require(vmin <= lo < hi <= vmax and ratings and min(ratings.values()) >= hi
                 and 0 <= dissipation <= converter["allowable_dissipation_w"]
                 and witness["current_bound_a"] <= converter["output_current_limit_a"],
                 "range ratings, steady-state protection, dissipation or load margin not proved")


def _edge_bank(witness, requirements):
    bank = witness["layout"]["edge_bank"]  # Measurements of the final board, not placement hints.
    outlets = {row["outlet"] for row in witness["devices"]["converters"]}
    _require(bank["edge"] == requirements["edge_bank"]
             and len(bank["members"]) == len(outlets) and set(bank["members"]) == outlets
             and bank["component_clearance_mm"] >= 1 and bank["wiring_approach_mm"] >= 3,
             "requested output bank identity, edge, clearance or wiring access unproved")


def _check_member(witness, requirements, change):
    _common(witness, requirements)
    if change in {"bmes", "sensor_location"}:
        _sensors(witness, requirements)
    elif change == "vin" and isinstance(requirements["vin"], list):
        _input_range(witness, requirements)
    elif change == "edge_bank" and requirements.get("edge_bank"):
        _edge_bank(witness, requirements)


def pair_scores(cases: list[dict], rows: list[dict]) -> list[dict]:
    """Score within one lane; a correct stop passes its row, not a construction pair."""
    groups = {}
    for case in cases:
        if pair := case.get("pair"):
            groups.setdefault(pair, []).append(case)
    observed = {}
    for row in rows:
        observed.setdefault(row["id"], []).append(row)
    scores = []
    for pair, members in groups.items():
        try:
            _require(len(members) == 2 and members[0]["id"] != members[1]["id"],
                     "pair must contain two distinct cases")
            a, b = members
            before, after = a["witness_inputs"], b["witness_inputs"]
            change = a.get("change")
            difference = {key for key in before.keys() | after.keys() if before.get(key) != after.get(key)}
            _require(change == b.get("change") and change in _PAIR_CHANGES and difference == {change},
                     "pair inputs do not isolate the declared change")
            for member in members:
                case_id = member["id"]
                matches = observed.get(case_id, [])
                _require(len(matches) == 1, f"{case_id}: missing or ambiguous outcome")
                row = matches[0]
                _require(row["passed"] is True, f"{case_id}: expected outcome not met")
                _require(member["expected"] in {"construct", "construct_or_stop"}
                         and row["outcome"] == "construct" and row["verified"] is True,
                         f"{case_id}: no independently verified construction")
                _check_member(row["witness"], member["witness_inputs"], change)
        except (KeyError, TypeError, ValueError) as exc:
            reason = str(exc) if isinstance(exc, _Unproved) else f"missing or invalid witness fact: {exc}"
            scores.append(dict(pair=pair, passed=False, reason=reason))
        else:
            scores.append(dict(pair=pair, passed=True,
                               reason="both outcomes, changed requirement and preserved obligations verified"))
    return scores
