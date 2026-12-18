import json
from copy import deepcopy
from pathlib import Path

import pytest

from kicraft.eval.composition_controls import pair_scores, public_cases
from kicraft.eval.composition_witness import witness


_EVIDENCE = Path(__file__).resolve().parents[1] / "docs/plans/phase-a-2026-12-18"


@pytest.fixture(scope="module")
def phase_a():
    panel = json.loads((_EVIDENCE / "panel.json").read_text())
    return {case["id"]: case for case in panel["cases"]}


def _published(phase_a, case_id):
    case = deepcopy(phase_a[case_id])
    evidence = json.loads((_EVIDENCE / "panel-evidence" / f"{case_id}.json").read_text())
    arch, graph = evidence["architecture"], evidence["graph"]
    return case, arch, graph, witness(case, arch, graph)


def _endpoints(graph):
    return (endpoint for line in graph["connections"] for endpoint in line["endpoints"])


def _remove_contacts(graph, refs, *, pins=None):
    for line in graph["connections"]:
        line["endpoints"] = [ep for ep in line["endpoints"]
                             if not (ep["ref"] in refs and (pins is None or ep["pin"] in pins))]


def _rewire(graph, ref, changes):
    _remove_contacts(graph, {ref}, pins=changes)
    for pin, net in changes.items():
        if net is not None:
            row = next(line for line in graph["connections"] if line["net_name"] == net)
            row["endpoints"].append(dict(ref=ref, pin=pin))


def _fit(graph, ref, mpn, symbol, value, nets):
    graph["parts"].append(dict(ref=ref, mpn=mpn, symbol=symbol, value=value))
    _rewire(graph, ref, {str(pin): net for pin, net in enumerate(nets, 1)})
    return ref


def _fit_pullup(graph, number, supply, signal):
    return _fit(graph, f"R{number}", "RC0603FR-074K7L", "Device:R", "4.7k", (supply, signal))


def _fit_sensor(graph, number, supply, ground, bus, sdo):
    ref = _fit(graph, f"U{number}", "BME280", "bme280-bosch-sensor:BME280", "BME280",
               (ground, supply, *bus, sdo, supply, ground, supply))
    caps = [_fit(graph, f"C{n}", "CL10B104KO8NNNC", "Device:C", "100nF", (supply, ground))
            for n in (number, number + 1)]
    pulls = [_fit_pullup(graph, n, supply, net) for n, net in enumerate(bus, number)]
    graph["recipe_ownership"].append({"refs": [ref, *caps, *pulls]})


def _fit_switch(graph, supply, ground, upstream):
    # Arbitrary net labels, with independently wired physical TSSOP contacts.
    downstream = (("LINE_E", "LINE_B"), ("LINE_A", "LINE_F"))
    reset = "LINE_D"
    graph["connections"].extend(
        dict(net_name=line, endpoints=[]) for line in (reset, *downstream[0], *downstream[1])
    )
    switch = _fit(graph, "U60", "TCA9548APWR", "tca9548a:TCA9548APWR", "TCA9548APWR",
                  (ground, ground, reset, *downstream[0], *downstream[1], *([None] * 4), ground,
                   *([None] * 8), ground, upstream[1], upstream[0], supply))
    graph.setdefault("no_connect_pins", []).extend(
        dict(ref=switch, pin=str(pin)) for pin in (*range(8, 12), *range(13, 21))
    )
    cap = _fit(graph, "C60", "CL10B104KO8NNNC", "Device:C", "100nF", (supply, ground))
    pulls = [_fit_pullup(graph, n, supply, line) for n, line in enumerate((reset, *upstream), 60)]
    graph["recipe_ownership"].append({"refs": [switch, cap, *pulls]})
    return downstream


def _sensor_only_base(case, architecture, graph, eeprom):
    architecture["obligations"] = deepcopy(case["input"]["obligations"])
    architecture["requirements"] = [{"obligations": [fact]} for fact in architecture["obligations"]]
    removable = {eeprom["ref"], eeprom["bypass"], *(r for refs in eeprom["pullups"] for r in refs)}
    _remove_contacts(graph, removable)
    graph["parts"] = [part for part in graph["parts"] if part["ref"] not in removable]
    graph["recipe_ownership"] = [owner for owner in graph["recipe_ownership"] if eeprom["ref"] not in owner["refs"]]


def test_rejects_missing_indicator(phase_a):
    case, architecture, graph, proof = _published(phase_a, "L4")
    missing = proof["devices"]["indicators"][0]["ref"]
    graph["parts"] = [part for part in graph["parts"] if part["ref"] != missing]
    _remove_contacts(graph, {missing})
    with pytest.raises(ValueError, match="indicator count"):
        witness(case, architecture, graph)


def test_rejects_swapped_eeprom_contacts(phase_a):
    case, architecture, graph, proof = _published(phase_a, "I1")
    target = proof["devices"]["eeproms"][0]["ref"]
    for endpoint in _endpoints(graph):
        if endpoint["ref"] == target and endpoint["pin"] in {"5", "6"}:
            endpoint["pin"] = {"5": "6", "6": "5"}[endpoint["pin"]]
    with pytest.raises(ValueError, match="wrong hardware TWI contact"):
        witness(case, architecture, graph)


@pytest.fixture(params=[("I1", "I6", "E1", ("4", "5")), ("I3", "I7", "E3", ("8", "9"))],
                ids=["ATtiny412", "ATtiny1614"])
def bus_base(phase_a, request):
    single, repeated, sensor, pins = request.param
    return _published(phase_a, single), deepcopy(phase_a[repeated]), sensor, pins


@pytest.fixture
def shared_bus(bus_base):
    (single, architecture, graph, proof), repeated, _, _ = bus_base
    existing = {fact["original_obligation_id"] for fact in single["input"]["obligations"]}
    architecture["obligations"].extend(fact for fact in repeated["input"]["obligations"]
                                       if fact["original_obligation_id"] not in existing)
    target = proof["devices"]["eeproms"][0]
    # Duplicate a fitted target and its dedicated bypass, keeping one legal shared pair of pull-ups.
    extra_refs = {target["ref"]: "U20", target["bypass"]: "C20"}
    graph["parts"].extend(dict(part, ref=extra_refs[part["ref"]]) for part in tuple(graph["parts"])
                          if part["ref"] in extra_refs)
    for line in graph["connections"]:
        line["endpoints"].extend(dict(ep, ref=extra_refs[ep["ref"]]) for ep in tuple(line["endpoints"])
                                 if ep["ref"] in extra_refs)
    graph["recipe_ownership"].append({"refs": list(extra_refs.values())})
    return repeated, architecture, graph, extra_refs[target["ref"]], proof


def test_rejects_duplicate_physical_eeprom_address(shared_bus):
    case, architecture, graph, _, _ = shared_bus
    with pytest.raises(ValueError, match="duplicate EEPROM address 0x50"):
        witness(case, architecture, graph)


@pytest.mark.parametrize(("high_straps", "address"), [({"1"}, "0x51"), ({"2", "3"}, "0x56")])
def test_accepts_distinct_physical_eeprom_addresses(shared_bus, high_straps, address):
    case, architecture, graph, target, proof = shared_bus
    supply, _ = proof["rails"]["input"]
    _rewire(graph, target, dict.fromkeys(high_straps, supply))

    eeproms = witness(case, architecture, graph)["devices"]["eeproms"]
    assert {target["address"] for target in eeproms} == {"0x50", address}
    assert eeproms[0]["bus"] == eeproms[1]["bus"]


def test_proves_standalone_sensor_on_public_controller_inputs(bus_base):
    (_, architecture, graph, base), _, sensor_case_id, pins = bus_base
    case = next(case for case in public_cases() if case["id"] == sensor_case_id)
    old_target = base["devices"]["eeproms"][0]
    _sensor_only_base(case, architecture, graph, old_target)

    supply, voltage = base["rails"]["input"]
    ground = base["rails"]["ground"]
    _fit_sensor(graph, 30, supply, ground, old_target["bus"], ground)

    devices = witness(case, architecture, graph)["devices"]
    sensor, = devices["sensors"]
    route = devices["i2c_segments"][sensor["segment"]]
    assert sensor["protocol"] == "i2c"
    assert sensor["location"] == "onboard"
    assert sensor["address"] == "0x76"
    assert (sensor["supply_v"], sensor["return"], sensor["csb"]) == (voltage, ground, supply)
    assert set(sensor["bypasses"]) == {"C30", "C31"}
    assert route["signals"] == sensor["signals"] == dict(zip(("SDA", "SCL"), old_target["bus"]))
    assert route["controller_path"] == [devices["controller"]["ref"], *pins]
    assert [devices["controller"]["used_gpio"][pin] for pin in pins] == [
        [role, sensor["signals"][role]] for role in ("SDA", "SCL")
    ]


@pytest.fixture
def mixed_bus(shared_bus):
    case, architecture, graph, second_eeprom, base = shared_bus
    supply, _ = base["rails"]["input"]
    ground = base["rails"]["ground"]
    bus = base["devices"]["eeproms"][0]["bus"]
    _rewire(graph, second_eeprom, {"1": supply})
    for number, line in enumerate(bus, 20):
        _fit_pullup(graph, number, supply, line)
    _fit_sensor(graph, 30, supply, ground, bus, ground)
    _fit_sensor(graph, 40, supply, ground, bus, supply)

    case["witness_inputs"]["bmes"] = 2
    case["input"]["goal"] += " Fit two independently reachable onboard BME280 I2C sensors."
    case["input"]["named_parts"].append("BME280")
    case["input"]["services"].append(dict(owner="environment", function="i2c_peripheral"))
    sensor = dict(kind="physical", original_obligation_id="environment", component_class="bme280")
    count = dict(kind="quantity", original_obligation_id="environment_count", subject="bme280", minimum=2)
    case["input"]["obligations"].extend((sensor, count))
    architecture["obligations"].extend((sensor.copy(), count.copy()))
    architecture["requirements"].append({"obligations": [sensor.copy()]})
    return case, architecture, graph, base


def test_proves_mixed_repeated_targets_and_aggregate_bias(mixed_bus):
    case, architecture, graph, base = mixed_bus
    proof = witness(case, architecture, graph)
    devices = proof["devices"]
    assert proof["service_counts"]["i2c_peripheral"] == 4
    assert {target["address"] for target in devices["eeproms"]} == {"0x50", "0x51"}
    assert {target["address"] for target in devices["sensors"]} == {"0x76", "0x77"}
    segment, = {target["segment"] for target in devices["sensors"]}
    route = devices["i2c_segments"][segment]
    eeprom = base["devices"]["eeproms"][0]
    for i, (role, line) in enumerate(zip(("SDA", "SCL"), eeprom["bus"])):
        assert route["signals"][role] == line
        pulls = route["pullups"][role]
        expected = {*eeprom["pullups"][i], *(f"R{n + i}" for n in (20, 30, 40))}
        assert set(pulls["refs"]) == expected
        assert pulls["sink_current_upper_a"] == pytest.approx(0.002493015258)
        assert pulls["rise_time_upper_s"] == pytest.approx(1.005533275e-7)
        assert all(set(target["pullups"][i]) == expected for target in devices["eeproms"])


def test_rejects_duplicate_physical_bme280_address(mixed_bus):
    case, architecture, graph, base = mixed_bus
    _rewire(graph, "U40", {"5": base["rails"]["ground"]})
    with pytest.raises(ValueError, match="duplicate BME280 address 0x76"):
        witness(case, architecture, graph)


@pytest.mark.parametrize(("pin", "destination", "reason"), [
    ("1", "supply", "ground contacts"),
    ("2", "ground", "CSB must be tied high"),
    ("3", "scl", "wrong hardware TWI contact"),
    ("4", None, "wrong hardware TWI contact"),
    ("5", "sda", "SDO address strap"),
    ("5", None, "SDO address strap"),
    ("6", "ground", "VDD/VDDIO"),
    ("7", "supply", "ground contacts"),
    ("8", "ground", "VDD/VDDIO"),
])
def test_rejects_wrong_sensor_contacts(mixed_bus, pin, destination, reason):
    case, architecture, graph, base = mixed_bus
    supply, _ = base["rails"]["input"]
    sda, scl = base["devices"]["eeproms"][0]["bus"]
    nets = dict(supply=supply, ground=base["rails"]["ground"], sda=sda, scl=scl)
    _rewire(graph, "U40", {pin: nets.get(destination)})
    with pytest.raises(ValueError, match=reason):
        witness(case, architecture, graph)


def test_rejects_sensor_on_5v_controller_domain(mixed_bus):
    case, architecture, graph, base = mixed_bus
    supply, _ = base["rails"]["input"]
    case["witness_inputs"]["vin"] = architecture["rail_voltages"][supply] = 5
    for obligations in (case["input"]["obligations"], architecture["obligations"],
                        *(requirement["obligations"] for requirement in architecture["requirements"])):
        for fact in obligations:
            if fact.get("quantity") == "input voltage":
                fact["value"] = 5
    with pytest.raises(ValueError, match="VDD/VDDIO need the common 3.3 V rail"):
        witness(case, architecture, graph)


@pytest.mark.parametrize("shared", [False, True], ids=["miswired", "reused"])
def test_rejects_unverified_sensor_bypass(mixed_bus, shared):
    case, architecture, graph, base = mixed_bus
    if shared:
        refs = next(owner["refs"] for owner in graph["recipe_ownership"] if "U40" in owner["refs"])
        refs[refs.index("C41")] = "C30"
    else:
        _rewire(graph, "C41", {"2": base["rails"]["input"][0]})
    with pytest.raises(ValueError, match="BME280 needs 2 dedicated supply bypass"):
        witness(case, architecture, graph)


def test_rejects_extra_pullup_exceeding_total_sink_bound(mixed_bus):
    case, architecture, graph, base = mixed_bus
    sda, _ = base["devices"]["eeproms"][0]["bus"]
    _fit_pullup(graph, 50, base["rails"]["input"][0], sda)
    with pytest.raises(ValueError, match="SDA bias exceeds 3 mA sink bound"):
        witness(case, architecture, graph)


def test_rejects_parallel_pullups_too_weak_for_rise_time_bound(mixed_bus):
    case, architecture, graph, base = mixed_bus
    eeprom = base["devices"]["eeproms"][0]
    weak_pulls = {*eeprom["pullups"][1], "R21", "R31", "R41"}
    for part in graph["parts"]:
        if part["ref"] in weak_pulls:
            part.update(mpn=None, value="68k")
    with pytest.raises(ValueError, match="SCL standard-mode rise-time bound fails"):
        witness(case, architecture, graph)


@pytest.fixture
def segmented_e2(phase_a):
    case = next(case for case in public_cases() if case["id"] == "E2")
    _, architecture, graph, base = _published(phase_a, "I3")
    eeprom, = base["devices"]["eeproms"]
    _sensor_only_base(case, architecture, graph, eeprom)
    supply, _ = base["rails"]["input"]
    ground = base["rails"]["ground"]
    downstream = _fit_switch(graph, supply, ground, eeprom["bus"])
    for number, bus in zip((30, 10), downstream):
        _fit_sensor(graph, number, supply, ground, bus, ground)
        _fit_sensor(graph, number + 10, supply, ground, bus, supply)
    return case, architecture, graph, supply, ground, eeprom["bus"], downstream


def test_segmented_e2_completes_sensor_count_pair(phase_a, segmented_e2):
    e2, architecture, graph, _, _, upstream, downstream = segmented_e2
    e2_proof = witness(e2, architecture, graph)
    devices = e2_proof["devices"]
    switch = devices["i2c_switch"]
    assert switch["address"] == "0x70"
    assert switch["signals"] == dict(zip(("SDA", "SCL"), upstream))
    assert switch["selection"] == dict(one_hot=True, all_off_between_channels=True, stop_after_each_write=True)
    sensors = {(s["segment"], s["address"]) for s in devices["sensors"]}
    assert sensors == {(f"channel-{n}", address) for n in range(2) for address in ("0x76", "0x77")}
    for channel, bus in enumerate(downstream):
        segment = devices["i2c_segments"][f"channel-{channel}"]
        assert segment["signals"] == dict(zip(("SDA", "SCL"), bus))
        assert segment["speed_limit_hz"] == 100_000
        assert segment["capacitance_limit_pf"] == 100
        assert segment["controller_path"] == [
            devices["controller"]["ref"], "8", "9", "U60", "23", "22",
            str(4 + 2 * channel), str(5 + 2 * channel),
        ]
        for offset, role in enumerate(("SDA", "SCL")):
            selected = segment["selected_path_pullups"][role]
            first = (30, 10)[channel]
            assert set(selected["refs"]) == {f"R{n + offset}" for n in (61, first, first + 10)}
            assert selected["sink_current_upper_a"] == pytest.approx(3 * (3.465 - .4) / (4700 * .99))
            assert selected["rise_time_upper_s"] <= 1e-6
            assert selected["remote_low_voltage_upper_v"] <= .49

    e3 = next(case for case in public_cases() if case["id"] == "E3")
    _, architecture, graph, base = _published(phase_a, "I3")
    eeprom, = base["devices"]["eeproms"]
    _sensor_only_base(e3, architecture, graph, eeprom)
    _fit_sensor(graph, 30, base["rails"]["input"][0], base["rails"]["ground"], eeprom["bus"], base["rails"]["ground"])
    rows = [dict(id=case["id"], passed=True, outcome="construct", verified=True, witness=proof)
            for case, proof in ((e2, e2_proof), (e3, witness(e3, architecture, graph)))]
    score, = pair_scores([e2, e3], rows)
    assert score["passed"], score["reason"]


def test_segmented_addresses_are_local_across_target_families(mixed_bus):
    case, architecture, graph, base = mixed_bus
    supply, _ = base["rails"]["input"]
    ground = base["rails"]["ground"]
    eeprom, = base["devices"]["eeproms"]
    bus = eeprom["bus"]
    downstream = _fit_switch(graph, supply, ground, bus)
    for channel, (sda, scl) in enumerate(downstream):
        number = 30 + 10 * channel
        storage = eeprom["ref"] if channel == 0 else "U20"
        _rewire(graph, storage, {"1": ground, "5": sda, "6": scl})
        _rewire(graph, f"U{number}", {"3": sda, "4": scl, "5": ground})
        _rewire(graph, f"R{number}", {"2": sda})
        _rewire(graph, f"R{number + 1}", {"2": scl})
        storage_pulls = eeprom["pullups"] if channel == 0 else [["R20"], ["R21"]]
        for refs, old, new in zip(storage_pulls, bus, (sda, scl)):
            for ref in refs:
                pin = next(ep["pin"] for line in graph["connections"] if line["net_name"] == old
                           for ep in line["endpoints"] if ep["ref"] == ref)
                _rewire(graph, ref, {pin: new})

    proof = witness(case, architecture, graph)
    devices = proof["devices"]
    assert proof["service_counts"]["i2c_peripheral"] == 4
    for channel in range(2):
        key = f"channel-{channel}"
        sensor, = (part for part in devices["sensors"] if part["segment"] == key)
        storage, = (part for part in devices["eeproms"] if part["segment"] == key)
        assert sensor["address"] == "0x76" and storage["address"] == "0x50"
        assert storage["bus"] == list(downstream[channel])
        assert sensor["signals"] == devices["i2c_segments"][key]["signals"]


@pytest.mark.parametrize(("ref", "pin", "destination", "reason"), [
    ("U60", "23", "upstream_scl", "upstream SDA/SCL cross"),
    ("U60", "4", "channel1_sda", "channel 1 is partial, crossed"),
    ("U40", "4", "channel1_scl", "crossed/unverified segment"),
    ("U40", "5", "ground", "duplicate BME280 address 0x76"),
    ("U60", "21", "supply", "address straps must all be grounded"),
    ("U60", "3", "supply", "dedicated RESET signal"),
    ("R60", "2", None, "RESET 4.7k pull-up"),
    ("R61", "2", None, "upstream SDA pull-up missing"),
    ("C60", "2", "supply", "TCA9548A needs 1 dedicated supply bypass"),
    ("U60", "7", None, "channel 1 is partial"),
])
def test_rejects_miswired_segmented_topology(segmented_e2, ref, pin, destination, reason):
    case, architecture, graph, supply, ground, upstream, downstream = segmented_e2
    nets = dict(supply=supply, ground=ground, upstream_scl=upstream[1],
                channel1_sda=downstream[1][0], channel1_scl=downstream[1][1])
    _rewire(graph, ref, {pin: nets.get(destination)})
    with pytest.raises(ValueError, match=reason):
        witness(case, architecture, graph)


def test_rejects_missing_downstream_pullup(segmented_e2):
    case, architecture, graph, *_ = segmented_e2
    _remove_contacts(graph, {"R30", "R40"}, pins={"2"})
    with pytest.raises(ValueError, match="channel-0 SDA pull-up missing"):
        witness(case, architecture, graph)


def test_rejects_unmarked_unused_switch_contact(segmented_e2):
    case, architecture, graph, *_ = segmented_e2
    graph["no_connect_pins"].remove(dict(ref="U60", pin="20"))
    with pytest.raises(ValueError, match="unused channel contacts must be explicit no-connects"):
        witness(case, architecture, graph)


def test_rejects_combined_selected_path_bias_even_with_safe_local_bias(segmented_e2):
    case, architecture, graph, supply, _, _, downstream = segmented_e2
    # Four 4.7k pulls on this line alone stay below 3 mA; the fifth is upstream.
    for n in (80, 81):
        _fit_pullup(graph, n, supply, downstream[0][0])
    with pytest.raises(ValueError, match="channel-0 selected-path SDA bias exceeds 3 mA"):
        witness(case, architecture, graph)


def test_rejects_overloaded_rail(phase_a):
    case, architecture, graph, _ = _published(phase_a, "P5")
    case["witness_inputs"]["amps"] = 1.0
    requirements = [case["input"]["obligations"], architecture["obligations"],
                    *(row["obligations"] for row in architecture["requirements"])]
    for obligations in requirements:
        for obligation in obligations:
            if obligation.get("quantity") == "output current":
                obligation["value"] = 1.0
    with pytest.raises(ValueError, match="exceeds 1 A"):
        witness(case, architecture, graph)


def test_rejects_dropped_quantity_constraint_even_with_correct_graph(phase_a):
    case, architecture, graph, _ = _published(phase_a, "G6")
    architecture["obligations"] = [row for row in architecture["obligations"] if row.get("subject") != "push-button"]
    with pytest.raises(ValueError, match="architecture dropped.*required fact"):
        witness(case, architecture, graph)


def test_rejects_lower_witness_count_than_typed_input(phase_a):
    case, architecture, graph, _ = _published(phase_a, "L4")
    case["witness_inputs"]["rail_leds"] -= 1
    with pytest.raises(ValueError, match="input quantity obligations.*independent service counts"):
        witness(case, architecture, graph)


def test_preserves_equivalent_typed_units(phase_a):
    case, architecture, graph, original = _published(phase_a, "P5")
    case["witness_inputs"].update(units="mA", wording="paraphrase")
    case["input"]["goal"] = "Deliver at least 990 mA at 3.3 V from 5 V with the named buck and two rail LEDs."
    current = next(row for row in case["input"]["obligations"] if row.get("quantity") == "output current")
    current.update(unit="mA", value=990)

    assert witness(case, architecture, graph)["current_bound_a"] == original["current_bound_a"]

    current["value"] = 991
    with pytest.raises(ValueError, match="input electrical facts"):
        witness(case, architecture, graph)


def test_rejects_scope_gap_even_with_correct_electrical_graph(phase_a):
    case, architecture, graph, _ = _published(phase_a, "I1")
    case["witness_inputs"]["sensor_location"] = "offboard"
    with pytest.raises(ValueError, match="unverified witness predicates: sensor_location"):
        witness(case, architecture, graph)


@pytest.mark.parametrize("label", ["direct", "supply"])
def test_direct_delivery_uses_distinct_positive_and_return_contacts(phase_a, label):
    sessions = json.loads((_EVIDENCE / "sessions.json").read_text())
    session = next(row for row in sessions if row["case"] == label)
    source = session["intent"]
    _, _, reference, _ = _published(phase_a, "L4")
    by_order = {part.get("lcsc"): part for part in reference["parts"] if part.get("lcsc")}
    contacts = session["contacts"]
    refs = dict.fromkeys(endpoint["ref"] for line in contacts for endpoint in line["endpoints"])
    graph = {"parts": [dict(by_order[order], ref=ref) for ref, order in zip(refs, session["orders"], strict=True)],
             "connections": contacts}
    predicates = dict(phase_a["L4"]["witness_inputs"], vin=session["vin"], rail_leds=0, delivery=1)
    architecture = {"rail_voltages": {"GND": 0, "VIN": session["vin"]}, "obligations": source["obligations"],
                    "requirements": [{"obligations": [row]} for row in source["obligations"]]}
    case = {"input": source, "witness_inputs": predicates}

    proof = witness(case, architecture, graph)
    assert proof["rails"]["output"] == [["VIN"], session["vin"]]
    assert {proof["devices"]["inlet"], *proof["devices"]["delivery"]} == refs.keys()
    for endpoint in _endpoints(graph):
        if endpoint["ref"] in proof["devices"]["delivery"]:
            endpoint["pin"] = {"1": "2", "2": "1"}[endpoint["pin"]]
    with pytest.raises(ValueError, match="direct delivery terminal polarity"):
        witness(case, architecture, graph)
