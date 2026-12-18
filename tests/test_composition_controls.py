from copy import deepcopy

import pytest

from kicraft.eval.composition_controls import pair_scores, public_cases


def _pair(name):
    return [case for case in public_cases() if case.get("pair") == name]


def _score(cases, *witnesses):
    rows = [dict(id=case["id"], verified=True, passed=True, outcome="construct", witness=witness)
            for case, witness in zip(cases, witnesses)]
    return pair_scores(cases, rows)[0]


def _inlet(vin=3.3):
    return {"rails": {"input": ["VIN", vin], "ground": "GND"}, "devices": {"inlet": "J1"}}


def _cpu(order, program, allocated):
    return {"order": order, "program_pin": program, "header": "J2", "decoupling": "C1",
            "used_gpio": allocated}


def _twi(order, program, data_pin, clock_pin):
    w = _inlet()
    w["devices"].update(
        controller=_cpu(order, program, {data_pin: ["SDA", "DATA"], clock_pin: ["SCL", "CLOCK"]}),
        eeproms=[{"order": "24LC256T-I/SN", "bus": ["DATA", "CLOCK"], "wp": "GND",
                  "address": "0x52", "pullups": [["R1"], ["R2"]], "bypass": "C2"}],
    )
    return w


def _delivery(*outputs, led=False, amps=.25):
    w = _inlet(vin=5)
    w["rails"]["output"] = [list(outputs), 3.3]
    w["devices"]["converters"] = [
        {"order": "AP63203WU-7", "pins": [net, "VIN", "VIN", "GND", f"SW{n}", f"BST{n}"],
         "inductor": f"L{n}", "outlet": f"J{n + 1}"}
        for n, net in enumerate(outputs, 1)
    ]
    if led:
        w["devices"]["indicators"] = [{"drive": outputs[0], "resistor": "R1", "upper_ma": 2.5}]
    w["current_bound_a"] = amps + (.0025 if led else 0)
    return w


def _bme(*assignments):
    w = _inlet()
    w["devices"]["controller"] = _cpu("ATTINY1614-SSNR", "10", {})
    w["devices"]["sensors"] = [
        {"ref": f"U{i + 2}", "order": "BME280", "protocol": "i2c", "location": "onboard",
         "supply_v": 3.3, "return": "GND", "signals": {"SDA": f"D{seg}", "SCL": f"C{seg}"},
         "address": address, "segment": seg}
        for i, (seg, address) in enumerate(assignments)
    ]
    w["devices"]["i2c_segments"] = {
        sensor["segment"]: {"signals": sensor["signals"],
                            "controller_path": ["U1.8", "U1.9", f"U6.CH{sensor['segment']}"]}
        for sensor in w["devices"]["sensors"]
    }
    return w


def test_panel_is_retained_and_direct_input_limit_is_not_guessed_from_runner_results():
    by_id = {case["id"]: case for case in public_cases()}
    assert set(by_id) >= {f"{prefix}{i}" for prefix, count in [("L", 4), ("G", 8), ("I", 7), ("E", 2), ("P", 7)]
                          for i in range(1, count + 1)}
    for case_id, count, outcome in [("G9", 4, "construct"), ("G5", 5, "construct"), ("G8", 6, "reject")]:
        case = by_id[case_id]
        assert any(ob["kind"] == "quantity" and ob["subject"] == "push-button" and ob["minimum"] == count
                   for ob in case["input"]["obligations"])
        assert case["expected"] == outcome
    assert by_id["G8"]["stop"] != by_id["G7"]["stop"]  # Capacity prefilter vs. joint allocation.


@pytest.mark.parametrize(("case_id", "voltage"), [("D1", 5), ("D2", 12)])
def test_direct_delivery_requires_no_invented_target_voltage(case_id, voltage):
    case = next(c for c in public_cases() if c["id"] == case_id)
    source = case["input"]
    assert {o["quantity"]: o["value"] for o in source["obligations"] if o["kind"] == "quantitative"} == {
        "input voltage": voltage,
    }
    assert {s["function"] for s in source["services"]} == {"dc_entry", "dc_delivery"}
    assert not source.get("constraints")


def test_selected_memory_path_requires_explicit_permission_and_independent_contact_evidence(tmp_path):
    from kicraft.eval.composition_benchmark import construct
    from kicraft.eval.composition_controls import _case

    cases = [_case(str(n), "mixed", pair="mixed", change="bmes", controls="ATTINY1614-SSNR",
                   eeproms=2, bmes=n) for n in (1, 3)]
    rows = [construct(case, tmp_path) for case in cases]
    assert not pair_scores(cases, rows)[0]["passed"]
    for case in cases:
        case["witness_inputs"]["eeprom_path"] = "selected-v1"
    rows = [construct(case, tmp_path) for case in cases]
    assert pair_scores(cases, rows)[0]["passed"]
    for mutate in (
        lambda d: d["i2c_segments"]["channel-1"]["controller_path"].__setitem__(-1, "5"),
        lambda d: d["i2c_switch"]["selection"].update(one_hot=False),
        lambda d: d["eeproms"][0].update(address="0x51"),
        lambda d: d["controller"]["used_gpio"].pop("8"),
        lambda d: d["eeproms"][0].update(wp="VIN"),
        lambda d: d["eeproms"][0]["bus"].reverse(),
        lambda d: d["i2c_segments"]["channel-2"]["selected_path_pullups"]["SDA"].update(sink_current_upper_a=.004),
    ):
        damaged = deepcopy(rows)
        mutate(damaged[1]["witness"]["devices"])
        assert not pair_scores(cases, damaged)[0]["passed"]


def test_controller_pin_remapping_preserves_actual_twi_roles_not_net_names():
    cases = _pair("controller-twi")
    old = _twi("ATTINY412-SSN", "6", "4", "5")
    new = _twi("ATTINY1614-SSNR", "10", "8", "9")
    new["devices"]["controller"]["used_gpio"] = {"8": ["SDA", "D"], "9": ["SCL", "C"]}
    new["devices"]["eeproms"][0]["bus"] = ["D", "C"]
    assert _score(cases, old, new)["passed"]
    new["devices"]["eeproms"][0]["bus"].reverse()
    assert not _score(cases, old, new)["passed"]


def test_family_change_requires_support_and_preserves_button_and_indicator_roles():
    cases = _pair("controller-family")
    old, new = _inlet(), _inlet()
    for w, order, programming, button, led in [(old, "ATTINY1614-SSNR", "10", "2", "3"),
                                               (new, "CH32V003F4P6", "18", "1", "2")]:
        w["devices"].update(controller=_cpu(order, programming, {button: ["button", "IN"], led: ["indicator", "OUT"]}),
                            buttons=[{"gpio": button, "net": "IN", "pullup": "R1"}],
                            indicators=[{"drive": "OUT", "resistor": "R2"}])
    assert not _score(cases, old, new)["passed"]
    new["devices"]["controller"]["reset_pullup"] = "R3"
    assert _score(cases, old, new)["passed"]
    new["devices"]["indicators"][0]["drive"] = "VIN"
    assert not _score(cases, old, new)["passed"]


def test_four_bme280s_require_distinct_segment_address_pairs():
    cases = _pair("sensor-count")  # E2 is the four-device member, E3 is the base.
    many = _bme(("A", "0x76"), ("A", "0x77"), ("B", "0x76"), ("B", "0x77"))
    one = _bme(("A", "0x77"))
    assert _score(cases, many, one)["passed"]
    many["devices"]["sensors"][2]["address"] = "0x77"
    assert not _score(cases, many, one)["passed"]


def test_correct_stop_is_not_verified_counterfactual_transfer():
    cases = _pair("sensor-count")
    rows = [
        dict(id="E2", outcome="unsupported", passed=True, verified=False, witness={}),
        dict(id="E3", outcome="construct", passed=True, verified=True, witness=_bme(("A", "0x76"))),
    ]
    score = pair_scores(cases, rows)[0]
    assert not score["passed"] and "no independently verified construction" in score["reason"]


def test_remote_sensor_leaves_a_cable_decision_not_an_onboard_sensor_demand():
    remote = next(c for c in _pair("sensor-location") if c["expected"] == "clarify")
    assert remote["stop"] in remote["input"]["evidence"]["unknowns"][0]["text"]
    assert "BME280" in remote["input"]["named_parts"]
    assert {o.get("protocol") for o in remote["input"]["obligations"] if o["kind"] == "external_interface"} == {"i2c"}
    assert not any(o.get("component_class") == "bme280" for o in remote["input"]["obligations"])


def test_current_unit_equivalence_rejects_dropped_load_and_unverified_rows():
    cases = _pair("current-units")
    limits = [next(o for o in c["input"]["obligations"] if o.get("quantity") == "output current") for c in cases]
    assert [(o["value"], o["unit"], o["relation"]) for o in limits] == [(.25, "A", "minimum"), (250, "mA", "minimum")]
    nominal = _delivery("OUT")
    assert _score(cases, nominal, deepcopy(nominal))["passed"]
    assert not _score(cases, nominal, _delivery("OUT", amps=0))["passed"]
    rows = [dict(id=c["id"], outcome="construct", passed=True, verified=verified, witness=nominal)
            for c, verified in zip(cases, (True, False))]
    assert not pair_scores(cases, rows)[0]["passed"]


def test_range_change_does_not_accept_nominal_voltage_or_inadequate_input_ratings():
    cases = _pair("input-range")  # P3 range, P8 nominal.
    changed, base = _delivery("OUT", led=True), _delivery("OUT", led=True)
    changed["rails"]["input"][1] = 24
    assert not _score(cases, changed, base)["passed"]
    changed["rails"]["input_range_v"] = [21.6, 26.4]
    converter = changed["devices"]["converters"][0]
    converter.update(operating_input_range_v=[4.3, 28], input_contact_ratings_v={"J1": 30, "C1": 25},
                     worst_case_dissipation_w=.2, allowable_dissipation_w=.3, output_current_limit_a=1)
    assert not _score(cases, changed, base)["passed"]
    converter["input_contact_ratings_v"]["C1"] = 50
    assert _score(cases, changed, base)["passed"]


@pytest.mark.parametrize("mutation", [{"members": ["J1", "J3"]}, {"wiring_approach_mm": 2.9}])
def test_final_edge_bank_must_be_the_output_terminals_with_wiring_access(mutation):
    cases = _pair("output-edge-bank")
    base = _delivery("O1", "O2")
    changed = deepcopy(base)
    assert not _score(cases, base, changed)["passed"]
    bank = {"edge": "right", "members": ["J2", "J3"], "component_clearance_mm": 1.1, "wiring_approach_mm": 3.1}
    changed["layout"] = {"edge_bank": bank}
    assert _score(cases, base, changed)["passed"]
    bank.update(mutation)
    assert not _score(cases, base, changed)["passed"]


def test_paraphrase_must_retain_the_indicator_and_isolate_wording():
    cases = _pair("paraphrase")
    a, b = _inlet(vin=5), _inlet(vin=5)
    a["devices"]["indicators"] = [{"drive": "VIN", "resistor": "R1"}]
    assert not _score(cases, a, b)["passed"]
    b["devices"]["indicators"] = [{"drive": "VIN", "resistor": "R7"}]
    assert _score(cases, a, b)["passed"]
    cases[1]["witness_inputs"]["vin"] = 3.3
    assert "isolate" in _score(cases, a, b)["reason"]
