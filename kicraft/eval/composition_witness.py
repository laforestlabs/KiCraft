"""Independent electrical contact witness for the public composition envelope.

The reviewed predicates and typed intent are the requirements, not the solver's
claims. This proves a bounded schematic/BOM construction, not PCB locality,
thermal behavior, firmware, transient protection, or interpretation of prose.
"""
from collections import Counter, defaultdict
from math import isfinite
import re


_EEPROM = "24LC256T-I/SN"
_BME = "BME280"
_I2C_BYPASS = "CL10B104KO8NNNC"
_I2C_4K7 = "RC0603FR-074K7L"
_I2C_ROLES = ("SDA", "SCL")
_I2C_SPEED_HZ = 100_000
_I2C_CAPACITANCE_PF = 100
_I2C_RISE_FACTOR = .8473 * _I2C_CAPACITANCE_PF * 1e-12
_SWITCH = "TCA9548APWR"
_SWITCH_UPSTREAM = ("23", "22")
_SWITCH_CHANNELS = (
    ("4", "5"), ("6", "7"), ("8", "9"), ("10", "11"),
    ("13", "14"), ("15", "16"), ("17", "18"), ("19", "20"),
)
# TI SCPS207H §§5.5–5.6: 30 Ω max at VCC=3–3.6 V, VO=0.4 V.
_SWITCH_ON_OHMS = 30
_SWITCH_SUPPLY_MAX_V = 3.465  # Upper end of the reviewed 3.3 V ±5% domain.
_BUCK = "AP63203WU-7"
_TERMINAL = "WJ126V-5.0-02P-14-00A"
_USB = "TYPE-C-31-M-12"
_BUTTON = "KMR232NGULCLFS"
_LED = "LTST-C190KGKT"
_TINY = {
    "ATTINY412-SSN": ("8", "6", ("4", "5"), ("2", "3", "4", "5", "7")),
    "ATTINY1614-SSNR": ("14", "10", ("8", "9"), (*map(str, range(2, 10)), "11", "12", "13")),
}
_COUNTS = ("buttons", "gpio_leds", "rail_leds", "eeproms", "delivery", "regulators", "bmes")
_OPERANDS = {"vin", "vout", "amps", "usb", "controls", *_COUNTS}
_RESISTANCE = re.compile(r"(\d+(?:\.\d+)?)\s*([kK]?)\s*(?:\s+(\d+(?:\.\d+)?)%)?")
_FIXED_RESISTORS = {_I2C_4K7: 4700, "RC0603FR-075K1L": 5100}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _number(value):
    return type(value) in (int, float) and isfinite(value)


def _rows(value, name):
    _require(isinstance(value, list) and all(isinstance(row, dict) for row in value), f"missing/invalid {name}")
    return value


def _orders(value):
    _require(isinstance(value, list) and all(map(_text, value)), "invalid named parts")
    return {part.strip().upper() for part in value}


def _fact(row):
    """Normalize only obligation shapes this witness actually knows how to check."""
    kind = row.get("kind")
    base = {"kind", "original_obligation_id"}
    fields = {k for k, v in row.items() if v is not None} - base
    if kind == "physical" and fields == {"component_class"} and _text(row["component_class"]):
        return kind, row["component_class"]
    if kind == "quantity" and fields == {"subject", "minimum"}:
        subject, count = row["subject"], row["minimum"]
        if _text(subject) and type(count) is int and count >= 1:
            return kind, subject, count
    if kind == "quantitative" and fields == {"quantity", "relation", "unit", "value"}:
        quantity, relation, unit, value = (row[key] for key in ("quantity", "relation", "unit", "value"))
        for q, r, base_unit in (("input voltage", "equal", "V"), ("output voltage", "equal", "V"),
                                ("output current", "minimum", "A")):
            if (quantity, relation) == (q, r) and _number(value) and unit in (base_unit, "m" + base_unit):
                return kind, quantity, value if unit == base_unit else value / 1000
    raise ValueError(f"unverified obligation: {row}")


def _facts(rows, name):
    result = {}
    for row in _rows(rows, name):
        key = row.get("original_obligation_id")
        _require(_text(key) and key not in result, f"missing or duplicate obligation in {name}")
        result[key] = _fact(row)
    return result


def _requirements(case, architecture):
    p = case.get("witness_inputs")
    source = case.get("input")
    _require(isinstance(p, dict) and isinstance(source, dict) and _text(source.get("goal")),
             "missing reviewed input or independent witness predicates")
    _require(_OPERANDS <= p.keys(), "missing independent witness predicates")
    extra = p.keys() - _OPERANDS - {"named", "units", "wording", "eeprom_path"}
    if "eeprom_path" in p:
        _require(p["eeprom_path"] == "selected-v1" and p["eeproms"]
                 and re.search(r"\bsegments allowed\b", source["goal"], re.I)
                 and not re.search(r"\b(?:direct(?:ly)?|unswitched|simultaneous\w*|no|not|without)\b",
                                   source["goal"], re.I), "unverified EEPROM path permission")
    _require(not extra, f"unverified witness predicates: {', '.join(sorted(extra))}")
    _require(p.get("wording") in (None, "paraphrase"), "unverified wording control")
    _require(not source.get("constraints") and not source.get("assumptions") and source.get("form_factor") is None,
             "unverified untyped constraint, operating assumption or board form factor")
    evidence = source.get("evidence")
    _require(evidence is None or (isinstance(evidence, dict) and not any(evidence.values())),
             "unverified requirement evidence outside the reviewed predicates")
    _require(all(type(p[key]) is int and p[key] >= 0 for key in _COUNTS) and type(p["usb"]) is bool,
             "invalid independent service counts")
    vin, vout, amps = (p[key] for key in ("vin", "vout", "amps"))
    _require(_number(vin) and 0 < vin <= 28, "unverified input voltage or operating range")
    _require(not p["usb"] or vin == 5, "unverified voltage for power-only USB-C inlet")
    if p["regulators"]:
        _require(p["delivery"] == p["regulators"] and vout == 3.3,
                 "unverified regulated delivery topology or output voltage")
    else:
        _require(vout is None, "unverified output voltage without a qualified converter")
        if p["delivery"]:
            _require(not (p["usb"] or p["controls"] or p["buttons"] or p["rail_leds"] or p["gpio_leds"]
                          or p["eeproms"] or p["bmes"]), "unverified direct delivery with another service or load")
    _require(amps is None or (_number(amps) and amps > 0 and p["delivery"] == p["regulators"] == 1),
             "unverified external load or branch allocation")
    controller = p["controls"]
    _require(controller is None or (_text(controller) and controller in _TINY),
             "unverified controller contact map")
    _require(controller or not (p["buttons"] or p["gpio_leds"] or p["eeproms"] or p["bmes"]),
             "controller required for GPIO or I2C services")

    roles = {
        ("dc_entry", "usb-c-receptacle" if p["usb"] else "screw-terminal"): 1,
        ("dc_delivery", "screw-terminal"): p["delivery"],
        ("regulation", "voltage-regulator"): p["regulators"],
        ("controller", "microcontroller"): int(controller is not None),
        ("digital_input", "push-button"): p["buttons"],
        ("logic_indicator", "led-0603"): p["gpio_leds"],
        ("power_indicator", "led-0603"): p["rail_leds"],
        ("i2c_peripheral", "i2c-eeprom-256k"): p["eeproms"],
        ("i2c_peripheral", "bme280"): p["bmes"],
    }
    source_rows = source.get("obligations")
    required = _facts(source_rows, "input obligations")
    if "units" in p:
        _require(any(row.get("unit") == p["units"] for row in source_rows if row["kind"] == "quantitative"),
                 "input does not contain the declared unit control")
    physical = {key: fact[1] for key, fact in required.items() if fact[0] == "physical"}
    services = {}
    for row in _rows(source.get("services"), "input services"):
        owner, function = row.get("owner"), row.get("function")
        _require(set(row) == {"owner", "function"} and _text(owner) and owner in physical
                 and owner not in services and _text(function) and (function, physical[owner]) in roles,
                 f"unverified service or missing unique physical owner: {row}")
        services[owner] = function
    _require(physical.keys() == services.keys()
             and Counter((function, physical[owner]) for owner, function in services.items())
             == Counter(role for role, count in roles.items() if count),
             "input physical obligations/service roles do not match independent predicates")
    _require(Counter(fact[1:] for fact in required.values() if fact[0] == "quantity")
             == Counter((component, count) for (_, component), count in roles.items() if count > 1),
             "input quantity obligations do not match independent service counts")
    quantities = {"input voltage": vin, "output voltage": vout, "output current": amps}
    _require(Counter(fact[1:] for fact in required.values() if fact[0] == "quantitative")
             == Counter((quantity, value) for quantity, value in quantities.items() if value is not None),
             "input electrical facts do not match independent predicates")
    orders = _orders(p.get("named", []))
    orders.update(order for order in (controller, _BUCK if p["regulators"] else None,
                                      _EEPROM if p["eeproms"] else None, _BME if p["bmes"] else None) if order)
    _require(_orders(source.get("named_parts", [])) == orders, "input named parts do not match independent predicates")

    retained = _facts(architecture.get("obligations"), "architecture obligations")
    _require(retained == required, "architecture dropped, changed, or added a required fact")
    owned = set()
    for row in _rows(architecture.get("requirements"), "architecture requirements"):
        for key, fact in _facts(row.get("obligations", []), "owned architecture obligations").items():
            _require(required.get(key) == fact, f"architecture requirement changed or added obligation {key}")
            owned.add(key)
    _require(all(key in owned for key, fact in required.items() if fact[0] != "quantity"),
             "architecture requirement dropped ownership of a required fact")
    counts = Counter()
    for (role, _), count in roles.items():
        if count:
            counts[role] += count
    return p, orders, sorted(required), dict(counts)


class _Contacts:
    def __init__(self, graph):
        self.parts = {}
        self.orders = defaultdict(list)
        self.resistors = []
        self.pins = defaultdict(dict)
        self.nets = defaultdict(set)
        self.no_connects = defaultdict(set)
        self.checked = {}
        for part in _rows(graph.get("parts"), "graph parts"):
            ref = part.get("ref")
            _require(_text(ref) and ref not in self.parts, "missing/duplicate BOM reference")
            self.parts[ref] = part
            order = part.get("mpn")
            _require(order is None or isinstance(order, str), f"invalid order identity on {ref}")
            if order:
                self.orders[order.upper()].append(ref)
            if part.get("symbol") == "Device:R":
                self.resistors.append(ref)
        for line in _rows(graph.get("connections"), "graph connections"):
            net = line.get("net_name")
            _require(_text(net), "missing graph net name")
            for endpoint in _rows(line.get("endpoints"), "net endpoints"):
                ref, pin = self._endpoint(endpoint)
                _require(self.pins[ref].setdefault(pin, net) == net, f"{ref}/{pin} is connected to multiple nets")
                self.nets[net].add((ref, pin))
        for endpoint in _rows(graph.get("no_connect_pins", []), "no-connect pins"):
            ref, pin = self._endpoint(endpoint)
            _require(pin not in self.pins[ref], f"{ref}/{pin} is connected and marked no-connect")
            self.no_connects[ref].add(pin)
        self.owners = _rows(graph.get("recipe_ownership", []), "recipe ownership")

    def _endpoint(self, endpoint):
        ref, pin = endpoint.get("ref"), endpoint.get("pin")
        _require(_text(ref) and ref in self.parts and (_text(pin) or type(pin) is int),
                 f"invalid graph endpoint: {endpoint}")
        return ref, str(pin)

    def contacts(self, ref, *pins):
        return [self.pins[ref].get(str(pin)) for pin in pins]

    def mark(self, ref, *pins):
        self.checked.setdefault(ref, set()).update(map(str, pins))

    def across(self, refs, a, b):
        return (ref for ref in refs if set(self.contacts(ref, 1, 2)) == {a, b})

    def owned(self, ref):
        owners = []
        for row in self.owners:
            refs = row.get("refs")
            _require(isinstance(refs, list) and all(map(_text, refs)), "invalid recipe references")
            if ref in refs:
                owners.append(refs)
        return set(_one(owners, f"uniquely owned support for {ref}"))

    def assert_covered(self):
        for ref in self.parts:
            _require(ref in self.checked and self.pins[ref].keys() <= self.checked[ref],
                     f"unverified BOM part or contact on {ref}")

    def resistance(self, ref):
        part = self.parts[ref]
        value = part.get("value")
        match = _RESISTANCE.fullmatch(value) if isinstance(value, str) else None
        _require(match, f"unrecognized resistance on {ref}: {value!r}")
        nominal = float(match[1]) * (1000 if match[2] else 1)
        order = part.get("mpn")
        fixed = _FIXED_RESISTORS.get(order.upper()) if order else None
        if order:
            _require(fixed == nominal and (match[3] is None or float(match[3]) == 1),
                     f"unverified resistance order or value on {ref}")
        tolerance = float(match[3]) / 100 if match[3] is not None else (.01 if fixed else .05)
        _require(_number(nominal) and nominal > 0 and 0 <= tolerance < 1, f"invalid resistance on {ref}")
        self.mark(ref, 1, 2)
        return nominal, nominal * (1 - tolerance), nominal * (1 + tolerance)


def _one(refs, label):
    entries = iter(refs)
    first = next(entries, None)
    _require(first is not None and next(entries, None) is None, f"{label}: expected exactly one")
    return first


def _inlet(board, levels, p, devices):
    terminals = board.orders[_TERMINAL]
    _require(len(terminals) == int(not p["usb"]) + p["delivery"], "wrong input/output terminal count")
    if p["usb"]:
        inlet = _one(board.orders[_USB], "power-only USB-C inlet")
        supply, supply_b, ground, ground_b, cc1, cc2 = board.contacts(inlet, "A4B9", "B4A9", "A1B12", "B1A12", "A5", "B5")
        nets = {supply, ground, cc1, cc2}
        _require(supply == supply_b and ground == ground_b and None not in nets and len(nets) == 4,
                 "USB-C VBUS/GND contacts and separate CC1/CC2 required")
        devices["inlet_cc_resistors"] = rds = []
        for cc, pin in ((cc1, "A5"), (cc2, "B5")):
            rd = _one(board.across(board.resistors, cc, ground), "USB-C CC Rd")
            _, lo, hi = board.resistance(rd)
            _require(4950 <= lo <= hi <= 5250 and len(board.nets[cc]) == 2,
                     f"incorrect or shared USB-C CC Rd at {pin}")
            rds.append(rd)
        shell = set(board.contacts(inlet, 1, 2, 3, 4))
        _require(len(shell) == 1 or shell <= {None, ground}, "unverified USB-C shield contacts")
        shield = shell - {None, ground}
        _require(not shield or (shield.isdisjoint(nets) and len(board.nets[next(iter(shield))]) == 4),
                 "USB-C shield tied to an unverified circuit")
        board.mark(inlet, "A4B9", "B4A9", "A1B12", "B1A12", "A5", "B5", 1, 2, 3, 4)
    elif p["delivery"] and not p["regulators"]:
        # On a direct shared rail the identical terminals are electrically interchangeable.
        inlet, *outlets = sorted(terminals)
        supply, ground = board.contacts(inlet, 1, 2)
        for outlet in outlets:
            _require(board.contacts(outlet, 1, 2) == [supply, ground],
                     "direct delivery terminal polarity or return mismatch")
            board.mark(outlet, 1, 2)
        board.mark(inlet, 1, 2)
        devices["delivery"] = outlets
    else:
        inlet = _one((ref for ref in terminals if levels.get(board.contacts(ref, 1)[0]) == p["vin"]),
                     "input terminal with required voltage")
        supply, ground = board.contacts(inlet, 1, 2)
        board.mark(inlet, 1, 2)
    _require(supply and ground and supply != ground and levels.get(supply) == p["vin"] and levels.get(ground) == 0,
             "wrong or missing inlet voltage/return on actual contacts")
    devices.update(inlet=inlet, inlet_kind="usb-c-receptacle" if p["usb"] else "screw-terminal")
    return supply, ground


def _converters(board, levels, p, supply, ground, devices):
    converters = board.orders[_BUCK]
    _require(len(converters) == p["regulators"], "wrong converter MPN or count")
    outputs = []
    for ref in converters:
        out, enable, vin, ret, sw, bst = board.contacts(ref, 1, 2, 3, 4, 5, 6)
        nets = {out, ground, supply, sw, bst}
        _require(enable == vin == supply and ret == ground and None not in nets and len(nets) == 5,
                 "converter contact or power-path mismatch")
        _require(out not in outputs and 4.3 <= p["vin"] <= 28 and levels.get(out) == p["vout"],
                 "converter output paralleled or voltage envelope mismatch")
        owned = board.owned(ref)
        inductor = _one(board.across((r for r in board.orders["FXL0630-4R7-M"] if r in owned), sw, out),
                        "converter inductor from SW to output")
        board.mark(inductor, 1, 2)
        caps = []
        bootstrap = []
        for order, a, b, count in (("C3225X7R1H226M250AC", supply, ground, 3),
                                    ("CL10B104KB8NNNC", supply, ground, 1),
                                    ("EMK316BB7226ML-T", out, ground, 2),
                                    ("CL10B104KB8NNNC", bst, sw, 1)):
            fitted = list(board.across((r for r in board.orders[order] if r in owned and r not in board.checked), a, b))
            _require(len(fitted) >= count, f"missing reviewed converter capacitor path {a}/{b}: {order}")
            for cap in fitted:
                board.mark(cap, 1, 2)
            caps.extend(fitted)
            if a == bst:
                bootstrap = fitted
        _require({r for r, _ in board.nets[bst]} == {ref, *bootstrap}
                 and {r for r, _ in board.nets[sw]} == {ref, inductor, *bootstrap},
                 "converter switch/bootstrap nets are shared or have unverified loads")
        outlet = _one((r for r in board.orders[_TERMINAL] if board.contacts(r, 1, 2) == [out, ground]),
                      "output terminal on converted rail")
        board.mark(outlet, 1, 2)
        board.mark(ref, 1, 2, 3, 4, 5, 6)
        outputs.append(out)
        devices.setdefault("delivery", []).append(outlet)
        devices.setdefault("converters", []).append(dict(ref=ref, order=_BUCK, pins=[out, enable, vin, ret, sw, bst],
                                                          inductor=inductor, capacitors=caps, outlet=outlet))
    return outputs


class _Controller:
    def __init__(self, board, order, supply, ground, voltage, devices):
        self.board, self.supply, self.ground = board, supply, ground
        self.ref = ref = _one(board.orders[order], "exact controller MPN")
        return_pin, program_pin, self.i2c_pins, self.gpio_pins = _TINY[order]
        vdd, ret, self.program = board.contacts(ref, 1, return_pin, program_pin)
        _require(1.8 <= voltage <= 5.5 and vdd == supply and ret == ground and self.program not in (None, ground, supply),
                 "controller voltage, return or UPDI contact is wrong")
        header = _one((r for r in board.orders["68000-404HLF"] if board.contacts(r, 1, 2, 3) == [supply, self.program, ground]),
                      "UPDI supply/program/ground header")
        _require(board.contacts(header, 4) == [None] and len(board.nets[self.program]) == 2,
                 "UPDI header fourth pin must be NC and programming signal dedicated")
        bypass = _one(board.across(board.orders["C0603C104K5RACTU"], supply, ground), "controller bypass")
        board.mark(ref, 1, return_pin, program_pin)
        board.mark(header, 1, 2, 3)
        board.mark(bypass, 1, 2)
        self.used = {}
        devices["controller"] = dict(ref=ref, order=order, header=header, decoupling=bypass,
                                     used_gpio=self.used, program_pin=program_pin)

    def allocate(self, net, role, fixed=None):
        _require(net not in (None, self.supply, self.ground, self.program), f"{role} must have its own signal")
        pin = _one((pin for pin in self.gpio_pins if self.board.contacts(self.ref, pin) == [net]),
                   f"{role} needs a unique physical GPIO on {net}")
        _require(pin not in self.used and (fixed is None or pin == fixed),
                 f"{role} overlaps a reserved GPIO or wrong hardware TWI contact")
        self.used[pin] = [role, net]
        self.board.mark(self.ref, pin)
        return pin


def _buttons(board, count, supply, ground, controller, devices):
    buttons = board.orders[_BUTTON]
    _require(len(buttons) == count, "missing or extra momentary push buttons")
    for ref in buttons:
        signal, ret = board.contacts(ref, 1, 2)
        _require(ret == ground, "button has no ground return")
        pin = controller.allocate(signal, "button")
        pull = _one(board.across(board.resistors, signal, supply), "external button pull-up")
        _, lo, hi = board.resistance(pull)
        _require(8000 <= lo <= hi <= 12000, "button pull-up outside reviewed bounds")
        board.mark(ref, 1, 2)
        devices.setdefault("buttons", []).append(dict(ref=ref, order=_BUTTON, gpio=pin, net=signal, pullup=pull))


def _indicators(board, p, rails, ground, controller, devices, rail_amperes):
    indicators = board.orders[_LED]
    _require(len(indicators) == p["gpio_leds"] + p["rail_leds"], "indicator count or exact part mismatch")
    rail_count = gpio_count = 0
    for ref in indicators:
        cathode, anode = board.contacts(ref, 1, 2)
        _require(cathode == ground and anode not in (None, ground) and anode not in rails,
                 "LED polarity or internal series node wrong")
        _require(len(board.nets[anode]) == 2, "LED must have a dedicated series node")
        limiter = _one((r for r in board.resistors if anode in board.contacts(r, 1, 2)), "LED current limiter")
        a, b = board.contacts(limiter, 1, 2)
        drive = b if a == anode else a
        _require(drive not in (None, ground), "LED drive is missing")
        on_rail = drive in rails
        if on_rail:
            rail_count += 1
        else:
            _require(p["gpio_leds"], "rail LED not tied to required source")
            controller.allocate(drive, "indicator")
            gpio_count += 1
        voltage = rails[drive] if on_rail else p["vin"]
        nominal_r, minimum_r, _ = board.resistance(limiter)
        nominal = (voltage - 2.0) / nominal_r
        ceiling = voltage / minimum_r
        _require(.0007 <= nominal <= .0013, "LED nominal current does not track source voltage")
        _require(ceiling <= .004, "LED worst-case current exceeds reviewed drive envelope")
        if on_rail:
            rail_amperes[drive] += ceiling
        board.mark(ref, 1, 2)
        devices.setdefault("indicators", []).append(dict(ref=ref, order=_LED, resistor=limiter, ohms=nominal_r, drive=drive,
                                                         nominal_ma=nominal * 1000, upper_ma=ceiling * 1000))
    _require((rail_count, gpio_count) == (p["rail_leds"], p["gpio_leds"]), "rail versus GPIO indicator roles lost")


def _target_bypasses(board, ref, supply, ground, count, label):
    owned = board.owned(ref)
    refs = list(board.across(
        (r for r in board.orders[_I2C_BYPASS] if r in owned and board.parts[r].get("symbol") == "Device:C"),
        supply, ground,
    ))
    _require(len(refs) == count and all(r not in board.checked for r in refs),
             f"{label} needs {count} dedicated supply bypass capacitor(s) on {ref}")
    for cap in refs:
        board.mark(cap, 1, 2)
    return refs


def _eeprom_contacts(board, ref, supply, ground, voltage):
    a0, a1, a2, ret, _, _, wp, power = board.contacts(ref, *range(1, 9))
    _require(ret == wp == ground and power == supply and 2.5 <= voltage <= 5.5,
             "EEPROM supply/GND/WP contact mismatch")
    straps = [a0, a1, a2]
    _require(all(strap in (ret, power) for strap in straps), "unverified EEPROM address straps")
    address = 0x50 + sum((strap == power) << bit for bit, strap in enumerate(straps))
    return address, dict(straps=straps, wp=wp)


def _bme_contacts(board, ref, supply, ground, voltage):
    ret, csb, _, _, sdo, vddio, ret2, vdd = board.contacts(ref, *range(1, 9))
    _require(voltage == 3.3 and vdd == vddio == supply and ret == ret2 == ground,
             "BME280 VDD/VDDIO need the common 3.3 V rail and both ground contacts")
    _require(csb == vddio, "BME280 CSB must be tied high to VDDIO for I2C")
    _require(sdo in (ground, vddio), "unverified BME280 SDO address strap")
    return (0x76 if sdo == ground else 0x77), {
        "protocol": "i2c", "location": "onboard", "supply": supply, "supply_v": voltage,
        "return": ret, "csb": csb, "sdo": sdo,
    }


def _i2c_pullups(board, line, supply, voltage, role, endpoints, *, fixed=False):
    refs = list(board.across(board.resistors, supply, line))
    _require(refs, f"I2C bus {role} pull-up missing")
    if fixed:
        _require(len(refs) == 1 and refs[0] in board.orders[_I2C_4K7],
                 f"I2C bus {role} needs one exact 4.7k pull-up")
    low_g = high_g = 0.0
    for ref in refs:
        _, lo, hi = board.resistance(ref)
        low_g += 1 / hi
        high_g += 1 / lo
        endpoints.add((ref, "1" if board.pins[ref]["1"] == line else "2"))
    _require(board.nets[line] == endpoints, f"I2C bus {role} has unverified contacts")
    rise = _I2C_RISE_FACTOR / low_g
    sink = (voltage - .4) * high_g
    _require(rise <= 1e-6, f"I2C bus {role} standard-mode rise-time bound fails at 100 pF")
    _require(sink <= .003, f"I2C bus {role} bias exceeds 3 mA sink bound")
    return dict(refs=refs, rise_time_upper_s=rise, sink_current_upper_a=sink)


class _I2CSegment:
    def __init__(self, key, bus, ref, pins, path):
        self.key = key
        self.bus = bus
        self.endpoints = [{(ref, pin)} for pin in pins]
        self.addresses = set()
        self.eeproms = []
        self.proof = dict(signals=dict(zip(_I2C_ROLES, bus)), controller_path=path,
                          speed_limit_hz=_I2C_SPEED_HZ, capacitance_limit_pf=_I2C_CAPACITANCE_PF)

    def check_pullups(self, board, supply, voltage, *, fixed=False):
        prefix = "upstream " if fixed else "" if self.key == "main" else f"{self.key} "
        self.proof["pullups"] = pulls = {
            role: _i2c_pullups(board, line, supply, voltage, prefix + role, members, fixed=fixed)
            for role, line, members in zip(_I2C_ROLES, self.bus, self.endpoints)
        }
        if self.eeproms:
            refs = [pulls[role]["refs"] for role in _I2C_ROLES]
            for target in self.eeproms:
                target["pullups"] = refs
        return pulls


def _switch_segments(board, supply, ground, voltage, controller, upstream, devices):
    ref = _one(board.orders[_SWITCH], "exact TCA9548A switch")
    straps = board.contacts(ref, 1, 2, 21)
    ret, vdd, reset = board.contacts(ref, 12, 24, 3)
    _require(voltage == 3.3 and vdd == supply and ret == ground, "TCA9548A needs the common 3.3 V rail and ground")
    _require(straps == [ground] * 3, "TCA9548A address straps must all be grounded (0x70)")
    _require(tuple(board.contacts(ref, *_SWITCH_UPSTREAM)) == upstream.bus,
             "TCA9548A upstream SDA/SCL cross or miss the hardware TWI contacts")

    signal_nets = {None, supply, ground, controller.program, *upstream.bus}
    _require(reset not in signal_nets, "TCA9548A requires a dedicated RESET signal")
    signal_nets.add(reset)
    pullup = _one(board.across(board.resistors, supply, reset), "TCA9548A RESET 4.7k pull-up")
    _require(pullup in board.orders[_I2C_4K7] and len(board.nets[reset]) == 2,
             "TCA9548A RESET needs one exact 4.7k pull-up and no other contacts")
    board.resistance(pullup)
    bypass, = _target_bypasses(board, ref, supply, ground, 1, "TCA9548A")
    board.mark(ref, 1, 2, 3, 12, 21, 24, *_SWITCH_UPSTREAM)
    for members, pin in zip(upstream.endpoints, _SWITCH_UPSTREAM):
        members.add((ref, pin))
    pulls = upstream.check_pullups(board, supply, _SWITCH_SUPPLY_MAX_V, fixed=True)

    segments = {}
    unused = set()
    for channel, pins in enumerate(_SWITCH_CHANNELS):
        bus = tuple(board.contacts(ref, *pins))
        if bus == (None, None):
            unused.update(pins)
            continue
        _require(not unused and not signal_nets.intersection(bus) and bus[0] != bus[1],
                 f"TCA9548A channel {channel} is partial, crossed, shorted or outside the first used channels")
        signal_nets.update(bus)
        key = f"channel-{channel}"
        path = [*upstream.proof["controller_path"], ref, *_SWITCH_UPSTREAM, *pins]
        segment = _I2CSegment(key, bus, ref, pins, path)
        segment.proof["channel"] = channel
        segments[bus] = segment
        board.mark(ref, *pins)
    _require(2 <= len(segments) <= 8, "TCA9548A needs 2–8 populated channels")
    _require(board.no_connects[ref] == unused, "TCA9548A unused channel contacts must be explicit no-connects")
    devices["i2c_switch"] = dict(
        ref=ref, order=_SWITCH, address="0x70", straps=straps, supply=vdd, return_net=ret,
        bypass=bypass, reset=reset, reset_pullup=pullup, signals=upstream.proof["signals"], pullups=pulls,
        selection=dict(one_hot=True, all_off_between_channels=True, stop_after_each_write=True),
    )
    return segments, pulls


def _selected_path_pullups(upstream, branch, segment):
    result = {}
    for role in _I2C_ROLES:
        a, b = upstream[role], branch[role]
        # Use both sides' worst sink load with the channel on. For rise time,
        # don't count on the pass FET to parallel the pull-ups: charge the
        # entire path load using the slower side plus the on-resistance allowance.
        sink = a["sink_current_upper_a"] + b["sink_current_upper_a"]
        rise = max(a["rise_time_upper_s"], b["rise_time_upper_s"]) + _I2C_RISE_FACTOR * _SWITCH_ON_OHMS
        _require(sink <= .003, f"I2C {segment} selected-path {role} bias exceeds 3 mA sink bound")
        _require(rise <= 1e-6, f"I2C {segment} selected-path {role} standard-mode rise-time bound fails at 100 pF")
        result[role] = dict(refs=[*a["refs"], *b["refs"]], sink_current_upper_a=sink,
                            rise_time_upper_s=rise, remote_low_voltage_upper_v=.4 + sink * _SWITCH_ON_OHMS)
    return result


def _i2c(board, p, supply, ground, controller, devices):
    groups = (
        (_EEPROM, "EEPROM", p["eeproms"], "eeproms", ("5", "6"), 1, _eeprom_contacts),
        (_BME, "BME280", p["bmes"], "sensors", ("3", "4"), 2, _bme_contacts),
    )
    for order, label, count, _, _, _, _ in groups:
        _require(len(board.orders[order]) == count, f"{label} count or exact part mismatch")
    if not (p["eeproms"] or p["bmes"]):
        return

    bus = tuple(board.contacts(controller.ref, *controller.i2c_pins))
    for line, role, pin in zip(bus, _I2C_ROLES, controller.i2c_pins):
        controller.allocate(line, role, fixed=pin)
    main = _I2CSegment("main", bus, controller.ref, controller.i2c_pins, [controller.ref, *controller.i2c_pins])
    voltage = p["vin"]
    upstream_pulls = None
    if board.orders[_SWITCH]:
        segments, upstream_pulls = _switch_segments(board, supply, ground, voltage, controller, main, devices)
    else:
        segments = {bus: main}

    for order, label, _, key, pins, bypass_count, contacts in groups:
        for ref in board.orders[order]:
            target_bus = tuple(board.contacts(ref, *pins))
            segment = segments.get(target_bus)
            _require(segment is not None, f"{label} on wrong hardware TWI contact or crossed/unverified segment")
            address, facts = contacts(board, ref, supply, ground, voltage)
            _require(address not in segment.addresses,
                     f"duplicate {label} address {address:#04x} on shared SDA/SCL bus ({segment.key})")
            segment.addresses.add(address)
            for members, pin in zip(segment.endpoints, pins):
                members.add((ref, pin))
            bypasses = _target_bypasses(board, ref, supply, ground, bypass_count, label)
            board.mark(ref, *range(1, 9))
            target = dict(ref=ref, order=order, address=f"{address:#04x}", **facts)
            if order == _EEPROM:
                target.update(bus=list(target_bus), bypass=bypasses[0])
                if upstream_pulls is not None:
                    target["segment"] = segment.key
                segment.eeproms.append(target)
            else:
                target.update(segment=segment.key, signals=segment.proof["signals"], bypasses=bypasses)
            devices.setdefault(key, []).append(target)

    devices["i2c_segments"] = routes = {}
    for segment in segments.values():
        if upstream_pulls is None:
            segment.check_pullups(board, supply, voltage)
        else:
            _require(1 <= len(segment.addresses) <= 2, f"I2C {segment.key} needs 1–2 downstream targets")
            pulls = segment.check_pullups(board, supply, _SWITCH_SUPPLY_MAX_V)
            segment.proof["selected_path_pullups"] = _selected_path_pullups(upstream_pulls, pulls, segment.key)
        routes[segment.key] = segment.proof


def witness(case: dict, architecture: dict, graph: dict) -> dict:
    """Return JSON proof from actual parts and nets, or raise ValueError if not verified."""
    _require(all(isinstance(obj, dict) for obj in (case, architecture, graph)), "missing case, architecture or graph")
    p, orders, fact_ids, counts = _requirements(case, architecture)
    levels = architecture.get("rail_voltages")
    _require(isinstance(levels, dict) and all(map(_number, levels.values())), "missing/invalid architecture rail voltages")
    board = _Contacts(graph)
    _require(orders <= board.orders.keys(), "missing required exact BOM identity")
    devices = {}
    supply, ground = _inlet(board, levels, p, devices)
    outputs = _converters(board, levels, p, supply, ground, devices)
    rails = dict(input=[supply, p["vin"]], ground=ground)
    result = dict(rails=rails, devices=devices, obligations=fact_ids, service_counts=counts)
    controller = _Controller(board, p["controls"], supply, ground, p["vin"], devices) if p["controls"] else None
    _buttons(board, p["buttons"], supply, ground, controller, devices)
    rail_amperes = dict.fromkeys(outputs or [supply], 0.0)
    _indicators(board, p, {net: levels[net] for net in rail_amperes}, ground, controller, devices, rail_amperes)
    _i2c(board, p, supply, ground, controller, devices)
    if outputs:
        rails["output"] = [outputs, p["vout"]]
        if p["amps"] is not None:
            rail_amperes[outputs[0]] += p["amps"]
        for net, total in rail_amperes.items():
            _require(total <= 1.0, f"required output load + worst-case LED demand on {net}: {total:g} A exceeds 1 A")
        result["current_bounds_a"] = rail_amperes
        if len(outputs) == 1:
            result["current_bound_a"] = rail_amperes[outputs[0]]
    elif p["delivery"]:
        rails["output"] = [[supply], p["vin"]]
    board.assert_covered()
    return result
