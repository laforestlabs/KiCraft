"""Non-publishing feasibility probes for reviewed passive channels and connector fanout.

This is a typed entry point, not a text recognizer. The caller must review the
obligations and supply any open operating questions separately. No draft is a
commit authorization: the ordinary architecture and work-unit validators own
construction, and open questions or missing receipts preclude publication.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from kicraft.design.architecture_intent import ArchitectureIntent
from kicraft.design.lowering import registered_lowerers
from kicraft.design.models import FunctionalSpec, IntentSlot
from kicraft.server.stage_contracts import (
    _normalize_stage_response,
    _validate_constructed_architecture,
)


from kicraft.design.reviewed_composition import ReviewedDraft, verify_crossings


def _words(value):
    return sorted(re.findall("[a-z0-9]+", value.casefold()))


def prepare_filter(source: IntentSlot, *, capacitor: str | None = None) -> ReviewedDraft:
    """Resolve a single passive channel; reject uncovered or conflicting facts."""
    if source.form_factor is not None or source.assumptions:
        raise ValueError("unreviewed mechanical or operating constraint")
    owners = {}
    for fact in source.obligations:
        match fact.kind:
            case "physical" if fact.component_class in {"bnc-connector", "trim-potentiometer"}:
                key = fact.component_class
            case "quantity" if fact.subject == "bnc-connector":
                if fact.minimum != 2:
                    raise ValueError(f"{fact.original_obligation_id}: incompatible connector count")
                key = "count"
            case "adjustability" if _words(fact.parameter) in (
                ["cutoff", "frequency"],
                ["cutoff", "frequency", "low", "pass"],
            ) and _words(fact.mechanism) == ["potentiometer", "trim"]:
                key = "adjustment"
            case "conversion" if (
                _words(fact.input_kind) == ["analog", "signal"]
                and _words(fact.output_kind) == ["analog", "filtered", "low", "pass", "signal"]
                and _words(fact.behavior) == ["filtering", "low", "pass", "passive", "rc"]
            ):
                key = "conversion"
            case "negative" if fact.absent_class == "microcontroller":
                key = "no_controller"
            case _:
                raise ValueError(f"{fact.original_obligation_id}: unsupported filter obligation")
        if key in owners:
            raise ValueError(f"{fact.original_obligation_id}: repeated or ambiguous {key}")
        owners[key] = fact.original_obligation_id
    required = {"count", "bnc-connector", "trim-potentiometer", "conversion", "adjustment"}
    if missing := required - owners.keys():
        raise ValueError(f"missing filter obligations: {sorted(missing)}")

    # Only the timing order has multiple qualified electrical implementations.
    by_family = {family: item for item in registered_lowerers() for family in item.families}
    jack = by_family["bnc-connector"]
    network = by_family["adjustable-rc-lowpass"]
    domains = dict(network.parameter_choices)
    orders = domains.pop("capacitor_exact_part")
    named = {part.casefold() for part in source.named_parts}
    required_orders = [order for order in orders if order.casefold() in named]
    if len(required_orders) > 1:
        raise ValueError("conflicting exact timing orders")
    capacitor = capacitor or (required_orders or orders)[0]
    if capacitor not in orders or (required_orders and capacitor not in required_orders):
        raise ValueError("incompatible exact timing order")
    parameters = {"capacitor_exact_part": capacitor}
    for name, choices in domains.items():
        (parameters[name],) = choices
    exact = {
        jack.reviewed_exact_part,
        network.reviewed_exact_part,
        parameters["capacitor_exact_part"],
    }
    allowed = {"bnc", *(p.casefold() for p in exact)}
    if any(name.casefold() not in allowed for name in source.named_parts):
        raise ValueError("no reviewed implementation for the exact order")
    connectors = [owners["bnc-connector"], owners["count"]]
    filtering = [owners[x] for x in ("conversion", "adjustment", "trim-potentiometer")]
    spec = FunctionalSpec(
        blocks=[
            dict(
                name="PORTS",
                category="interface",
                purpose="Signal input and output with a common return",
                count=2,
                obligation_ids=connectors,
            ),
            dict(
                name="FILTER",
                category="process",
                purpose="Passive adjustable RC low-pass",
                obligation_ids=filtering,
            ),
        ],
        connections=[
            dict(
                from_block="PORTS",
                to_block="FILTER",
                signal_type="analog",
                description="Input signal",
            ),
            dict(
                from_block="FILTER",
                to_block="PORTS",
                signal_type="analog",
                description="Filtered output",
            ),
        ],
        obligations=source.obligations,
    )
    requirements = [
        dict(
            id=name,
            sheet=name.upper(),
            family="bnc-connector",
            role="connector",
            exact_part=jack.reviewed_exact_part,
            functional_blocks=["PORTS"],
            obligation_ids=[owners["bnc-connector"]],
            ties={"gnd": "GND"},
        )
        for name in ("inlet", "outlet")
    ]
    requirements.append(
        dict(
            id="filter",
            sheet="MAIN",
            role="analog_block",
            family="adjustable-rc-lowpass",
            exact_part=network.reviewed_exact_part,
            parameters=parameters,
            functional_blocks=["FILTER"],
            obligation_ids=filtering,
            ties={"gnd": "GND"},
        )
    )
    draft = ArchitectureIntent(
        sheets=[
            dict(name="MAIN", stem="MAIN", role="main", function="Passive signal conditioning"),
            dict(name="INLET", stem="INLET", role="inlet", function="Signal input"),
            dict(name="OUTLET", stem="OUTLET", role="outlet", function="Filtered output"),
        ],
        requirements=requirements,
        signals=[
            {"name": "ANALOG_IN", "from": "inlet.signal", "to": "filter.input"},
            {"name": "ANALOG_OUT", "from": "filter.output", "to": "outlet.signal"},
        ],
        obligations=source.obligations,
    )
    return ReviewedDraft(spec, draft)


def is_breakout(source):
    return any(
        o.kind == "physical" and o.component_class == "usb-c-receptacle" for o in source.obligations
    )


def active_capability(source):
    """Dispatch by claimed functions; a resolver must still cover every obligation."""
    classes = {o.component_class for o in source.obligations if o.kind == "physical"}
    if "usb-c-receptacle" in classes:
        from kicraft.design import reviewed_usb_led

        if any(o.kind == "conversion" and reviewed_usb_led.matches_conversion(o)
               for o in source.obligations):
            return reviewed_usb_led
    if {"attiny402", "warm-white-led"} <= classes:
        from kicraft.design import reviewed_ornament
        return reviewed_ornament
    if {"usb-a-connector", "usb-c-receptacle", "status-led"} <= classes:
        from kicraft.design import reviewed_distribution

        return reviewed_distribution
    if {"bluetooth-le-soc", "chip-antenna", "coin-cell-holder", "push-button"} <= classes:
        from kicraft.design import reviewed_beacon

        return reviewed_beacon
    if {"lora-radio-module", "microcontroller", "sma-connector"} <= classes:
        from kicraft.design import reviewed_radio

        return reviewed_radio
    if {"microcontroller", "environmental-sensor", "usb-c-receptacle", "status-led"} <= classes:
        from kicraft.design import reviewed_esp

        return reviewed_esp
    if {"environmental-sensor", "qwiic-connector", "indicator-led"} <= classes:
        from kicraft.design import reviewed_environment

        return reviewed_environment
    if {"microcontroller", "can-transceiver", "db9-connector"} <= classes:
        from . import reviewed_can

        return reviewed_can
    if "rs485-transceiver" in classes:
        from kicraft.design import reviewed_rs485

        if any(
            o.kind == "conversion" and reviewed_rs485.matches_conversion(o)
            for o in source.obligations
        ):
            return reviewed_rs485
    if "screw-terminal" in classes and any(
        o.kind == "quantitative"
        and o.unit
        and o.unit.casefold() == "v"
        and o.value is not None
        and o.value < 0
        for o in source.obligations
    ):
        from kicraft.design import reviewed_dualrail

        return reviewed_dualrail
    if {"p-channel-mosfet", "thermal-pad", "screw-terminal"} <= classes:
        from kicraft.design import reviewed_highside

        if any(
            o.kind == "conversion" and reviewed_highside.matches_conversion(o)
            for o in source.obligations
        ):
            return reviewed_highside
    if {"resistor-network", "op-amp"} <= classes:
        from kicraft.design import reviewed_dac

        return reviewed_dac
    if (
        {"microcontroller", "usb-c-receptacle"} <= classes
        and any(name.casefold() == "rp2040" for name in source.named_parts)
        and any(o.kind == "fabrication" and o.feature == "castellated-edge" for o in source.obligations)
    ):
        from . import reviewed_rp2040

        return reviewed_rp2040
    if {"microcontroller", "crystal", "push-button", "usb-c-receptacle", "pin-header"} <= classes:
        from . import reviewed_stm

        return reviewed_stm
    if {"pwm-driver", "pin-header", "screw-terminal"} <= classes:
        from kicraft.design import reviewed_servo

        return reviewed_servo
    return None


def claims_reviewed(source: IntentSlot) -> bool:
    """Recognize a typed capability claim without validating its fit or exact orders."""
    if active_capability(source):
        return True
    classes = {o.component_class for o in source.obligations if o.kind == "physical"}
    if "bnc-connector" in classes or any(
        o.kind == "quantity" and o.subject == "bnc-connector" for o in source.obligations
    ):
        return True
    conversions = [o for o in source.obligations if o.kind == "conversion"]
    if conversions:
        from kicraft.design import reviewed_highside, reviewed_rs485, reviewed_usb_led

        # These exact typed functions can claim the circuit before the required
        # component list is complete. The resolver must still refuse it.
        if any(
            capability.matches_conversion(conversion)
            for conversion in conversions
            for capability in (reviewed_highside, reviewed_rs485, reviewed_usb_led)
        ):
            return True
    # A Type-C receptacle alone is common on powered boards. Require a typed
    # fanout witness, not a mention of USB-C in a goal, constraint, or order.
    return (
        "usb-c-receptacle" in classes
        and classes <= {"usb-c-receptacle", "pin-header"}
        and not conversions
        and (
            "pin-header" in classes
            or any(
                o.kind == "quantitative" and _words(o.quantity) == ["header", "pitch"]
                for o in source.obligations
            )
        )
    )


def prepare_reviewed(source: IntentSlot) -> ReviewedDraft:
    capability = active_capability(source)
    return capability.prepare(source) if capability else prepare_passive(source)


def prepare_passive(source: IntentSlot) -> ReviewedDraft:
    if not is_breakout(source):
        if not any(
            o.kind == "physical" and o.component_class == "bnc-connector"
            for o in source.obligations
        ):
            raise ValueError("No reviewed passive composition covers the requested interfaces")
        return prepare_filter(source)
    if source.form_factor or source.assumptions:
        raise ValueError("unreviewed breakout operating or outline constraint")
    owners = {}
    for fact in source.obligations:
        if fact.kind == "physical" and fact.component_class in {"usb-c-receptacle", "pin-header"}:
            key = fact.component_class
        elif (
            fact.kind == "quantitative"
            and _words(fact.quantity) == ["header", "pitch"]
            and fact.relation == "equal"
            and (fact.unit, fact.value) in {("in", 0.1), ("mm", 2.54)}
        ):
            key = "pitch"
        else:
            raise ValueError(f"{fact.original_obligation_id}: no passive breakout witness")
        if key in owners:
            raise ValueError(f"{fact.original_obligation_id}: ambiguous connector multiplicity")
        owners[key] = fact.original_obligation_id
    if set(owners) != {"usb-c-receptacle", "pin-header", "pitch"}:
        raise ValueError("missing reviewed header carrier and pitch")
    usb = next(item for item in registered_lowerers() if "usb-c-breakout" in item.families)
    header = "B-2100S04P-A110"
    allowed = {"usb-c", usb.reviewed_exact_part.casefold(), header.casefold()}
    if any(name.casefold() not in allowed for name in source.named_parts):
        raise ValueError("no reviewed implementation for the exact connector order")
    # Contiguous 4-position carriers keep each differential pair together.
    banks = (
        ("vbus", "gnd", "cc1", "cc2"),
        ("sbu1", "sbu2", "usb_dp", "usb_dm"),
        ("tx1p", "tx1n", "rx1p", "rx1n"),
        ("tx2p", "tx2n", "rx2p", "rx2n"),
    )
    jack_ids = [owners["usb-c-receptacle"]]
    header_ids = [owners["pin-header"], owners["pitch"]]
    spec = FunctionalSpec(
        blocks=[
            dict(
                name="RECEPTACLE",
                category="interface",
                purpose="Passive Type-C contacts",
                obligation_ids=jack_ids,
            ),
            dict(
                name="HEADERS",
                category="interface",
                purpose="Separate test contacts",
                count=len(banks),
                obligation_ids=header_ids,
            ),
        ],
        connections=[
            dict(
                from_block="RECEPTACLE",
                to_block="HEADERS",
                signal_type="bus",
                description="Direct passive contact fanout",
            )
        ],
        obligations=source.obligations,
    )
    sheets = [
        dict(
            name="RECEPTACLE", stem="RECEPTACLE", role="main", function="Passive Type-C receptacle"
        )
    ]
    requirements = [
        dict(
            id="receptacle",
            family="usb-c-breakout",
            role="connector",
            sheet="RECEPTACLE",
            exact_part=usb.reviewed_exact_part,
            obligation_ids=jack_ids,
            functional_blocks=["RECEPTACLE"],
            ties={"gnd": "GND"},
        )
    ]
    signals = []
    for index, bank in enumerate(banks, 1):
        name = f"bank{index}"
        sheets.append(
            dict(
                name=name.upper(), stem=name.upper(), role=name, function="Accessible test contacts"
            )
        )
        requirements.append(
            dict(
                id=name,
                family="pin-header",
                role="connector",
                sheet=name.upper(),
                exact_part=header,
                functional_blocks=["HEADERS"],
                obligation_ids=header_ids,
                ties={f"pin{i}": "GND" for i, port in enumerate(bank, 1) if port == "gnd"},
            )
        )
        for pin, port in enumerate(bank, 1):
            if port != "gnd":
                signals.append(
                    {"name": port.upper(), "from": f"receptacle.{port}", "to": f"{name}.pin{pin}"}
                )
    return ReviewedDraft(
        spec,
        ArchitectureIntent(
            sheets=sheets,
            requirements=requirements,
            signals=signals,
            obligations=source.obligations,
        ),
    )


def _construct(source: IntentSlot, root: Path, draft: ReviewedDraft):
    state = {"intent": source.model_dump(exclude_none=True)}
    state["functional_spec"], _ = _normalize_stage_response(
        "functional_spec", draft.spec.model_dump(exclude_none=True), state
    )
    architecture, _ = _normalize_stage_response(
        "architecture", draft.architecture.model_dump(by_alias=True, exclude_none=True), state
    )
    constructed = _validate_constructed_architecture(architecture, state, project_root=str(root))
    if constructed is None:
        raise ValueError("unresolved model-owned construction")
    from kicraft.design import reviewed_beacon

    if active_capability(source) is reviewed_beacon:
        reviewed_beacon.bind_placement(constructed)
    return architecture, constructed


def preflight_filter(source: IntentSlot, root: Path):
    """Electrical construction only; not proof of orderability."""
    return _construct(source, root, prepare_filter(source))[1]


@dataclass(frozen=True)
class FilterAssessment:
    """Immutable stage projections and independent sourcing observations."""

    architecture: str
    graph: str
    eliminated: tuple[str, ...]
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    receipts: str
    stock: str


def _order_mpn(part):
    # The published USB recipe owns the value and land but deliberately has
    # no MPN. Its order belongs to the sourcing projection, not the recipe.
    if (
        part.recipe_id == "usb-c-usb2-device@2"
        and part.recipe_role == "usb_series"
        and part.value == "22R"
        and part.mpn is None
        and part.lcsc == "C107701"
    ):
        return "RC0603FR-0722RL"
    return part.mpn


def is_fabricated_edge_contact(part, edge_refs):
    """Only declared, unorderable plated board contacts may bypass part sourcing."""
    return (
        part.ref in edge_refs
        and not part.assembly and not part.mpn and not part.lcsc and not part.accessories
        and (part.symbol, part.footprint) == (
            "castellated-pad-2p54:Conn_01x01",
            "castellated-pad-2p54:Castellated_Pad_2.54mm",
        )
    )


def assess_reviewed(source: IntentSlot, root: Path) -> FilterAssessment:
    """Run the BOM's orderability and accessory gates before any stage writes."""
    import json
    from kicraft.design.cli_app import _resolve_bom_mpn_sourcing
    from kicraft.design.sourcing_policy import validate_bom_accessories

    from kicraft.design.cli_app import _bom_stock_floor, _DUMP_AGE_WARN_DAYS
    from kicraft.design.part_identity import physical_inventory_record
    from kicraft.parts_library import jlcparts, lcsc_retail
    from . import reviewed_can
    from kicraft.design import reviewed_ornament

    first = prepare_reviewed(source)
    capability = active_capability(source)
    if capability or is_breakout(source):
        options = ("fixed composition",)
    else:
        network = next(
            item for item in registered_lowerers() if "adjustable-rc-lowpass" in item.families
        )
        orders = dict(network.parameter_choices)["capacitor_exact_part"]
        named = {name.casefold() for name in source.named_parts}
        # Never relax a named order when considering another variant.
        options = [o for o in orders if o.casefold() in named] or orders
    eliminated = []
    for index, order in enumerate(options):
        draft = first if index == 0 else prepare_filter(source, capacitor=order)
        architecture, bom = _construct(source, root, draft)
        from kicraft.design.models import Architecture

        resolved = Architecture.model_validate(architecture)
        if capability:
            verify_crossings(resolved, bom)
            capability.verify(bom)
        # The USB2 recipe specifies a value and land, not a manufacturer.
        # Bind an order only for its unassigned, compiler-owned series pair.
        for part in bom.parts:
            if (
                part.recipe_id == "usb-c-usb2-device@2"
                and part.recipe_role == "usb_series"
                and part.value == "22R"
                and not part.mpn
                and not part.lcsc
            ):
                part.lcsc = "C107701"
        identity = [(_order_mpn(p), p.symbol, p.footprint, p.lcsc) for p in bom.parts]
        receipts = []
        errors, warnings = _resolve_bom_mpn_sourcing(
            bom, root, receipts, named_parts=source.named_parts, brief=source.goal
        )
        accessory_errors, accessories = validate_bom_accessories(bom, resolved)
        errors.extend(accessory_errors)
        age = jlcparts.dump_age_days()
        if age is None or age > _DUMP_AGE_WARN_DAYS:
            errors.append("missing or stale assembly inventory")
        readings = {r["ref"]: r for r in receipts}
        edge_refs = {ref for row in bom.edge_interfaces for ref in row.refs}
        stock = {}
        for item in accessories:
            code = item["exact_lcsc"]
            assembly = jlcparts.lookup(code)
            try:
                retail = lcsc_retail.stock(code)
            except lcsc_retail.RetailUnavailable:
                retail = None
            stock[code] = (assembly, retail)
            if (
                not assembly
                or not retail
                or code != "C6680974"
                or assembly["brand"] != "Samtec"
                or retail.get("manufacturer") != "Samtec"
                or retail.get("product_code") != code
                or assembly["model"] != retail.get("product_model")
                or assembly["model"] != "SNT-100-BL-G"
            ):
                errors.append(f"{code}: unverified accessory supplier identity or stale evidence")
            elif assembly["stock"] < max(_bom_stock_floor(), item["quantity"]) or retail[
                "stock"
            ] < max(lcsc_retail.retail_floor(), retail["min_buy"], item["quantity"]):
                errors.append(f"{code}: insufficient stock for required accessory")
        receipts.extend(accessories)
        for part, (mpn, symbol, footprint, pin) in zip(bom.parts, identity, strict=True):
            record = physical_inventory_record(mpn=mpn, symbol=symbol, footprint=footprint)
            receipt = readings.get(part.ref, {})
            if receipt.get("verdict") == "excluded_not_assembled" and (
                is_fabricated_edge_contact(part, edge_refs)
                or (capability is reviewed_can and reviewed_can.is_termination_link(part))
                or (capability is reviewed_ornament and reviewed_ornament.is_hanger(part))
            ):
                continue
            if (
                (_order_mpn(part), part.symbol, part.footprint) != (mpn, symbol, footprint)
                or (pin is not None and pin != part.lcsc)
                or not record
                or not record.lcsc
                or (symbol, footprint) != (record.symbol, record.footprint)
                or part.lcsc != record.lcsc
            ):
                errors.append(f"{part.ref}: sourcing changed or lost {mpn} identity")
                continue
            code = record.lcsc
            if code not in stock:
                try:
                    retail = lcsc_retail.stock(code)
                except lcsc_retail.RetailUnavailable:
                    retail = None
                stock[code] = (jlcparts.lookup(code), retail)
            assembly, retail = stock[code]
            brand = {
                "C127629": "Walsin",
                "C190794": "NORDIC",
                "C2886894": "E-Switch",
                "C2979167": "MYOUNG",
                "C2636238": "ECS",
                "C519280": "NDK",
                "C107368": "Samsung Electro-Mechanics",
                "C1525": "Samsung Electro-Mechanics",
                "C29936": "Samsung Electro-Mechanics",
                "C161304": "muRata",
                "C77177": "muRata",
                "C76915": "muRata",
                "C2912277": "muRata",
                "C2903683": "Chilisin",
                "C77110": "muRata",
                "C694499": "TDK",
                "C2837587": "Kinghelm",
                "C34846": "BOURNS",
                "C2167597": "KEMET",
                "C76626": "TDK",
                "C5119948": "Amphenol",
                "C124378": "Ckmtw",
                "C124376": "Ckmtw",
                "C46595973": "XFCN",
                "C116490": "MICROCHIP",
                "C66501": "Samsung Electro-Mechanics",
                "C23630": "Samsung Electro-Mechanics",
                "C95204": "YAGEO",
                "C723637": "YAGEO",
                "C8404": "KANGNEX",
                "C2678753": "NXP",
                "C431196": "AOS",
                "C173431": "MDD(Microdiode Semiconductor)",
                "C81464": "onsemi",
                "C116692": "YAGEO",
                "C25804": "UNI-ROYAL",
                "C8401": "KANGNEX",
                "C20617261": "ReSine PS",
                "C3911753": "Coilcraft",
                "C729678": "Nichicon",
                "C5370002": "YAGEO",
                "C970664": "DMBJ",
                "C72482": "ROQANG",
                "C7402729": "Samtec",
                "C19738": "MAXIM",
                "C22261": "ADI",
                "C55266": "TI",
                "C530629": "Korean Hroparts Elec",
                "C165948": "Korean Hroparts Elec",
                "C125094": "LITEON",
                "C105580": "YAGEO",
                "C126359": "YAGEO",
                "C77093": "muRata",
                "C178289": "Amphenol",
                "C3172723": "Amphenol",
                "C2844472": "DreamLNK",
                "C94085": "ST",
                "C8734": "ST",
                "C12084": "TI",
                "C92489": "Bosch",
                "C160404": "JST",
                "C77831": "CONNFLY Elec",
                "C114928": "YAGEO",
                "C98220": "YAGEO",
                "C2682774": "YXC Crystal Oscillators",
                "C21390358": "KEMET",
                "C86038": "muRata",
                "C7519": "ST",
                "C1591": "Samsung Electro-Mechanics",
                "C107701": "YAGEO",
                "C39051": "MICROCHIP",
                "C77096": "muRata",
                "C221681": "C&K",
                "C114668": "YAGEO",
                "C2931152": "KANGNEX",
                "C2040": "Raspberry Pi",
                "C20625731": "ABRACON",
                "C179173": "Winbond",
                "C60490": "YAGEO",
                "C106235": "YAGEO",
                "C854236": "YAGEO",
                "C71629": "muRata",
                "C161530": "muRata",
                "C408142": "muRata",
                "C2913201": "ESPRESSIF",
                "C40256": "TI",
                "C131941": "TI",
                "C167218": "cjiang",
                "C15850": "Samsung Electro-Mechanics",
                "C52923": "Samsung Electro-Mechanics",
                "C5673": "Samsung Electro-Mechanics",
                "C77026": "muRata",
                "C77042": "muRata",
                "C385906": "Taiyo Yuden",
                "C137714": "YAGEO",
                "C10425": "TI",
                "C137752": "YAGEO",
                "C15127": "AOS",
                "C163425": "YAGEO",
                "C185343": "YAGEO",
                "C246015": "YAGEO",
                "C2864845": "TI",
                "C500782": "DIODES",
                "C694521": "TDK",
                "C77055": "muRata",
                "C77095": "muRata",
                "C840530": "BOURNS",
                "C844904": "VISHAY",
                "C85098": "DIODES",
                "C85980": "muRata",
                "C89347": "TI",
                "C895444": "onsemi",
                "C616056": "MICROCHIP",
                "C54741550": "CHONGTIAN",
                "C20917": "AOS",
                "C23848": "onsemi",
                "C49066": "Samsung Electro-Mechanics",
                "C114610": "YAGEO",
                "C105579": "YAGEO",
                "C14675": "YAGEO",
            }.get(code)
            maker = {
                "C127629": "Walsin Tech Corp",
                "C190794": "Nordic Semicon",
                "C161304": "Murata Electronics",
                "C77177": "Murata Electronics",
                "C76915": "Murata Electronics",
                "C2912277": "Murata Electronics",
                "C2903683": "Chilisin Elec",
                "C77110": "Murata Electronics",
                "C2837587": "Shenzhen Kinghelm Elec",
                "C5119948": "Amphenol ICC",
                "C124378": "Ckmtw(Shenzhen Cankemeng)",
                "C124376": "Ckmtw(Shenzhen Cankemeng)",
                "C116490": "Microchip Tech",
                "C8404": "Ningbo Kangnex Elec",
                "C2678753": "NXP Semicon",
                "C431196": "Alpha & Omega Semicon",
                "C25804": "UNI-ROYAL(Uniroyal Elec)",
                "C8401": "Ningbo Kangnex Elec",
                "C19738": "Analog Devices Inc./Maxim Integrated",
                "C22261": "Analog Devices",
                "C55266": "Texas Instruments",
                "C125094": "Lite-On",
                "C77093": "Murata Electronics",
                "C178289": "Amphenol ICC",
                "C3172723": "Amphenol ICC",
                "C94085": "STMicroelectronics",
                "C8734": "STMicroelectronics",
                "C12084": "Texas Instruments",
                "C92489": "Bosch Sensortec",
                "C7519": "STMicroelectronics",
                "C86038": "Murata Electronics",
                "C77096": "Murata Electronics",
                "C39051": "Microchip Tech",
                "C2931152": "Ningbo Kangnex Elec",
                "C20625731": "Abracon LLC",
                "C179173": "Winbond Elec",
                "C71629": "Murata Electronics",
                "C161530": "Murata Electronics",
                "C408142": "Murata Electronics",
                "C2913201": "Espressif Systems",
                "C40256": "Texas Instruments",
                "C131941": "Texas Instruments",
                "C167218": "cjiang (Changjiang Microelectronics Tech)",
                "C77026": "Murata Electronics",
                "C77042": "Murata Electronics",
                "C10425": "Texas Instruments",
                "C15127": "Alpha & Omega Semicon",
                "C2864845": "Texas Instruments",
                "C500782": "Diodes Incorporated",
                "C77055": "Murata Electronics",
                "C77095": "Murata Electronics",
                "C844904": "Vishay Intertech",
                "C85098": "Diodes Incorporated",
                "C85980": "Murata Electronics",
                "C89347": "Texas Instruments",
                "C616056": "Microchip Tech",
                "C20917": "Alpha & Omega Semicon",
            }.get(code, brand)
            if (
                not brand
                or not assembly
                or not retail
                or (
                    assembly["model"].casefold() != mpn.casefold()
                    or assembly["brand"] != maker
                    or retail.get("product_code") != code
                    or retail.get("product_model") != assembly["model"]
                    or (retail.get("manufacturer") or "").casefold() != brand.casefold()
                )
            ):
                errors.append(
                    f"{part.ref}: unverified supplier identity or stale evidence for {code}"
                )
                continue
            if assembly["stock"] < _bom_stock_floor() or retail["stock"] < max(
                lcsc_retail.retail_floor(), retail["min_buy"]
            ):
                errors.append(
                    f"{mpn} ({code}): insufficient stock (assembly {assembly['stock']}, retail {retail['stock']})"
                )
                continue
            if receipt.get("verdict") != "pass" or receipt.get("catalog_mpn") != assembly["model"]:
                errors.append(f"{part.ref}: missing exact sourcing evidence for {part.lcsc}")
                continue
            if receipt["assembly_stock"] < _bom_stock_floor() or receipt["retail_stock"] < max(
                lcsc_retail.retail_floor(), receipt["retail_min_buy"]
            ):
                errors.append(f"{part.ref}: insufficient stock for {part.lcsc}")
        result = FilterAssessment(
            json.dumps(architecture, sort_keys=True),
            bom.model_dump_json(),
            tuple(eliminated),
            tuple(errors),
            tuple(warnings),
            json.dumps(receipts),
            json.dumps(stock, sort_keys=True),
        )
        if not errors:
            return result
        eliminated.append(f"{order}: {'; '.join(errors)}")
    return result


def projections(result: FilterAssessment):
    """Split one accepted graph by the owned fields at the CLI commit boundary."""
    import json

    if result.errors:
        raise ValueError("cannot project a rejected plan")
    bom = json.loads(result.graph)
    # BOM owns the lowerer pins immediately. Wiring revalidates their complete
    # assignment and marks completion; dropping them breaks canonical provenance.
    wiring = {name: bom[name] for name in ("connections", "no_connect_pins")}
    yield "architecture", json.loads(result.architecture)
    yield "bom", bom
    yield "wiring", wiring
