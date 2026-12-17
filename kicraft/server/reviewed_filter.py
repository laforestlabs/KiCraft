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
from kicraft.design.part_identity import class_key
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
    adjustment_in_conversion = False
    for fact in source.obligations:
        match fact.kind:
            case "physical" if class_key(fact.component_class) in {
                "bnc-connector", "trim-potentiometer", "capacitor",
            }:
                key = class_key(fact.component_class)
            case 'external_analog_source' if not fact.model_dump(exclude_none=True, exclude={'kind', 'original_obligation_id'}):
                key = 'analog_source'
            case 'external_interface' if fact.protocol == 'analog-signal':
                key = 'analog_port'
            case 'quantitative' if (class_key(fact.quantity) == 'bnc-connector'
                    and fact.unit.casefold() in {'items', 'connectors', 'pcs'} and fact.relation == 'equal'):
                if fact.value != 2:
                    raise ValueError(f'{fact.original_obligation_id}: incompatible connector count')
                key = 'exact_count'
            case 'quantity' if class_key(fact.subject) == 'trim-potentiometer' and fact.minimum == 1:
                key = 'trim_count'
            case "quantity" if class_key(fact.subject) == "bnc-connector":
                if fact.minimum != 2:
                    raise ValueError(f"{fact.original_obligation_id}: incompatible connector count")
                key = "count"
            case "adjustability" if _words(fact.parameter) in (
                ["cutoff", "frequency"],
                ["cutoff", "filter", "frequency"],
                ["cutoff", "frequency", "low", "pass"],
            ) and _words(fact.mechanism) in (["potentiometer", "trim"], ["pot", "trim"]):
                key = "adjustment"
            case "conversion":
                analog = r"analog(?: (?:electrical )?signal)?"
                low_pass = r"low ?pass"

                def normalize(text: str) -> str:
                    return " ".join(re.sub(r"[-‐‑–]", " ", text.casefold()).split())

                behavior = normalize(fact.behavior).removesuffix(".")
                control = re.search(
                    r" with (?:a )?cutoff(?: frequency)? (?:set|adjusted|controlled) by "
                    r"(?:a |the )?trim (?:pot|potentiometer)$"
                    r"| with (?:a )?trim (?:pot|potentiometer) adjustable cutoff(?: frequency)?$", behavior,
                )
                if control:
                    behavior = behavior[:control.start()]
                    adjustment_in_conversion = True
                if not (
                    re.fullmatch(analog, normalize(fact.input_kind))
                    and re.fullmatch(
                        rf"(?:(?:{low_pass} )?filtered )?{analog}|filtered analog {low_pass} signal",
                        normalize(fact.output_kind),
                    )
                    and re.fullmatch(
                        rf"passiv(?:e|ely) (?:rc )?{low_pass} filter(?:ing)?"
                        r"(?:(?: of)? (?:the )?(?:analog )?input(?: signal)?)?"
                        r"|passive rc (?:network|filter) attenuates (?:higher )?frequencies "
                        r"above (?:its |the )?(?:adjustable )?cutoff(?: frequency)?",
                        behavior,
                    )
                ):
                    raise ValueError(f"{fact.original_obligation_id}: unsupported filter obligation")
                key = "conversion"
            case "negative" if fact.absent_class == "microcontroller":
                key = "no_controller"
            case _:
                raise ValueError(f"{fact.original_obligation_id}: unsupported filter obligation")
        if key in owners:
            raise ValueError(f"{fact.original_obligation_id}: repeated or ambiguous {key}")
        owners[key] = fact.original_obligation_id
    required = {"bnc-connector", "trim-potentiometer", "conversion"}
    if not adjustment_in_conversion:
        required.add("adjustment")
    if 'exact_count' not in owners:
        required.add('count')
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
    allowed = {"bnc", "bnc connector", "trim potentiometer", "trim pot", *(p.casefold() for p in exact)}
    if any(name.casefold() not in allowed for name in source.named_parts):
        raise ValueError("no reviewed implementation for the exact order")
    connectors = [owners[key] for key in ('bnc-connector', 'count', 'exact_count', 'analog_source', 'analog_port') if key in owners]
    filtering = [owners[key] for key in ('conversion', 'adjustment', 'trim-potentiometer',
                                          'trim_count', 'capacitor') if key in owners]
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
            obligation_ids=[owners['bnc-connector'], *[owners[key] for key in ('exact_count', 'analog_source')
                                                       if key in owners and name == 'inlet'],
                            *([owners['analog_port']] if name == 'outlet' and 'analog_port' in owners else [])],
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


def prepare_passive(source: IntentSlot) -> ReviewedDraft:
    if source.form_factor or source.assumptions:
        raise ValueError("unreviewed breakout operating or outline constraint")
    owners = {}
    for fact in source.obligations:
        if fact.kind == "physical" and fact.component_class in {"usb-c-receptacle", "pin-header"}:
            key = fact.component_class
        elif (fact.kind == "quantity" and class_key(fact.subject) == "usb-c-receptacle"
              and fact.minimum == 1):
            key = "receptacle-count"
        elif (
            fact.kind == "quantitative"
            and class_key(fact.quantity) in {"header-pitch", "header-pin-pitch", "pin-header-pitch"}
            and fact.relation == "equal"
            and (fact.unit.casefold(), fact.value) in {("in", 0.1), ("inch", 0.1), ("inches", 0.1), ("mm", 2.54)}
        ):
            key = "pitch"
        else:
            raise ValueError(f"{fact.original_obligation_id}: no passive breakout witness")
        if key in owners:
            raise ValueError(f"{fact.original_obligation_id}: ambiguous connector multiplicity")
        owners[key] = fact.original_obligation_id
    if not {"usb-c-receptacle", "pin-header", "pitch"} <= owners.keys():
        raise ValueError("missing reviewed header carrier and pitch")
    usb = next(item for item in registered_lowerers() if "usb-c-breakout" in item.families)
    header = "B-2100S04P-A110"
    allowed = {"usb-c", "usb-c receptacle", usb.reviewed_exact_part.casefold(), header.casefold()}
    from kicraft.design.reviewed_composition import breakout_header_descriptor
    if any(name.casefold() not in allowed and not breakout_header_descriptor(name) for name in source.named_parts):
        raise ValueError("no reviewed implementation for the exact connector order")
    # Contiguous 4-position carriers keep each differential pair together.
    banks = (
        ("vbus", "gnd", "cc1", "cc2"),
        ("sbu1", "sbu2", "usb_dp", "usb_dm"),
        ("tx1p", "tx1n", "rx1p", "rx1n"),
        ("tx2p", "tx2n", "rx2p", "rx2n"),
    )
    jack_ids = [owners[key] for key in ("usb-c-receptacle", "receptacle-count") if key in owners]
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


def normalized_draft(source: IntentSlot, draft: ReviewedDraft):
    state = {"intent": source.model_dump(exclude_none=True)}
    state["functional_spec"], _ = _normalize_stage_response(
        "functional_spec", draft.spec.model_dump(exclude_none=True), state
    )
    architecture, _ = _normalize_stage_response(
        "architecture", draft.architecture.model_dump(by_alias=True, exclude_none=True), state
    )
    return {**state, "architecture": architecture}


def _construct(source: IntentSlot, root: Path, draft: ReviewedDraft, *, proposals=None):
    from .stage_work_units import resolve_units
    state = normalized_draft(source, draft)
    architecture = state["architecture"]
    resolution = resolve_units(state, project_root=root, proposals=proposals,
                               validate_bom_identity=bool(proposals))
    if resolution.graph is None:
        raise ValueError('unresolved or rejected electrical units: ' +
                         ', '.join(unit.unit_id for unit in resolution.remaining))
    constructed = _validate_constructed_architecture(
        architecture, state, project_root=str(root), constructed=resolution.graph,
    )
    if constructed is None:
        raise ValueError("unresolved model-owned construction")
    from kicraft.design import reviewed_beacon

    if any(r.family == 'nrf52840-walsin-ble' for r in draft.architecture.requirements):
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
    inventory: dict | None = None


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


def assess_reviewed(source: IntentSlot, root: Path, *, selection=None, proposals=None,
                    inventory=None) -> FilterAssessment:
    """Run the BOM's orderability and accessory gates before any stage writes."""
    from kicraft.parts_library.inventory import InventoryContext
    from .composition import resolve_composition

    selection = selection or resolve_composition(source)
    first = selection.draft
    if not selection.complete:
        raise ValueError('unresolved electrical obligations')
    # Selection by the solver does not turn a calculated passive or a
    # general constructor into a prequalified, fixed-order publication.
    strict = bool(selection.contracts or selection.passive)
    if selection.passive != 'filter' or len(first.architecture.requirements) != len(selection.protected):
        options = ("fixed composition",)
    else:
        network = next(
            item for item in registered_lowerers() if "adjustable-rc-lowpass" in item.families
        )
        orders = dict(network.parameter_choices)["capacitor_exact_part"]
        named = {name.casefold() for name in source.named_parts}
        # Never relax a named order when considering another variant.
        options = [o for o in orders if o.casefold() in named] or orders
    with (inventory or InventoryContext()).session() as inventory:
        return _assess_orders(source, root, selection, proposals, inventory, strict, options)


def _assess_orders(source, root, selection, proposals, inventory, strict, options):
    import json
    from kicraft.design import reviewed_ornament
    from kicraft.design.models import Architecture
    from kicraft.design.reviewed_composition import verify_channel, verify_breakout
    from kicraft.design.sourcing_policy import verify_bom_sourcing
    from . import reviewed_can

    first = selection.draft
    eliminated = []
    for index, order in enumerate(options):
        # Build alternatives with the same explicit inputs as composition.
        draft = first if index == 0 else prepare_filter(source.model_copy(update={
            'assumptions': [a for a in source.assumptions if not a.rstrip().casefold().endswith('(defaulted)')],
        }), capacitor=order)
        architecture, bom = _construct(source, root, draft, proposals=proposals)
        resolved = Architecture.model_validate(architecture)
        verify_crossings(resolved, bom)
        if selection.protected:
            protected = set(selection.protected)
            refs = {p.ref for p in bom.parts if p.lowering_requirement_id in protected}
            for manifest in bom.recipe_ownership:
                if protected.intersection(manifest.requirement_ids):
                    refs.update(manifest.refs)
            region = bom
            if len(protected) != len(draft.architecture.requirements):
                if strict or not selection.synthesized:
                    strict = refs
                sheets = {r.sheet for r in resolved.requirements if r.id in protected}
                region = bom.model_copy(update={
                    'parts': [p for p in bom.parts if p.ref in refs],
                    'connections': [n for n in bom.connections if n.sheet in sheets],
                    'no_connect_pins': [p for p in bom.no_connect_pins if p.ref in refs],
                    'lowerer_ownership': [p for p in bom.lowerer_ownership if p.ref in refs],
                    'recipe_ownership': [m for m in bom.recipe_ownership if protected.intersection(m.requirement_ids)],
                })
            for contract in selection.contracts:
                contract.verify(region)
            if selection.passive == 'filter':
                verify_channel(region)
            elif selection.passive == 'breakout':
                verify_breakout(region)
        edge_refs = {ref for row in bom.edge_interfaces for ref in row.refs}

        def approved_non_purchase(part):
            return (
                is_fabricated_edge_contact(part, edge_refs)
                or (reviewed_can in selection.contracts and reviewed_can.is_termination_link(part))
                or (reviewed_ornament in selection.contracts and reviewed_ornament.is_hanger(part))
            )

        if selection.synthesized and strict is not True:
            from kicraft.design.part_identity import order_mpn, physical_inventory_record

            # Pin every known order with its reviewed library pair. Calculated
            # parts still go through ordinary exact identity and stock checks.
            strict = set(strict or ())
            for part in bom.parts:
                if (mpn := order_mpn(part)) and (record := physical_inventory_record(
                    mpn=mpn, symbol=part.symbol, footprint=part.footprint
                )) and record.lcsc:
                    strict.add(part.ref)
        sourcing = verify_bom_sourcing(
            bom, resolved, root, strict=strict, inventory=inventory,
            named_parts=source.named_parts, brief=source.goal,
            approved_non_purchase=approved_non_purchase,
        )
        result = FilterAssessment(
            json.dumps(architecture, sort_keys=True),
            sourcing.bom.model_dump_json(),
            tuple(eliminated),
            sourcing.errors,
            sourcing.warnings,
            json.dumps(sourcing.receipts),
            json.dumps(sourcing.stock, sort_keys=True),
            sourcing.inventory,
        )
        if not result.errors:
            return result
        eliminated.append(f"{order}: {'; '.join(result.errors)}")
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
    from kicraft.design.stage_state import invalidate_downstream
    invalidate_downstream({"bom": bom}, "bom")
    yield "architecture", json.loads(result.architecture)
    yield "bom", bom
    yield "wiring", wiring
