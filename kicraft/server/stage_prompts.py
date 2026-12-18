"""Stage specification loading and system-prompt construction."""

from __future__ import annotations
import hashlib

import json
import re
from pathlib import Path

from kicraft.parts_library import jlcparts, lcsc_retail

from .config import STAGE_COLLECTION_BOUNDS, CollectionBound
from .pricing import _stock_floor
from .question_policy import QUESTION_OPTIONS_INSTRUCTION
from .stage_contracts import StageResponseContract



def _bundle_sourcing_lcsc(bundle: str) -> str:
    """The vendored bundle's pinned sourcing C#, or '' (best-effort, offline)."""
    try:
        manifest = _REPO / "kicraft" / "parts_library" / bundle / "manifest.json"
        data = json.loads(manifest.read_text(encoding="utf-8"))
        return str((data.get("sourcing") or {}).get("lcsc") or "").strip()
    except Exception:
        return ""


_REPO = Path(__file__).resolve().parents[2]
_SPEC_DIRS = [
    _REPO / "kicraft" / "skill_assets" / "skill" / "stages",  # packaged (preferred)
    _REPO / ".agents" / "skills" / "kicraft" / "stages",  # repository Agent Skill
]


def _spec_text(stage: str) -> str:
    for d in _SPEC_DIRS:
        p = d / f"{stage}.md"
        if p.is_file():
            return p.read_text(encoding="utf-8")
    return ""


def stage_spec_sha256(stage: str) -> str:
    """Hash the exact canonical stage specification used in provider prompts."""
    return hashlib.sha256(_spec_text(stage).encode("utf-8")).hexdigest()


def _stage_extra(stage: str) -> str:
    if stage == "intent":
        # The flat-output sentence is load-bearing: the CURRENT DESIGN STATE
        # block shows '"intent": null' as a top-level state key, and 4 of 9
        # recent boards wrapped the slot under an "intent" key to match it --
        # a guaranteed "goal: Field required" bounce (2026-07-19 review §5.1).
        return (
            "\n- Output the slot's fields directly at the JSON top level -- "
            'do NOT wrap them under an "intent" (or any other) key. '
            'Also include a top-level "project_stem" string (2-3 significant words, '
            "UPPER_SNAKE_CASE, <=32 chars) as a SIBLING key in that same flat "
            'object, e.g. {"project_stem": "LED_RING", "goal": "...", '
            '"constraints": [...], ...}. It is stripped from the slot and passed '
            "separately, per the spec."
            "\n- Capture every explicit physical component class, quantity, adjustability, "
            "conversion behavior, and numerical limit in `obligations`, using the typed "
            "schema and stable original_obligation_id values. Preserve units and the "
            "original requirement; constraints/named_parts prose cannot replace these "
            "obligations. A BNC is not a header, a binding post is not a banana socket, "
            "and a trim potentiometer is not a fixed resistor. "
            "Interpret requirements, not a proposed solution. Do not decompose a function into "
            "imagined parts or add a second physical part for a function served by a stated one. "
            "Support parts, channel allocation and unstated connector dimensions belong to synthesis. "
            "A board-mounted RGB LED (including an RGB status indicator) is the physical "
            "class `rgb-led`, not `led`; use `rgb-led` for its quantity subject, too. "
            "Physical classes name placeable hardware, not composite functions: a protected "
            "output needs its actual fuse/connector classes, retained output quantity and "
            "protection constraints, not an invented physical output class. Do not invent "
            "a fuse count from an output count. "
            "A `quantity` counts independently installed items only when stated; use the same "
            "subject as component_class. Plural contacts, rails, channels, signals or terminal "
            "positions do not establish the number of connector housings. Preserve the stated "
            "count and counted noun as a quantitative property instead. Do not convert a load "
            "rating to a supply rating. Preserve the signs on individual rails. "
            "Use one quantitative row per measurement, not synonyms for the same fact. "
            "When only a connector's voltage is stated, say 'terminal voltage'; do not "
            "assume it is the voltage at a connected motor, logic device or load. "
            "\n- Use kind=source with ref from _source_operands for matching measurements and "
            "onboard hardware. Do NOT copy the row or emit it again. These are candidate mentions, "
            "not mandatory parts: never promote off-board loads, signals or examples to hardware. "
            "If the operand is ambiguous or lacks necessary qualifiers use a full typed row instead. "
            "Retain all exact names separately. "
            "\n- Describe electrical services by their owner obligation ID when the brief states their roles. "
            "One role per physical demand (regulation may instead name a DC conversion). "
            "dc_entry/dc_delivery are the supply inlet and load outlet, not a data connector. "
            "For each separately specified DC delivery with both limits stated, use its own physical "
            "owner and set voltage_id and current_id to its quantitative output voltage and output "
            "current obligations. Use distinct IDs for each delivery even when values are equal. "
            "Set regulator_id only when the brief names which regulation service feeds that delivery; "
            "it is the owner ID of that service, not a part name or an invented connection. Leave all "
            "three references null for unscoped roles; never guess a missing limit. Record a stated ceiling "
            "on supply draw separately as quantitative input current with relation maximum. "
            "power_indicator follows the rail, logic_indicator is individually controlled. "
            "digital_input is an onboard input device; digital_input_bank and digital_output are "
            "external signal contacts. Use i2c_peripheral for a controlled bus device. "
            "Use independent only for a separate circuit explicitly disconnected from the rest "
            "of the board, including its supplies. Do not assume isolation. "
            "Never guess a role from a part name alone. Keep all quantity, interface, transfer, "
            "operating and mechanical constraints in obligations. Do not propose wiring. "
            "Use kind=transfer with the schema's operator whenever it expresses the exact function. "
            "Choose the most specific stated source and sink types, retaining the actual interface "
            "standard at both ends. Never substitute a generic electrical domain for a stated interface. "
            "Do not restate this as a conversion. Operators describe behavior, not circuit selections. "
            "Never pick a nearest approximation. For any other or additionally qualified function use "
            "kind=conversion with input_kind, output_kind and behavior. Preserve every stated "
            "qualifier, including isolation, signal direction and switching method. "
            "Record control mechanisms as adjustability rather than burying them in behavior. "
            "Separate transformations from connectivity. For ordinary onboard control or an internal "
            "bus, keep the exact endpoint relationship and protocol in constraints; do not invent a "
            "conversion from the fact that one part controls another. Keep any specified transfer "
            "function as an obligation. An explicit external bus or load remains an external interface. "
            "Do not convert the source and sink domains of a transfer into invented protocols. "
            "Record the requested physical contacts and quantities independently. "
            "An external load is not a board-mounted component: use `external_interface` with its protocol for a "
            "board-side interface to that load; use `physical` only when the component "
            "itself belongs on the board. DC power and voltage are not protocol names. "
            "For DC screw-terminal outputs use the reviewed `screw-terminal-dc-power-output` "
            "protocol, without prefixing it with a voltage or appending an output count. "
            "Keep voltage, current, connector, output count and any protection in their own "
            "typed obligations; preserve explicitly requested external protocols. A board fabrication feature "
            "(printed copper area as a heatsink, a thermal-via field) or the absence of a "
            "class ('no microcontroller') is never a `physical` obligation: use `kind` "
            "`fabrication` with its `feature` and any stated `minimum`/`unit`, or `kind` "
            "`negative` with the `absent_class`. A prototyping area (a pad field the user "
            "solders into: a prototyping shield, board, perfboard or pad field) is such a "
            "board feature and MUST be recorded as `kind` `fabrication` with `feature` "
            "`prototyping-area` -- no component class can carry it. Record engineering "
            "assumptions separately. A model default or auto-answer cannot authorize "
            "a material substitution."
            "\n- If the user specifies that holding a reset button disables a regulator "
            "and releasing it restarts that rail, record an `adjustability` obligation "
            "with parameter `regulator-reset` and mechanism `momentary-button` in addition "
            "to the physical button and retained button count. Do not infer this behavior "
            "for an unspecified reset or for a reset that targets different hardware."
            "\n- Preserve explicit sensor location and connector pinout. For any explicit "
            "external analog signal source, record an `external_analog_source` obligation "
            "even if every quantitative and sequencing field is unknown. Leave unstated "
            "voltage, source impedance, sample rate, error and unpowered-drive fields null. "
            "The signal voltage is not the host power voltage. A header alone does not imply "
            "an external sensor; leave unspecified sensor location for the functional spec."
            "\n- A request to drive a speaker means a passive speaker power output unless the "
            "user explicitly specifies a powered speaker, external amplifier, line-level output "
            "or passive crossover. Preserve that drive obligation; do not reduce it to signaling."
        )
    if stage == "functional_spec":
        return (
            "\n- The typed obligation rows are written for you from the committed intent; do NOT "
            "emit or repeat them. Name which obligations each block implements in that block's "
            "`obligation_ids` (`original_obligation_id` values), so ownership is explicit. "
            "Functional blocks must cover their required functions without replacing physical "
            "classes, quantities, operating limits, or adjustability with prose."
            "\n- For an unspecified speaker load default to an 8 ohm passive speaker and specify "
            "a speaker-driving output function, not merely a logic-level signal or header. An "
            "explicit line-level or external-amplifier request remains line-level."
            "\n- Keep an explicit off-board sensor as a connector-to-receiver analog edge even "
            "when no numerical limits are given. If location is unspecified for ambient-light "
            "conditioning, default once to one on-board sensor in `assumptions` and expose the "
            "conditioned output on the requested header; do not also add an external sensor "
            "edge. Preserve any stated pinout. Do not infer voltage gain above unity."
            "\n- A board feature that names no component function is NOT a block: do not emit a "
            "block for a prototyping pad field (a prototyping shield, board, perfboard or pad "
            "field), and draw no connection to or from it -- a block is a user-visible function, "
            "and the pad field carries no signal of its own. Its sheet and its bare 2.54 mm pad "
            "grid are derived downstream from the intent's `fabrication` obligation."
        )
    if stage == "architecture":
        return (
            "\n- The typed obligation rows are the compiler's to write: the architecture's "
            "top-level `obligations` list and each requirement's resolved rows come from the "
            "committed intent and functional spec. Name which obligations each requirement "
            "implements in that requirement's `obligation_ids` (`original_obligation_id` values); "
            "several requirements may name the same id when the design implements one obligation "
            "in more than one place. Never emit an obligation row or a paraphrase of one: a "
            "requirement that names an id no committed stage carries is refused. A unique reviewed "
            "physical owner is assigned for you when the evidence proves exactly one candidate. "
            "An `external_analog_source` obligation must be owned by its physical signal "
            "connector requirement; also name other implementing owners as needed. "
            "Bind that owner's actual connector pad on a non-power signal net to a public "
            "receiving input of the destination owner. Output, feedback and private sensor "
            "nets are not ingress. Report an unsupported external path rather than moving "
            "the sensor on board or swapping the user's amplifier. "
            "A `quantity`, `fabrication`, or "
            "`negative` board-wide fact needs no owner. A `quantitative` row needs an owner unless "
            "it explicitly measures the board/PCB outline with a geometric unit (for example board "
            "width in mm) or names the board's own build stack-up in `layers`/`plies`; voltage, "
            "current, frequency, pitch, and component values remain on the "
            "realizing requirement. A board/PCB outline is `fabrication`, never `physical`; a "
            "mounting hole remains a realizable physical obligation. "
            "A functional block whose nonempty obligation IDs exclusively measure board outline "
            "dimensions or layer count is realized by geometry/stack-up, not by a component. "
            "Keep those measurements; never add an empty header to own them. "
            "Every real requirement, including a supporting regulator, needs nonempty "
            "functional_blocks naming existing committed blocks it serves. If no separate "
            "regulator block exists, name the power or powered-device block; do not invent "
            "a new Functional Spec block or leave its membership empty. "
            "Use the published finite lowerer interfaces and supported parameters; "
            "a failed supported lowerer is a contract defect, not permission to invent "
            "an alternate interface. Use published logical port keys for `signals`, `supply`, "
            "and `ties`; the compiler derives physical pins and support circuitry, not the "
            "intended electrical peers. Only uncurated hardware needs `declared_ports`. "
            "For pin-header, pinN is physical pad N regardless of binding order. The exact "
            "contact-count obligation sizes the carrier, including trailing spares; leave spare "
            "pads individually unbound and preserve the requested pitch and explicit pinout. "
            "For a single two-wire supply on a `screw-terminal`, source the input rail "
            "from `positive` and use `negative` as its return, or use `pin1`/`pin2` consistently. "
            "Do not connect application signals, button outputs or an LED drive to these contacts. "
            "For an always-on power LED, tie the reviewed status LED's `drive` contact "
            "to the indicated rail and `gnd` to its return; no application signal is needed. "
            "A separate signal header needs a stated functional purpose, actual signal endpoints "
            "and their reference. Do not replace a required JST carrier with a generic header. "
            "For SPI use a published controller's SCK/MOSI/MISO/CS on distinct contacts with "
            "that controller's return. "
            "\n- For a removable regulator enable jumper choose a converter with reviewed EN "
            "control at the required input/output and current. If its recipe offers "
            "`enable_control=true` and owns an `enable_jumper`, bind the typed enable and jumper "
            "obligations to that converter, set the parameter, and omit a separate jumper or "
            "external EN net. An always-on three-pin module with no EN cannot implement this. "
            "For a separate switch circuit provide a sourced, compatible logic rail and one "
            "actual controlled input, or explicitly expose the switch signal and return as "
            "a user input interface. A reset must actuate an actual published reset function: "
            "do not fake one on a random GPIO or on the raw supply. A recipe-owned reset button "
            "implements the obligation without another switch. "
            "For typed `regulator-reset`, use its actual regulator as owner. "
            "The reviewed `tps54331-3v3-shunt-controls` family is a 3.3 V/0.5 A "
            "regulator from 18–28 V with independently selectable `reset_control` and "
            "`enable_control`. Set the required controls true and assign their functional "
            "blocks and obligations to this regulator: it already owns the momentary "
            "shutdown button and removable disable shunt, using unswitched input bias. "
            "It publishes no external EN pin; do not add redundant standalone controls or "
            "drive its enable from the rail that it switches. Route independent application "
            "buttons separately: distinct switch-input signals and one shared return on "
            "their dedicated header. "
            "\n- Verify I2C resources before choosing a channel topology. A published "
            "`fixed_i2c_address` is immovable for that construction: multiple copies on the "
            "same SDA/SCL pair are not independent channels. Use reviewed individually "
            "addressed devices, independent buses, or independently acquired analog channels "
            "as appropriate; preserve the requested channel count. For an I2C EEPROM keep its "
            "SDA/SCL on the declared controller bus with a distinct address. "
            "Each independent MCU signal needs its own application port: `output_<id>` "
            "names one physical GPIO channel, not a shared bus index. For example, "
            "`output_hub75_r0` and `output_hub75_g0` are different ports; do not bind "
            "both colour signals to `output_0`. Different named signals sharing a source "
            "port are refused. To fan out one signal, list its destinations in `to`. "
            "Use neutral input_<id>/adc_<id> for unconstrained analog inputs: reviewed analog "
            "producer connections require actual ADC-capable physical pads. gpioN preserves an "
            "explicit physical GPIO and cannot be silently reassigned. "
            "Lowerer supply_port_keys are authoritative: relay/ULN2003 vmotor feeds the "
            "coil/driver supply independently of controls and switched contacts. Several "
            "published supplies require explicit supply_bindings. Relay output terminals are "
            "compiler-owned; do not add duplicate relays or connectors. "
            "Fixed-output regulators must match bound input/output rails and current; changing "
            "an output_voltage parameter cannot change a fixed divider. Choose only a compatible "
            "reviewed construction, preserving requested exact parts and rail voltages. "
            "Use the recipe's conversion_operating_contract. Its current ceiling is not a "
            "board thermal, transient, or header-load guarantee. When selecting a reviewed "
            "recipe, remove any stale declared_ports from a different device. "
            "For published lowerer supply ports such as analog `vplus` or relay `vmotor`, "
            "bind that rail's `from` to an actual input contact or regulator output, not null "
            "or a load pin. Keep the requested input source. Use a compatible reviewed "
            "regulator after any requested input protection when conversion is needed. "
            "For generic ambient-light acquisition where direct MCU ADC is not required, an "
            "existing alternative is TEMT6000X01 at 3.3 V into ADS1115IDGSR io0 (AIN0, pin 4), "
            "then the MCU's allocated I2C SDA/SCL. Share 3.3 V/GND, use address_strap=gnd, "
            "tie unused io1/io2/io3 to GND, leave unused interrupt unbound, and include "
            "i2c-pullups at 3.3 V/400 kHz/50 pF (4.7k); the ADC owns its 100 nF bypass. "
            "Record single-ended AIN0, +/-4.096 V full scale and at least approximately 50 us "
            "after stable supply before I2C. This is a powered connectivity contract, not a "
            "precision, settling-rate, calibration or independent-power guarantee; preserve "
            "and reject unsupported quantitative requirements. Do not rewrite an explicit "
            "direct-MCU-ADC requirement into this alternative. The direct 3.3 V light output "
            "is not safe for the reviewed ESP32-S3 ADC's 2.9 V limit; a producer's claimed "
            "consumer_input_max_v cannot enlarge the actual consumer domain. "
            "\n- Every owned `external_interface` obligation needs a requirement selecting "
            "a reviewed construction from `extras.circuit_recipes` or `extras.circuit_lowerers` "
            "whose `external_interface_protocols` contains the retained protocol. Use its "
            "published `family` and, when deliberately selecting that construction, "
            "`exact_part`. A sheet title, topology prose, `comms_protocols`, generic "
            "edge header, or obligation ownership alone does not select an implementation. "
            "Power the selected construction through `supply`/`power.rails` and connect "
            "its published contacts through application `signals`; the compiler "
            "derives port bindings. Do not invent ports or duplicate a connector already "
            "owned by that reviewed construction. Preserve explicit interface protocols "
            "and requested physical connector classes."
            "\n- For an unspecified passive speaker output, use the reviewed "
            "pam8302a-pwm-speaker@2 recipe (family pwm-passive-speaker-driver): connect 5 V supply and ground, "
            "and declare an MCU PWM output signal to the recipe's pwm input. Its two-pin "
            "header is included and bridge driven, never grounded. For an unspecified load "
            "default to an 8 ohm, at least 2 W speaker and budget 0.6 A at 5 V; do not add "
            "a second speaker connector. Preserve any explicitly different speaker ratings. "
            "Explicit external-amplifier or line-level outputs do not require this amplifier. "
            "\n- For a powered addressable LED string with no specified current, assume "
            "a maximum external string load of 0.25 A, and record this limit in assumptions. "
            "Preserve any user-specified load; never reduce it to fit a supply. Include "
            "the external string load, onboard amplifier and interface planning reserves "
            "(`supply_current_reservations_a` in recipe summaries), and any downstream "
            "logic converter input current in the simultaneous upstream rail budget. "
            "These reservations are conservative planning allocations, not measured "
            "consumption or manufacturer maximums; `rated_output_current_a` is capacity. "
            "Account for conversion losses and every shared rail; select an adequately "
            "rated supply if the original capacity cannot cover all concurrent loads. "
            "For a HUB75 panel default to external 5 V panel power, not board-powered "
            "panel LEDs, unless board panel power is explicitly requested. Record that "
            "arrangement and that panel current is unmeasured and model-specific; do not "
            "assume a particular panel SKU. Record the numeric USB PD source voltage "
            "and current required for the bound concurrent converter and load allocations, "
            "including conversion losses and positive margin; it is an operating-source "
            "assumption, not a measurement. Preserve explicit user source and load values. "
            "A selectable PD construction exposes every selectable voltage and its transient "
            "envelope to downstream parts; check all of their reviewed ratings. The reviewed "
            "PD receptacle construction does not guarantee above 3 A. "
            "For a default fixed 9 V input, use family usb-pd-fixed-trigger "
            "(ch224k-pd-trigger@3): it already includes the PD receptacle and owns CC "
            "internally; its only published ports are vbus and gnd. Do not add another "
            "PD receptacle or CC signals to that fixed block. The separate "
            "tps26631-pd-power-path has input/output/gnd/power_good ports, never CC ports. "
            "Declare the fixed trigger's rail from its vbus and feed the AP converters "
            "from that rail; the compiler inserts the controlled series path, splits raw "
            "and protected rails, and connects its power-good to their enable pins. "
            "Normally let the compiler add this path. If you explicitly declare the "
            "controlled path, supply both AP converters from a rail sourced by that "
            "path's output, never from its raw input or the trigger's vbus. Merely "
            "declaring a protection part does not protect a load wired around it. "
            "If a retained power-to-power conversion obligation needs a physical owner, "
            "explicitly declare that controlled path for an unchanged-voltage path, "
            "or the actual regulator for a voltage change, and assign the conversion's "
            "obligation_ids to that implementing requirement. Do not assign that "
            "conversion id to the PD trigger or source connector: their vbus/gnd "
            "ports accept power but have no distinct power input and output. Keep "
            "the trigger's identity, PD function and functional-block mapping intact. "
            "A user-requested selectable trigger instead exposes cc1/cc2 to its separate "
            "PD-only receptacle; preserve that different contract. The reviewed controlled "
            "PD power path holds downstream bulk capacitance and regulators off at the 5 V "
            "pre-negotiation fallback, then ramps after the 9 V contract; its hardware "
            "power-good holds downstream AP63203/AP63205 converter enables low until the "
            "bulk output reaches its ready threshold. Pre-negotiation loading consists of "
            "the controller and path quiescent currents and the limited "
            "raw VBUS capacitance; this is not whole-board 5 V operation or a 3 A startup "
            "requirement. Full external-output operation requires negotiated voltage and "
            "sufficient source current. Do not claim an arbitrary adapter works or that a "
            "converter's full rated output is available to one load while other loads are powered. "
            "A family name is not an ordering code: leave `exact_part` null unless "
            "the user actually requires a specific part, or a particular reviewed "
            "construction is deliberately selected. Preserve user-specified exact parts, "
            "memory, radio, USB, electrical and load ratings. Recipe current ratings and "
            "allowed parameters describe the reviewed circuit, not the headline rating "
            "of its controller or module; do not invent a higher current rating. "
            "For an unspecified programming method, choose a published production recipe "
            "and its actual ports rather than adding an unrequested USB data interface. "
            "For relay outputs with unspecified coil voltage, compare the published "
            "lowerer choices against the actual input rail and use a compatible coil "
            "supply; contact ratings and the coil supply are distinct requirements. "
            "Recipe `default_for_family` identifies the resolver's family default; a "
            "production UART variant may share that family and be chosen by the resolver "
            "when programming and USB are unconstrained. When selecting among generic "
            "families, prefer a compatible reviewed default whose principal-part assembly "
            "snapshot is present and stocked over one absent or dry in that snapshot. "
            "That snapshot covers only the pinned principal part, not retail or the other "
            "parts of the circuit, and its absence means unknown, not unavailable. "
            "Never substitute it for a user-required exact identity or capability. "
            "Different grounds or rails must not be merged by name similarity. "
            "A declared standard form factor requires its real owned stacking "
            "connectors, not generic headers added after wiring; their pin maps come "
            "from the template. The STANDARD FORM FACTOR block in this prompt lists "
            "that template's fixed connector roles and pin maps verbatim: emit exactly "
            "those roles as your stacking requirements.\n"
            "- For RP2040, use breakout_style='none' for an integrated application-board "
            "core. gpio_exposed limits allocatable MCU GPIOs; it does not put pads on the "
            "board edge. Use breakout_style='castellated' only for a requested fabricated "
            "castellated breakout; it provides two banks of 17 contacts at 2.54 mm pitch. "
            "An ordinary SPI, I2C or GPIO connector still needs its own physical requirement.\n"
            "- CH340C and CP2102N recipes already include their USB-C receptacle, "
            "protection and CC resistors: do not add another connector on that data pair. "
            "Assign all functions that it implements to its functional_blocks, including "
            "a separately listed USB-connection block; one circuit may own several functions. "
            "Declare its USB VBUS as a separate 5 V rail, not the MCU's 3.3 V supply. "
            "Use supply_bindings={'vbus':'VBUS'} to bind that declared rail explicitly. "
            "CH340C and its MCU should share the same logic supply. "
            "For RP2040 plus a USB-UART bridge, use programming='swd' unless native USB "
            "programming was requested; UART carries application data, not RP2040 ROM "
            "programming. Keep any explicit native_usb/programming parameters consistent "
            "with that choice."
            " When PD power input and native-USB programming use separate receptacles, "
            "declare the programming socket's 5-V VBUS rail in `rails` on both USB data "
            "signals. Never join programming VBUS to negotiated PD VBUS or regulated board "
            "power. Preserve an explicitly requested single-connector design."
        )
    if stage == "bom":
        return (
            "\n- ARCHITECTURE DECISIONS ARE CLOSED: the committed architecture is binding. "
            "Never ask the user to choose an MCU, programming interface, control architecture, "
            "topology, sheet, or component family that architecture already decided. In a work "
            "unit, emit only the named requirement and owned role; components for sibling "
            "requirements are rejected. For beginner/intermediate users, select a concrete "
            "suitable part and record the default. A user question is allowed only for a "
            "genuine unresolved sourcing failure or an explicit user-named-part substitution "
            "that cannot be resolved automatically; it must offer 2-4 concrete viable options.\n"
            "\n- TOOLS available this stage: list_parts (curated bundles + exact symbol/"
            "footprint strings); search_symbols / search_footprints (find a stock KiCad symbol / "
            "footprint id by keyword); lookup_symbol (verify a 'Library:Name' symbol exists + "
            "pins); lookup_footprint (verify a footprint exists + pad count); lookup_lcsc_id "
            "(MPN/keyword -> LCSC C-number); add_part_from_lcsc (fetch a real symbol+footprint "
            "bundle into the project).\n"
            "- STOCK IS A HARD GATE: never specify a low-stock part. A pick must clear at "
            "least 100 units of JLCPCB-assembly stock ('stock' in lookup_lcsc_id output / the "
            "`stock` column in list_parts) AND be orderable at the lcsc.com retail storefront "
            "('retail_stock'); the commit gate bounces a pick that fails either, forcing a "
            "costly re-draft. The selection tools already enforce this: lookup_lcsc_id vetoes a "
            "below-floor match and hands back a stock-sorted candidate list, and a list_parts "
            "bundle flagged `⚠<100` is below the floor — do NOT adopt it. Generic passives "
            "always have in-stock equivalents; never fight for a specific dry C#.\n"
            "- A SOURCING C# MUST MATCH THE FOOTPRINT: an 'LCSC C#' in sourcing_note must be "
            "the exact part the symbol/footprint were drawn for — never a merely-equivalent "
            "part (the commit gate bounces e.g. a chip resistor pinned to a trimmer footprint, "
            "or an elbow/right-angle connector pinned to a _Vertical footprint). If the right "
            "orderable part exists only as a C#, add_part_from_lcsc it and use that bundle's "
            "own symbol/footprint ids instead of a stock footprint.\n"
            "- NEVER guess a stock 'Library:Name'. If unsure of the exact symbol OR footprint id, "
            "call search_symbols / search_footprints by keyword (e.g. 'conn 02x08', "
            "'pinheader 2x08', 'barreljack') to find it; a symbol or footprint that does not "
            "resolve is rejected at commit.\n"
            "- Use a library bundle VERBATIM only when it supports every required signal: "
            "symbol '<name>:<sym>', footprint '<name>:<fp>'. The usb-c-16p bundle is USB2-only; "
            "SuperSpeed TX/RX pairs require a verified full-contact USB-C receptacle.\n"
            "- Trivial / generic parts from STOCK KiCad: discrete passives (R, C, L, LED, diode) "
            "AND generic mechanical/connectors (pin headers, barrel jacks, battery holders, basic "
            "switches). Use Device:R / Device:C / Device:L / Device:LED for passives. For their "
            "footprints use these DEFAULTS VERBATIM (already verified -- do NOT call a tool to "
            "check them): R -> Resistor_SMD:R_0603_1608Metric, C -> Capacitor_SMD:C_0603_1608Metric, "
            "L -> Inductor_SMD:L_0805_2012Metric, LED -> LED_SMD:LED_0805_2012Metric, "
            "diode -> Diode_SMD:D_SOD-123. The house default for R and C is 0603; prefer 0603 or "
            "SMALLER and go to a LARGER package (0805/1206/...) ONLY when the required value or "
            "power/voltage rating is not available in 0603 or smaller. For DECOUPLING/bypass caps "
            "on an LED array, size them to sit beside the LEDs: 0603 by default, or 0402 when the "
            "LED package is smaller than 2.5 mm (e.g. WS2812 2020/1515/1313). Only call "
            "search_footprints for a passive if the board needs a DIFFERENT package (e.g. 0402, or "
            "through-hole 'LED_THT:LED_D5.0mm...'). For connectors/mechanical, call "
            "search_footprints for the exact id (e.g. "
            "'Connector_PinHeader_2.54mm:PinHeader_2x08_P2.54mm_Vertical'); when results "
            "include a curated bundle, the bundle WINS over a stock footprint. For an ordinary "
            "1xNN pin header, use the verified symbol pattern Connector_Generic:Conn_01xNN "
            "with the matching Connector_PinHeader_2.54mm:"
            "PinHeader_1xNN_P2.54mm_Vertical footprint (NN is zero-padded, such as 02 or 09). "
            "For a plain test point use Connector:TestPoint; these exact stock families need "
            "no lookup. Connectors with a mating or orientation constraint (RF/coax: BNC, SMA, "
            "U.FL; USB; card sockets) are NOT generic: use a curated bundle, or resolve the real "
            "part with "
            "lookup_lcsc_id + add_part_from_lcsc — never a stock footprint drawn for a "
            "different manufacturer's connector.\n"
            "- ICs, sensors, MCUs, regulators, or ANY part where a specific MPN matters: do NOT "
            "pick a stock symbol/footprint. Resolve the real part: lookup_lcsc_id then "
            "add_part_from_lcsc, then list_parts to read the exact '<name>:<sym>' / '<name>:<fp>' "
            "strings. Substituting a generic stock part for a specific IC is wrong.\n"
            "- SEARCH BUDGET: lookup_lcsc_id is one query + at most one retry per part (retry "
            "with the bare part family, no descriptive words). If it still misses — or reports "
            "the backend unreachable — STOP searching for that part. Select a different "
            "concrete implementation only if it satisfies the same original physical, "
            "functional, quantitative, and identity obligations. A material substitution "
            "requires an explicit human-approved contract change; an assumption, "
            "substitution-ledger row, model default, or auto-answer is not consent. "
            "Otherwise report the unresolved sourcing/coverage obligation, never "
            "a header or annotation pretending to implement the required device. "
            "Generic passive choices remain allowed within the declared ratings.\n"
            "- POLARIZED caps: an electrolytic/tantalum bulk or reservoir cap uses symbol Device:CP with a polarized footprint (a CP_* or Capacitor_Tantalum_* footprint) -- NEVER Device:C / C_* (non-polarized ceramic/film only); the symbol/footprint polarity mismatch is rejected at commit (9.25).\n"
            "- EFFICIENCY: most work units require ZERO tool calls: use matching curated "
            "parts and the verified generic defaults above directly, without rechecking them. "
            "If a genuinely missing part remains, you have ONE optional tool-call round; batch "
            "every independent lookup together in that turn. The next response is final JSON, "
            "so never spend the lookup round verifying a result already in the prompt.\n"
            "- ONE BOM REPRESENTATION: output `groups` only. Each group is one identical "
            "component type with a stable lowercase `id`, uppercase `reference_prefix`, "
            "integer `quantity`, and the shared value/symbol/footprint/sheet fields. KiCraft "
            "assigns references sequentially per prefix in group order; never emit refs or "
            "individual parts. Use quantity 1 for a unique component.\n"
            "- ARRAYS REFERENCE GROUPS: arrays[].group_id names one complete group; KiCraft "
            "derives its member refs. Do not enumerate array refs.\n"
            "- SHEET NAMES ARE CLOSED: every groups[].sheet must copy one "
            "architecture.sheets[].name verbatim; never invent a sheet name.\n"
            "- Every symbol AND footprint MUST resolve to a real file. When finished, output "
            "ONLY the BOM slot JSON."
        )
    if stage == "wiring":
        return (
            "\n- OUTPUT FINAL PIN STATE: `pins` contains exactly one record for every "
            "(component ref, pin number). A connected pin is "
            '{"ref":"U1","pin":"1","net":"+3V3"}; an intentionally unused pin is '
            '{"ref":"U1","pin":"2","no_connect":true}. Do not emit connection rows, '
            "sheet names, endpoint lists, or patch operations; KiCraft derives them.\n"
            "- NET COVERAGE IS ENFORCED: every (ref, pin) in extras.symbol_pinouts must "
            "appear exactly once. Omitting or duplicating a pin fails commit.\n"
            "- Use exact pin NUMBERS from extras.symbol_pinouts, never pin names.\n"
            "- `net` should match an architecture power net or inter-sheet net verbatim "
            "where applicable; descriptive sheet-local names are allowed.\n"
            "- PULL-UP / PULL-DOWN: assign the signal-side resistor pin to the signal net "
            "and its rail-side pin to the power or ground net. Rail names belong in `net`, "
            "never `ref`.\n"
            "- SERIES COMPONENTS MUST FORM A COMPLETE PATH: a two-terminal resistor, capacitor, "
            "inductor, ferrite, diode, or fuse uses distinct nets on its two sides, and EACH net "
            "must also reach another component pin. For example: source pin + R1.1 use `SIG_IN`; "
            "R1.2 + destination pin use `SIG_OUT`. When inserting a series part into an existing "
            "signal, move the destination pin to the new local net; leaving both endpoints on the "
            "old net makes the new net dangle, while putting both resistor pins on one net shorts "
            "the part out.\n"
            "- BOM SHORTFALL = SELF-REPAIR, NOT A USER QUESTION: if required support parts "
            'are missing, emit one blocking question with `reconcile_target":"bom"` and '
            "a precise instruction. Do not invent refs or mark required pins no-connect.\n"
            "- Use compact JSON. Correction always returns this same complete `pins` shape."
        )
    return ""


def _format_core_defaults_block(rows) -> str | None:
    """Compact prompt rendering of the core-components registry: the curated
    default part per common functional block (repo catalog core_blocks.json,
    synced into /admin/core-components). The notes and price/stock snapshots
    are deliberately dropped; this table rides the user prompt through every
    BOM tool round, so it must stay small (~6.5KB for 49 rows). Rows the admin
    disabled are skipped, and rows whose default C# is missing or below the
    JLC stock floor in the current offline catalog are omitted (with a caveat
    line) so the model never adopts a dry default — no live retail lookup
    here; the lookup tool + §9.26 gate own that. None when nothing remains."""
    live = [r for r in (rows or []) if r.get("enabled", True)]
    dropped = []
    if live and jlcparts.available():
        floor = _stock_floor()
        kept = []
        for r in live:
            cid = (r.get("default_lcsc") or "").strip()
            if not cid and r.get("bundle"):
                # Bundle rows carry their C# in the vendored manifest, not in
                # default_lcsc -- they were invisible to this dry filter, and
                # the prompt tells the model NOT to re-verify bundle rows, so
                # a dry bundle default was a guaranteed §9.26 bounce on every
                # adoption (live board 631, drv8833: 3,299 assembly but 0
                # lcsc.com retail -- 2026-07-19 review §5.2).
                cid = _bundle_sourcing_lcsc(str(r.get("bundle")))
            if cid:
                hit = jlcparts.lookup(cid)
                # None = pruned out of the catalog (curated C#s are real
                # parts, so absence means effectively dry) — same fate as a
                # sub-floor row.
                if hit is None or (hit.get("stock") or 0) < floor:
                    dropped.append(f"{r.get('function_key')} ({r.get('default_mpn')})")
                    continue
                # Retail: act only on a FRESH cached storefront reading (the
                # BOM tools populate the cache during normal runs); no
                # network from the prompt-assembly path.
                retail = lcsc_retail.cached_stock(cid)
                if (
                    lcsc_retail.enabled()
                    and retail is not None
                    and retail < lcsc_retail.retail_floor()
                ):
                    dropped.append(f"{r.get('function_key')} ({r.get('default_mpn')}; retail-dry)")
                    continue
            kept.append(r)
        live = kept
    if not live:
        return None
    lines = [
        "## Core component defaults",
        "Curated default part per common functional block. Precedence: a matching "
        "curated bundle in the available-parts table > the core default below > "
        "research tools. When a needed function matches a row and no stated "
        "constraint disqualifies it, adopt the default directly:",
        "- Rows with a `bundle` are ALREADY in the parts library: take the exact "
        "'<bundle>:<symbol>' / '<bundle>:<footprint>' strings from the "
        "available-parts table (extras.parts_block) or list_parts. Do NOT call "
        "add_part_from_lcsc or lookup_lcsc_id for these.",
        "- Passive series rows (no C-number) name the package to use with stock "
        "Device:R / Device:C symbols.",
        "",
        "| function_key | block | qualifier | default part | LCSC | package | bundle |",
        "|---|---|---|---|---|---|---|",
    ]
    caveats = []
    for r in live:
        cells = (
            r.get("function_key"),
            r.get("display_name"),
            r.get("qualifier"),
            r.get("default_mpn"),
            r.get("default_lcsc"),
            r.get("package"),
            r.get("bundle"),
        )
        lines.append("| " + " | ".join(str(c) if c else "-" for c in cells) + " |")
        if re.search(r"\b(WLP|CSP|BGA)\b", r.get("package") or ""):
            caveats.append(
                f"- {r.get('function_key')} ({r.get('default_mpn')}): "
                f"{r.get('package')} is machine-assembly-only; if hand assembly "
                "is required, research an alternative instead of adopting it."
            )
    if caveats:
        lines += ["", "### Package caveats", *caveats]
    if dropped:
        lines += [
            "",
            f"({len(dropped)} core default(s) omitted — below the "
            f"JLC stock floor in the current catalog: "
            f"{', '.join(dropped)})",
        ]
    return "\n".join(lines)


# Hand-written compact example instance per stage. A mid-tier model pattern-
# matches one worked example far more reliably than it infers nested-optional
# shape from a raw $defs/anyOf schema dump (2026-07-19 review §7.1). Every stage
# carries one -- DeepSeek's `json_object` mode (the `deepseek` profile) asks for
# a concrete example to copy, and the nested architecture/BOM/wiring slots need
# it most. Each example is a tiny 3.3V-regulator board so the stages teach a
# consistent story, and every one is validated against the real Pydantic models
# in tests/test_stage_driver_prompt_examples.py, so a schema change that breaks
# an example fails the suite instead of teaching the model a bounce.
_WORKED_EXAMPLES = {
    "intent": (
        '{"goal": "Regulate a 5V DC input to 3.3V at up to 100 mA for a '
        'breadboard project", "constraints": ["Input: 5V DC barrel jack", '
        '"Output: 3.3V at up to 100 mA", "Single rectangular board"], '
        '"named_parts": [], "inferred_expertise": "beginner", '
        '"assumptions": [], "project_stem": "REG_3V3"}'
    ),
    "functional_spec": (
        '{"blocks": ['
        '{"name": "POWER INPUT", "category": "power", "purpose": "Accept the 5V '
        'DC input and protect against reverse polarity", "count": 1, '
        '"obligation_ids": []}, '
        '{"name": "3V3 REGULATOR", "category": "power", "purpose": "Regulate the '
        '5V rail down to a clean 3.3V logic rail", "count": 1, '
        '"obligation_ids": []}], '
        '"connections": [{"from_block": "POWER INPUT", "to_block": '
        '"3V3 REGULATOR", "signal_type": "power", "description": "5V rail to the '
        'regulator input"}], '
        '"assumptions": ["Linear regulator chosen over a buck for the low current '
        '(defaulted)"]}'
    ),
    "architecture": (
        '{"topologies": {"POWER": "Linear regulator"}, "comms_protocols": [], '
        '"mcu_present": false, "power": {"rails": {"+5V": {"voltage": 5.0, '
        '"from": "jack.pin1"}, "+3V3": {"voltage": 3.3, "from": "reg.output"}}}, '
        '"sheets": [{"name": "POWER", "stem": "POWER", "role": "power", '
        '"function": "Regulate the 5 V input to 3.3 V and distribute both rails", '
        '"from_library": null, "library_instance": null, "replication_group": null, '
        '"replication_instance": null}], "requirements": [{"id": "jack", "sheet": '
        '"POWER", "role": "power_input", "family": "pin-header", "exact_part": '
        'null, "parameters": {"rows": 1, "gender": "female"}, "supply": null, '
        '"programming": null, "interfaces": [], "functional_blocks": '
        '["POWER INPUT"], "obligation_ids": [], "ties": {"pin2": "GND"}, '
        '"declared_ports": []}, '
        '{"id": "reg", "sheet": "POWER", "role": "regulator", "family": '
        '"me6211-3v3", "exact_part": "ME6211C33M5G-N", "parameters": {}, '
        '"supply": "+5V", "programming": null, "interfaces": [], '
        '"functional_blocks": ["3V3 REGULATOR"], "obligation_ids": [], "ties": {}, '
        '"declared_ports": []}], '
        '"signals": [], "assumptions": ["Linear regulator chosen for the low '
        'current (defaulted)"]}'
    ),
    "bom": (
        '{"groups": ['
        '{"id": "regulator", "reference_prefix": "U", "quantity": 1, '
        '"value": "L78L33_TO92", "symbol": "Regulator_Linear:L78L33_TO92", '
        '"footprint": "Package_TO_SOT_THT:TO-92_Inline", "sheet": "POWER", '
        '"mpn": "L78L33ACZ"}, '
        '{"id": "bulk_cap", "reference_prefix": "C", "quantity": 1, '
        '"value": "10uF", "symbol": "Device:C", '
        '"footprint": "Capacitor_SMD:C_0603_1608Metric", "sheet": "POWER"}, '
        '{"id": "bypass_cap", "reference_prefix": "C", "quantity": 1, '
        '"value": "100nF", "symbol": "Device:C", '
        '"footprint": "Capacitor_SMD:C_0603_1608Metric", "sheet": "POWER"}, '
        '{"id": "input_jack", "reference_prefix": "J", "quantity": 1, '
        '"value": "DC barrel jack", "symbol": "Connector:Barrel_Jack_Switch", '
        '"footprint": "Connector_BarrelJack:BarrelJack_Horizontal", '
        '"sheet": "POWER"}], '
        '"assumptions": ["Input jack selected from stock library (defaulted)"], '
        '"substitutions": []}'
    ),
    "wiring": (
        '{"pins": ['
        '{"ref": "J1", "pin": "1", "net": "VIN"}, '
        '{"ref": "U1", "pin": "3", "net": "VIN"}, '
        '{"ref": "C1", "pin": "1", "net": "VIN"}, '
        '{"ref": "U1", "pin": "1", "net": "+3V3"}, '
        '{"ref": "C2", "pin": "1", "net": "+3V3"}, '
        '{"ref": "J1", "pin": "2", "net": "GND"}, '
        '{"ref": "U1", "pin": "2", "net": "GND"}, '
        '{"ref": "C1", "pin": "2", "net": "GND"}, '
        '{"ref": "C2", "pin": "2", "net": "GND"}, '
        '{"ref": "J1", "pin": "3", "no_connect": true}]}'
    ),
}


def _worked_example(stage: str, *, work_unit: bool = False) -> str:
    example = _WORKED_EXAMPLES.get(stage)
    if not example:
        return ""
    scope = "work unit" if work_unit else "slot"
    return (
        f"\nWorked example of a VALID {scope} (a tiny 3.3V-regulator board -- "
        "match its SHAPE and compact one-line-per-item style, not its "
        "content; when scoped, emit only the named ownership boundary):\n" + example + "\n"
    )


def _collection_bounds_sentence(bounds: tuple[CollectionBound, ...]) -> str:
    """Render collection policies once for both normal and recovery prompts."""
    clauses: list[str] = []
    for bound in bounds:
        clause = f"The `{bound.field}` collection must contain at most {bound.total} items total"
        if bound.per_group is not None and bound.group_key is not None:
            clause += f" and at most {bound.per_group} items per `{bound.group_key}`"
        if len(bound.unique_keys) == 1:
            clause += f"; every `{bound.unique_keys[0]}` value must be unique"
        elif bound.unique_keys:
            keys = ", ".join(f"`{key}`" for key in bound.unique_keys)
            clause += f"; every ({keys}) combination must be unique"
        clauses.append(clause + ".")
    return " ".join(clauses)


def _bounded_output_contract(stage: str, bounds: tuple[CollectionBound, ...] | None = None) -> str:
    configured = STAGE_COLLECTION_BOUNDS.get(stage, ()) if bounds is None else bounds
    sentence = _collection_bounds_sentence(configured)
    if not sentence:
        return ""
    guidance = (
        "Emit each actual causal inter-block flow once. Do not enumerate all block pairs "
        "or signal-type combinations. Descriptions do not create new connections; "
        "reverse directions and different signal types belong only when real flows require them."
        if stage == "functional_spec"
        else "Emit only items required by the accepted intent and this stage's scope; "
        "do not pad collections with speculative or repeated items."
    )
    return (
        "\n\n=== BOUNDED OUTPUT POLICY ===\n"
        f"{sentence} {guidance}"
        "\n=== END BOUNDED OUTPUT POLICY ==="
    )


def _clarifying_questions_block(stage: str, allow_questions: bool, *, autonomous=False) -> str:
    """The clarify instruction for the contract's shape.

    When questions are allowed the schema carries a required ``questions`` array
    (empty is the normal answer); when they are not, the slot must be produced
    with defaults only. See ``stage_contracts._response_schema``.
    """
    if not allow_questions:
        return (
            "\n- CLARIFYING QUESTIONS ARE DISABLED for this call. Never infer a material "
            "requirement or consent. Preserve unresolved facts; cosmetic defaults alone "
            'may be recorded in `assumptions` ending with "(defaulted)".'
        )
    if stage == "intent":
        recommendation = (
            "For missing information the compiler prefers reviewed operating profiles. "
            "Offer concrete, conservative bench design targets in options; place the most "
            "defensible recommendation first, with a short reason, not a request to check "
            "specifications or approve. Leave assumptions empty. Never claim an external "
            "measurement. For conflicts describe what would need to change, without changing it. "
            if autonomous else "For unknown external facts recommend checking the actual specification first. "
        )
        return (
            "\n- INTERPRETATION AND CLARIFICATION: report what the user asked for; "
            "do not design the circuit in this stage. Leave unspecified implementation "
            "choices for the compiler to propose and review later. Do not ask the user to "
            "select a topology, an orderable part, or a connector the compiler can choose "
            "within the brief. Preserve any such choice the user explicitly requires. "
            "A shape alone does not imply an enclosure, a fixed size, or a mating pattern. "
            "Ask about fit only for an actual external constraint. Do not ask for equipment specs "
            "the brief does not imply. Distinguish a required output from what a source can supply. "
            "Keep generic component descriptors in typed obligations, not in named_parts. "
            "For repeated loads on a limited energy source clarify required simultaneous operation "
            "or duty cycle if unknown and material to feasibility; never assume intermittent use."
            "\n- Always flag missing, ambiguous, or conflicting user constraints needed to "
            "define the board's required operating or fit envelope (such as the available "
            "supply voltage, external load rating, or mating interface), or to resolve a "
            "conflict with an expressly required part. Do not invent an answer or ask about "
            "facts already supplied. Ask one decision per question. Use `material: true` "
            "and `blocking: true` for electrical, safety, sourcing and fit decisions. "
            "Only harmless preferences may use `material: false`. Give 2–4 distinct choices "
            "in `options`, recommended default first, and allow a freeform answer. "
            f"{recommendation}"
            "A recommendation is never a user requirement, approval or consent. "
            "Tag each question with `topics` from the schema: e.g. supply for the proposed "
            "power supply, usb-role for data versus power, cell for battery format, "
            "span for DAC output range, logic for digital levels, filter-loading for "
            "source/load impedance. Include every topic. Use other for unlisted decisions, "
            "fixed equipment facts, safety or compliance ratings and conflicts. Do not ask "
            "whether to change a required component just because it needs support circuitry."
            "\n- Return the flat intent fields with every known fact and typed obligation "
            "even when asking questions. Leave unknown facts unset; add the unanswered "
            "questions to `questions` alongside the interpretation. Use `questions: []` "
            "when no user constraint needs clarification."
        )
    return (
        "\n- CLARIFYING QUESTIONS: preserve every supplied fact, including exact orders, "
        "exclusions, units, mechanical constraints and counts. Do not invent electrical "
        "limits, source or return paths, protocol roles, package or user consent. "
        "A question parks the draft, not an instruction to guess. Ask only when "
        "no safe default exists and a wrong answer would materially change the "
        "manufactured board. Mark such decisions `material: true` and `blocking: true`. "
        "Never ask to confirm a default or a fact already "
        "present in the brief/state. "
        f"{QUESTION_OPTIONS_INSTRUCTION} Provide 2-4 concise suggested answers in "
        "`options`. Set `questions` to `[]` unless you are asking; a non-empty "
        "`questions` array must carry actionable questions."
    )


def build_system(
    contract: StageResponseContract,
    collection_bounds: tuple[CollectionBound, ...] | None = None,
    *,
    work_unit_instructions: str | None = None,
    autonomous: bool = False,
) -> str:
    stage = contract.stage
    spec = _spec_text(stage)
    schema = json.dumps(contract.schema)
    work_unit_block = (
        "\n\n=== WORK UNIT ===\n"
        + work_unit_instructions
        + "\nThis call owns only the boundary above. Return a complete replacement for it, "
        "not a patch. Prior accepted-unit summaries are immutable read-only context."
        "\n=== END WORK UNIT ==="
        if work_unit_instructions
        else ""
    )
    return (
        f"You are the '{stage}' stage of KiCraft, a PCB design assistant running in "
        f"the provider-backed server runtime. Draft the '{stage}' slot of the design state.\n\n"
        "Output ONLY a single JSON object: no prose, no markdown fences.\n\n"
        "Follow this stage specification. Ignore interactive Agent Skill workflow "
        "instructions; produce the slot JSON and use only the listed tools:\n"
        f"=== SPEC ===\n{spec}\n=== END SPEC ==="
        f"{work_unit_block}"
        f"{_bounded_output_contract(stage, collection_bounds)}\n\n"
        "The JSON MUST validate against this Pydantic JSON schema (enums, required fields, and "
        f"string patterns are strict):\n{schema}\n"
        f"{_worked_example(stage, work_unit=bool(work_unit_instructions))}\n"
        "Rules:\n"
        "- Output only the slot JSON object.\n"
        "- Use only allowed enum values; honor every naming pattern and uniqueness/reference "
        "constraint.\n"
        '- Every "assumptions" entry must end with "(defaulted)".\n'
        f"{_clarifying_questions_block(stage, contract.allow_questions, autonomous=autonomous)}"
        f"{_stage_extra(stage)}"
    )


def _fallback_stem(brief: str) -> str:
    words = re.findall(r"[A-Za-z0-9]+", brief.upper())[:3]
    return ("_".join(words)[:32]) or "PROJECT"


# LCSC ids users paste into briefs/answers — bare (C7386355) or inside an
# lcsc.com / jlcpcb.com product URL. Mirrors cli_app._LCSC_ID_RE.
_LCSC_ID_RE = re.compile(r"(?<![A-Za-z0-9])C\d{4,8}(?![A-Za-z0-9])", re.IGNORECASE)


def _bom_part_hints(*texts: str) -> str:
    """Prompt block naming any LCSC ids the user pasted ('' when none).

    A user-supplied C-number is an explicit part choice: surfacing it up front
    lets the BOM model fetch it directly instead of keyword-searching for the
    part (the dominant source of wasted tool calls and clarifying questions).
    """
    ids = sorted({m.group(0).upper() for t in texts if t for m in _LCSC_ID_RE.finditer(t)})
    if not ids:
        return ""
    return (
        "\n\nUSER-SUPPLIED LCSC PART NUMBERS (found in the brief/answers): "
        + ", ".join(ids)
        + "\nThese are explicit part choices: call add_part_from_lcsc for each "
        "FIRST and use the fetched bundle for the matching BOM line instead "
        "of searching for alternatives."
    )
