"""12 V power-indicator reference; not a controller-enable or fabrication recipe."""
from .models import (
    RecipeElectricalAssertion as Assertion,
    RecipeNoConnectSpec as NoConnect,
    RecipePinSpec as Pin,
    RecipePort as Port,
    RecipeSourceDocument as Source,
)
from .wave_b_power import _catalog_cap
from .wave_d_display import POWER_LED_AL8860, _part


# Use a separate versioned identity: neither CTRL nor the emitter's non-polar
# land has the same connection as the active family's original recipe.
AL8860_POWER_INDICATOR = POWER_LED_AL8860.model_copy(update={
    "recipe": "al8860-12v-power-indicator@1",
    "family": "12v-power-indicator",
    "exact_part": None,
    "default_for_family": False,
    "maturity": "experimental",
    "protected_aliases": (),
    "identity_aliases": (),
    "ports": (
        Port(name="vin", direction="power", supply_voltage_range_v=(11.4, 12.6)),
        Port(name="gnd", direction="power"),
    ),
    "parts": (
        *(part for part in POWER_LED_AL8860.parts if part.role in {"driver", "catch_diode"}),
        _part("emitter", "D", "JNJ-LTJW0115W120/63MIL/6500-7000K",
              "jnj-30101870-a3:JNJ-30101870-A3", "jnj-30101870-a3:LED-3535-JNJ-30101870-A3",
              mpn="JNJ-LTJW0115W120/63MIL/6500-7000K"),
        _part("inductor", "L", "100uH 5.3A SRP1770TA-101M",
              "srp1770ta-101m:SRP1770TA-101M", "srp1770ta-101m:SRP1770TA-101M",
              mpn="SRP1770TA-101M"),
        _part("sense", "R", "0.15R 1%", "Device:R", "Resistor_SMD:R_2512_6332Metric",
              mpn="RL2512FK-070R15L").model_copy(update={"sourcing_note": "LCSC C876469"}),
        _catalog_cap("input_bulk", "10uF 25V X7R").model_copy(update={"sheet_role": "interface"}),
        _catalog_cap("decoupling", "100nF 50V X7R").model_copy(update={"sheet_role": "interface"}),
    ),
    "pins": (
        *(pin for pin in POWER_LED_AL8860.pins
          if pin.role not in {"input_bulk", "decoupling"}
          and (pin.role, pin.pin) not in {("driver", "4"), ("emitter", "3")}),
        *(Pin(role=role, pin=pin, net=net) for role in ("input_bulk", "decoupling")
          for pin, net in (("1", "vin"), ("2", "gnd"))),
    ),
    "no_connects": (
        *POWER_LED_AL8860.no_connects,
        NoConnect(role="driver", pin="4"),
        NoConnect(role="emitter", pin="3"),
    ),
    "supply_current_reservations_a": {"vin": 0.4},
    "source_documents": (
        Source(url="https://www.diodes.com/datasheet/download/AL8860.pdf", title="Diodes AL8860",
               revision="9-2", reviewed_date="2026-12-13",
               sections=("Pin Descriptions", "Electrical Characteristics", "Inductor Selection")),
        Source(url="https://www.lcsc.com/datasheet/C19185884.pdf", title="JNJ 3535 white emitter",
               revision="A3", reviewed_date="2026-12-13",
               sections=("Package outline dimensions", "Absolute Maximum Rating", "Optical Characteristics")),
        Source(url="https://www.bourns.com/docs/product-datasheets/SRP1770TA.pdf",
               title="Bourns SRP1770TA shielded inductors", revision="current", reviewed_date="2026-12-13",
               sections=("Electrical Specifications", "Recommended Layout")),
    ),
    "electrical_assertions": (
        Assertion(code="led_power_indicator_reference", message=(
            "The VIN-to-SET 0.15 ohm shunt drives the 3 W-class emitter at 0.667 A nominal; "
            "96–104 mV threshold and 1% resistor tolerance give a 0.634–0.701 A static range "
            "before delay and switching effects. CTRL is left open as documented and cannot "
            "enable a separate controller. The emitter's pad 3 has no electrical tie."
        )),
        Assertion(code="pcb_release_hold", message=(
            "Reference only: validate the boost supply at low line and startup, LED forward "
            "voltage and current over temperature, isolated heat-spreader land, inductor/diode "
            "losses and routed thermal performance. JNJ recommends a metal substrate and "
            "heat-spreading area above 80 cm² for 3 W operation; an ordinary FR-4 board has no "
            "proven equivalence. The 0.4 A reservation is a 12 V planning value."
        )),
    ),
})
