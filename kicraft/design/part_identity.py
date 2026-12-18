"""Reviewed device, physical-part, and family membership relations.

Identity equivalence is deliberately narrow.  Physical selections are exposed
separately so validators can require an exact, portable symbol/footprint pair
instead of treating a matching product-family label as construction evidence.
"""

from __future__ import annotations
import re

from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Mapping

TPS54331_DDA_NATIVE_BUNDLE = "tps54331-dda-no-vip"
TPS54331_DDA_NATIVE_SYMBOL = f"{TPS54331_DDA_NATIVE_BUNDLE}:TPS54331DDAR"
TPS54331_DDA_NATIVE_LAND = f"{TPS54331_DDA_NATIVE_BUNDLE}:TI_TPS54331_DDA_PowerPAD_NoVIP"


@dataclass(frozen=True)
class ReviewedPart:
    """A reviewed physical candidate, or an explicit identity-only boundary.

    ``identity`` is an exact, normalized MPN/order code.  A portable candidate
    has non-``None`` ``bundle``, ``symbol``, and ``footprint`` fields; callers
    MUST use that symbol/footprint pair verbatim.  ``contacts`` enumerates
    signal contacts only (not mounting tabs).  An identity-only record models
    a reviewed package boundary but MUST NOT be selected for a BOM.
    """

    identity: str
    family: str
    package: str
    bundle: str | None
    symbol: str | None
    footprint: str | None
    physical_features: frozenset[str] = frozenset()
    function_keys: frozenset[str] = frozenset()
    contacts: tuple[str, ...] = ()
    manufacturer_sources: tuple[str, ...] = ()
    lcsc: str | None = None
    current_feedback: Mapping[str, object] = field(default_factory=dict)
    power_transfer: Mapping[str, object] = field(default_factory=dict)
    operating_limits: Mapping[str, object] = field(default_factory=dict)
    bootstrap: Mapping[str, object] = field(default_factory=dict)
    port_pins: Mapping[str, str] = field(default_factory=dict)
    support_network: Mapping[str, object] = field(default_factory=dict)

    @property
    def is_portable_candidate(self) -> bool:
        """Whether this record names a complete vendored library pair."""
        return self.bundle is not None and self.symbol is not None and self.footprint is not None


@dataclass(frozen=True)
class SupplierManufacturer:
    """Reviewed names for the same manufacturer in the two supplier catalogs."""

    retail: str
    assembly: str


# Scope each supplier spelling to the orders for which it was independently
# checked; a manufacturer alias is not evidence for an unrelated listing.
_REVIEWED_SUPPLIER_MANUFACTURERS = {
    code: SupplierManufacturer(retail, assembly)
    for retail, assembly, codes in (
        ("Walsin", "Walsin Tech Corp", "C127629"),
        ("NORDIC", "Nordic Semicon", "C190794"),
        ("E-Switch", "E-Switch", "C2886894"),
        ("MYOUNG", "MYOUNG", "C2979167"),
        ("ECS", "ECS", "C2636238"),
        ("NDK", "NDK", "C519280"),
        ("Samsung Electro-Mechanics", "Samsung Electro-Mechanics",
         "C107368 C1525 C29936 C66501 C23630 C1591 C15850 C52923 C5673 C49066"),
        ("muRata", "Murata Electronics",
         "C161304 C77177 C76915 C2912277 C77110 C77093 C86038 C77096 C71629 C161530 C408142 "
         "C77026 C77042 C77055 C77095 C85980"),
        ("Chilisin", "Chilisin Elec", "C2903683"),
        ("TDK", "TDK", "C694499 C76626 C694521"),
        ("Kinghelm", "Shenzhen Kinghelm Elec", "C2837587"),
        ("BOURNS", "BOURNS", "C34846 C840530"),
        ("KEMET", "KEMET", "C2167597 C21390358"),
        ("Amphenol", "Amphenol ICC", "C5119948 C178289 C3172723"),
        ("Ckmtw", "Ckmtw(Shenzhen Cankemeng)", "C124378 C124376"),
        ("XFCN", "XFCN", "C46595973"),
        ("MICROCHIP", "Microchip Tech", "C116490 C39051 C616056 C5458 C481364"),
        ("YAGEO", "YAGEO",
         "C95204 C723637 C116692 C5370002 C105580 C126359 C114928 C98220 C107701 C114668 C60490 "
         "C106235 C854236 C137714 C137752 C163425 C185343 C246015 C114610 C105579 C14675"),
        ("KANGNEX", "Ningbo Kangnex Elec", "C8404 C8401 C2931152"),
        ("NXP", "NXP Semicon", "C2678753"),
        ("AOS", "Alpha & Omega Semicon", "C431196 C15127 C20917"),
        ("MDD(Microdiode Semiconductor)", "MDD(Microdiode Semiconductor)", "C173431"),
        ("onsemi", "onsemi", "C81464 C895444 C23848"),
        ("UNI-ROYAL", "UNI-ROYAL(Uniroyal Elec)", "C25804"),
        ("ReSine PS", "ReSine PS", "C20617261"),
        ("Coilcraft", "Coilcraft", "C3911753"),
        ("Nichicon", "Nichicon", "C729678"),
        ("DMBJ", "DMBJ", "C970664"),
        ("ROQANG", "ROQANG", "C72482"),
        ("Samtec", "Samtec", "C7402729"),
        ("MAXIM", "Analog Devices Inc./Maxim Integrated", "C19738"),
        ("ADI", "Analog Devices", "C22261"),
        ("TI", "Texas Instruments", "C55266 C12084 C40256 C131941 C10425 C2864845 C89347"),
        # Vendored EasyEDA symbol manufacturer's label; archived assembly brand.
        ("TI(德州仪器)", "Texas Instruments", "C130026"),
        ("Korean Hroparts Elec", "Korean Hroparts Elec", "C530629 C165948"),
        ("LITEON", "Lite-On", "C125094"),
        ("DreamLNK", "DreamLNK", "C2844472"),
        ("ST", "STMicroelectronics", "C94085 C8734 C7519"),
        ("Bosch", "Bosch Sensortec", "C92489"),
        ("JST", "JST", "C160404"),
        ("CONNFLY Elec", "CONNFLY Elec", "C77831 C7430380"),
        ("kinghelm", "Shenzhen Kinghelm Elec", "C2797213"),
        ("YXC Crystal Oscillators", "YXC Crystal Oscillators", "C2682774"),
        ("C&K", "C&K", "C221681"),
        ("Raspberry Pi", "Raspberry Pi", "C2040"),
        ("ABRACON", "Abracon LLC", "C20625731"),
        ("Winbond", "Winbond Elec", "C179173"),
        ("ESPRESSIF", "Espressif Systems", "C2913201"),
        ("cjiang", "cjiang (Changjiang Microelectronics Tech)", "C167218"),
        ("Taiyo Yuden", "Taiyo Yuden", "C385906"),
        ("DIODES", "Diodes Incorporated", "C500782 C85098"),
        ("VISHAY", "Vishay Intertech", "C844904"),
        ("CHONGTIAN", "CHONGTIAN", "C54741550"),
    )
    for code in codes.split()
}


@dataclass(frozen=True)
class ReviewedAccessory:
    mpn: str
    manufacturer: SupplierManufacturer


# A procured accessory has supplier identity but no PCB symbol/land pair.
_REVIEWED_ACCESSORIES = {
    "C6680974": ReviewedAccessory("SNT-100-BL-G", SupplierManufacturer("Samtec", "Samtec")),
}


def reviewed_supplier_codes() -> tuple[str, ...]:
    """All exact orders with audited manufacturer identities in both feeds."""
    return tuple(sorted(_REVIEWED_SUPPLIER_MANUFACTURERS.keys() | _REVIEWED_ACCESSORIES.keys()))


def reviewed_supplier_manufacturer(lcsc: str) -> SupplierManufacturer | None:
    return _REVIEWED_SUPPLIER_MANUFACTURERS.get(lcsc)


def reviewed_accessory(lcsc: str) -> ReviewedAccessory | None:
    return _REVIEWED_ACCESSORIES.get(lcsc)


def recipe_order(part) -> ReviewedPart | None:
    """Reviewed ordering identity for an exact recipe-owned value and land."""
    if (
        part.recipe_id == "usb-c-usb2-device@2"
        and part.recipe_role == "usb_series"
        and part.value == "22R"
        and part.mpn is None
        and part.lcsc in (None, "C107701")
        and part.symbol == "Device:R"
        and part.footprint == "Resistor_SMD:R_0603_1608Metric"
    ):
        return reviewed_part("rc0603fr-0722rl")
    return None


def order_mpn(part) -> str | None:
    """The order code a purchased part claims, including a bound recipe order."""
    order = recipe_order(part)
    return order.identity if order is not None else part.mpn


# Manufacturer evidence reviewed 2026-09-16 is recorded per physical record.
# These metadata records are an inventory, not substitutions: the identity,
# package, and complete library pair all remain mandatory at selection time.
_NRF52840_QIAA_CONTACTS = tuple(
    "0 A8 A10 A12 A14 A16 A18 A20 A22 A23 "
    "B1 B3 B5 B7 B9 B11 B13 B15 B17 B19 B24 "
    "C1 D2 D23 E24 F2 F23 G1 H2 H23 J1 J24 K2 L1 L24 M2 N1 N24 "
    "P2 P23 R1 R24 T2 T23 U1 U24 V23 W1 W24 Y2 Y23 AA24 AB2 "
    "AC5 AC9 AC11 AC13 AC15 AC17 AC19 AC21 AC24 "
    "AD2 AD4 AD6 AD8 AD10 AD12 AD14 AD16 AD18 AD20 AD22 AD23".split()
)


# Exact 0402/0603 components for the QIAA reference development circuit.
# The first source is the manufacturer-authored drawing hosted by the supplier.
_BEACON_CAPACITORS = (
    # MPN, LCSC, metric package, F, maximum V, dielectric, tolerance, drawing ID.
    ("cl05b104ko5nnnc", "C1525", "0402", 100e-9, 16, "X7R", 0.10, "02336ea48ea44ca18c72517dd3cb7b47"),
    ("cl10b105ka8nnnc", "C29936", "0603", 1e-6, 25, "X7R", 0.10, "02336ea48ea44ca18c72517dd3cb7b47"),
    ("cl10b475kq8nqnc", "C107368", "0603", 4.7e-6, 6.3, "X7R", 0.10, "02336ea48ea44ca18c72517dd3cb7b47"),
    ("gjm1555c1h120fb01d", "C161304", "0402", 12e-12, 50, "C0G", 0.01, "4a08ecd0959b4a70a0cd51cfec2b2184"),
    ("grm1555c1h101ja01d", "C77177", "0402", 100e-12, 50, "C0G", 0.05, "1c0273bb6d714e9db52c7856051f2a55"),
    ("gjm1555c1hr80bb01d", "C76915", "0402", 0.8e-12, 50, "C0G", 0.125, "8349d1cf7cbc4c45a87e42e16d524dbe"),
    ("gcm1555c1hr50wa16d", "C2912277", "0402", 0.5e-12, 50, "C0G", 0.10, "42de420eac4ba4a2b5dceb9146b57c01"),
)
_BEACON_INDUCTORS = (
    ("hp0402-4n7h-n", "C2903683", 4.7e-9, 0.03, "9297b0d141d706c4dff59fea42e7fa4e"),
    ("lqg15hs6n8j02d", "C77110", 6.8e-9, 0.05, "034feb052b73b07a04cfb54c2dbdd7b8"),
)
_WALSIN_ANTENNA_DRAWING = "https://datasheet.lcsc.com/datasheet/pdf/e8dfc87438a9fb41bc0c50479206cfaf.pdf?productCode=C127629"


REVIEWED_PARTS: tuple[ReviewedPart, ...] = (
    *(
        ReviewedPart(
            identity=mpn,
            family=f"capacitor-{size}",
            package=f"{size} {dielectric} MLCC",
            bundle="kicad-standard",
            symbol="Device:C",
            footprint=f"Capacitor_SMD:C_{size}_{'1005' if size == '0402' else '1608'}Metric",
            physical_features=frozenset({"capacitor", f"capacitor-{size}"}),
            contacts=("1", "2"),
            manufacturer_sources=(f"https://datasheet.lcsc.com/datasheet/pdf/{drawing}.pdf?productCode={code}",),
            lcsc=code,
            operating_limits={"capacitance_f": capacitance, "voltage_max_v": volts,
                              "dielectric": dielectric, "tolerance_fraction": tolerance},
        )
        for mpn, code, size, capacitance, volts, dielectric, tolerance, drawing in _BEACON_CAPACITORS
    ),
    *(
        ReviewedPart(
            identity=mpn,
            family="rf-inductor-0402",
            package="0402 high-frequency inductor",
            bundle="kicad-standard",
            symbol="Device:L",
            footprint="Inductor_SMD:L_0402_1005Metric",
            physical_features=frozenset({"inductor", "rf-inductor"}),
            contacts=("1", "2"),
            manufacturer_sources=(f"https://datasheet.lcsc.com/datasheet/pdf/{drawing}.pdf?productCode={code}",),
            lcsc=code,
            operating_limits={"inductance_h": inductance, "tolerance_fraction": tolerance},
        )
        for mpn, code, inductance, tolerance, drawing in _BEACON_INDUCTORS
    ),
    ReviewedPart(
        identity="ecs-320-8-37b-cky-tr",
        family="crystal-2016",
        package="ECS ECX-1637B 2.0 x 1.6 mm four-pad 32 MHz crystal; pads 2 and 4 are ground",
        bundle="kicad-standard",
        symbol="Device:Crystal_GND24",
        footprint="Crystal:Crystal_SMD_2016-4Pin_2.0x1.6mm",
        physical_features=frozenset({"crystal", "crystal-2016"}),
        contacts=("1", "2", "3", "4"),
        manufacturer_sources=("https://datasheet.lcsc.com/datasheet/pdf/3785d03b60e10912baf0d4c0be5f784c.pdf?productCode=C2636238",),
        lcsc="C2636238",
        operating_limits={"frequency_mhz": 32.0, "load_capacitance_pf": 8.0,
                          "esr_ohm_max": 50.0, "tolerance_ppm": 10.0,
                          "temperature_stability_ppm": 10.0, "drive_level_uw_max": 100.0},
    ),
    ReviewedPart(
        identity="rfant3216120a5t",
        family="chip-antenna-2g4",
        package="Walsin RFANT3216120A5T ceramic chip antenna, 3.2 x 1.6 x 1.2 mm",
        bundle="walsin-rfant3216120a5t",
        symbol="walsin-rfant3216120a5t:RFANT3216120A5T",
        footprint="walsin-rfant3216120a5t:RFANT3216120A5T",
        physical_features=frozenset({"chip-antenna", "2.4ghz-antenna", "bluetooth-antenna"}),
        contacts=("1", "2"),
        port_pins={"feed": "1", "nc": "2"},
        manufacturer_sources=(_WALSIN_ANTENNA_DRAWING,),
        lcsc="C127629",
        operating_limits={"frequency_low_mhz": 2400, "frequency_high_mhz": 2500,
                          "impedance_ohm": 50, "operating_temperature_min_c": -40,
                          "operating_temperature_max_c": 85},
        support_network={"rf_antenna_geometry": {
            "source": _WALSIN_ANTENNA_DRAWING,
            "local_shape": ((-3.58, -1.74), (2.42, -1.74), (2.42, 4.26), (-3.58, 4.26)),
            "rule_area_name": "walsin-rf-keepout",
            "prohibited": ("vias", "copperpour"),
            "corner": "top-right",
            "feed_window": (-3.58, -0.4, -2.53, 0.4),
            "board_thickness_mm": 1.2,
            "track_rules": ("walsin-front-no-track", "walsin-bottom-no-track"),
            "matching_part": "lqg15hs6n8j02d",
        }},
    ),
    ReviewedPart(
        identity="xal7070-472mec",
        family="power-inductor",
        package="Coilcraft XAL7070 shielded power inductor",
        bundle="xal7070",
        symbol="xal7070:XAL7070-472MEC",
        footprint="xal7070:XAL7070-472MEC",
        physical_features=frozenset({"inductor", "power-inductor"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://www.coilcraft.com/getmedia/1ba55433-bcc8-4838-9b21-382f497e12e0/xal7070.pdf",
        ),
        lcsc="C3911513",
        operating_limits={
            "inductance_h": 4.7e-6,
            "tolerance_fraction": 0.20,
            "dc_resistance_max_ohm": 0.01426,
            "saturation_current_typ_a": 15.2,
            "rms_current_40c_rise_a": 13.6,
            "voltage_max_v": 60.0,
        },
    ),
    ReviewedPart(
        identity="xal7070-682mec",
        family="power-inductor",
        package="Coilcraft XAL7070 shielded power inductor",
        bundle="xal7070-682mec",
        symbol="xal7070-682mec:XAL7070-682MEC",
        footprint="xal7070-682mec:XAL7070-682MEC",
        physical_features=frozenset({"inductor", "power-inductor"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://www.coilcraft.com/getmedia/1ba55433-bcc8-4838-9b21-382f497e12e0/xal7070.pdf",
        ),
        lcsc="C3911753",
        operating_limits={
            "inductance_h": 6.8e-6,
            "tolerance_fraction": 0.20,
            "dc_resistance_max_ohm": 0.01962,
            "saturation_current_typ_a": 12.8,
            "rms_current_20c_rise_a": 6.8,
            "voltage_max_v": 60.0,
        },
    ),
    ReviewedPart(
        identity="xal7070-222mec",
        family="power-inductor",
        package="Coilcraft XAL7070 shielded power inductor",
        bundle="xal7070-222mec",
        symbol="xal7070-222mec:XAL7070-222MEC",
        footprint="xal7070-222mec:XAL7070-222MEC",
        physical_features=frozenset({"inductor", "power-inductor"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://www.coilcraft.com/getmedia/1ba55433-bcc8-4838-9b21-382f497e12e0/xal7070.pdf",
        ),
        lcsc="C3911470",
        operating_limits={
            "inductance_h": 2.2e-6,
            "tolerance_fraction": 0.20,
            "dc_resistance_max_ohm": 0.00633,
            "saturation_current_typ_a": 19.6,
            "rms_current_20c_rise_a": 13.2,
            "voltage_max_v": 60.0,
        },
    ),
    ReviewedPart(
        identity="srp1770ta-101m",
        family="power-inductor",
        package="Bourns SRP1770TA shielded power inductor",
        bundle="srp1770ta-101m",
        symbol="srp1770ta-101m:SRP1770TA-101M",
        footprint="srp1770ta-101m:SRP1770TA-101M",
        physical_features=frozenset({"inductor", "power-inductor"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://www.bourns.com/docs/product-datasheets/SRP1770TA.pdf",
        ),
        lcsc="C2045587",
        operating_limits={
            "inductance_h": 100e-6,
            "tolerance_fraction": 0.20,
            "dc_resistance_max_ohm": 0.118,
            "saturation_current_20percent_drop_a": 6.5,
            "rms_current_40c_rise_a": 5.3,
            "temperature_max_c": 150.0,
        },
    ),
    ReviewedPart(
        identity="kh-bnc50-3511",
        family="bnc-connector",
        package="right-angle through-hole BNC jack",
        bundle="bnc-pcb-jack",
        symbol="bnc-pcb-jack:KH-BNC50-3511",
        footprint="bnc-pcb-jack:ANT-TH_KH-BNC50-3511",
        physical_features=frozenset({"bnc-connector", "coaxial-connector"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://www.lcsc.com/datasheet/C2837587.pdf",),
        lcsc="C2837587",
        port_pins={"signal":"1", "shield":"2"},
        support_network={"shield_pins": ("2", "3", "4")},
        operating_limits={"impedance_ohm": 50.0, "frequency_max_hz": 3e9},
    ),
    # SHOU HAN DC005 — the 5.5/2.1 mm DC power jack the corpus asks for as a
    # "12 V DC barrel jack" (Surprise-me seeds 16/17/22).  The bundle is the
    # vendored easyeda2kicad pair the parts loader resolves for MPN ``DC005``,
    # so the record names that same symbol/footprint pair: physical_inventory_record
    # classifies a part only when (mpn, symbol, footprint) all match it exactly.
    # LCSC C431533 is the bundle's own catalog row (64 903 in stock at the installed
    # 2026-09-16 dump), and the datasheet is the citation for everything asserted
    # here: it publishes the DC 12 V / 0.5 A rating carried below and the -30..+70 C
    # range, and shows a 2.1 mm centre pin, a sleeve and a normally-closed switch
    # contact (drawing A1, 2023-02-12).  The classification comes from that part
    # identity and the catalog's "DC Power Connectors" category, never from a name
    # or footprint prefix rule.
    #
    # The vendored symbol exposes three contact numbers (1, 2, 3) and names none of
    # them; the vendor drawing numbers its *terminals* 1..4, so which number is the
    # centre, the sleeve and the switch is NOT asserted here.  Nothing in the
    # pipeline reads that mapping today (there is no barrel-jack lowerer: a draft
    # declares the jack's ports and the BOM selects this part), and a wrong guess
    # would be a fabricated electrical fact.  What matters for design is stated
    # without it: one of the three contacts is a normally-closed switch, so a design
    # that does not use it must leave it unconnected rather than tie it to the return.
    ReviewedPart(
        identity="dc005",
        family="barrel-jack",
        package=(
            "SHOU HAN DC005 right-angle through-hole DC power jack, 2.1 mm centre "
            "pin / 5.5 mm barrel, 3 contacts (centre, sleeve, normally-closed switch)"
        ),
        bundle="dc005-barrel-jack",
        symbol="dc005-barrel-jack:DC005_C431533",
        footprint="dc005-barrel-jack:DC-IN-TH_DC005",
        physical_features=frozenset(
            {
                "barrel-jack-connector",
                "power-connector",
                "wire-to-board-connector",
                # The family name is a feature on this record for the same reason the
                # screw-terminal and buck-converter records carry theirs: the BOM
                # work-unit derives a requirement's typed demand from its family
                # (`_required_physical_feature`), and a demand the library cannot name
                # silently stops pruning the unit's groups.
                "barrel-jack",
            }
        ),
        contacts=("1", "2", "3"),
        manufacturer_sources=(
            "https://datasheet.lcsc.com/datasheet/pdf/c1c86644cdb5448d228bda08350b2b1f.pdf",
        ),
        lcsc="C431533",
        # Contact functions from the datasheet's own SCHEMATIC (sheet 1 of the cited PDF):
        # contact 1 is the sprung tip/centre contact, contact 2 is the normally-closed switch
        # contact drawn closed to 1, contact 3 is the barrel/sleeve contact. The record holds
        # the *functions*; which net is the positive one stays the draft's statement.
        port_pins={"tip": "1", "switch": "2", "sleeve": "3"},
        operating_limits={"voltage_v": 12.0, "current_a": 0.5},
    ),
    ReviewedPart(
        identity="3296w-1-103lf",
        family="trim-potentiometer",
        package="3296W through-hole vertical trimmer",
        bundle="trim-pot-3296w-10k",
        symbol="trim-pot-3296w-10k:3296W-1-103LF",
        footprint="trim-pot-3296w-10k:RES-ADJ-TH_3296W",
        physical_features=frozenset({"trim-potentiometer", "adjustable-resistor"}),
        contacts=("1", "2", "3"),
        manufacturer_sources=("https://www.bourns.com/docs/product-datasheets/3296.pdf",),
        lcsc="C34846",
        # Pin functions from the cited datasheet's ordering block ("3296 W - 1 - 103 __ LF"),
        # which labels the three terminals with their travel ends: 1 = CCW end, 2 = wiper,
        # 3 = CW end.
        port_pins={"ccw": "1", "wiper": "2", "cw": "3"},
        operating_limits={"resistance_ohm": 10_000.0, "tolerance_fraction": 0.1, "power_at_70c_w": 0.5},
    ),
    ReviewedPart(
        # TDK commercial C series, 20150309, C2012 C0G 1H 103 J.
        # T000N is the delivery label, not a generic package match.
        identity="c2012c0g1h103jt000n",
        family="timing-capacitor",
        package="TDK 0805 (2012 metric)",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_SMD:C_0805_2012Metric",
        physical_features=frozenset({"timing-capacitor", "c0g-capacitor"}),
        function_keys=frozenset({"c0g-timing-capacitor-10nf"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://datasheet.lcsc.com/datasheet/pdf/38af89a3abb50324a7de8b759d1fdf7e.pdf?productCode=C76626",
        ),
        lcsc="C76626",
        operating_limits={
            "capacitance_nf": 10.0, "tolerance_fraction": 0.05,
            "voltage_v": 50.0, "dielectric": "C0G/NP0",
        },
    ),
    ReviewedPart(
        identity="c0805c103j5gactu",
        family="timing-capacitor",
        package="0805 (2012 metric)",
        bundle="c0805c103j5gactu",
        symbol="c0805c103j5gactu:C0805C103J5GACTU",
        footprint="c0805c103j5gactu:C_0805_2012Metric",
        physical_features=frozenset({"timing-capacitor", "c0g-capacitor"}),
        function_keys=frozenset({"c0g-timing-capacitor-10nf"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://search.kemet.com/download/specsheet/C0805C103J5GACTU",),
        lcsc="C2167597",
        operating_limits={
            "capacitance_nf": 10.0,
            "tolerance_fraction": 0.05,
            "voltage_v": 50.0,
            "dielectric": "C0G/NP0",
        },
    ),
    ReviewedPart(
        identity="attiny402-ssn",
        family="attiny402",
        package="SOIC150, 8-pin",
        bundle="attiny402-ssn",
        symbol="attiny402-ssn:ATTINY402-SSN",
        footprint="attiny402-ssn:SOIC-8_L5.0-W4.0-P1.27-LS6.0-BL",
        physical_features=frozenset({"microcontroller", "updi-programmable", "attiny402"}),
        function_keys=frozenset({"ornament-controller"}),
        contacts=tuple(str(number) for number in range(1, 9)),
        manufacturer_sources=(
            "https://onlinedocs.microchip.com/oxy/GUID-5A56DB3A-31E1-4F46-984F-39186535C84E-en-US-7/GUID-CC06B137-262F-43C8-90FD-A14C59BF9C29.html",
            "https://jlcpcb.com/partdetail/MicrochipTech-ATTINY402SSN/C1339884",
        ),
        lcsc="C1339884",
        port_pins={"vdd": "1", "gnd": "8", "updi": "6", "i2c_sda": "4", "i2c_scl": "5"},
        operating_limits={
            "supply_min_v": 1.8,
            "supply_max_v": 5.5,
            "temperature_min_c": -40,
            "temperature_max_c": 105,
            "maximum_cpu_mhz": 20,
            "carrier": "tube-or-tray",
        },
    ),
    ReviewedPart(
        identity="attiny402-ssnr",
        family="attiny402",
        package="SOIC150, 8-pin",
        bundle="attiny402-ssnr",
        symbol="attiny402-ssnr:ATTINY402-SSNR",
        footprint="attiny402-ssnr:SOIC-8_L5.0-W4.0-P1.27-LS6.0-BL",
        physical_features=frozenset({"microcontroller", "updi-programmable", "attiny402"}),
        function_keys=frozenset({"ornament-controller"}),
        contacts=tuple(str(number) for number in range(1, 9)),
        manufacturer_sources=(
            "https://onlinedocs.microchip.com/oxy/GUID-5A56DB3A-31E1-4F46-984F-39186535C84E-en-US-7/GUID-CC06B137-262F-43C8-90FD-A14C59BF9C29.html",
            "https://jlcpcb.com/partdetail/MicrochipTech-ATTINY402SSNR/C616056",
        ),
        lcsc="C616056",
        port_pins={"vdd": "1", "gnd": "8", "updi": "6", "i2c_sda": "4", "i2c_scl": "5"},
        operating_limits={
            "supply_min_v": 1.8,
            "supply_max_v": 5.5,
            "temperature_min_c": -40,
            "temperature_max_c": 105,
            "maximum_cpu_mhz": 20,
            "carrier": "tape-and-reel",
            "same_device_package_grade_as": "attiny402-ssn",
        },
    ),
    ReviewedPart(
        identity="pj-320d",
        family="audio-jack-3-5mm",
        package="SMD 3.5 mm TRS jack",
        bundle="pj-320d",
        symbol="pj-320d:PJ-320D",
        footprint="pj-320d:AUDIO-SMD_PJ-320D-1",
        physical_features=frozenset({"audio-jack-3-5mm", "trs-audio-jack"}),
        contacts=("1", "2", "3", "4"),
        manufacturer_sources=("https://www.lcsc.com/datasheet/C431535.pdf",),
        lcsc="C431535",
    ),
    ReviewedPart(
        identity="sj1-3533ng",
        family="audio-jack-3-5mm",
        package="right-angle through-hole 3.5 mm TRS jack",
        bundle="sj1-3533ng",
        symbol="sj1-3533ng:SJ1-3533NG",
        footprint="sj1-3533ng:Jack_3.5mm_CUI_SJ1-3533NG_Horizontal",
        physical_features=frozenset({"audio-jack-3-5mm", "trs-audio-jack"}),
        function_keys=frozenset({"stereo-audio-input"}),
        contacts=("S", "T", "R"),
        manufacturer_sources=(
            "https://www.sameskydevices.com/product/interconnect/connectors/audio-connectors/jacks/sj1-3533ng",
            "https://www.sameskydevices.com/product/resource/sj1-353xng.pdf",
            "https://www.digikey.com/en/products/detail/same-sky-formerly-cui-devices/SJ1-3533NG/738701",
            "https://jlcpcb.com/partdetail/CUI-SJ13533NG/C4992459",
        ),
        lcsc="C4992459",
        operating_limits={
            "voltage_vdc": 12,
            "current_a": 1,
            "temperature_min_c": -25,
            "temperature_max_c": 85,
            "internal_switches": 0,
        },
        port_pins={
            "common": "S",
            "left": "T",
            "right": "R",
        },
    ),
    ReviewedPart(
        identity="kh-fg0.5-h2.0-24pin",
        family="fpc-connector",
        package="24-contact, 0.50 mm-pitch, bottom-contact flip-lock SMT FPC",
        bundle="fpc-24-0-5-kinghelm",
        symbol="fpc-24-0-5-kinghelm:KH-FG0.5-H2.0-24PIN",
        footprint="fpc-24-0-5-kinghelm:FPC-SMD_KH-FG0.5-H2.0-24PIN",
        physical_features=frozenset({"fpc-connector", "ffc-connector"}),
        contacts=tuple(str(number) for number in range(1, 25)),
        manufacturer_sources=(
            "https://www.kinghelm.net/fpc-connector-53730/55197.html",
            "https://www.kinghelm.net/applicationDetail/16048",
        ),
        lcsc="C2797213",
    ),
    ReviewedPart(
        identity="wj126v-5.0-02p-14-00a",
        family="screw-terminal",
        package="KANGNEX 1x02, 5.00 mm-pitch, through-hole screw terminal",
        bundle="screw-terminal-5mm-2p",
        symbol="screw-terminal-5mm-2p:WJ126V-5.0-2P",
        footprint="screw-terminal-5mm-2p:CONN-TH_WJ126V-5.0-2P",
        physical_features=frozenset({"screw-terminal", "terminal-block", "power-connector"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://www.lcsc.com/product-detail/Terminal-Blocks_WJ126V-5-0-2P_C8404.html",
            "https://www.lcsc.com/datasheet/C8404.pdf",
        ),
        lcsc="C8404",
        operating_limits={
            "pitch_mm": 5.0,
            "positions": 2,
            "voltage_v": 250,
            "current_a": 18,
            "temperature_min_c": -40,
            "temperature_max_c": 105,
        },
    ),
    ReviewedPart(
        # The demanded `jst-xh-connector` had no reviewed carrier, so a live brief that asked for
        # two XH connectors could not be built (owner's priority: a demanded part the library does
        # not carry must be added, not refused). The bundle was already vendored and marked
        # `production`; this is its reviewed record: real order code, real LCSC id, the datasheet,
        # its two signal contacts, and the class the demand names.
        identity="b2b-xh-a(lf)(sn)",
        family="jst-xh-connector",
        package="JST 1x02, 2.50 mm-pitch, top-entry shrouded XH header",
        bundle="b2b-xh-a-lf-sn",
        symbol="b2b-xh-a-lf-sn:B2B-XH-A",
        footprint="b2b-xh-a-lf-sn:CONN-TH_B2B-XH-A-LF-SN",
        physical_features=frozenset(
            {
                "jst-connector",
                "jst-xh-connector",
                "wire-to-board-connector",
                "power-connector",
            }
        ),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://lcsc.com/product-detail/XH-Connectors_JST_B2B-XH-A-LF-SN_XHsocket-1-2P-"
            "pitch2-5mm_C158012.html",
        ),
        lcsc="C158012",
        operating_limits={
            "pitch_mm": 2.5,
            "positions": 2,
            "voltage_v": 250,
            "current_a": 3,
            "temperature_min_c": -25,
            "temperature_max_c": 85,
        },
    ),
    # Generic JST requests may name their contact count but no series. The XH four-position
    # header is interchangeable for that generic role; its contacts are not the Qwiic receptacle's
    # fixed I²C pinout. KiCad's stock symbol and manufacturer-named footprint carry the same 1..4
    # contact map published by the JST XH series drawing.
    ReviewedPart(
        identity="b4b-xh-a(lf)(sn)",
        family="jst-xh-connector",
        package="JST XH 1x04, 2.50 mm-pitch, top-entry shrouded header",
        bundle="kicad-standard",
        symbol="Connector_Generic:Conn_01x04",
        footprint="Connector_JST:JST_XH_B4B-XH-A_1x04_P2.50mm_Vertical",
        physical_features=frozenset(
            {
                "jst-connector",
                "jst-xh-connector",
                "wire-to-board-connector",
                "power-connector",
            }
        ),
        contacts=("1", "2", "3", "4"),
        manufacturer_sources=("https://www.jst-mfg.com/product/pdf/eng/eXH.pdf",),
        operating_limits={
            "pitch_mm": 2.5,
            "positions": 4,
            "voltage_v": 250,
            "current_a": 3,
            "temperature_min_c": -25,
            "temperature_max_c": 85,
        },
    ),
    # PM254V-11 is an unkeyed single row. The drawing labels positions 1 and 2;
    # the library numbers the remaining identical contacts sequentially along the row.
    *(
        ReviewedPart(
            identity=f"pm254v-11-{count:02d}-h85",
            family="pin-header",
            package=f"XFCN PM254V 1x{count:02d}, 2.54 mm vertical female through-hole header",
            bundle=f"xfcn-pm254v-11-{count:02d}-h85",
            symbol=f"xfcn-pm254v-11-{count:02d}-h85:PM254V-11-{count:02d}-H85",
            footprint=f"xfcn-pm254v-11-{count:02d}-h85:XFCN_PM254V_11_{count:02d}_H85",
            physical_features=frozenset(
                {"connector", "header", "pin-header", "female", "single-row", "through-hole"}
            ),
            contacts=tuple(str(pin) for pin in range(1, count + 1)),
            manufacturer_sources=(
                "https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8773172995512909824",
                f"https://www.lcsc.com/product-detail/{lcsc}.html",
            ),
            lcsc=lcsc,
            operating_limits={
                "pitch_mm": 2.54,
                "positions": count,
                "current_a": 3,
                "temperature_min_c": -40,
                "temperature_max_c": 105,
            },
        )
        for count, lcsc in ((2, "C541849"), (4, "C541851"), (8, "C46595973"))
    ),
    # The offline catalog retains the Chinese "pin" suffix in this exact order
    # name. C49257 links the 1xN manufacturer drawing; N=3 is the purchased part,
    # not a cut-down longer strip. Its recommended nominal finished hole is 1 mm.
    ReviewedPart(
        identity="2.54-1*3p针",
        family="pin-header",
        package="BOOMELE 1x3 male through-hole header, 2.54 mm pitch, 0.64 mm square posts",
        bundle="kicad-standard",
        symbol="Connector_Generic:Conn_01x03",
        footprint="Connector_PinHeader_2.54mm:PinHeader_1x03_P2.54mm_Vertical",
        physical_features=frozenset(
            {"connector", "header", "pin-header", "male", "single-row", "through-hole"}
        ),
        contacts=("1", "2", "3"),
        manufacturer_sources=(
            "https://datasheet.lcsc.com/datasheet/pdf/d52c83a07830c4e9e9a614accc55f5cd.pdf?productCode=C49257",
            "https://www.lcsc.com/product-detail/C49257.html",
        ),
        lcsc="C49257",
        operating_limits={
            "pitch_mm": 2.54,
            "positions": 3,
            "post_width_mm": 0.64,
            "pcb_hole_diameter_mm": 1.0,
            "mating_length_mm": 5.7,
            "pcb_tail_length_mm": 3.0,
            "current_a": 3,
            "contact_resistance_max_ohm": 0.020,
            "temperature_min_c": -40,
            "temperature_max_c": 105,
        },
    ),
    ReviewedPart(
        identity="b-2100s03p-a110",
        family="pin-header",
        package="Ckmtw B-2100S03P-A110 1x3 vertical male through-hole header, 2.54 mm pitch",
        bundle="kicad-standard",
        symbol="Connector_Generic:Conn_01x03",
        footprint="Connector_PinHeader_2.54mm:PinHeader_1x03_P2.54mm_Vertical",
        physical_features=frozenset(
            {"connector", "header", "pin-header", "male", "single-row", "through-hole"}
        ),
        contacts=("1", "2", "3"),
        manufacturer_sources=("https://www.lcsc.com/datasheet/C124376.pdf",),
        lcsc="C124376",
        operating_limits={"pitch_mm": 2.54, "positions": 3, "post_width_mm": 0.64,
                          "mating_length_mm": 6.0, "pcb_tail_length_mm": 3.0, "current_a": 3},
    ),
    ReviewedPart(
        identity="b-2100s04p-a110",
        family="pin-header",
        package="Ckmtw B-2100S04P-A110 1x4 vertical male through-hole header, 2.54 mm pitch",
        bundle="kicad-standard",
        symbol="Connector_Generic:Conn_01x04",
        footprint="Connector_PinHeader_2.54mm:PinHeader_1x04_P2.54mm_Vertical",
        physical_features=frozenset(
            {"connector", "header", "pin-header", "male", "single-row", "through-hole"}
        ),
        contacts=("1", "2", "3", "4"),
        manufacturer_sources=(
            "https://datasheet.lcsc.com/datasheet/pdf/219f7e7eb5f34457895b2c164313179f.pdf?productCode=C124378",
            "https://www.lcsc.com/product-detail/C124378.html",
        ),
        lcsc="C124378",
        operating_limits={
            "pitch_mm": 2.54,
            "positions": 4,
            "post_width_mm": 0.64,
            "post_width_tolerance_mm": 0.02,
            "reviewed_nominal_pcb_hole_mm": 1.0,
            "mating_length_mm": 6.0,
            "pcb_tail_length_mm": 3.0,
            "current_a": 3,
            "contact_resistance_max_ohm": 0.020,
            "temperature_min_c": -40,
            "temperature_max_c": 105,
        },
    ),
    # Exact catalog spelling includes "straight pin". Its own product-code
    # drawing specifies the 1xN land pattern; N=6 is the order, not a cut strip.
    ReviewedPart(
        identity="2.54-1x6p直针",
        family="pin-header",
        package="BOOMELE 1x6 vertical male through-hole header, 2.54 mm pitch",
        bundle="kicad-standard",
        symbol="Connector_Generic:Conn_01x06",
        footprint="Connector_PinHeader_2.54mm:PinHeader_1x06_P2.54mm_Vertical",
        physical_features=frozenset(
            {"connector", "header", "pin-header", "male", "single-row", "through-hole"}
        ),
        contacts=("1", "2", "3", "4", "5", "6"),
        manufacturer_sources=(
            "https://datasheet.lcsc.com/datasheet/pdf/cb0770a379b121177c8c7d26dfb00406.pdf?productCode=C37208",
            "https://www.lcsc.com/product-detail/C37208.html",
        ),
        lcsc="C37208",
        operating_limits={
            "pitch_mm": 2.54,
            "positions": 6,
            "post_width_mm": 0.64,
            "pcb_hole_diameter_mm": 1.0,
            "mating_length_mm": 5.7,
            "pcb_tail_length_mm": 3.0,
            "current_a": 3,
            "contact_resistance_max_ohm": 0.020,
            "temperature_min_c": -40,
            "temperature_max_c": 105,
        },
    ),
    # Connfly drawing C-DS1021-XXXXX-X-O rev P, sheets 1–2: single-row
    # straight Type 1, 2.54 mm centers, 0.64 mm square posts, 1.02 mm holes.
    # Only these exact widths have checked supplier orders and vendored pairs.
    *(
        ReviewedPart(
            identity=f"ds1021-1x{count}sf11-b",
            family="pin-header",
            package=f"Connfly DS1021-1x{count}SF11-B vertical male through-hole header, 2.54 mm pitch",
            bundle=f"connfly-ds1021-1x{count}sf11-b",
            symbol=f"connfly-ds1021-1x{count}sf11-b:DS1021-1x{count}SF11-B",
            footprint=f"connfly-ds1021-1x{count}sf11-b:DS1021_1x{count:02d}_P2.54mm_Vertical",
            physical_features=frozenset(
                {"connector", "header", "pin-header", "male", "single-row", "through-hole"}
            ),
            contacts=tuple(str(pin) for pin in range(1, count + 1)),
            manufacturer_sources=(
                "https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8590927130203410432",
            ),
            lcsc=lcsc,
            operating_limits={
                "pitch_mm": 2.54,
                "positions": count,
                "post_width_mm": 0.64,
                "reviewed_nominal_pcb_hole_mm": 1.02,
            },
        )
        for count, lcsc in ((9, "C7430365"), (24, "C7430380"))
    ),
    # Samtec's SNT shunt drawing specifies TSW mating, 0.64 mm square posts,
    # and 4.32 mm minimum insertion; TSW -07 supplies a 5.84 mm mating post.
    ReviewedPart(
        identity="tsw-102-07-g-s",
        family="jumper-header",
        package="Samtec TSW 1x02, 2.54 mm through-hole header for an SNT removable shunt",
        bundle="kicad-standard",
        symbol="Connector_Generic:Conn_01x02",
        footprint="Connector_PinHeader_2.54mm:PinHeader_1x02_P2.54mm_Vertical",
        physical_features=frozenset({"jumper", "jumper-header", "pin-header"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://www.samtec.com/products/tsw-102-07-g-s",
            "https://www.lcsc.com/datasheet/C6680974.pdf",
        ),
        lcsc="C7402729",
        operating_limits={"operating_temperature_min_c": -55, "operating_temperature_max_c": 125},
        port_pins={"signal": "1", "selected_level": "2"},
        support_network={
            "fitted_accessory_mpn": "SNT-100-BL-G",
            "fitted_accessory": "Samtec C6680974 blue removable 2.54 mm shunt; fitted=closed, removed=open",
        },
    ),
    ReviewedPart(
        identity="wj126v-5.0-03p-14-00a",
        family="screw-terminal",
        package="KANGNEX 1x03, 5.00 mm-pitch, through-hole screw terminal",
        bundle="screw-terminal-5mm-3p",
        symbol="screw-terminal-5mm-3p:WJ126V-5.0-3P",
        footprint="screw-terminal-5mm-3p:CONN-TH_3P-P5.00_WJ126V-5.0-3P",
        physical_features=frozenset({"screw-terminal", "terminal-block", "power-connector"}),
        contacts=("1", "2", "3"),
        manufacturer_sources=(
            "https://www.lcsc.com/product-detail/Terminal-Blocks_WJ126V-5-0-3P_C8401.html",
            "https://www.lcsc.com/datasheet/C8401.pdf",
        ),
        lcsc="C8401",
        operating_limits={
            "pitch_mm": 5.0,
            "positions": 3,
            "voltage_v": 250,
            "current_a": 18,
            "temperature_min_c": -40,
            "temperature_max_c": 105,
        },
    ),
    ReviewedPart(
        identity="dshp03tsget",
        family="three-position-dip-switch",
        package="YE 3-channel 1.27 mm-pitch SMD DIP switch",
        bundle="dip-switch-3pos",
        symbol="dip-switch-3pos:DSHP03TSGER",
        footprint="dip-switch-3pos:SW-SMD_6P-L5.4-W5.4-P1.27-LS8.4",
        physical_features=frozenset({"dip-switch", "three-channel-selector"}),
        contacts=("1", "2", "3", "4", "5", "6"),
        manufacturer_sources=(
            "https://www.lcsc.com/product-detail/DIP-Switches_1-27mm-3_C50844.html",
        ),
        lcsc="C50844",
    ),
    ReviewedPart(
        identity="ss13d07vg4",
        family="three-position-selector",
        package="SHOUHAN 4-contact, 3-position through-hole slide switch with two frame tabs",
        bundle="ss13d07vg4",
        symbol="ss13d07vg4:SS13D07VG4",
        footprint="ss13d07vg4:SW-TH_SS13D07VG4",
        physical_features=frozenset({"three-position-selector", "sp3t-selector"}),
        contacts=("1", "2", "3", "4"),
        manufacturer_sources=(
            "https://datasheet.lcsc.com/datasheet/pdf/39fcef34462917ff9922c33e708581d0.pdf?productCode=C2681578",
        ),
        lcsc="C2681578",
        operating_limits={"voltage_vdc": 30, "current_a": 0.5},
        port_pins={
            "throw_1": "1",
            "common": "2",
            "throw_2": "3",
            "throw_3": "4",
        },
        support_network={
            "conductive_frame_pads": ("5", "6"),
            "frame_pads_must_be_grounded": True,
        },
    ),
    ReviewedPart(
        identity="tca9548apwr",
        family="tca9548a-i2c-switch",
        package="TI PW TSSOP-24",
        bundle="tca9548a",
        symbol="tca9548a:TCA9548APWR",
        footprint="tca9548a:TSSOP-24_L7.8-W4.4-P0.65-LS6.4-BL",
        physical_features=frozenset({"tca9548a-i2c-switch", "i2c-switch", "i2c-multiplexer"}),
        contacts=tuple(str(number) for number in range(1, 25)),
        manufacturer_sources=(
            "https://www.ti.com/lit/ds/symlink/tca9548a.pdf",
            "https://e2e.ti.com/support/interface-group/interface/f/interface-forum/1539559/tca9548a-unused-channels-state",
        ),
        lcsc="C130026",
        # TI SCPS207H §4 PW column and §5.3 (PW orderable ambient through 85 °C).
        operating_limits={"vdd_min_v": 1.65, "vdd_max_v": 5.5},
        port_pins={
            "a0": "1", "a1": "2", "reset": "3",
            "sd0": "4", "sc0": "5", "sd1": "6", "sc1": "7",
            "sd2": "8", "sc2": "9", "sd3": "10", "sc3": "11",
            "gnd": "12", "sd4": "13", "sc4": "14", "sd5": "15", "sc5": "16",
            "sd6": "17", "sc6": "18", "sd7": "19", "sc7": "20",
            "a2": "21", "scl": "22", "sda": "23", "vdd": "24",
        },
    ),
    ReviewedPart(
        identity="bme280",
        family="environmental-sensor",
        package="Bosch 8-pad LGA, 2.5 x 2.5 mm",
        bundle="bme280-bosch-sensor",
        symbol="bme280-bosch-sensor:BME280",
        footprint="bme280-bosch-sensor:LGA-8_BME280_BL",
        physical_features=frozenset({"bme280", "environmental-sensor", "i2c-sensor"}),
        contacts=tuple(str(number) for number in range(1, 9)),
        manufacturer_sources=(
            "https://www.bosch-sensortec.com/media/boschsensortec/downloads/datasheets/bst-bme280-ds002.pdf",
        ),
        lcsc="C92489",
        operating_limits={"vdd_min_v": 1.71, "vdd_max_v": 3.6, "vddio_min_v": 1.2, "vddio_max_v": 3.6},
        # Bosch BST-BME280-DS001-24 §§6.1–6.2: pin 5 is MISO in SPI mode.
        support_network={
            "address_strap": {
                "pin": "5",
                "binary_ports": ("sdo",),
                "straps": ("ground", "vddio"),
                "mode_tie": ("chip_select", "vddio"),
                "addresses": {"ground": 0x76, "vddio": 0x77},
            },
        },
        port_pins={
            "ground": "1",
            "chip_select": "2",
            "sda": "3",
            "scl": "4",
            "sdo": "5",
            "vddio": "6",
            "vdd": "8",
        },
    ),
    ReviewedPart(
        identity="dc3-2.54-16pas",
        family="idc-header",
        package="ZHOURI vertical shrouded IDC header, 2 x 8 contacts, 2.54 mm pitch",
        bundle="dc3-2p54-16pas",
        symbol="dc3-2p54-16pas:DC3-2.54-16PAS",
        footprint="dc3-2p54-16pas:IDC-TH_16P-P2.54_C3406",
        physical_features=frozenset({"pin-header", "idc-connector", "hub75-connector"}),
        contacts=tuple(str(pin) for pin in range(1, 17)),
        manufacturer_sources=(
            "https://datasheet.lcsc.com/datasheet/pdf/055cf18ba17849eca60ce642d5bb6917.pdf?productCode=C2977594",
        ),
        lcsc="C2977594",
    ),
    ReviewedPart(
        identity="sm04b-srss-tb(lf)(sn)",
        family="qwiic-i2c-connector",
        package="JST SH 1x04, 1.00 mm-pitch side-entry SMD receptacle",
        bundle="jst-sh-4p-qwiic",
        symbol="jst-sh-4p-qwiic:SM04B-SRSS-TB",
        footprint="jst-sh-4p-qwiic:CONN-SMD_4P-P1.00_SM04B-SRSS-TB-LF-SN",
        physical_features=frozenset({"qwiic-connector", "i2c-connector"}),
        contacts=("1", "2", "3", "4"),
        manufacturer_sources=(
            "https://www.lcsc.com/product-detail/Others_JST-Sales-America__JST-Sales-America-SM04B-SRSS-TB-LF-SN_C160404.html",
        ),
        lcsc="C160404",
        operating_limits={"voltage_v": 50, "current_a": 1.0},
        port_pins={"ground": "1", "vcc": "2", "sda": "3", "scl": "4"},
    ),
    ReviewedPart(
        identity="mcp6004-i/sl",
        family="quad-operational-amplifier",
        package="Microchip SOIC-14",
        bundle="mcp6004",
        symbol="mcp6004:MCP6004-I_SL",
        footprint="mcp6004:SOIC-14_L8.7-W3.9-P1.27-LS6.0-BL",
        physical_features=frozenset({"quad-operational-amplifier"}),
        contacts=tuple(str(number) for number in range(1, 15)),
        manufacturer_sources=("https://www.lcsc.com/datasheet/C1346056.pdf",),
        lcsc="C1346056",
        port_pins={"vdd": "4", "vss": "11"},
    ),
    ReviewedPart(
        identity="pc817c-s",
        family="optocoupler",
        package="UMW 4-pin SOP optocoupler",
        bundle="pc817c-s",
        symbol="pc817c-s:PC817C-S",
        footprint="pc817c-s:SOP-4_L6.5-W4.6-P2.54-LS10.3-TL",
        physical_features=frozenset({"optocoupler", "isolated-interface"}),
        contacts=("1", "2", "3", "4"),
        manufacturer_sources=("https://www.lcsc.com/datasheet/C3008369.pdf",),
        lcsc="C3008369",
        port_pins={"anode": "1", "cathode": "2", "emitter": "3", "collector": "4"},
    ),
    ReviewedPart(
        identity="adum1301arwz-rl",
        family="digital-isolator",
        package="Analog Devices wide-body SOIC-16",
        bundle="adum1301arwz-rl",
        symbol="adum1301arwz-rl:ADUM1301ARWZ-RL",
        footprint="adum1301arwz-rl:SOIC-16W_L10.3-W7.5-P1.27-LS10.3-BL",
        physical_features=frozenset({"digital-isolator", "isolated-interface"}),
        contacts=tuple(str(number) for number in range(1, 17)),
        manufacturer_sources=(
            "https://www.analog.com/media/en/technical-documentation/data-sheets/ADuM1300_1301.pdf",
        ),
        lcsc="C22261",
        operating_limits={"supply_min_v": 2.7, "supply_max_v": 5.5, "data_rate_mbps": 1},
        port_pins={
            "vdd1": "1",
            "gnd1": "2",
            "ve1": "7",
            "gnd1_return": "8",
            "gnd2": "9",
            "ve2": "10",
            "gnd2_return": "15",
            "vdd2": "16",
        },
    ),
    ReviewedPart(
        identity="b0509s-1wr3",
        family="isolated-dc-dc-converter",
        package="EVISUN SIP-4, 11.68 x 10.20 mm",
        bundle="b0509s-1wr3",
        symbol="b0509s-1wr3:B0509S-1WR3",
        footprint="b0509s-1wr3:SIP-4_L11.68-W10.20-P2.54-BL",
        physical_features=frozenset({"isolated-dc-dc-converter", "isolated-interface"}),
        contacts=("1", "2", "3", "4"),
        manufacturer_sources=("https://www.lcsc.com/datasheet/C7500906.pdf",),
        lcsc="C7500906",
        # The reviewed 1 W isolated module's input window: the B_S-1WR3 series is a
        # 5 V nominal part, and this order code is published as a 4.5-5.5 V input
        # (LCSC C7500906: "Isolated Module DC DC Converter 9 V 112 mA 4.5 V~5.5 V
        # Input").  Without the window a design containing it cannot prove its
        # input rail is inside the reviewed range (§9.38).
        operating_limits={
            "input_v": 5.0,
            "input_voltage_min_v": 4.5,
            "input_voltage_max_v": 5.5,
            "output_v": 9.0,
            "output_power_w": 1.0,
            "isolation_vdc": 1500,
        },
        port_pins={
            "input_negative": "1",
            "input_positive": "2",
            "output_negative": "3",
            "output_positive": "4",
        },
        # The module IS the complete converter: the LCSC row (C7500906) is a 1 W
        # isolated module, 4.5-5.5 V in to 9 V / 112 mA out at 1.5 kV isolation, so
        # its datasheet path is the module-level one (input pin 2 -> output pin 4)
        # and its return (pin 1 -> pin 3) is the isolated reference domain §9.39
        # requires a record to declare.  Both pins are named by number because the
        # review is of the module's own pin table, not of a pin-name convention.
        power_transfer={
            "isolated": True,
            "paths": [
                {"from_pin": "2", "to_pin": "4", "return_from_pin": "1", "return_to_pin": "3"}
            ],
        },
    ),
    ReviewedPart(
        identity="hs96l03w2c03",
        family="i2c-oled-display",
        package="0.96 inch 128x64 SSD1315 OLED module, 4-pin through-hole header",
        bundle="hs96l03w2c03",
        symbol="hs96l03w2c03:HS96L03W2C03",
        footprint="hs96l03w2c03:OLED-TH_L27.8-W27.2-P2.54_C9900033791",
        physical_features=frozenset({"i2c-oled-display", "oled-display"}),
        contacts=("1", "2", "3", "4"),
        manufacturer_sources=("https://www.lcsc.com/datasheet/C5248080.pdf",),
        lcsc="C5248080",
        port_pins={"ground": "1", "vcc": "2", "scl": "3", "sda": "4"},
    ),
    ReviewedPart(
        identity="stm32f103c8t6",
        family="stm32f103",
        package="STMicroelectronics LQFP-48, 7 x 7 mm, 0.50 mm pitch",
        bundle="stm32f103c8t6",
        symbol="stm32f103c8t6:STM32F103C8T6",
        footprint="stm32f103c8t6:LQFP-48_L7.0-W7.0-P0.50-LS9.0-BL",
        physical_features=frozenset({"microcontroller", "stm32-mcu"}),
        contacts=tuple(str(number) for number in range(1, 49)),
        manufacturer_sources=("https://www.st.com/resource/en/datasheet/stm32f103c8.pdf",),
        lcsc="C8734",
        operating_limits={"supply_min_v": 2.0, "supply_max_v": 3.6, "cpu_max_mhz": 72},
        port_pins={"swdio": "34", "swclk": "37", "nrst": "7", "boot0": "44", "boot1": "20",
                   "uart_tx": "30", "uart_rx": "31", "i2c_sda": "43", "i2c_scl": "42"},
    ),
    ReviewedPart(
        identity="e6c0805wway1uda(1.1t m)",
        family="warm-white-led",
        package="EKINGLUX 0805 (2012 metric) SMD LED",
        bundle="e6c0805wway1uda-1-1t-m",
        symbol="e6c0805wway1uda-1-1t-m:E6C0805WWAY1UDA",
        footprint="e6c0805wway1uda-1-1t-m:LED0805-RD_WHITE",
        physical_features=frozenset({"warm-white-led", "led-0805", "indicator-led"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://www.lcsc.com/product-detail/Light-Emitting-Diodes-LED_EKINGLUX-E6C0805WWAY1UDA-1-1T-M_C6916225.html",
            "https://www.lcsc.com/datasheet/C6916225.pdf",
        ),
        lcsc="C6916225",
        operating_limits={
            "color_temperature_min_k": 2800,
            "color_temperature_max_k": 3200,
            "forward_voltage_v": 3.0,
            "forward_current_ma": 20,
        },
        port_pins={"cathode": "1", "anode": "2"},
    ),
    ReviewedPart(
        identity="nrf52840-qiaa-r",
        family="nrf52840",
        package="Nordic 73-contact AQFN, 7.0 x 7.0 mm, 0.50 mm pitch, 4.85 mm exposed pad",
        bundle="nrf52840-qiaa-r",
        symbol="nrf52840-qiaa-r:NRF52840-QIAA-R",
        footprint="nrf52840-qiaa-r:AQFN-73_L7.0-W7.0-P0.50-BL-EP4.8",
        physical_features=frozenset({"microcontroller", "bluetooth-le-soc", "nrf52840"}),
        contacts=_NRF52840_QIAA_CONTACTS,
        manufacturer_sources=(
            "https://lcsc.com/product-detail/Others_Nordic-Semicon_NRF52840-QIAA-R_Nordic-Semicon-NRF52840-QIAA-R_C190794.html",
        ),
        lcsc="C190794",
        port_pins={
            "antenna": "H23",
            "reset": "AC13",
            "swdclk": "AA24",
            "swdio": "AC24",
            "usb_minus": "AD4",
            "usb_plus": "AD6",
            "vdd": "A22",
            "ground": "B7",
        },
    ),
    ReviewedPart(
        identity="nrf52840-qiaa-r7",
        family="nrf52840",
        package="Nordic 73-contact AQFN, 7.0 x 7.0 mm, 0.50 mm pitch, 4.85 mm exposed pad; R7 is the reel order code for this package",
        bundle="nrf52840-qiaa-r",
        symbol="nrf52840-qiaa-r:NRF52840-QIAA-R",
        footprint="nrf52840-qiaa-r:AQFN-73_L7.0-W7.0-P0.50-BL-EP4.8",
        physical_features=frozenset({"microcontroller", "bluetooth-le-soc", "nrf52840"}),
        contacts=_NRF52840_QIAA_CONTACTS,
        manufacturer_sources=(
            "https://datasheet.lcsc.com/lcsc/2201271000_Nordic-Semicon-NRF52840-QIAA-R7_C1851953.pdf",
        ),
        lcsc="C1851953",
        port_pins={
            "antenna": "H23",
            "reset": "AC13",
            "swdclk": "AA24",
            "swdio": "AC24",
            "usb_minus": "AD4",
            "usb_plus": "AD6",
            "vdd": "A22",
            "ground": "B7",
        },
    ),
    ReviewedPart(
        identity="h2u38d1e1b0100",
        family="chip-antenna-2g4",
        package="Unictron CW324S ceramic chip antenna, 3.2 x 1.6 x 1.3 mm",
        bundle="unictron-h2u38d1e1b0100",
        symbol="unictron-h2u38d1e1b0100:H2U38D1E1B0100",
        footprint="unictron-h2u38d1e1b0100:ANT-SMD_L3.2-W1.6-3",
        physical_features=frozenset({"chip-antenna", "2.4ghz-antenna", "bluetooth-antenna"}),
        contacts=("1", "2"),
        port_pins={"feed": "1", "nc": "2"},
        manufacturer_sources=(
            "https://www.unictron.com/wp-content/uploads/datasheet/H2U38D1E1B0100.pdf",
            "https://www.unictron.com/wireless-communications/product/h2u38d1e1b0100/",
        ),
        lcsc="C6569546",
        operating_limits={
            "frequency_low_mhz": 2400,
            "frequency_high_mhz": 2500,
            "impedance_ohm": 50,
            "maximum_input_power_w": 2,
            "operating_temperature_min_c": -40,
            "operating_temperature_max_c": 85,
            "height_mm": 1.3,
        },
    ),
    ReviewedPart(
        identity="aonr21357",
        family="p-channel-highside-mosfet",
        package="AOS 3.0 x 3.0 mm DFN-8 with exposed drain thermal pad",
        bundle="aonr21357",
        symbol="aonr21357:AONR21357",
        footprint="aonr21357:DFN-8_L3.0-W3.0-P0.65-BL",
        physical_features=frozenset({"p-channel-mosfet", "highside-switch", "thermal-pad"}),
        contacts=tuple(str(number) for number in range(1, 10)),
        manufacturer_sources=(
            "https://www.lcsc.com/product-detail/MOSFETs_Alpha-Omega-Semicon-AONR21357_C431196.html",
            "https://www.lcsc.com/datasheet/C431196.pdf",
        ),
        lcsc="C431196",
        operating_limits={
            "vds_max_v": 30.0,
            "continuous_drain_a": 34.0,
            "rds_on_ohm_at_vgs_minus_4p5v": 0.0123,
            "vgs_abs_max_v": 25.0,
            "power_dissipation_w": 30.0,
        },
        power_transfer={"from_pin": "1", "to_pin": "5", "preserves_nominal_voltage": True},
        port_pins={"source": "1", "gate": "4", "drain": "5", "thermal_drain": "9"},
        support_network={
            "source_pins": ("1", "2", "3"),
            "drain_pins": ("5", "6", "7", "8", "9"),
            "thermal_pad": "9",
        },
    ),
    ReviewedPart(
        identity="wra2412s-3wr2",
        family="dual-output-dc-dc-converter",
        package="SIP-8, 22 x 9.5 x 12 mm through-hole module",
        bundle="wra2412s-3wr2",
        symbol="wra2412s-3wr2:WRA2412S-3WR2",
        footprint="wra2412s-3wr2:Converter_DCDC_ReSine_WRAxxxxS-3WR2_THT",
        physical_features=frozenset({"dual-output-dc-dc-converter", "isolated-dc-dc-converter"}),
        function_keys=frozenset({"24v-to-plus-minus-12v"}),
        contacts=("1", "2", "3", "5", "6", "7", "8"),
        manufacturer_sources=(
            "https://www.lcsc.com/datasheet/C20617261.pdf",
            "https://jlcpcb.com/partdetail/ReSinePS-WRA2412S3WR2/C20617261",
            "https://www.lcsc.com/product-detail/Isolated-Power-Modules_ReSine-PS-WRA2412S-3WR2_C20617261.html",
        ),
        lcsc="C20617261",
        operating_limits={
            "input_min_v": 18.0,
            "input_max_v": 36.0,
            "nominal_input_v": 24.0,
            "positive_output_v": 12.0,
            "negative_output_v": -12.0,
            "output_current_per_rail_min_a": 0.0125,
            "output_current_per_rail_max_a": 0.125,
            "output_power_w": 3.0,
            "isolation_vdc": 1500,
            "output_capacitance_max_uf": 470,
            "temperature_min_c": -40,
            "temperature_max_c": 105,
        },
        power_transfer={
            "isolated": True,
            "paths": [
                {"from_pin": "VIN", "to_pin": "+VO"},
                {"from_pin": "VIN", "to_pin": "-VO"},
            ],
        },
        port_pins={
            "input_return": "GND",
            "input_positive": "VIN",
            "control": "CTRL",
            "no_connect": "NC",
            "output_positive": "+VO",
            "output_common": "0V",
            "output_negative": "-VO",
        },
    ),
    ReviewedPart(
        identity="keystone-8734",
        family="binding-post",
        package="90-degree through-hole, M2.5 screw-clamp binding post",
        bundle="keystone-8734-binding-post",
        symbol="keystone-8734-binding-post:Keystone_8734",
        footprint="keystone-8734-binding-post:Keystone_8734",
        physical_features=frozenset({"binding-post", "screw-clamp-terminal"}),
        function_keys=frozenset({"bare-wire-binding-post"}),
        contacts=("1",),
        manufacturer_sources=("https://www.keyelco.com/product.cfm/product_id/14242",),
        operating_limits={"wire_awg_min": 14, "wire_awg_max": 22},
    ),
    ReviewedPart(
        identity="dayton-lw18-50",
        family="air-core-inductor",
        package="43 mm OD, 16 mm high radial through-hole coil",
        bundle="dayton-lw18-50",
        symbol="dayton-lw18-50:Dayton_LW18-50",
        footprint="dayton-lw18-50:Dayton_LW18-50",
        physical_features=frozenset({"air-core-inductor", "speaker-crossover-inductor"}),
        function_keys=frozenset({"speaker-crossover-inductor-0.5mh"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://www.daytonaudio.com/product/1327/lw18-50-0-50mh-18-awg-perfect-layer-inductor",
        ),
        operating_limits={
            "inductance_mh": 0.5,
            "tolerance_fraction": 0.03,
            "dc_resistance_ohm": 0.33,
            "rms_power_w": 300,
        },
    ),
    ReviewedPart(
        identity="mkp20685j2g362230",
        family="speaker-crossover-capacitor",
        package="radial metallized polypropylene, 48.0 mm pitch",
        bundle="kyet-mkp20685j2g362230",
        symbol="kyet-mkp20685j2g362230:KYET_MKP20685J2G362230",
        footprint="kyet-mkp20685j2g362230:KYET_MKP20685J2G362230_P48.0mm",
        physical_features=frozenset({"film-capacitor", "speaker-crossover-capacitor"}),
        function_keys=frozenset({"speaker-crossover-capacitor-6.8uf"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://datasheet.lcsc.com/datasheet/pdf/988445a2fd1023836a8a59546d7ba7fe.pdf?productCode=C521054",
        ),
        lcsc="C521054",
        operating_limits={
            "capacitance_uf": 6.8,
            "tolerance_fraction": 0.05,
            "dc_voltage_v": 400,
            "dielectric": "metallized-polypropylene",
        },
    ),
    ReviewedPart(
        identity="mkp1848510924k2",
        family="speaker-crossover-capacitor",
        package="radial metallized polypropylene, 27.5 mm pitch",
        bundle="vishay-mkp1848510924k2",
        symbol="vishay-mkp1848510924k2:VISHAY_MKP1848510924K2",
        footprint="vishay-mkp1848510924k2:VISHAY_MKP1848510924K2_P27.5mm",
        physical_features=frozenset({"film-capacitor", "speaker-crossover-capacitor"}),
        function_keys=frozenset({"speaker-crossover-capacitor-1uf"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://datasheet.lcsc.com/datasheet/pdf/e1923bec7fca44547afd891a5eadb594.pdf?productCode=C3802212",
        ),
        lcsc="C3802212",
        operating_limits={
            "capacitance_uf": 1.0,
            "tolerance_fraction": 0.05,
            "dc_voltage_v": 1200,
            "dielectric": "metallized-polypropylene",
        },
    ),
    ReviewedPart(
        identity="tps2553dbvr",
        family="current-limited-power-switch",
        package="DBV SOT-23-6",
        bundle="tps2553dbvr",
        symbol="tps2553dbvr:TPS2553DBVR",
        footprint="tps2553dbvr:SOT-23-6_DBV",
        physical_features=frozenset({"current-limited-power-switch", "usb-current-limiter"}),
        function_keys=frozenset({"usb-independent-current-limit"}),
        contacts=("1", "2", "3", "4", "5", "6"),
        manufacturer_sources=("https://www.ti.com/lit/ds/symlink/tps2553.pdf",),
        lcsc="C55266",
        operating_limits={"vin_min_v": 2.5, "vin_max_v": 6.5, "continuous_current_a": 1.5, "reverse_leakage_max_a": 1e-6},
        power_transfer={"from_pin": "IN", "to_pin": "OUT", "preserves_nominal_voltage": True},
        port_pins={
            "input": "IN",
            "ground": "GND",
            "enable": "EN",
            "fault": "FAULT",
            "limit": "ILIM",
            "output": "OUT",
        },
        support_network={
            "ilim_resistor_ohm_min": 15000,
            "ilim_resistor_ohm_max": 232000,
            "input_decoupling_uf_min": 0.1,
        },
    ),
    ReviewedPart(
        identity="tps22948dckr",
        family="current-limited-power-switch",
        package="Texas Instruments TPS22948DCKR SC-70-6",
        bundle="tps22948dckr",
        symbol="tps22948dckr:TPS22948DCKR",
        footprint="tps22948dckr:SC-70-6_L2.0-W1.3-P0.65-LS2.1-BR",
        physical_features=frozenset({"current-limited-power-switch", "reverse-current-blocking"}),
        contacts=("1", "2", "3", "4", "5", "6"),
        manufacturer_sources=("https://www.ti.com/lit/ds/symlink/tps22948.pdf",),
        lcsc="C1849487",
        operating_limits={
            "vin_min_v": 2.5,
            "vin_max_v": 5.5,
            "continuous_current_a": 0.130,
            "current_limit_min_a": 0.130,
            "current_limit_typ_a": 0.240,
            "current_limit_max_a": 0.350,
            # TI table 6.5: VIN=5 V, ON low, OUT grounded, -40..125 C. This bounds
            # forward off leakage; reverse leakage is not a substitute.
            "off_input_current_max_a": 5e-6,
            "off_input_current_test_voltage_v": 5.0,
            "temperature_min_c": -40,
            "temperature_max_c": 125,
        },
        power_transfer={"from_pin": "1", "to_pin": "6", "preserves_nominal_voltage": True},
        port_pins={"input": "1", "ground": "2", "enable": "3", "fault": "5", "output": "6"},
        support_network={"input_decoupling_uf_min": 1.0, "output_decoupling_uf": 0.018},
    ),
    ReviewedPart(
        identity="tps3808g33dbvr",
        family="voltage-supervisor",
        package="Texas Instruments TPS3808G33DBVR DBV SOT-23-6",
        bundle="kicad-standard",
        symbol="Power_Supervisor:TPS3808DBV",
        footprint="Package_TO_SOT_SMD:SOT-23-6",
        physical_features=frozenset({"voltage-supervisor", "power-cycle-isolation-supervisor"}),
        function_keys=frozenset({"3v3-power-good-supervisor"}),
        contacts=("1", "2", "3", "4", "5", "6"),
        manufacturer_sources=("https://www.ti.com/lit/ds/symlink/tps3808.pdf",),
        lcsc="C43698",
        operating_limits={
            "vdd_min_v": 1.7,
            "vdd_max_v": 6.5,
            "sense_threshold_v": 3.07,
            "sense_threshold_accuracy_fraction": 0.015,
            "hysteresis_fraction_max": 0.025,
            "supply_current_max_a": 6e-6,
            "sense_input_current_max_a": 1.7e-6,
            "reset_leakage_max_a": 0.3e-6,
            "temperature_min_c": -40,
            "temperature_max_c": 125,
        },
        port_pins={"reset": "1", "ground": "2", "manual_reset": "3", "ct": "4", "sense": "5", "vdd": "6"},
        support_network={
            "reset_pullup_ohm_min": 10_000,
            "reset_pullup_ohm_max": 1_000_000,
            "decoupling_uf_min": 0.1,
            "ct_open_delay_min_ms": 12,
            "ct_open_delay_typ_ms": 20,
            "ct_open_delay_max_ms": 28,
        },
    ),
    ReviewedPart(
        identity="tps3808g50dbvr",
        family="voltage-supervisor",
        package="Texas Instruments TPS3808G50DBVR DBV SOT-23-6",
        bundle="kicad-standard",
        symbol="Power_Supervisor:TPS3808DBV",
        footprint="Package_TO_SOT_SMD:SOT-23-6",
        physical_features=frozenset({"voltage-supervisor", "power-cycle-isolation-supervisor"}),
        function_keys=frozenset({"5v-power-good-supervisor"}),
        contacts=("1", "2", "3", "4", "5", "6"),
        manufacturer_sources=("https://www.ti.com/lit/ds/symlink/tps3808.pdf",),
        lcsc="C134123",
        operating_limits={
            "vdd_min_v": 1.7,
            "vdd_max_v": 6.5,
            "sense_threshold_v": 4.65,
            "sense_threshold_accuracy_fraction": 0.02,
            "hysteresis_fraction_max": 0.025,
            "supply_current_max_a": 6e-6,
            "sense_input_current_max_a": 1.7e-6,
            "reset_leakage_max_a": 0.3e-6,
            "temperature_min_c": -40,
            "temperature_max_c": 125,
        },
        port_pins={"reset": "1", "ground": "2", "manual_reset": "3", "ct": "4", "sense": "5", "vdd": "6"},
        support_network={
            "reset_pullup_ohm_min": 10_000,
            "reset_pullup_ohm_max": 1_000_000,
            "decoupling_uf_min": 0.1,
            "ct_open_delay_min_ms": 12,
            "ct_open_delay_typ_ms": 20,
            "ct_open_delay_max_ms": 28,
        },
    ),

    ReviewedPart(
        identity="sn74lvc1g66dbvr",
        family="single-bilateral-analog-switch",
        package="Texas Instruments SN74LVC1G66DBV SOT-23-5",
        bundle="kicad-standard",
        symbol="74xGxx:74LVC1G66",
        footprint="Package_TO_SOT_SMD:SOT-23-5",
        physical_features=frozenset({"bilateral-analog-switch", "signal-isolation-switch"}),
        contacts=("1", "2", "3", "4", "5"),
        manufacturer_sources=("https://www.ti.com/lit/ds/symlink/sn74lvc1g66.pdf",),
        operating_limits={
            "supply_min_v": 1.65,
            "supply_max_v": 5.5,
            "signal_min_v": 0.0,
            "signal_max_v": 5.5,
            "switch_current_max_a": 0.05,
            "off_leakage_max_a": 1e-6,
        },
        port_pins={"signal_a": "1", "signal_b": "2", "ground": "3", "control": "4", "vdd": "5"},
        support_network={"decoupling_uf_min": 0.1},
    ),
    ReviewedPart(
        identity="sn74lvc1g17dbvr",
        family="schmitt-trigger-buffer",
        package="Texas Instruments SN74LVC1G17DBV SOT-23-5",
        bundle="kicad-standard",
        symbol="74xGxx:74LVC1G17",
        footprint="Package_TO_SOT_SMD:SOT-23-5",
        physical_features=frozenset({"logic-buffer", "schmitt-trigger"}),
        contacts=("1", "2", "3", "4", "5"),
        manufacturer_sources=("https://www.ti.com/lit/ds/symlink/sn74lvc1g17.pdf",),
        lcsc="C7836",
        operating_limits={
            "supply_min_v": 1.65,
            "supply_max_v": 5.5,
            "input_current_max_a": 5e-6,
            "positive_threshold_max_v_at_5v5": 3.33,
        },
        port_pins={"no_connect": "1", "input": "2", "ground": "3", "output": "4", "vdd": "5"},
        support_network={"decoupling_uf_min": 0.1},
    ),
    ReviewedPart(
        identity="sn74lvc1g17dckr",
        family="schmitt-trigger-buffer",
        package="Texas Instruments SN74LVC1G17DCK SC70-5",
        bundle="kicad-standard",
        symbol="74xGxx:74LVC1G17",
        footprint="Package_TO_SOT_SMD:SOT-353_SC-70-5",
        physical_features=frozenset({"logic-buffer", "schmitt-trigger"}),
        contacts=("1", "2", "3", "4", "5"),
        manufacturer_sources=("https://www.ti.com/lit/ds/symlink/sn74lvc1g17.pdf",),
        lcsc="C10425",
        operating_limits={"supply_min_v": 1.65, "supply_max_v": 5.5,
                          "input_current_max_a": 5e-6},
        port_pins={"no_connect": "1", "input": "2", "ground": "3", "output": "4", "vdd": "5"},
        support_network={"decoupling_uf_min": 0.1},
    ),
    ReviewedPart(
        identity="sn74ahct1g125dbvr",
        family="ttl-input-buffer",
        package="Texas Instruments SN74AHCT1G125DBV SOT-23-5",
        bundle="kicad-standard",
        symbol="74xGxx:74AHCT1G125",
        footprint="Package_TO_SOT_SMD:SOT-23-5",
        physical_features=frozenset({"logic-buffer", "ttl-input"}),
        contacts=("1", "2", "3", "4", "5"),
        manufacturer_sources=("https://www.ti.com/lit/ds/symlink/sn74ahct1g125.pdf",),
        lcsc="C7484",
        operating_limits={
            "supply_min_v": 4.5,
            "supply_max_v": 5.5,
            "input_high_min_v": 2.0,
            "input_low_max_v": 0.8,
            "output_high_min_v": 3.8,
            "output_low_max_v": 0.44,
            "output_current_max_a": 0.008,
            "input_transition_max_ns_per_v": 20.0,
        },
        port_pins={"enable_n": "1", "input": "2", "ground": "3", "output": "4", "vdd": "5"},
        support_network={"decoupling_uf_min": 0.1},
    ),
    ReviewedPart(
        identity="mf-msmf050/30x-2",
        family="resettable-fuse",
        package="Bourns MF-MSMF 1812 polymer PTC",
        bundle="mf-msmf050-30x-2",
        symbol="mf-msmf050-30x-2:Polyfuse_1812",
        footprint="mf-msmf050-30x-2:MF-MSMF-1812",
        physical_features=frozenset({"resettable-fuse", "fuse"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://www.bourns.com/docs/product-datasheets/mf-msmf.pdf",),
        lcsc="C3761417",
        port_pins={"input": "1", "output": "2"},
        power_transfer={"from_pin": "1", "to_pin": "2", "preserves_nominal_voltage": True},
        operating_limits={
            "vin_min_v": 0.0, "vin_max_v": 30.0,
            "hold_current_a_at_23_c": 0.5, "trip_current_a_at_23_c": 1.0,
            "fault_current_max_a": 40.0,
        },
        support_network={"temperature_derating_required": True, "precision_current_limiter": False},
    ),
    ReviewedPart(
        identity="mf-msmf075/33x-2",
        family="resettable-fuse",
        package="Bourns MF-MSMF 1812 polymer PTC",
        bundle="mf-msmf075-33x-2",
        symbol="mf-msmf075-33x-2:Polyfuse_1812",
        footprint="mf-msmf075-33x-2:MF-MSMF-1812",
        physical_features=frozenset({"resettable-fuse", "fuse"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://www.bourns.com/docs/product-datasheets/mf-msmf.pdf",),
        lcsc="C3760814",
        port_pins={"input": "1", "output": "2"},
        power_transfer={"from_pin": "1", "to_pin": "2", "preserves_nominal_voltage": True},
        operating_limits={
            "vin_min_v": 0.0, "vin_max_v": 33.0,
            "hold_current_a_at_23_c": 0.75, "trip_current_a_at_23_c": 1.5,
            "fault_current_max_a": 20.0,
        },
        support_network={"temperature_derating_required": True, "precision_current_limiter": False},
    ),
    ReviewedPart(
        identity="aptf1616lseezgkqbkc",
        family="rgb-led",
        package="Kingbright 1.6 x 1.6 x 0.7 mm four-contact common-anode RGB LED",
        bundle="aptf1616lseezgkqbkc",
        symbol="aptf1616lseezgkqbkc:APTF1616LSEEZGKQBKC",
        footprint="aptf1616lseezgkqbkc:LED-SMD_4P-L1.6-W1.6_XZMDKDGCBD110W",
        physical_features=frozenset({"rgb-led"}),
        contacts=("1", "2", "3", "4"),
        manufacturer_sources=(
            "https://www.kingbrightusa.com/images/catalog/SPEC/APTF1616LSEEZGKQBKC.pdf",
        ),
        lcsc="C3019103",
        port_pins={
            "common_anode": "1", "red_cathode": "2",
            "green_cathode": "3", "blue_cathode": "4",
        },
        operating_limits={
            "reverse_voltage_max_v": 5.0,
            "red_forward_voltage_max_v_at_2ma": 2.1,
            "green_forward_voltage_max_v_at_2ma": 3.1,
            "blue_forward_voltage_max_v_at_2ma": 3.1,
            "red_continuous_current_max_a": 0.03,
            "green_continuous_current_max_a": 0.025,
            "blue_continuous_current_max_a": 0.03,
        },
    ),
    ReviewedPart(
        identity="xl-1615rgbc-rf",
        family="rgb-led",
        package="XINGLIGHT 1.6 x 1.5 x 0.6 mm four-contact common-anode RGB LED",
        bundle="xl-1615rgbc-rf",
        symbol="xl-1615rgbc-rf:XL-1615RGBC-RF",
        footprint="xl-1615rgbc-rf:XL-1615RGBC-RF",
        physical_features=frozenset({"rgb-led"}),
        contacts=("1", "2", "3", "4"),
        manufacturer_sources=(
            "https://mm.digikey.com/Volume0/opasdata/d220001/medias/docus/8903/XL-1615RGBC-RF.pdf",
            "https://atta.szlcsc.com/upload/public/pdf/source/20201230/C965840_8C3C6189FA91F090C0C29FA2A5E3FA85.pdf",
        ),
        lcsc="C965840",
        port_pins={
            "common_anode": "2", "red_cathode": "1",
            "green_cathode": "4", "blue_cathode": "3",
        },
        operating_limits={
            "reverse_voltage_max_v": 5.0,
            "red_forward_voltage_max_v_at_20ma": 2.4,
            "green_forward_voltage_max_v_at_20ma": 3.4,
            "blue_forward_voltage_max_v_at_20ma": 3.4,
            "red_continuous_current_max_a": 0.02,
            "green_continuous_current_max_a": 0.02,
            "blue_continuous_current_max_a": 0.02,
        },
    ),
    ReviewedPart(
        identity="tps26600pwpr",
        family="current-limited-power-switch",
        package="Texas Instruments PWP0016A HTSSOP-16 with isolated RTN PowerPAD",
        bundle="tps26600",
        symbol="tps26600:TPS26600PWPR",
        footprint="tps26600:HTSSOP-16_L5.0-W4.4-P0.65-LS6.4-BL-EP3.3",
        physical_features=frozenset({
            "current-limited-power-switch", "reverse-current-blocking",
            "reverse-polarity-protection",
        }),
        contacts=tuple(str(pin) for pin in range(1, 18)),
        manufacturer_sources=("https://www.ti.com/lit/ds/symlink/tps2660.pdf",),
        lcsc="C544399",
        operating_limits={"vin_min_v": 4.2, "vin_max_v": 60.0, "continuous_current_a": 2.0},
        power_transfer={"from_pin": "1", "to_pin": "15", "preserves_nominal_voltage": True},
        port_pins={
            "input": "1", "undervoltage": "3", "overvoltage": "5", "mode": "6",
            "enable": "7", "control_return": "8", "ground": "9",
            "current_monitor": "10", "limit": "11", "slew": "12",
            "fault": "14", "output": "15", "thermal_return": "17",
        },
        support_network={
            "input_pins": ("1", "2"), "output_pins": ("15", "16"),
            "system_ground_pins": ("9",), "control_return_pins": ("8", "17"),
            "no_connect_pins": ("4", "13"),
            "control_return_must_be_separate_from_system_ground": True,
            "ilim_resistor_ohm_min": 5360, "ilim_resistor_ohm_max": 120000,
            "input_decoupling_uf_min": 0.1, "output_decoupling_uf_min": 0.1,
            "enable_max_v": 4.0, "fault_max_v": 60.0,
            "reverse_current_blocking": True, "thermal_vias_required": True,
        },
    ),
    ReviewedPart(
        identity="tps25940lrvcr",
        family="current-limited-power-switch",
        package="Texas Instruments RVC0020A WQFN-20, 3x4 mm, grounded exposed pad",
        bundle="tps25940l",
        symbol="tps25940l:TPS25940LRVCR",
        footprint="tps25940l:WQFN-20_L4.0-W3.0-P0.50-BL-EP",
        physical_features=frozenset({"current-limited-power-switch", "reverse-current-blocking"}),
        contacts=tuple(str(pin) for pin in range(1, 22)),
        manufacturer_sources=("https://www.ti.com/lit/ds/symlink/tps25940.pdf",),
        lcsc="C2867756",
        operating_limits={"vin_min_v": 2.7, "vin_max_v": 18.0},
        power_transfer={"from_pin": "9", "to_pin": "4", "preserves_nominal_voltage": True},
        port_pins={
            "sleep": "1", "power_good": "2", "power_good_threshold": "3",
            "output": "4", "input": "9", "enable": "14", "overvoltage": "15",
            "ground": "16", "limit": "17", "slew": "18", "current_monitor": "19",
            "fault": "20", "thermal_ground": "21",
        },
        support_network={
            "input_pins": ("9", "10", "11", "12", "13"),
            "output_pins": ("4", "5", "6", "7", "8"),
            "ground_pins": ("16", "21"),
            "ilim_resistor_ohm_min": 16900, "ilim_resistor_ohm_max": 150000,
            "input_decoupling_uf_min": 0.1, "output_decoupling_uf_min": 0.1,
            "enable_max_v": 18.0, "reverse_current_blocking": True,
            "fault_recovery": "latch; reset by pulling EN/UVLO to ground",
            "thermal_vias_required": True,
        },
    ),
    ReviewedPart(
        identity="lm2577t-adj/nopb",
        family="boost-converter",
        package="Texas Instruments KC0005A straight-lead TO-220-5",
        bundle="lm2577t-adj-nopb",
        symbol="lm2577t-adj-nopb:LM2577T-ADJ_NOPB",
        footprint="lm2577t-adj-nopb:TO-220-5L_L10.2-W4.5-P1.70-BL",
        physical_features=frozenset({"boost-converter"}),
        contacts=("1", "2", "3", "4", "5"),
        manufacturer_sources=("https://www.ti.com/lit/ds/symlink/lm2577.pdf",),
        lcsc="C544697",
        operating_limits={
            "vin_min_v": 3.5,
            "vin_max_v": 40.0,
            "switch_current_max_a": 3.0,
            "switch_voltage_max_v": 60.0,
        },
        power_transfer={"from_pin": "4", "to_pin": "3"},
        port_pins={
            "compensation": "1", "feedback": "2", "ground": "3",
            "switch": "4", "input": "5",
        },
        support_network={
            "reference_voltage_v": 1.230,
            "reference_voltage_min_v": 1.206,
            "reference_voltage_max_v": 1.254,
            "reference_boost": {
                "input_min_v": 5.0, "input_max_v": 10.0,
                "nominal_output_v": 12.0, "continuous_output_max_a": 0.8,
                "source_figure": "SNOS658D Figure 31",
            },
            # SNOS658D absolute-rating note 3: boost timing can defeat the
            # internal current limit; the external circuit must cap it.
            "external_switch_current_limit_required_a": 6.0,
            "artifact_requirements": {
                "input_bulk": {
                    "converter_port": "input", "return_port": "ground",
                    "mpn": "SPZ1CM221E08O00RAXXX", "capacitance_uf": 220.0,
                    "voltage_min_v": 16.0,
                },
                "inductor": {
                    "input_relation": True, "switch_port": "switch",
                    "mpn": "SRP1770TA-101M", "inductance_uh": 100.0,
                    "rms_current_40c_rise_a": 5.3,
                    "saturation_current_20percent_drop_a": 6.5,
                },
                "rectifier": {
                    "anode_port": "switch", "cathode_relation": "regulated_output",
                    "mpns": ("1N5821RLG", "B340A-13-F"), "forward_current_min_a": 3.0,
                    "reverse_voltage_min_v": 30.0,
                },
                "output_bulk": {
                    "regulated_output_relation": True,
                    "mpn": "SPZ1EM681F14000RAXXX", "capacitance_uf": 680.0,
                    "voltage_min_v": 25.0,
                },
                "compensation": {
                    "converter_port": "compensation", "return_port": "ground",
                    "series_resistance_ohm": 2000.0, "capacitance_uf": 0.33,
                    "capacitor_mpn": "CC0603KRX7R8BB334",
                },
            },
        },
    ),
    ReviewedPart(
        identity="tps552892ryqr",
        family="four-switch-buck-boost-converter",
        package="Texas Instruments RYQ0021A HotRod VQFN-21, 5.0 x 3.0 mm",
        bundle="tps552892",
        symbol="tps552892:TPS552892RYQR",
        footprint="tps552892:VQFN-21_L5.0-W3.0-P0.50-TL",
        physical_features=frozenset({"buck-boost-converter", "integrated-four-switch"}),
        function_keys=frozenset({"adjustable-buck-boost"}),
        contacts=tuple(str(pin) for pin in range(1, 22)),
        manufacturer_sources=("https://www.ti.com/lit/ds/symlink/tps552892.pdf",),
        lcsc="C19272254",
        operating_limits={
            "vin_min_v": 3.0, "vin_max_v": 36.0, "vout_min_v": 0.8,
            "vout_max_v": 22.0, "average_inductor_current_limit_min_a": 7.0,
            "operating_junction_max_c": 125.0,
            "thermal_shutdown_typ_c": 175.0,
            "rtheta_ja_standard_c_per_w": 43.4,
            "rtheta_ja_evm_c_per_w": 27.5,
        },
        port_pins={
            "enable_uvlo": "1", "mode": "2", "power_good": "3",
            "constant_current": "4", "sync": "5", "frequency": "6",
            "input": "7", "buck_switch": "8", "power_ground": "9",
            "boost_switch": "10", "output": "11", "current_sense_positive": "12",
            "current_sense_negative": "13", "feedback": "14", "compensation": "15",
            "cable_compensation": "16", "analog_ground": "17", "vcc": "18",
            "boost_bootstrap": "19", "buck_bootstrap": "20",
            # SLVSH28A table 5-1: logic-low selects external 5 V at VCC;
            # EXTVCC is a selector input, not the external supply contact.
            "external_vcc_select": "21",
        },
        support_network={
            "boot1_capacitor_uf": 0.1, "boot1_negative_pin": "8",
            "boot2_capacitor_uf": 0.1, "boot2_negative_pin": "10",
            "vcc_capacitance_uf_exclusive_min": 4.7, "vcc_capacitor_negative_pin": "17",
            "input_capacitance_uf_effective_min": 4.7,
            "output_capacitance_uf_effective_min": 10.0,
            "output_capacitance_uf_effective_max": 1000.0,
            "enable_high_true_threshold_v": 1.15, "enable_uvlo_reference_typ_v": 1.23,
            "current_limit_sense_v_typ": 0.05,
            "short_protection": "hiccup after 2ms current-limit with VOUT below 0.8V",
            "thermal_vias_required": True,
            "artifact_requirements": {
                "input_bank": {
                    "converter_port": "input", "return_port": "analog_ground",
                    "mpn": "C3225X7R1H106KT000E", "quantity": 4,
                    "capacitance_uf_each": 10.0, "voltage_min_v": 50.0,
                    "effective_capacitance_min_uf": 4.7,
                    "effective_capacitance_status": "unverified_delivery_mpn",
                },
                "inductor": {
                    "between_ports": ("buck_switch", "boost_switch"),
                    "mpn": "XAL7070-472MEC", "inductance_uh": 4.7,
                    "rms_current_40c_rise_a": 10.5,
                    "saturation_current_typ_a": 15.2,
                },
                "output_bank": {
                    "converter_port": "output", "return_port": "analog_ground",
                    "mpn": "CGA6P3X7R1E226MT000N", "quantity": 4,
                    "capacitance_uf_each": 22.0, "voltage_min_v": 25.0,
                    "effective_capacitance_min_uf": 10.0,
                    "effective_capacitance_max_uf": 1000.0,
                    "effective_capacitance_status": "unverified_delivery_mpn",
                },
                "vcc": {
                    "converter_port": "vcc", "return_port": "analog_ground",
                    "mpn": "CGA6P3X7R1E226MT000N", "nominal_capacitance_uf": 22.0,
                    "voltage_min_v": 25.0,
                    "required_nominal_capacitance_strictly_gt_uf": 4.7,
                    "effective_capacitance_status": "unverified_delivery_mpn",
                },
                "boost_bootstrap": {
                    "converter_port": "boost_bootstrap", "peer_port": "boost_switch",
                    "mpn": "GRM155R71H104KE14D", "capacitance_uf": 0.1,
                },
                "buck_bootstrap": {
                    "converter_port": "buck_bootstrap", "peer_port": "buck_switch",
                    "mpn": "GRM155R71H104KE14D", "capacitance_uf": 0.1,
                },
                "current_sense": {
                    "between_ports": (
                        "current_sense_positive", "current_sense_negative",
                    ),
                    "mpn": "WSL2512R0220FEA", "resistance_ohm": 0.022,
                    "tolerance_fraction": 0.01, "power_min_w": 1.0,
                    "series_filter": {
                        "resistor_mpn": "CRCW060310R0FKEA",
                        "resistance_ohm_each": 10.0, "tolerance_fraction": 0.01,
                        "capacitor_mpn": "GRM155R71H104KE14D",
                        "capacitance_uf": 0.1,
                    },
                },
                "compensation": {
                    "converter_port": "compensation", "return_port": "analog_ground",
                    "variants": (
                        {
                            "output_voltage_v": 12.0,
                            "series_resistance_ohm": 3830.0,
                            "capacitor_mpn": "CL10B473KB8NNNC",
                            "capacitance_uf": 0.047,
                            "hf_capacitor_mpn": "CL10C220JB8NNNC",
                            "hf_capacitance_pf": 22.0,
                        },
                        {
                            "output_voltage_v": 5.0,
                            "series_resistance_ohm": 825.0,
                            "capacitor_mpn": "CL10B104KB8NNNC",
                            "capacitance_uf": 0.1,
                            "hf_capacitor_mpn": "GRM1885C1H181JA01D",
                            "hf_capacitance_pf": 180.0,
                        },
                    ),
                },
            },
        },
    ),
    ReviewedPart(
        identity="tps61088rhlr",
        family="synchronous-boost-converter",
        package="Texas Instruments RHL0020A VQFN-20, 4.5 x 3.5 mm, exposed pad",
        bundle="tps61088",
        symbol="tps61088:TPS61088RHLR",
        footprint="tps61088:VQFN-20_L4.6-W3.6-P0.50-BL",
        physical_features=frozenset({"synchronous-boost-converter"}),
        contacts=tuple(str(pin) for pin in range(1, 22)),
        manufacturer_sources=("https://www.ti.com/lit/ds/symlink/tps61088.pdf",),
        lcsc="C87357",
        operating_limits={"vin_min_v": 2.7, "vin_max_v": 12.0, "vout_max_v": 12.6},
        port_pins={"vcc": "1", "enable": "2", "frequency": "3", "switch": "4",
                   "bootstrap": "8", "input": "9", "soft_start": "10", "mode": "13",
                   "output": "14", "feedback": "17", "compensation": "18",
                   "limit": "19", "analog_ground": "20", "power_ground": "21"},
        support_network={
            "switch_pins": ("4", "5", "6", "7"), "output_pins": ("14", "15", "16"),
            "no_connect_pins": ("11", "12"), "thermal_vias_required": True,
            "artifact_requirements": {
                "input_bypass": {
                    "converter_port": "input", "return_port": "analog_ground",
                    "mpn": "EMK316BB7226ML-T", "quantity": 2,
                    "capacitance_uf_each": 22.0, "voltage_min_v": 16.0,
                },
                "inductor": {
                    "input_relation": True, "switch_port": "switch",
                    "mpn": "XAL7070-222MEC", "inductance_uh": 2.2,
                    "rms_current_20c_rise_a": 13.2,
                    "saturation_current_typ_a": 19.6,
                },
                "output_bank": {
                    "converter_port": "output", "return_port": "analog_ground",
                    "mpn": "CGA6P3X7R1E226MT000N", "quantity": 3,
                    "capacitance_uf_each": 22.0, "voltage_min_v": 25.0,
                    "effective_capacitance_status": "unverified_delivery_mpn",
                },
                "dual_source_5v": {
                    "converter_port": "output", "return_port": "analog_ground",
                    "mpn": "6TPE100MAZB", "lcsc": "C79109", "quantity": 3,
                    "capacitance_uf_each": 100.0, "voltage_min_v": 6.3,
                    "measurement_condition": "Initial +20 C capacitance and ESR",
                    "design_operating_condition": "nominal +20 C ambient only",
                    "guaranteed_capacitance_min_uf": 240.0,
                    "maximum_esr_ohm": 0.011667,
                    "required_capacitance_min_uf": 6.8,
                    "required_capacitance_derivation": (
                        "TPS61088 recommended operating conditions require at least "
                        "6.8 uF effective output capacitance; this exceeds the "
                        "3.33 uF ripple-only result of Eq. 11 at 0.5 A and 600 kHz."
                    ),
                    "effective_capacitance_status": "bounded_20c_initial_delivery_mpn",
                    "manufacturer_sources": (
                        "https://media.digikey.com/pdf/Data%20Sheets/Panasonic%20Capacitors%20PDFs/TPE_Series_POSCAP_Rev02_Oct_2017.pdf",
                    ),
                    "compensation": {
                        "rcomp_ohm": 69800.0, "rcomp_mpn": "RC0603FR-0769K8L",
                        "ccomp_f": 15e-9, "ccomp_mpn": "C2012C0G1H153JT000N",
                        "chigh_f": 33e-12, "chigh_mpn": "CL10C330JB8NNNC",
                        "inputs": {
                            "vout_v": 5.0, "duty_cycle": 0.4,
                            "load_resistance_ohm": 10.0, "fsw_hz": 600000.0,
                            "crossover_hz": 20000.0, "inductance_h": 2.2e-6,
                            "rhpz_hz": 260435.0, "rhpz_limit_hz": 52087.0,
                            "rsense_ohm": 0.08, "vref_v_typ": 1.204,
                            "gea_a_per_v_typ": 190e-6, "cout_f": 192e-6,
                            "resr_ohm_max": 0.011667,
                        },
                        "equations": (
                            "TPS61088 Eqs.18-20: R5=70.31 kohm -> 69.8 kohm; "
                            "C5=13.65 nF -> 15 nF; C8=31.86 pF -> 33 pF."
                        ),
                        "design_margin": (
                            "192 uF is a conservative design value below the 240 uF "
                            "initial tolerance floor, not a joint aging/ESR guarantee."
                        ),
                        "source": "https://strawberry-linux.com/pub/tps61088.pdf",
                        "stability_status": (
                            "datasheet typical design only; dynamic phase/gain "
                            "margin and temperature behavior need characterization"
                        ),
                    },
                },
                "bootstrap": {
                    "converter_port": "bootstrap", "peer_port": "switch",
                    "mpn": "CL10B104KO8NNNC", "capacitance_uf": 0.1,
                },
                "compensation": {
                    "converter_port": "compensation", "return_port": "analog_ground",
                    "series_resistance_ohm": 3480.0,
                    "capacitor_mpn": "CL10B823KB8NNNC",
                    "capacitor_uf": 0.082,
                    "hf_capacitor_mpn": "CL10C390JB81PNC",
                    "hf_capacitance_pf": 39.0,
                },
            },
        },
    ),
    ReviewedPart(
        identity="fusb303btmx",
        family="usb-c-current-detector",
        package="onsemi case 722AG X2QFN-12, no center land",
        bundle="fusb303b",
        symbol="fusb303b:FUSB303BTMX",
        footprint="fusb303b:X2QFN-12_1.6x1.6mm_P0.4mm_722AG",
        physical_features=frozenset({"usb-c-current-detector"}),
        contacts=tuple(str(pin) for pin in range(1, 13)),
        manufacturer_sources=("https://www.onsemi.com/pdf/datasheet/fusb303b-d.pdf",),
        lcsc="C895444",
        port_pins={"cc1": "1", "cc2": "2", "port": "3", "vbus_detect": "4",
                   "gpio_select": "5", "current_grant": "7", "ground": "10",
                   "enable": "11", "vdd": "12"},
        operating_limits={"vdd_min_v": 2.85, "vdd_max_v": 5.5, "vbus_max_v": 22.0},
    ),
    ReviewedPart(
        identity="tps259474lrpwr",
        family="current-limited-power-switch",
        package="TI RPW0010A VQFN-HR-10, separate large IN and OUT lands",
        bundle="tps259474",
        symbol="tps259474:TPS259474LRPWR",
        footprint="tps259474:VQFN-HR-10_2x2mm_RPW0010A",
        physical_features=frozenset({"current-limited-power-switch", "reverse-current-blocking"}),
        contacts=tuple(str(pin) for pin in range(1, 11)),
        manufacturer_sources=("https://www.ti.com/lit/ds/symlink/tps25947.pdf",),
        lcsc="C2864845",
        operating_limits={"vin_min_v": 2.7, "vin_max_v": 23.0, "rds_on_max_ohm": 0.045},
        port_pins={"enable": "1", "overvoltage": "2", "power_good": "3",
                   "power_good_threshold": "4", "input": "5", "output": "6",
                   "slew": "7", "ground": "8", "limit": "9", "overcurrent_timer": "10"},
        power_transfer={"from_pin": "5", "to_pin": "6", "preserves_nominal_voltage": True},
        support_network={"fault_recovery": "latched overload; adjustable OVLO with slew on recovery"},
    ),
    ReviewedPart(
        identity="tps70933dbvr",
        family="ldo",
        package="TI DBV0005A SOT-23-5",
        bundle="tps70933",
        symbol="tps70933:TPS70933DBVR",
        footprint="tps70933:SOT-23-5_DBV0005A",
        physical_features=frozenset({"voltage-regulator"}),
        contacts=("1", "2", "3", "4", "5"),
        manufacturer_sources=("https://www.ti.com/lit/ds/symlink/tps709.pdf",),
        lcsc="C89347",
        operating_limits={"vin_min_v": 2.7, "vin_max_v": 30.0, "output_voltage_v": 3.3,
                          "continuous_output_a": 0.15},
        port_pins={"input": "1", "ground": "2", "enable": "3", "output": "5"},
        support_network={"minimum_effective_output_capacitance_uf": 1.5},
    ),
    ReviewedPart(
        identity="srp1265a-470m",
        family="power-inductor",
        package="Bourns SRP1265A shielded 13.5 x 12.5 mm, lead frame terminals",
        bundle="srp1265a",
        symbol="srp1265a:SRP1265A-470M",
        footprint="srp1265a:SRP1265A_13.5x12.5mm",
        physical_features=frozenset({"inductor", "power-inductor"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://www.bourns.com/docs/product-datasheets/SRP1265A.pdf",),
        lcsc="C840530",
        operating_limits={"inductance_h": 47e-6, "tolerance_fraction": 0.20,
                          "dc_resistance_max_ohm": 0.090, "saturation_current_typ_a": 9.5,
                          "rms_current_40c_rise_a": 6.5},
    ),
    ReviewedPart(
        identity="al8860mp-13",
        family="constant-current-led-driver",
        package="MSOP-8EP",
        bundle="al8860",
        symbol="al8860:AL8860MP-13",
        footprint="al8860:MSOP-8_L3.0-W3.0-P0.65-LS4.9-BL-EP1.8",
        physical_features=frozenset({"constant-current-led-driver"}),
        function_keys=frozenset({"usb-led-current-regulator-1a"}),
        contacts=("1", "2", "3", "4", "5", "6", "7", "8", "9"),
        manufacturer_sources=("https://www.diodes.com/datasheet/download/AL8860.pdf",),
        lcsc="C500782",
        current_feedback={
            "sense_pin": "SET",
            "reference_pin": "VIN",
            "sense_voltage_v": 0.1,
            "sense_tolerance": 0.04,
            "topology": "high_side_sense_low_side_switch",
        },
        power_transfer={"from_pin": "SW", "to_pin": "GND"},
        port_pins={
            "input": "VIN",
            "ground": "GND",
            "switch": "SW",
            "set": "SET",
            "control": "CTRL",
        },
        operating_limits={
            "vin_min_v": 4.5,
            "vin_max_v": 40.0,
            "continuous_output_a": 1.5,
            "control_full_current_min_v": 2.5,
            "control_drive_max_v": 5.0,
        },
        support_network={
            "thermal_pad": "9",
            "input_decoupling": {
                "positive_pin": "VIN",
                "negative_pin": "GND",
                "capacitance_min_uf": 10.0,
                "dielectric": "X7R",
            },
            "catch_diode": {
                "cathode_pin": "VIN",
                "anode_pin": "SW",
            },
        },
    ),
    ReviewedPart(
        identity="jnj-ltjw0115w120/63mil/6500-7000k",
        family="high-power-led",
        package="JNJOPTO 3535 three-pad high-power white LED, 3.4 V typical at 1 A",
        bundle="jnj-ltjw0115w120-63mil-6500-7000k",
        symbol="jnj-ltjw0115w120-63mil-6500-7000k:JNJ-LTJW0115W120_63MIL_6500-7000K",
        footprint="jnj-ltjw0115w120-63mil-6500-7000k:LED-SMD_3P-L3.5-W3.5-RD-C",
        physical_features=frozenset({"led", "high-power-led", "thermal-pad-led"}),
        contacts=("1", "2", "3"),
        manufacturer_sources=("https://atta.szlcsc.com/upload/public/pdf/source/20260612/76B34D4641C08A45FB8AFF7DB841CA41.pdf",),
        lcsc="C19185884",
        operating_limits={
            "forward_voltage_typ_v": 3.4, "forward_voltage_max_v": 4.0,
            "forward_current_a": 1.0, "junction_max_c": 115.0, "power_w": 3.0,
        },
        port_pins={"cathode": "1", "anode": "2", "thermal_cathode": "3"},
        support_network={"thermal_pad": "3", "thermal_copper_required": True},
    ),
    ReviewedPart(
        identity="ss14",
        family="schottky-diode",
        package="SS14 SMA (DO-214AC) 40 V, 1 A Schottky diode",
        bundle="ss14",
        symbol="ss14:SS14",
        footprint="ss14:SMA_L4.3-W2.6-LS5.0-RD",
        physical_features=frozenset({"schottky-diode"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://www.lcsc.com/datasheet/C2837270.pdf",),
        lcsc="C2837270",
        operating_limits={"reverse_voltage_v": 40.0, "forward_current_a": 1.0},
        port_pins={"anode": "2", "cathode": "1"},
    ),
    ReviewedPart(
        identity="ss14-e3/61t",
        family="schottky-diode",
        package="Vishay SS14-E3/61T SMA (DO-214AC) Schottky diode",
        bundle="ss14",
        symbol="ss14:SS14",
        footprint="ss14:SMA_L4.3-W2.6-LS5.0-RD",
        physical_features=frozenset({"schottky-diode"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://www.vishay.com/docs/88746/ss12.pdf",),
        operating_limits={"reverse_voltage_v": 40.0, "forward_current_a": 1.0},
        port_pins={"anode": "2", "cathode": "1"},
    ),
    ReviewedPart(
        identity="max7219cwg",
        family="seven-segment-driver",
        package="MAX7219CWG 24-pin wide SO, serial common-cathode LED-display driver",
        bundle="kicad-standard",
        symbol="Driver_LED:MAX7219",
        footprint="Package_SO:SOIC-24W_7.5x15.4mm_P1.27mm",
        physical_features=frozenset({"seven-segment-driver", "led-matrix-driver"}),
        contacts=tuple(str(pin) for pin in range(1, 25)),
        manufacturer_sources=("https://www.analog.com/media/en/technical-documentation/data-sheets/max7219-max7221.pdf",),
        lcsc="C63756",
        operating_limits={"supply_min_v": 4.0, "supply_max_v": 5.5, "digit_count_max": 8, "segment_count": 8},
        port_pins={"vdd": "19", "ground": "4", "din": "1", "dout": "24", "load": "12", "clk": "13", "iset": "18"},
    ),
    ReviewedPart(
        identity="sn74hct245pwr-jsm",
        family="logic-level-translator",
        package="JSMSEMI SN74HCT245PWR-JSM 20-pin TSSOP octal bus transceiver",
        bundle="sn74hct245",
        symbol="sn74hct245:SN74HCT245PWR-JSM",
        footprint="sn74hct245:TSSOP-20_L6.5-W4.4-P0.65-LS6.4-BL",
        physical_features=frozenset({"logic-level-translator", "hct-buffer"}),
        contacts=tuple(str(pin) for pin in range(1, 21)),
        # JSMSEMI V1.0 pp. 3-4: TTL thresholds at VCC 4.5-5.5 V;
        # p. 8: TSSOP-20, 6.40-6.60 x 4.30-4.50 mm, 0.65 mm pitch.
        manufacturer_sources=("https://www.lcsc.com/datasheet/C53436288.pdf",),
        lcsc="C53436288",
        operating_limits={
            "supply_min_v": 4.5, "supply_max_v": 5.5,
            "input_high_min_v": 2.0, "input_low_max_v": 0.8,
        },
        port_pins={"dir": "1", "a0": "2", "a1": "3", "a2": "4", "gnd": "10", "b2": "16", "b1": "17", "b0": "18", "oe_n": "19", "vdd": "20"},
    ),
    ReviewedPart(
        identity="cc56-12ewa",
        family="four-digit-seven-segment",
        package="Kingbright CC56-12EWA 14.22 mm common-cathode four-digit seven-segment display",
        bundle="kicad-standard",
        symbol="Display_Character:CC56-12EWA",
        footprint="Display_7Segment:CA56-12EWA",
        physical_features=frozenset({"four-digit-seven-segment", "common-cathode-display"}),
        contacts=tuple(str(pin) for pin in range(1, 13)),
        manufacturer_sources=("https://www.kingbrightusa.com/images/catalog/SPEC/CC56-12EWA.pdf",),
        port_pins={"segment_a": "11", "segment_b": "7", "segment_c": "4", "segment_d": "2",
                   "segment_e": "1", "segment_f": "10", "segment_g": "5", "decimal_point": "3",
                   "cathode_1": "12", "cathode_2": "9", "cathode_3": "8", "cathode_4": "6"},
    ),
    ReviewedPart(
        identity="tps61175pwpr",
        family="boost-converter",
        package="Texas Instruments PWP 14-pin HTSSOP with exposed PowerPAD",
        bundle="tps61175",
        symbol="tps61175:TPS61175PWPR",
        footprint="tps61175:HTSSOP-14_L5.0-W4.4-P0.65-LS6.4-BL-EP",
        physical_features=frozenset({"boost-converter", "voltage-regulator", "sepic-controller"}),
        contacts=tuple(str(pin) for pin in range(1, 16)),
        manufacturer_sources=("https://www.ti.com/lit/ds/symlink/tps61175.pdf",
                              "https://www.ti.com/lit/an/slva337/slva337.pdf"),
        lcsc="C43276",
        operating_limits={"vin_min_v": 2.9, "vin_max_v": 18.0},
        power_transfer={"from_pin": "VIN", "to_pin": "SW"},
        port_pins={"input": "3", "switch": "1", "enable": "4",
                   "soft_start": "5", "feedback": "9", "compensation": "8",
                   "frequency": "10", "analog_ground": "7", "power_ground": "12"},
        support_network={"topology": "boost", "switch_pins": ("1", "2"),
                         "ground_pins": ("6", "7", "11", "12", "13", "14", "15"),
                         "qualification": "finite protected USB boost12V/linear5V composition; not a generic SEPIC pass"},
    ),
    ReviewedPart(
        identity="k7803m-1000r3",
        family="fixed-buck-module",
        package="YLPTEC SIP-3 regulator module, 11.6 x 7.5 x 10.2 mm",
        bundle="ylptec-k7803m-1000r3",
        symbol="ylptec-k7803m-1000r3:K7803M-1000R3_C22749779",
        footprint="ylptec-k7803m-1000r3:PWRM-TH_K78XXM-1000R3",
        physical_features=frozenset({"voltage-regulator", "integrated-inductor-regulator"}),
        contacts=("1", "2", "3"),
        manufacturer_sources=(
            "https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8603362912006254592",
        ),
        lcsc="C22749779",
        power_transfer={"from_pin": "Vin", "to_pin": "Vo"},
        operating_limits={
            "vin_min_v": 6.0, "vin_max_v": 36.0,
            "output_voltage_v": 3.3, "vendor_rated_output_a": 1.0,
            "output_capacitance_max_f": 2200e-6,
        },
        port_pins={"input": "1", "ground": "2", "output": "3"},
        support_network={
            "topology": "integrated-buck",
            "reviewed_input_cap_mpns": ("CL31B106KBHNNNE", "CL31B106KBHNFNE"),
            "reference_output_cap_mpn": "EMK316BB7226ML-T",
            "reference_input_domain_v": (6.0, 30.0),
            "input_voltage_max_exclusive_v": 30.0,
            "reference_current_a": 0.5,
            "ambient_max_c": 85.0,
            "cooling": "natural convection; manufacturer load derating applies",
            "hotplug_supported": False,
            "assembly_process": "through-hole wave or manual soldering",
        },
    ),
    ReviewedPart(
        identity="l7805cv",
        family="linear-regulator",
        package="STMicroelectronics TO-220-3, grounded tab",
        bundle="l7805cv",
        symbol="l7805cv:L7805CV",
        footprint="l7805cv:TO-220-3_L10.0-W4.5-P2.54-L",
        physical_features=frozenset({"linear-regulator"}),
        contacts=("1", "2", "3"),
        manufacturer_sources=("https://www.st.com/resource/en/datasheet/l7805cv.pdf",),
        lcsc="C111887",
        operating_limits={"regulated_input_min_v": 7.0, "input_voltage_max_v": 18.0,
                          "output_voltage_v": 5.0, "regulated_output_min_load_a": 0.005,
                          "input_bypass_min_f": 0.33e-6, "output_bypass_min_f": 0.1e-6},
        port_pins={"input": "IN", "enable": "IN", "ground": "GND", "output": "OUT"},
    ),
    ReviewedPart(
        identity="b360a",
        family="schottky-diode",
        package="FUXINSEMI SMA DO-214AC",
        bundle="fuxinsemi-b360a",
        symbol="fuxinsemi-b360a:B360A",
        footprint="fuxinsemi-b360a:SMA_L4.3-W2.6-LS5.1-RD",
        physical_features=frozenset({"schottky-diode"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://datasheet.lcsc.com/datasheet/pdf/4341698a2794575dc7c94af0a06dfb39.pdf?productCode=C6807778",),
        lcsc="C6807778",
        operating_limits={"reverse_voltage_max_v": 60.0, "forward_current_a": 3.0,
                          "forward_voltage_max_v": 0.7},
        port_pins={"cathode": "K", "anode": "A"},
    ),
    ReviewedPart(
        identity="tps54331ddar",
        family="buck-converter",
        package="SO PowerPAD, 8-pin DDA",
        bundle="tps54331",
        symbol="tps54331:TPS54331DDAR",
        footprint="tps54331:SOIC-8_L4.9-W3.9-P1.27-LS6.0-BL-EP",
        physical_features=frozenset({"buck-converter"}),
        function_keys=frozenset({"adjustable-buck"}),
        contacts=("1", "2", "3", "4", "5", "6", "7", "8", "9"),
        manufacturer_sources=("https://www.ti.com/lit/ds/symlink/tps54331.pdf",),
        lcsc="C90761",
        operating_limits={
            "vin_min_v": 3.5,
            "vin_max_v": 28.0,
            "continuous_output_a": 3.0,
        },
        bootstrap={
            "positive_pin": "BOOT",
            "negative_pin": "PH",
            "capacitance_uf": 0.1,
        },
        power_transfer={"from_pin": "VIN", "to_pin": "PH"},
        port_pins={
            "input": "VIN",
            "ground": "GND",
            "switch": "PH",
            "feedback": "VSENSE",
        },
        support_network={
            "catch_diode": {
                "anode_pin": "GND",
                "cathode_pin": "PH",
                "minimum_forward_current_a": 3.0,
                "minimum_reverse_voltage_v": 28.0,
            },
            "enable": {
                "pin": "EN",
                "float_enables": True,
                "on_threshold_max_v": 1.35,
                "absolute_max_voltage_v": 6.0,
                # SLVS839H §6.1 gives 100 uA as the larger absolute EN
                # current limit; use either sign as a conservative bias bound.
                "bias_current_bound_a": 0.0001,
            },
            "artifact_requirements": {
                "input_bypass": {
                    "converter_port": "input", "return_port": "ground",
                    "mpn": "C3225X7R1H226M250AC", "quantity": 2,
                    "capacitance_uf_each": 22.0, "voltage_min_v": 50.0,
                    "effective_capacitance_status": "unverified_delivery_mpn",
                },
                "inductor": {
                    "switch_port": "switch", "regulated_output_relation": True,
                    "mpns": ("XAL7070-682MEC", "FXL0630-150-M"),
                    "inductance_uh": (6.8, 15.0),
                    "ratings": (
                        {"mpn": "XAL7070-682MEC", "rms_current_20c_rise_a": 6.8,
                         "saturation_current_typ_a": 12.8},
                        {"mpn": "FXL0630-150-M", "current_20c_rise_max_column_a": 2.6,
                         "rms_current_40c_rise_typ_a": 3.0,
                         "saturation_current_30pct_drop_max_column_a": 3.5,
                         "saturation_current_typ_a": 4.0, "test_ambient_c": 25.0},
                    ),
                },
                "bootstrap": {
                    "converter_port": "boot", "peer_port": "switch",
                    "mpn": "CL10B104KO8NNNC", "capacitance_uf": 0.1,
                },
                "catch_diode": {
                    "anode_port": "ground", "cathode_port": "switch",
                    "mpn": "B340A-13-F", "forward_current_min_a": 3.0,
                    "reverse_voltage_min_v": 40.0,
                },
                "output_bank": {
                    "converter_port": "output", "return_port": "ground",
                    "mpns": ("C3225X7R1H226M250AC",),
                    "quantity": 2, "capacitance_uf_each": 22.0,
                    "effective_capacitance_status": "unverified_delivery_mpn",
                },
            },
        },
    ),
    ReviewedPart(
        identity="tps5430",
        family="buck-converter",
        package="HSOIC PowerPAD, 8-pin DDA",
        bundle=None,
        symbol=None,
        footprint=None,
        manufacturer_sources=("https://www.ti.com/lit/ds/symlink/tps5430.pdf",),
        operating_limits={
            "vin_min_v": 5.5,
            "vin_max_v": 36.0,
            "continuous_output_a": 3.0,
        },
        bootstrap={
            "positive_pin": "BOOT",
            "negative_pin": "PH",
            "capacitance_uf": 0.01,
        },
        power_transfer={"from_pin": "VIN", "to_pin": "PH"},
        port_pins={
            "input": "VIN",
            "ground": "GND",
            "switch": "PH",
            "feedback": "VSENSE",
        },
    ),
    ReviewedPart(
        identity="tps5430dda",
        family="buck-converter",
        package="HSOIC PowerPAD, 8-pin DDA",
        bundle=None,
        symbol=None,
        footprint=None,
        manufacturer_sources=("https://www.ti.com/lit/ds/symlink/tps5430.pdf",),
        operating_limits={
            "vin_min_v": 5.5,
            "vin_max_v": 36.0,
            "continuous_output_a": 3.0,
        },
        bootstrap={
            "positive_pin": "BOOT",
            "negative_pin": "PH",
            "capacitance_uf": 0.01,
        },
        power_transfer={"from_pin": "VIN", "to_pin": "PH"},
        port_pins={
            "input": "VIN",
            "ground": "GND",
            "switch": "PH",
            "feedback": "VSENSE",
        },
    ),
    # The buck-3a row emits the stock KiCad pair Regulator_Switching:TPS5430DDA +
    # its HSOP-8 land pattern for this TI order code (TI SLVS632L; the row's
    # part_inventory fact and the reviewed sourceability note both name it, with
    # LCSC C9864 in the read-only JLC/LCSC dump).  The order code therefore
    # carries that exact pair instead of staying identity-only: the "tps5430"
    # device designation and the "tps5430dda" package designation above remain
    # the identity-only boundaries, and nothing here is package-inferred.
    ReviewedPart(
        identity="tps5430ddar",
        family="buck-converter",
        package="HSOIC PowerPAD, 8-pin DDA; tape-and-reel carrier",
        bundle="kicad-standard",
        symbol="Regulator_Switching:TPS5430DDA",
        footprint="Package_SO:HSOP-8-1EP_3.9x4.9mm_P1.27mm_EP2.41x3.1mm",
        physical_features=frozenset({"buck-converter"}),
        contacts=("1", "2", "3", "4", "5", "6", "7", "8", "9"),
        manufacturer_sources=("https://www.ti.com/lit/ds/symlink/tps5430.pdf",),
        lcsc="C9864",
        operating_limits={
            "vin_min_v": 5.5,
            "vin_max_v": 36.0,
            "continuous_output_a": 3.0,
        },
        bootstrap={
            "positive_pin": "BOOT",
            "negative_pin": "PH",
            "capacitance_uf": 0.01,
        },
        power_transfer={"from_pin": "VIN", "to_pin": "PH"},
        port_pins={
            "input": "VIN",
            "ground": "GND",
            "switch": "PH",
            "feedback": "VSENSE",
        },
    ),
    ReviewedPart(
        identity="stm32l072czu6",
        family="stm32l0",
        package="UFQFPN-48, 7 x 7 mm; not LQFP-48",
        bundle=None,
        symbol=None,
        footprint=None,
        manufacturer_sources=("https://www.st.com/resource/en/datasheet/stm32l072cz.pdf",),
    ),
    # --- LoRa node reference hardware (reviewed 2026-09-16) -------------------
    # The original lora-node brief names an unqualified "SX1276 module", an
    # "STM32L0", an "SMA antenna connector" and a "screw-terminal sensor input".
    # These records make each one exact hardware instead of prose. Semtech's own
    # SX1276RF1JAS/RF1IAS carrier modules are legacy and not recommended for new
    # designs, so the reviewed module is a currently-manufactured SX1276 design.
    ReviewedPart(
        identity="dl-rfm95-868m",
        family="sx1276-module",
        package="DreamLNK 16 x 16 x 1.8 mm SMD-16 LoRa module built on the Semtech SX1276",
        bundle="dl-rfm95-868m",
        symbol="dl-rfm95-868m:DL-RFM95-868M",
        footprint="dl-rfm95-868m:COMM-SMD_RFM95W",
        physical_features=frozenset({"sx1276-module", "lora-module", "spi-radio-module"}),
        contacts=tuple(str(number) for number in range(1, 17)),
        manufacturer_sources=(
            "https://www.dreamlnk.com/en/DL-RFM95.html",
            "https://www.lcsc.com/datasheet/C2844472.pdf",
        ),
        lcsc="C2844472",
        operating_limits={
            "supply_min_v": 1.8,
            "supply_max_v": 3.7,
            "supply_typical_v": 3.3,
            "frequency_min_mhz": 820,
            "frequency_max_mhz": 1020,
            "band_mhz": 868,
            "tx_power_max_dbm": 19.5,
        },
        port_pins={
            "ground": "1",
            "miso": "2",
            "mosi": "3",
            "sck": "4",
            "nss": "5",
            "reset": "6",
            "antenna": "9",
            "vdd": "13",
            "dio0": "14",
        },
    ),
    ReviewedPart(
        identity="stm32l031k6t6",
        family="stm32l0",
        package="STMicroelectronics LQFP-32, 7 x 7 mm, 0.80 mm pitch",
        bundle="kicad-standard",
        symbol="MCU_ST_STM32L0:STM32L031K6Tx",
        footprint="Package_QFP:LQFP-32_7x7mm_P0.8mm",
        physical_features=frozenset({"microcontroller", "stm32-mcu"}),
        contacts=tuple(str(number) for number in range(1, 33)),
        manufacturer_sources=(
            "https://www.st.com/resource/en/datasheet/stm32l031k4.pdf",
            "https://www.st.com/en/microcontrollers-microprocessors/stm32l031k6.html",
        ),
        lcsc="C94085",
        operating_limits={
            "supply_min_v": 1.65,
            "supply_max_v": 3.6,
            "max_clock_mhz": 32,
        },
        port_pins={
            "vdd": "1",
            "nrst": "4",
            "vdda": "5",
            "vss": "16",
            "swdio": "23",
            "swclk": "24",
            "boot0": "31",
        },
    ),
    ReviewedPart(
        identity="132289",
        family="sma-connector",
        package="Amphenol RF 132289 50-ohm SMA end-launch jack for a 1.57 mm board edge",
        bundle="kicad-standard",
        symbol="Connector:Conn_Coaxial",
        footprint="Connector_Coaxial:SMA_Amphenol_132289_EdgeMount",
        physical_features=frozenset({"sma-connector", "coaxial-connector", "rf-connector"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://www.amphenolrf.com/library/download/link/link_id/592024/",
            "https://www.lcsc.com/datasheet/C3172723.pdf",
        ),
        lcsc="C3172723",
        operating_limits={"impedance_ohm": 50, "frequency_max_ghz": 18},
        port_pins={"center": "1", "shell": "2"},
    ),
    ReviewedPart(
        identity="wj126v-5.0-04p-14-00a",
        family="screw-terminal",
        package="KANGNEX 1x04, 5.00 mm-pitch, through-hole screw terminal",
        bundle="screw-terminal-5mm-4p",
        symbol="screw-terminal-5mm-4p:WJ126V-5.0-4P",
        footprint="screw-terminal-5mm-4p:CONN-TH_4P-P5.00_WJ126V-5.0-4P-1",
        physical_features=frozenset({"screw-terminal", "terminal-block", "power-connector"}),
        contacts=("1", "2", "3", "4"),
        manufacturer_sources=(
            "https://www.china-wj.com/cms/en/prod_pdf/id/18.html",
            "https://www.lcsc.com/datasheet/C2931152.pdf",
        ),
        lcsc="C2931152",
        operating_limits={"pitch_mm": 5.0, "positions": 4},
    ),
    ReviewedPart(
        identity="grm188r71c104ka01d",
        family="capacitor-0603",
        package="Murata 0603 (1608 metric) X7R MLCC",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_SMD:C_0603_1608Metric",
        physical_features=frozenset({"capacitor-0603"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://www.murata.com/en-global/products/productdetail?partno=GRM188R71C104KA01D",
        ),
        lcsc="C45000",
        operating_limits={"capacitance_nf": 100.0, "voltage_v": 16.0, "dielectric": "X7R"},
    ),
    ReviewedPart(
        identity="grm188r61a106ke69d",
        family="capacitor-0603",
        package="Murata 0603 (1608 metric) X5R MLCC",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_SMD:C_0603_1608Metric",
        physical_features=frozenset({"capacitor-0603"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://www.murata.com/en-global/products/productdetail?partno=GRM188R61A106KE69D",
        ),
        lcsc="C77044",
        operating_limits={"capacitance_uf": 10.0, "voltage_v": 10.0, "dielectric": "X5R"},
    ),
    ReviewedPart(
        identity="erj-3ekf1002v",
        family="resistor-0603",
        package="Panasonic 0603 (1608 metric) thick-film resistor",
        bundle="kicad-standard",
        symbol="Device:R",
        footprint="Resistor_SMD:R_0603_1608Metric",
        physical_features=frozenset({"resistor-0603"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://industrial.panasonic.com/cdbs/www-data/pdf/RDM0000/AOA0000C304.pdf",
        ),
        # No stock LCSC code is reviewed for this exact order code; the
        # Panasonic document above is the only reviewed source.
        operating_limits={"resistance_ohm": 10000.0, "tolerance_fraction": 0.01},
    ),
    # --- Reviewed interface, module, relay, and regulator parts (2026-09-16) --
    # Each record below names an exact order code, the exact library pair a
    # design must emit verbatim, and the manufacturer document it was reviewed
    # against.  Bundle-backed records take their MPN, symbol, and footprint
    # names from that bundle's own manifest ("<bundle>:<manifest name>");
    # kicad-standard records use the stock KiCad library ids unchanged, exactly
    # as the 132289 and stm32l031k6t6 entries do.  Nothing here is a
    # substitution claim: a record is usable only with its own pair.
    ReviewedPart(
        identity="max31855kasa+",
        family="max31855",
        package="Analog Devices MAX31855KASA+ SOIC-8, 3.9 x 4.9 mm, 1.27 mm pitch",
        bundle="kicad-standard",
        symbol="Sensor_Temperature:MAX31855KASA",
        footprint="Package_SO:SOIC-8_3.9x4.9mm_P1.27mm",
        physical_features=frozenset({"thermocouple-converter", "spi-sensor"}),
        contacts=tuple(str(number) for number in range(1, 9)),
        manufacturer_sources=(
            "https://www.analog.com/media/en/technical-documentation/data-sheets/MAX31855.pdf",
        ),
        operating_limits={"supply_min_v": 3.0, "supply_max_v": 3.6},
        port_pins={
            "ground": "1",
            "t_minus": "2",
            "t_plus": "3",
            "vcc": "4",
            "sck": "5",
            "chip_select": "6",
            "so": "7",
            "no_connect": "8",
        },
    ),
    # MAX485ESA+ and MAX485ESA+T are the same 8-lead narrow SO device from the
    # ADI ordering table; the trailing +T is the tape-and-reel shipping carrier,
    # not a different package or grade (see the membership comment below).
    ReviewedPart(
        identity="max485esa+",
        family="max485",
        package="Analog Devices MAX485ESA+ SOIC-8, 8-lead narrow, 3.9 x 4.9 mm, 1.27 mm pitch",
        bundle="kicad-standard",
        symbol="Interface_UART:MAX485E",
        footprint="Package_SO:SOIC-8_3.9x4.9mm_P1.27mm",
        physical_features=frozenset({"rs485-transceiver"}),
        contacts=tuple(str(number) for number in range(1, 9)),
        manufacturer_sources=(
            "https://www.analog.com/media/en/technical-documentation/data-sheets/MAX1487-MAX491.pdf",
            "https://www.analog.com/en/products/max485.html",
        ),
        operating_limits={"supply_min_v": 4.75, "supply_max_v": 5.25},
        port_pins={
            "ro": "1",
            "re_n": "2",
            "de": "3",
            "di": "4",
            "ground": "5",
            "a": "6",
            "b": "7",
            "vcc": "8",
        },
    ),
    ReviewedPart(
        identity="max485esa+t",
        family="max485",
        package="Analog Devices MAX485ESA+T SOIC-8, 8-lead narrow, 3.9 x 4.9 mm, 1.27 mm pitch; +T is the tape-and-reel carrier for the MAX485ESA+ device",
        bundle="kicad-standard",
        symbol="Interface_UART:MAX485E",
        footprint="Package_SO:SOIC-8_3.9x4.9mm_P1.27mm",
        physical_features=frozenset({"rs485-transceiver"}),
        contacts=tuple(str(number) for number in range(1, 9)),
        manufacturer_sources=(
            "https://www.analog.com/media/en/technical-documentation/data-sheets/MAX1487-MAX491.pdf",
            "https://www.analog.com/en/products/max485.html",
        ),
        lcsc="C19738",
        operating_limits={"supply_min_v": 4.75, "supply_max_v": 5.25},
        port_pins={
            "ro": "1",
            "re_n": "2",
            "de": "3",
            "di": "4",
            "ground": "5",
            "a": "6",
            "b": "7",
            "vcc": "8",
        },
    ),
    ReviewedPart(
        identity="abm8-272-t3",
        family="crystal-3225",
        package="Abracon ABM8-272-T3 12 MHz, 10 pF load, 3.2 x 2.5 mm four-pad crystal",
        bundle="kicad-standard",
        symbol="Device:Crystal_GND24",
        footprint="Crystal:Crystal_SMD_3225-4Pin_3.2x2.5mm",
        physical_features=frozenset({"crystal", "crystal-3225"}),
        contacts=("1", "2", "3", "4"),
        manufacturer_sources=("https://abracon.com/datasheets/ABM8-272-T3.pdf",),
        lcsc="C20625731",
        operating_limits={"frequency_hz": 12_000_000, "load_capacitance_pf": 10},
    ),
    ReviewedPart(
        identity="x32258msb4si",
        family="crystal-3225",
        package="YXC X32258MSB4SI 8 MHz, 3.2 x 2.5 mm four-pad crystal",
        bundle="crystal-8mhz-3225",
        symbol="crystal-8mhz-3225:X32258MSB4SI",
        footprint="crystal-8mhz-3225:CRYSTAL-SMD_4P-L3.2-W2.5-BL",
        physical_features=frozenset({"crystal", "crystal-3225"}),
        contacts=("1", "2", "3", "4"),
        manufacturer_sources=("https://www.lcsc.com/datasheet/C2682774.pdf",),
        lcsc="C2682774",
        operating_limits={"frequency_hz": 8_000_000},
    ),
    ReviewedPart(
        identity="w25q16jvss",
        family="spi-flash",
        package="Winbond W25Q16JV, 16 Mbit, SS 208-mil SOIC-8, 5.3 x 5.3 mm",
        bundle="kicad-standard",
        symbol="Memory_Flash:W25Q16JVSS",
        footprint="Package_SO:SOIC-8_5.3x5.3mm_P1.27mm",
        physical_features=frozenset({"flash-memory"}),
        contacts=tuple(str(number) for number in range(1, 9)),
        manufacturer_sources=(
            "https://www.winbond.com/hq/support/documentation/levelOne.jsp?__locale=en&DocNo=DA00-W25Q16JV.1",
        ),
    ),
    ReviewedPart(
        identity="w25q16rvcsjq",
        family="spi-flash",
        package="Winbond W25Q16RV-Q, 16 Mbit, CS 208-mil SOIC-8, 5.3 x 5.3 mm",
        bundle="kicad-standard",
        symbol="Memory_Flash:W25Q16JVSS",
        footprint="Package_SO:SOIC-8_5.3x5.3mm_P1.27mm",
        physical_features=frozenset({"flash-memory"}),
        contacts=tuple(str(number) for number in range(1, 9)),
        manufacturer_sources=(
            "https://www.winbond.com/hq/product/code-storage-flash/qspi-nor/w25q-rv"
            "?__locale=en&partNo=W25Q16RVCSJQ",
        ),
    ),
    ReviewedPart(
        identity="w25q32jvssiq",
        family="spi-flash",
        package="Winbond W25Q32JVSSIQ, 32 Mbit, SS 208-mil SOIC-8, 5.3 x 5.3 mm",
        bundle="kicad-standard",
        symbol="Memory_Flash:W25Q16JVSS",
        footprint="Package_SO:SOIC-8_5.3x5.3mm_P1.27mm",
        physical_features=frozenset({"flash-memory"}),
        contacts=tuple(str(number) for number in range(1, 9)),
        manufacturer_sources=(
            "https://www.lcsc.com/datasheet/C179173.pdf",
        ),
        lcsc="C179173",
        operating_limits={"supply_min_v": 2.7, "supply_max_v": 3.6, "flash_mbit": 32},
        port_pins={"cs": "1", "io1": "2", "io2": "3", "gnd": "4",
                   "io0": "5", "clk": "6", "io3": "7", "vcc": "8"},
    ),
    *(
        ReviewedPart(
            identity=mpn.lower(),
            family=f"{kind}-{size}",
            package=f"{maker} {size} {description}",
            bundle="kicad-standard",
            symbol=f"Device:{symbol}",
            footprint=f"{library}_SMD:{symbol}_{land}Metric",
            physical_features=frozenset({f"{kind}-{size}"}),
            contacts=("1", "2"),
            manufacturer_sources=(f"https://www.lcsc.com/datasheet/{order}.pdf",),
            lcsc=order,
            operating_limits=limits,
        )
        for mpn, order, maker, size, description, limits in (
            ("RC0402FR-071KL", "C106235", "Yageo", "0402", "1 kΩ 1% resistor", {"resistance_ohm": 1000}),
            ("RC0402FR-0710KL", "C60490", "Yageo", "0402", "10 kΩ 1% resistor", {"resistance_ohm": 10000}),
            ("RT0402FRE0727RL", "C854236", "Yageo", "0402", "27 Ω 1% thin-film resistor", {"resistance_ohm": 27}),
            ("GRM155R71C104KA88D", "C71629", "Murata", "0402", "100 nF 16 V X7R MLCC", {"capacitance_f": 100e-9, "voltage_v": 16}),
            ("GRM1555C1H150FA01D", "C161530", "Murata", "0402", "15 pF 50 V C0G MLCC", {"capacitance_f": 15e-12, "voltage_v": 50}),
            ("GRM21BR71C106KE51L", "C408142", "Murata", "0805", "10 µF 16 V X7R MLCC", {"capacitance_f": 10e-6, "voltage_v": 16}),
        )
        for kind, symbol, library in (
            ("resistor", "R", "Resistor") if "resistor" in description else ("capacitor", "C", "Capacitor"),
        )
        for land in ("0402_1005" if size == "0402" else "0805_2012",)
    ),
    ReviewedPart(
        identity="rp2040",
        family="rp2040",
        package="Raspberry Pi RP2040 QFN-56, 7 x 7 mm, 0.40 mm pitch, 3.2 x 3.2 mm exposed pad",
        bundle="kicad-standard",
        symbol="MCU_RaspberryPi:RP2040",
        footprint="Package_DFN_QFN:QFN-56-1EP_7x7mm_P0.4mm_EP3.2x3.2mm",
        physical_features=frozenset({"microcontroller"}),
        contacts=tuple(str(number) for number in range(1, 58)),
        manufacturer_sources=("https://datasheets.raspberrypi.com/rp2040/rp2040-datasheet.pdf",),
        lcsc="C2040",
        operating_limits={
            # RP2040 datasheet §5.6, Table 634: 3.3 V is nominal, not the maximum.
            "io_supply_min_v": 1.62,
            "io_supply_max_v": 3.63,
            "maximum_cpu_mhz": 133,
            "output_high_min_v_at_3v3": 2.62,
            "output_low_max_v_at_3v3": 0.5,
        },
        port_pins={
            "uart_tx": "2",
            "uart_rx": "3",
            "adc0": "38",
            "adc1": "39",
            "adc2": "40",
            "adc3": "41",
            "xin": "20",
            "xout": "21",
            "swclk": "24",
            "swdio": "25",
            "run": "26",
            "vreg_vin": "44",
            "vreg_vout": "45",
            "usb_dm": "46",
            "usb_dp": "47",
            "qspi_sclk": "52",
            "qspi_ss": "56",
            "ground": "57",
        },
    ),
    ReviewedPart(
        identity="sn65hvd230",
        family="sn65hvd230",
        package="Texas Instruments SN65HVD230 SOIC-8, 3.9 x 4.9 mm, 1.27 mm pitch",
        bundle="kicad-standard",
        symbol="Interface_CAN_LIN:SN65HVD230",
        footprint="Package_SO:SOIC-8_3.9x4.9mm_P1.27mm",
        physical_features=frozenset({"can-transceiver"}),
        contacts=tuple(str(number) for number in range(1, 9)),
        manufacturer_sources=("https://www.ti.com/lit/ds/symlink/sn65hvd230.pdf",),
        lcsc="C12084",
        operating_limits={"supply_min_v": 3.0, "supply_max_v": 3.6, "data_rate_mbps": 1.0},
        port_pins={
            "txd": "1",
            "ground": "2",
            "vcc": "3",
            "rxd": "4",
            "vref": "5",
            "canl": "6",
            "canh": "7",
            "rs": "8",
        },
    ),
    # Espressif ESP32-S3-WROOM-1: N8R8 and N16R8 are the same 41-contact module
    # with the same pin map and the same 8 MB PSRAM, differing only in Quad-SPI
    # flash capacity (8 vs 16 MB).  They are separate reviewed identities (see
    # the membership comment below); neither stands in for the other silently.
    ReviewedPart(
        identity="esp32-s3-wroom-1-n8r8",
        family="esp32-s3",
        package="Espressif ESP32-S3-WROOM-1 41-contact SMD module, 18.0 x 25.5 x 3.1 mm, 3.0 to 3.6 V supply",
        bundle="esp32-s3-wroom-1",
        symbol="esp32-s3-wroom-1:ESP32-S3-WROOM-1",
        footprint="esp32-s3-wroom-1:WIRELM-SMD_ESP32-S3-WROOM-1",
        physical_features=frozenset(
            {"microcontroller", "wifi-module", "bluetooth-le-soc", "esp32-s3-module"}
        ),
        contacts=tuple(str(number) for number in range(1, 42)),
        manufacturer_sources=(
            "https://www.lcsc.com/datasheet/C2913201.pdf",
            "https://documentation.espressif.com/esp32-s3-wroom-1_wroom-1u_datasheet_en.pdf",
        ),
        lcsc="C2913201",
        operating_limits={
            "supply_min_v": 3.0,
            "supply_max_v": 3.6,
            # ESP32-S3-WROOM-1 datasheet v1.8, Table 6-3 (p. 27).
            "output_high_min_v_at_3v3": 2.64,
            "output_low_max_v_at_3v3": 0.495,
            "flash_mb": 8,
            "psram_mb": 8,
        },
        # Table 6-3's loaded-output rows are per I/O/T GPIO pad with
        # PAD_DRIVER = 3. It does not state a simultaneous-output or aggregate
        # GPIO-current guarantee; do not infer either from the absolute maxima.
        support_network={
            "gpio_output_test_conditions": {
                "supply_v": 3.3,
                "source_sink_current_a": {"source": 0.040, "sink": 0.028},
                "source": "https://documentation.espressif.com/esp32-s3-wroom-1_wroom-1u_datasheet_en.pdf",
                "table": "6-3; DC Characteristics (3.3 V, 25 °C), p. 27; PAD_DRIVER = 3",
            },
        },
        port_pins={
            "ground": "1",
            "vdd": "2",
            "enable": "3",
            "io0": "27",
            "io19": "13",
            "io20": "14",
            "rxd0": "36",
            "txd0": "37",
        },
    ),
    ReviewedPart(
        identity="esp32-s3-wroom-1-n16r8",
        family="esp32-s3",
        package="Espressif ESP32-S3-WROOM-1 41-contact SMD module, 18.0 x 25.5 x 3.1 mm, 3.0 to 3.6 V supply; 16 MB flash variant",
        bundle="esp32-s3-wroom-1-n16r8",
        symbol="esp32-s3-wroom-1-n16r8:ESP32-S3-WROOM-1",
        footprint="esp32-s3-wroom-1-n16r8:WIRELM-SMD_ESP32-S3-WROOM-1",
        physical_features=frozenset(
            {"microcontroller", "wifi-module", "bluetooth-le-soc", "esp32-s3-module"}
        ),
        contacts=tuple(str(number) for number in range(1, 42)),
        manufacturer_sources=(
            "https://www.lcsc.com/datasheet/C2913202.pdf",
            "https://documentation.espressif.com/esp32-s3-wroom-1_wroom-1u_datasheet_en.pdf",
        ),
        lcsc="C2913202",
        operating_limits={
            "supply_min_v": 3.0,
            "supply_max_v": 3.6,
            # ESP32-S3-WROOM-1 datasheet v1.8, Table 6-3 (p. 27).
            "output_high_min_v_at_3v3": 2.64,
            "output_low_max_v_at_3v3": 0.495,
            "flash_mb": 16,
            "psram_mb": 8,
        },
        # Table 6-3's loaded-output rows are per I/O/T GPIO pad with
        # PAD_DRIVER = 3. It does not state a simultaneous-output or aggregate
        # GPIO-current guarantee; do not infer either from the absolute maxima.
        support_network={
            "gpio_output_test_conditions": {
                "supply_v": 3.3,
                "source_sink_current_a": {"source": 0.040, "sink": 0.028},
                "source": "https://documentation.espressif.com/esp32-s3-wroom-1_wroom-1u_datasheet_en.pdf",
                "table": "6-3; DC Characteristics (3.3 V, 25 °C), p. 27; PAD_DRIVER = 3",
            },
        },
        port_pins={
            "ground": "1",
            "vdd": "2",
            "enable": "3",
            "io0": "27",
            "io19": "13",
            "io20": "14",
            "rxd0": "36",
            "txd0": "37",
        },
    ),
    ReviewedPart(
        identity="esp32-c3-mini-1-n4",
        family="esp32-c3",
        package="Espressif ESP32-C3-MINI-1 53-contact SMD module, 13.2 x 16.6 x 2.4 mm, 3.0 to 3.6 V supply, 4 MB flash",
        bundle="esp32-c3-mini-1-n4",
        symbol="esp32-c3-mini-1-n4:ESP32-C3-MINI-1-N4",
        footprint="esp32-c3-mini-1-n4:WIFIM-SMD_ESP32-C3-MINI-1",
        physical_features=frozenset({"microcontroller", "wifi-module", "bluetooth-le-soc", "esp32-c3-module"}),
        contacts=tuple(str(number) for number in range(1, 54)),
        manufacturer_sources=(
            "https://www.espressif.com/sites/default/files/documentation/esp32-c3-mini-1_datasheet_en.pdf",
            "https://documentation.espressif.com/esp32-c3-mini-1_datasheet_en.pdf",
        ),
        lcsc="C2838502",
        operating_limits={
            "supply_min_v": 3.0,
            "supply_max_v": 3.6,
            # ESP32-C3-MINI-1 datasheet v2.2, Table 6-3 (p. 21).
            "output_high_min_v_at_3v3": 2.64,
            "output_low_max_v_at_3v3": 0.495,
            "flash_mb": 4,
        },
        # Table 6-3's loaded-output rows are per I/O/T GPIO pad with
        # PAD_DRIVER = 3. It does not state a simultaneous-output or aggregate
        # GPIO-current guarantee; do not infer either from the absolute maxima.
        support_network={
            "gpio_output_test_conditions": {
                "supply_v": 3.3,
                "source_sink_current_a": {"source": 0.040, "sink": 0.028},
                "source": "https://documentation.espressif.com/esp32-c3-mini-1_datasheet_en.pdf",
                "table": "6-3; DC Characteristics (3.3 V, 25 °C), p. 21; PAD_DRIVER = 3",
            },
        },
        port_pins={
            "ground": "1",
            "vdd": "3",
            "enable": "8",
            "io0": "12",
            "io1": "13",
            "io18": "26",
            "io19": "27",
            "rxd0": "30",
            "txd0": "31",
        },
    ),
    ReviewedPart(
        identity="esp32-c3-mini-1-h4x",
        family="esp32-c3",
        package="Espressif ESP32-C3-MINI-1-H4X, 53-contact module, 4 MB flash, onboard PCB antenna",
        bundle="esp32-c3-mini-1-h4x",
        symbol="esp32-c3-mini-1-h4x:ESP32-C3-MINI-1-H4X",
        footprint="esp32-c3-mini-1-h4x:WIFIM-SMD_ESP32-C3-MINI-1",
        physical_features=frozenset({"microcontroller", "wifi-module", "bluetooth-le-soc", "esp32-c3-module"}),
        contacts=tuple(str(number) for number in range(1, 54)),
        manufacturer_sources=("https://documentation.espressif.com/esp32-c3_mini_1_datasheet_en.pdf",),
        lcsc="C41349510",
        operating_limits={"supply_min_v": 3.0, "supply_max_v": 3.6, "flash_mb": 4,
                          "output_high_min_v_at_3v3": 2.64, "output_low_max_v_at_3v3": 0.495},
        support_network={
            "gpio_output_test_conditions": {
                "supply_v": 3.3,
                "source_sink_current_a": {"source": 0.040, "sink": 0.028},
                "source": "https://documentation.espressif.com/esp32-c3_mini_1_datasheet_en.pdf",
                "table": "v2.2 table 6-3, individual I/O at 25 C; not aggregate current",
            },
        },
        port_pins={"ground": "1", "vdd": "3", "enable": "8", "io0": "12",
                   "io1": "13", "io18": "26", "io19": "27", "rxd0": "30", "txd0": "31"},
    ),
    ReviewedPart(
        identity="mcp23017t-e/ss",
        family="mcp23017",
        package="Microchip MCP23017T-E/SS SSOP-28, 10.2 x 5.3 mm, 0.65 mm pitch",
        bundle="mcp23017t-e-ss",
        symbol="mcp23017t-e-ss:MCP23017T-E_SS",
        footprint="mcp23017t-e-ss:SSOP-28_L10.2-W5.3-P0.65-LS7.8-BL",
        physical_features=frozenset({"io-expander", "i2c-gpio-expander"}),
        contacts=tuple(str(number) for number in range(1, 29)),
        manufacturer_sources=(
            "https://ww1.microchip.com/downloads/en/DeviceDoc/21952a.pdf",
            "https://www.lcsc.com/datasheet/C558584.pdf",
        ),
        lcsc="C558584",
        operating_limits={"supply_min_v": 1.8, "supply_max_v": 5.5, "gpio_count": 16},
        port_pins={
            "gpio_b0": "1",
            "gpio_b7": "8",
            "vdd": "9",
            "vss": "10",
            "scl": "12",
            "sda": "13",
            "a0": "15",
            "a1": "16",
            "a2": "17",
            "reset": "18",
            "gpio_a0": "21",
            "gpio_a7": "28",
        },
    ),
    ReviewedPart(
        identity="pca9685pw,118",
        family="pca9685",
        package="NXP PCA9685PW,118 TSSOP-28, 9.7 x 4.4 mm, 0.65 mm pitch",
        bundle="pca9685",
        symbol="pca9685:PCA9685PW118",
        footprint="pca9685:TSSOP-28_L9.7-W4.4-P0.65-LS6.4-TL",
        physical_features=frozenset({"pwm-driver", "i2c-pwm-driver"}),
        contacts=tuple(str(number) for number in range(1, 29)),
        manufacturer_sources=(
            "https://www.nxp.com/docs/en/data-sheet/PCA9685.pdf",
            "https://www.lcsc.com/datasheet/C2678753.pdf",
        ),
        lcsc="C2678753",
        operating_limits={
            "supply_min_v": 2.3,
            "supply_max_v": 5.5,
            "pwm_channels": 16,
            "pwm_resolution_bits": 12,
        },
        port_pins={
            "a0": "1",
            "a5": "24",
            "output_enable": "23",
            "scl": "26",
            "sda": "27",
            "vdd": "28",
            "vss": "14",
        },
    ),
    ReviewedPart(
        identity="ads1115idgsr",
        family="ads1115",
        package="Texas Instruments ADS1115IDGSR VSSOP-10 (MSOP-10 footprint), 3.0 x 3.0 mm, 0.50 mm pitch",
        bundle="ads1115",
        symbol="ads1115:ADS1115IDGSR",
        footprint="ads1115:MSOP-10_L3.0-W3.0-P0.50-LS5.0-BL",
        physical_features=frozenset({"adc", "i2c-adc"}),
        contacts=tuple(str(number) for number in range(1, 11)),
        manufacturer_sources=(
            "https://www.ti.com/lit/ds/symlink/ads1115.pdf",
            "https://lcsc.com/product-detail/Analog-To-Digital-Converters-ADCs_TI_ADS1115IDGSR_ADS1115IDGSR_C37593.html",
        ),
        lcsc="C37593",
        operating_limits={
            "supply_min_v": 2.0,
            "supply_max_v": 5.5,
            "resolution_bits": 16,
            "single_ended_channels": 4,
        },
        port_pins={
            "addr": "1",
            "alert": "2",
            "ground": "3",
            "ain0": "4",
            "ain1": "5",
            "ain2": "6",
            "ain3": "7",
            "vdd": "8",
            "sda": "9",
            "scl": "10",
        },
        support_network={
            # The ADDR pin straps the converter to one of four I2C addresses
            # (0x48–0x4B): pulled to GND, VDD, SDA or SCL. Two converters on one
            # bus that share a strap answer at the same address, and the family
            # has no fifth strap, so one bus reaches at most four of them. That
            # is the datasheet's address table and the manifest's own
            # "I2C addr set by ADDR strap (0x48-0x4B)" note.
            "address_strap": {
                "pin": "ADDR",
                "straps": ("gnd", "vdd", "sda", "scl"),
            },
            # AIN0..AIN3 are the single-ended inputs. The PGA chooses a
            # full-scale conversion range; it does not extend or protect the
            # pin, whose absolute maximum is GND-0.3 V .. VDD+0.3 V against the
            # device's own supply (datasheet absolute maximum ratings).
            "analog_input": {
                "pins": ("AIN0", "AIN1", "AIN2", "AIN3"),
                "reference_pin": "VDD",
                "ground_pin": "GND",
                # Recommended operating domain is GND..VDD; unlike the
                # absolute-maximum margins below, it is suitable for design.
                "recommended_min_above_ground_v": 0.0,
                "recommended_max_above_reference_v": 0.0,
                # A reviewed TEMT6000 acquisition uses single-ended AIN0
                # with the ±4.096 V FSR. Wait at least 50 µs after stable
                # supply before I2C; FSR does not enlarge the pin domain.
                # This makes no precision, settling-rate, calibration, or
                # independent-power guarantee.
                "above_reference_margin_v": 0.3,
                "below_ground_margin_v": 0.3,
            },
        },
    ),
    ReviewedPart(
        identity="drv8833pwpr",
        family="drv8833",
        package="Texas Instruments DRV8833PWPR TSSOP-16 with exposed pad, 5.0 x 4.4 mm, 0.65 mm pitch",
        bundle="drv8833",
        symbol="drv8833:DRV8833PWP",
        footprint="drv8833:TSSOP-16_L5.0-W4.4-P0.65-LS6.4-BL-EP",
        physical_features=frozenset({"motor-driver", "dual-h-bridge"}),
        contacts=tuple(str(number) for number in range(1, 18)),
        manufacturer_sources=(
            "https://www.ti.com/lit/ds/symlink/drv8833.pdf",
            "https://lcsc.com/product-detail/Motor-Drivers_TI_DRV8833PWP_DRV8833PWP_C50506.html",
        ),
        lcsc="C50506",
        operating_limits={
            "motor_supply_min_v": 2.7,
            "motor_supply_max_v": 10.8,
            "continuous_current_per_channel_a": 1.5,
            "peak_current_per_channel_a": 2.0,
        },
        port_pins={
            "sleep_n": "1",
            "aout1": "2",
            "aisense": "3",
            "aout2": "4",
            "bout2": "5",
            "bisense": "6",
            "bout1": "7",
            "fault_n": "8",
            "bin1": "9",
            "bin2": "10",
            "vcp": "11",
            "vm": "12",
            "ground": "13",
            "vint": "14",
            "ain2": "15",
            "ain1": "16",
            "exposed_pad": "17",
        },
    ),
    ReviewedPart(
        identity="srd-05vdc-sl-c",
        family="relay",
        package="Songle SRD-05VDC-SL-C sealed through-hole power relay, 19.0 x 15.2 x 15.5 mm",
        bundle="srd-05vdc-sl-c",
        symbol="srd-05vdc-sl-c:SRD-05VDC-SL-C",
        footprint="srd-05vdc-sl-c:RELAY-TH_SRD-XXVDC-XL-C",
        physical_features=frozenset({"relay", "through-hole-relay"}),
        contacts=("1", "2", "3", "4", "5"),
        manufacturer_sources=(
            "https://lcsc.com/product-detail/Relays_SRD-05VDC-SL-C_C35449.html",
            "https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8588886957702832128",
        ),
        lcsc="C35449",
        operating_limits={
            "coil_voltage_v": 5.0,
            "contact_current_a": 10.0,
            "contact_voltage_vac": 250.0,
            "contact_voltage_vdc": 30.0,
            "contact_form": "SPDT",
        },
        # C-form bottom view, matched to this bundle's numbered pads and symbol.
        # The coil is non-polarized; A/B identify contacts, not required polarity.
        port_pins={
            "coil_a": "1",
            "coil_b": "4",
            "common": "5",
            "normally_closed": "3",
            "normally_open": "2",
        },
    ),
    ReviewedPart(
        identity="srd-24vdc-sl-c",
        family="relay",
        package="Songle SRD-24VDC-SL-C sealed SPDT through-hole relay",
        bundle="srd-24vdc-sl-c",
        symbol="srd-24vdc-sl-c:SRD-24VDC-SL-C",
        footprint="srd-24vdc-sl-c:RELAY-TH_SRD-XXVDC-XL-C",
        physical_features=frozenset({"relay", "through-hole-relay"}),
        contacts=("1", "2", "3", "4", "5"),
        manufacturer_sources=("https://datasheet.lcsc.com/datasheet/pdf/9ddfe54b7529126320ff1ddcabf6bab7.pdf?productCode=C15840",),
        lcsc="C15840",
        operating_limits={"coil_voltage_v": 24.0, "coil_resistance_ohm": 1600.0,
                          "coil_resistance_tolerance": 0.10, "initial_operate_voltage_max_v_at_20c": 18.0,
                          "contact_form": "SPDT"},
        port_pins={"coil_a": "1", "coil_b": "4", "common": "5",
                   "normally_open": "2", "normally_closed": "3"},
    ),
    ReviewedPart(
        identity="uln2003adr",
        family="uln2003",
        package="Texas Instruments ULN2003ADR SOIC-16, 9.9 x 3.9 mm, 1.27 mm pitch",
        bundle="uln2003adr",
        symbol="uln2003adr:ULN2003ADR",
        footprint="uln2003adr:SOIC-16_L9.9-W3.9-P1.27-LS6.0-BL",
        physical_features=frozenset({"darlington-array"}),
        contacts=tuple(str(number) for number in range(1, 17)),
        manufacturer_sources=(
            "https://www.ti.com/lit/ds/symlink/uln2003a.pdf",
            "https://lcsc.com/product-detail/High-CurrentDrivers_TI_ULN2003ADR_ULN2003ADR_C7512.html",
        ),
        lcsc="C7512",
        operating_limits={
            "output_voltage_max_v": 50.0,
            "continuous_output_current_a": 0.5,
            "channels": 7,
        },
        port_pins={
            "in1": "1",
            "in7": "7",
            "ground": "8",
            "com": "9",
            "out7": "10",
            "out1": "16",
        },
    ),
    ReviewedPart(
        identity="tb6612fng",
        family="tb6612fng",
        package="Toshiba TB6612FNG SSOP24-P-300-0.65A dual DC motor driver",
        bundle="tb6612fng",
        symbol="tb6612fng:TB6612FNG",
        footprint="tb6612fng:SSOP24-P-300-0.65A",
        physical_features=frozenset({"dual-h-bridge", "motor-driver"}),
        contacts=tuple(str(number) for number in range(1, 25)),
        manufacturer_sources=(
            "https://toshiba.semicon-storage.com/info/TB6612FNG_datasheet_en_20141001.pdf?did=10660&prodName=TB6612FNG",
        ),
        lcsc="C88224",
        operating_limits={
            "logic_voltage_min_v": 2.7,
            "logic_voltage_max_v": 5.5,
            "motor_voltage_min_v": 2.5,
            "motor_voltage_max_v": 13.5,
            "channels": 2,
        },
        port_pins={
            "ao1": "1", "ao2": "5", "bo2": "7", "bo1": "11",
            "pgnd1": "3", "pgnd2": "9", "vm1": "24", "vm2": "13",
            "vcc": "20", "gnd": "18", "stby": "19",
            "ain1": "21", "ain2": "22", "pwma": "23",
            "bin1": "17", "bin2": "16", "pwmb": "15",
        },
    ),
    ReviewedPart(
        identity="smbj5.0a-13-f",
        family="tvs-diode",
        package="Diodes Inc. SMBJ5.0A-13-F SMB, unidirectional 5 V TVS diode",
        bundle="diodes-smbj5-0a",
        symbol="diodes-smbj5-0a:SMBJ5.0A-13-F",
        footprint="diodes-smbj5-0a:SMB_L4.6-W3.6-LS5.3-RD",
        physical_features=frozenset({"tvs-diode", "transient-clamp"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://www.diodes.com/assets/Datasheets/ds19002.pdf",),
        lcsc="C110528",
        operating_limits={
            "standoff_voltage_v": 5.0,
            "breakdown_voltage_min_v": 6.4,
            "breakdown_voltage_max_v": 7.23,
            "clamp_voltage_max_v": 9.2,
            "peak_pulse_power_w": 600.0,
        },
        port_pins={"anode": "2", "cathode": "1"},
    ),
    ReviewedPart(
        identity="smbj26a",
        family="tvs-diode",
        package="TWGMC SMBJ26A, SMB unidirectional TVS",
        bundle="twgmc-smbj26a",
        symbol="twgmc-smbj26a:SMBJ26A_C726831",
        footprint="twgmc-smbj26a:SMB_L4.4-W3.6-LS5.3-RD",
        physical_features=frozenset({"tvs-diode", "transient-clamp"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://datasheet.lcsc.com/datasheet/pdf/a5de6b41e5c0fc8fd537b2d1bace2e83.pdf?productCode=C726831",),
        lcsc="C726831",
        operating_limits={"standoff_voltage_v": 26.0, "clamp_voltage_max_v": 42.1,
                          "peak_pulse_current_a": 14.3, "peak_pulse_power_w": 600.0},
        port_pins={"anode": "2", "cathode": "1"},
    ),
    ReviewedPart(
        identity="a4988-carrier-socket",
        family="a4988-driver-socket",
        package="Pololu 1182-compatible A4988 carrier mating socket, 2x8 2.54 mm rows, 12.70 mm row separation, 15.2 x 20.3 mm carrier keepout",
        bundle="a4988-carrier-socket",
        symbol="a4988-carrier-socket:A4988_CARRIER_SOCKET",
        footprint="a4988-carrier-socket:A4988_CARRIER_SOCKET_POLolu_1182",
        physical_features=frozenset({"stepper-driver-socket", "carrier-socket"}),
        contacts=tuple(str(number) for number in range(1, 17)),
        manufacturer_sources=(
            "https://www.pololu.com/product-info-merged/1182",
            "https://www.pololu.com/file/0J1082/a4988-stepper-motor-driver-carrier-dimension-diagram.pdf",
        ),
        operating_limits={"carrier_width_mm": 15.2, "carrier_length_mm": 20.3, "row_pitch_mm": 12.70},
        port_pins={
            "enable": "1", "ms1": "2", "ms2": "3", "ms3": "4",
            "reset": "5", "sleep": "6", "step": "7", "dir": "8",
            "gnd_logic": "9", "vdd": "10", "coil_1b": "11", "coil_1a": "12",
            "coil_2a": "13", "coil_2b": "14", "gnd_motor": "15", "vmot": "16",
        },
    ),
    # Reviewed SMT 3.3 V regulators.  The keys below are the LDO's/converter's
    # own reviewed ratings; they deliberately do not use the "vin_max_v" /
    # "continuous_output_a" keys, which the evidence pass reads as the power
    # path's design envelope rather than one small regulator's absolute limit.
    ReviewedPart(
        identity="me6211c33m5g-n",
        family="linear-regulator",
        package="Microne ME6211C33M5G-N SOT-23-5, 3.0 x 1.7 mm, 0.95 mm pitch",
        bundle="me6211c33",
        symbol="me6211c33:ME6211C33M5G-N",
        footprint="me6211c33:SOT-23-5_L3.0-W1.7-P0.95-LS2.8-BL",
        physical_features=frozenset({"smt-3v3-regulator", "voltage-regulator", "ldo-regulator"}),
        contacts=("1", "2", "3", "4", "5"),
        manufacturer_sources=("https://www.lcsc.com/datasheet/C82942.pdf",),
        lcsc="C82942",
        operating_limits={
            "input_voltage_min_v": 2.5,
            "input_voltage_max_v": 6.0,
            "output_voltage_v": 3.3,
            "output_current_a": 0.5,
            # Microne V14 p. 5 absolute maximum for SOT23; the source
            # specifies no board/ambient conditions or thermal derating.
            "dissipated_power_limit_w": 0.3,
            # ME6211 V14, C33 electrical-characteristics test conditions.
            # These qualify nominal voltage, not the typical 500 mA headline.
            "regulated_input_min_v": 4.3,
            "input_bypass_min_f": 1e-6,
            "output_bypass_min_f": 1e-6,
        },
        port_pins={
            "input": "VIN",
            "ground": "VSS",
            "enable": "CE",
            "no_connect": "NC",
            "output": "VOUT",
        },
        # The reviewed source-to-load path §9.39 proves: this linear regulator conducts
        # VIN to VOUT. Its siblings (`ap2112k-3.3trg1`, `ams1117-5.0`) already carry this
        # fact; without it a 5 V to 3.3 V shield has no transfer witness at all and the
        # wiring stage refuses with "no reviewed source-to-load transfer", even though the
        # part is the reviewed one its recipe emits. Pin names come from the record's own
        # `port_pins` above (Microne ME6211 datasheet: VIN pin 1, VOUT pin 5, SOT-23-5).
        power_transfer={"from_pin": "VIN", "to_pin": "VOUT"},
    ),
    ReviewedPart(
        identity="ap2112k-3.3trg1",
        family="linear-regulator",
        package="Diodes Incorporated AP2112K-3.3TRG1 SOT-25, 2.9 x 1.6 mm, 0.95 mm pitch",
        bundle="ap2112k-3v3",
        symbol="ap2112k-3v3:AP2112K-3.3TRG1",
        footprint="ap2112k-3v3:SOT-25-5_L2.9-W1.6-P0.95-LS2.8-BL",
        physical_features=frozenset({"smt-3v3-regulator", "voltage-regulator", "ldo-regulator"}),
        contacts=("1", "2", "3", "4", "5"),
        manufacturer_sources=(
            "https://www.diodes.com/assets/Datasheets/AP2112.pdf",
            "https://lcsc.com/product-detail/Low-Dropout-Regulators-LDO_DIODES_AP2112K-3-3TRG1_AP2112K-3-3TRG1_C51118.html",
        ),
        lcsc="C51118",
        operating_limits={
            "input_voltage_min_v": 2.5,
            "input_voltage_max_v": 6.0,
            "output_voltage_v": 3.3,
            "output_current_a": 0.6,
            # AP2112 DS39724 Rev. 2-2, p8, 3.3 V electrical characteristics.
            "regulated_input_min_v": 4.3,
            "input_bypass_min_f": 1e-6,
            "output_bypass_min_f": 1e-6,
        },
        port_pins={
            "input": "VIN",
            "ground": "GND",
            "enable": "EN",
            "no_connect": "NC",
            "output": "VOUT",
        },
        # An LDO's source-to-load path is its own datasheet-documented VIN->VOUT
        # transfer; without it §9.39 has no reviewed path for a 5 V -> 3.3 V rail.
        power_transfer={"from_pin": "VIN", "to_pin": "VOUT"},
    ),
    ReviewedPart(
        identity="tlv62569dbvr",
        family="buck-regulator",
        package="Texas Instruments TLV62569DBVR SOT-23-5, 3.0 x 1.7 mm, 0.95 mm pitch",
        bundle="tlv62569",
        symbol="tlv62569:TLV62569DBVR",
        footprint="tlv62569:SOT-23-5_L3.0-W1.7-P0.95-LS2.8-BR",
        physical_features=frozenset({"smt-3v3-regulator", "voltage-regulator", "buck-regulator"}),
        contacts=("1", "2", "3", "4", "5"),
        manufacturer_sources=(
            "https://www.ti.com/lit/ds/symlink/tlv62569.pdf",
            "https://lcsc.com/product-detail/DC-DC-Converters_Texas-Instruments_TLV62569DBVR_Texas-Instruments-TI-TLV62569DBVR_C141836.html",
        ),
        lcsc="C141836",
        operating_limits={
            # §9.38 compares a typed VIN rail against the reviewed range via the
            # canonical vin_min_v/vin_max_v keys, so a power-transfer device must
            # declare them; the input_voltage_* spelling is kept for the
            # design-envelope pass.
            "vin_min_v": 2.5,
            "vin_max_v": 5.5,
            "input_voltage_min_v": 2.5,
            "input_voltage_max_v": 5.5,
            "output_current_a": 2.0,
            "output_voltage_v": 3.3,
        },
        power_transfer={"from_pin": "VIN", "to_pin": "SW"},
        port_pins={
            "enable": "EN",
            "ground": "GND",
            "switch": "SW",
            "input": "VIN",
            "feedback": "FB",
        },
    ),
    # The fixed-output synchronous bucks the corpus's higher-voltage briefs resolve to
    # (`ap63203-3v3@2` for 3V3, `ap63205-5v@3` for 5V).  Both are rows of the same Diodes
    # datasheet and the same TSOT-26 pin table (FB 1, EN 2, VIN 3, GND 4, SW 5, BST 6),
    # and both are catalog parts (C780769 / C2071056), so each order code carries its own
    # record -- neither is inferred from the other, and the 5 V part deliberately does NOT
    # carry the 3.3 V class.
    #
    # The §9.39 fact is the converter's own datasheet path: the high-side FET conducts VIN
    # to the switch node SW, and the recipe's own power inductor (a plain `L` part from
    # switch to output) carries it on to the regulated rail -- the generic inductor edge
    # `_reviewed_transfer_edges` already adds.  Without these records the group's MPN
    # resolves to no reviewed identity at all, so an 18 V -> 3V3 brief had no
    # source-to-load witness and the wiring stage refused with
    # "E_POWER_TRANSFER 'regulator': no reviewed source-to-load transfer from '+18V' to
    # '+3V3'" even though the part the recipe emitted is the reviewed one.
    #
    # The bootstrap specification is the part's mandatory external, straight from the
    # datasheet's typical application (BST to SW, 0.1 uF), and the bundle's own
    # `watch_out_for` note.  §9.37 then proves the recipe's own bootstrap capacitor.
    ReviewedPart(
        identity="ap63203wu-7",
        family="buck-converter",
        package=(
            "Diodes AP63203WU-7 fixed-3.3 V synchronous buck, TSOT-26, "
            "3.8-32 V input, 2 A"
        ),
        bundle="ap63203",
        symbol="ap63203:AP63203WU-7",
        footprint="ap63203:TSOT-26_L2.9-W1.6-P0.95-LS2.8-BL",
        physical_features=frozenset(
            {"buck-converter", "buck-regulator", "voltage-regulator", "smt-3v3-regulator"}
        ),
        function_keys=frozenset({"fixed-3v3-buck"}),
        contacts=("1", "2", "3", "4", "5", "6"),
        manufacturer_sources=(
            "https://www.diodes.com/assets/Datasheets/AP63200-AP63201-AP63203-AP63205.pdf",
            "https://lcsc.com/product-detail/DC-DC-Converters_DIODES_AP63203WU-7_AP63203WU-7_C780769.html",
        ),
        lcsc="C780769",
        operating_limits={
            "vin_min_v": 3.8,
            "vin_max_v": 32.0,
            "input_voltage_min_v": 3.8,
            "input_voltage_max_v": 32.0,
            "output_voltage_v": 3.3,
            "output_current_a": 2.0,
        },
        bootstrap={"positive_pin": "BST", "negative_pin": "SW", "capacitance_uf": 0.1},
        power_transfer={"from_pin": "VIN", "to_pin": "SW"},
        port_pins={
            "input": "VIN",
            "ground": "GND",
            "switch": "SW",
            "feedback": "FB",
            "enable": "EN",
            "bootstrap": "BST",
        },
    ),
    ReviewedPart(
        identity="ap63205wu-7",
        family="buck-converter",
        package=(
            "Diodes AP63205WU-7 fixed-5 V synchronous buck, TSOT-26, "
            "3.8-32 V input, 2 A"
        ),
        bundle="ap63205",
        symbol="ap63205:AP63205WU-7",
        footprint="ap63205:TSOT-23-6_L2.9-W1.6-P0.95-LS2.8-BL",
        physical_features=frozenset({"buck-converter", "buck-regulator", "voltage-regulator"}),
        function_keys=frozenset({"fixed-5v-buck"}),
        contacts=("1", "2", "3", "4", "5", "6"),
        manufacturer_sources=(
            "https://www.diodes.com/assets/Datasheets/AP63200-AP63201-AP63203-AP63205.pdf",
            "https://lcsc.com/product-detail/DC-DC-Converters_DIODES_AP63205WU-7_AP63205WU-7_C2071056.html",
        ),
        lcsc="C2071056",
        operating_limits={
            "vin_min_v": 3.8,
            "vin_max_v": 32.0,
            "input_voltage_min_v": 3.8,
            "input_voltage_max_v": 32.0,
            "output_voltage_v": 5.0,
            "output_current_a": 2.0,
        },
        bootstrap={"positive_pin": "BST", "negative_pin": "SW", "capacitance_uf": 0.1},
        power_transfer={"from_pin": "VIN", "to_pin": "SW"},
        port_pins={
            "input": "VIN",
            "ground": "GND",
            "switch": "SW",
            "feedback": "FB",
            "enable": "EN",
            "bootstrap": "BST",
        },
    ),
    ReviewedPart(
        identity="u-a-24ss-w-2",
        family="usb-a-receptacle",
        package="Korean Hroparts U-A-24SS-W-2 USB 2.0 type-A receptacle, right-angle SMD, 1.5 A",
        bundle="usb-a-24ss-w-2",
        symbol="usb-a-24ss-w-2:U-A-24SS-W-2",
        footprint="usb-a-24ss-w-2:USB-A-SMD_U-A-24SS-W-2",
        physical_features=frozenset({"usb-a-receptacle", "usb-connector"}),
        contacts=("1", "2", "3", "4"),
        manufacturer_sources=(
            "https://lcsc.com/product-detail/USB-Connectors_Korean-Hroparts-Elec-U-A-24SS-W-2_C530629.html",
        ),
        lcsc="C530629",
        operating_limits={"voltage_v": 5.0, "current_a": 1.5, "usb_generation": "2.0"},
        port_pins={"vbus": "1", "d_minus": "2", "d_plus": "3", "ground": "4"},
        support_network={
            "shell_pads": ("5", "6"),
            "shell_pads_must_be_grounded": True,
        },
    ),
    # --- Reviewed recipe and package-identity completions (2026-09-16) -------
    # These close the "recipe emits an MPN nothing resolves" gap: every identity
    # below is either an order code a registered recipe already emits or a
    # documented order code from the reference evidence, and each is paired with
    # the exact symbol/footprint that recipe or reference row declares.
    ReviewedPart(
        identity="attiny1614-ssnr",
        family="attiny1614",
        package="Microchip ATtiny1614 SOIC-14 (SOIC150), 3.9 x 8.7 mm, 1.27 mm pitch",
        bundle="kicad-standard",
        symbol="MCU_Microchip_ATtiny:ATtiny1614-SS",
        footprint="Package_SO:SOIC-14_3.9x8.7mm_P1.27mm",
        physical_features=frozenset({"microcontroller", "updi-programmable", "attiny1614"}),
        contacts=tuple(str(number) for number in range(1, 15)),
        manufacturer_sources=(
            "https://ww1.microchip.com/downloads/en/DeviceDoc/ATtiny1614-16-17-DataSheet-DS40002204A.pdf",
            "https://ww1.microchip.com/downloads/aemDocuments/documents/MCU08/ProductDocuments/DataSheets/ATtiny1614-16-17-DataSheet-DS40002204.pdf",
        ),
        lcsc="C481364",
        port_pins={"vdd": "1", "gnd": "14", "updi": "10", "uart_tx": "7", "uart_rx": "6", "i2c_sda": "8", "i2c_scl": "9"},
        operating_limits={
            "supply_min_v": 1.8,
            "supply_max_v": 5.5,
            "temperature_min_c": -40,
            "temperature_max_c": 105,
            "maximum_cpu_mhz": 20,
        },
    ),
    ReviewedPart(
        identity="attiny412-ssn",
        family="attiny412",
        package="Microchip ATtiny412 SOIC-8 (SOIC150), 3.9 x 4.9 mm, 1.27 mm pitch",
        bundle="kicad-standard",
        symbol="MCU_Microchip_ATtiny:ATtiny412-SS",
        footprint="Package_SO:SOIC-8_3.9x4.9mm_P1.27mm",
        physical_features=frozenset({"microcontroller", "updi-programmable", "attiny412"}),
        contacts=tuple(str(number) for number in range(1, 9)),
        manufacturer_sources=(
            "https://ww1.microchip.com/downloads/aemDocuments/documents/MCU08/ProductDocuments/DataSheets/ATtiny212-214-412-414-416-DataSheet-DS40002287A.pdf",
        ),
        port_pins={"vdd": "1", "gnd": "8", "updi": "6", "i2c_sda": "4", "i2c_scl": "5"},
        operating_limits={
            "supply_min_v": 1.8,
            "supply_max_v": 5.5,
            "temperature_min_c": -40,
            "temperature_max_c": 105,
            "maximum_cpu_mhz": 20,
        },
    ),
    # Two of the six MCUs the Surprise-me brief generator names (`BRIEF_SLOTS["mcu"]`) had no
    # reviewed carrier, while the class they answer (`microcontroller`) is covered and therefore
    # requires one: a brief that drew either died at the BOM with "requires 1 real
    # microcontroller, found 0" whatever the unit emitted (live run KC-YMEWZV, seed 28 —
    # ATtiny1604 — where the unit offered the right ordering code three times and no resolvable
    # symbol/footprint pair, so no retry could ever satisfy the demand). Both records are the
    # standard KiCad symbol/footprint pair plus the ordering code the offline catalog resolves;
    # `tests/test_onboarding_examples.py` holds every generator MCU to this.
    ReviewedPart(
        identity="attiny1604-ssn",
        family="attiny1604",
        package="Microchip ATtiny1604 SOIC-14 (SOIC150), 3.9 x 8.7 mm, 1.27 mm pitch",
        bundle="kicad-standard",
        symbol="MCU_Microchip_ATtiny:ATtiny1604-SS",
        footprint="Package_SO:SOIC-14_3.9x8.7mm_P1.27mm",
        physical_features=frozenset({"microcontroller", "updi-programmable", "attiny1604"}),
        contacts=tuple(str(number) for number in range(1, 15)),
        manufacturer_sources=(
            "https://www.microchip.com/en-us/product/ATtiny1604",
            "https://lcsc.com/product-detail/C614830.html",
        ),
        lcsc="C614830",
        port_pins={"vdd": "1", "gnd": "14", "updi": "10", "uart_tx": "7", "uart_rx": "6", "i2c_sda": "8", "i2c_scl": "9"},
        operating_limits={
            "supply_min_v": 1.8,
            "supply_max_v": 5.5,
            "temperature_min_c": -40,
            "temperature_max_c": 105,
            "maximum_cpu_mhz": 20,
        },
    ),
    ReviewedPart(
        identity="stm32g030f6p6",
        family="stm32g0",
        package="STMicro STM32G030F6P6 TSSOP-20, 4.4 x 6.5 mm, 0.65 mm pitch",
        bundle="kicad-standard",
        symbol="MCU_ST_STM32G0:STM32G030F6Px",
        footprint="Package_SO:TSSOP-20_4.4x6.5mm_P0.65mm",
        physical_features=frozenset({"microcontroller", "swd-programmable", "stm32g0"}),
        contacts=tuple(str(number) for number in range(1, 21)),
        manufacturer_sources=(
            "https://www.st.com/en/microcontrollers-microprocessors/stm32g030f6.html",
            "https://www.st.com/resource/en/datasheet/stm32g030f6.pdf",
            "https://lcsc.com/product-detail/C724040.html",
        ),
        lcsc="C724040",
        operating_limits={
            "supply_min_v": 2.0,
            "supply_max_v": 3.6,
            "temperature_min_c": -40,
            "temperature_max_c": 85,
            "maximum_cpu_mhz": 64,
            "output_high_min_v_at_3v3": 2.9,
            "output_low_max_v_at_3v3": 0.4,
        },
        support_network={
            "gpio_output_test_conditions": {
                "supply_v": 3.3, "source_sink_current_a": 0.006,
                "source": "https://www.st.com/resource/en/datasheet/stm32g030k8.pdf",
                "table": "50; CMOS I/O",
            },
        },
        # DS12991 Rev. 4, Figure 5 and Tables 12–13: PA2/PA3 are
        # TSSOP20 contacts 9/10 and USART2 TX/RX on AF1.
        port_pins={"uart_tx": "9", "uart_rx": "10"},
    ),
    # DS12991 Figure 4/Table 12: this K6 is a distinct 32-contact package,
    # not a footprint substitution for the F6 TSSOP.
    ReviewedPart(
        identity="stm32g030k6t6",
        family="stm32g0",
        package="STMicroelectronics STM32G030K6T6 LQFP-32, 7 x 7 mm, 0.8 mm pitch",
        bundle="kicad-standard",
        symbol="MCU_ST_STM32G0:STM32G030K6Tx",
        footprint="Package_QFP:LQFP-32_7x7mm_P0.8mm",
        physical_features=frozenset({"microcontroller", "swd-programmable", "stm32g0"}),
        contacts=tuple(str(number) for number in range(1, 33)),
        manufacturer_sources=(
            "https://www.st.com/en/microcontrollers-microprocessors/stm32g030k6.html",
            "https://www.st.com/resource/en/datasheet/stm32g030k8.pdf",
            "https://datasheet.lcsc.com/datasheet/pdf/753f35401d4598e355b1dd55569495e1.pdf?productCode=C529331",
            "https://www.lcsc.com/product-detail/C529331.html",
        ),
        lcsc="C529331",
        operating_limits={
            "supply_min_v": 2.0, "supply_max_v": 3.6,
            "temperature_min_c": -40, "temperature_max_c": 85,
            "maximum_cpu_mhz": 64,
            "output_high_min_v_at_3v3": 2.9, "output_low_max_v_at_3v3": 0.4,
        },
        support_network={
            "gpio_output_test_conditions": {
                "supply_v": 3.3, "source_sink_current_a": 0.006,
                "source": "https://www.st.com/resource/en/datasheet/stm32g030k8.pdf",
                "table": "50; CMOS I/O",
            },
        },
        port_pins={"uart_tx": "9", "uart_rx": "10"},
    ),
    # Microchip DS21952A orders MCP23017-E/SO as the 28-lead SOIC (wide body).
    # That is a different package from the SSOP-28 MCP23017T-E/SS record above,
    # so neither is a member of the other's identity; each is selected only with
    # its own symbol/footprint pair.
    ReviewedPart(
        identity="mcp23017-e/so",
        family="mcp23017",
        package="Microchip MCP23017-E/SO SOIC-28W (wide body), 7.5 x 17.9 mm, 1.27 mm pitch",
        bundle="kicad-standard",
        symbol="Interface_Expansion:MCP23017_SO",
        footprint="Package_SO:SOIC-28W_7.5x17.9mm_P1.27mm",
        physical_features=frozenset({"io-expander", "i2c-gpio-expander"}),
        contacts=tuple(str(number) for number in range(1, 29)),
        manufacturer_sources=("https://ww1.microchip.com/downloads/en/DeviceDoc/21952a.pdf",),
        operating_limits={"supply_min_v": 1.8, "supply_max_v": 5.5, "gpio_count": 16},
        port_pins={
            "gpio_b0": "1",
            "gpio_b7": "8",
            "vdd": "9",
            "vss": "10",
            "scl": "12",
            "sda": "13",
            "a0": "15",
            "a1": "16",
            "a2": "17",
            "reset": "18",
            "gpio_a0": "21",
            "gpio_a7": "28",
        },
    ),
    # Amphenol's USB-C receptacle is documented under both the hyphen and the
    # '#2A' order-code spellings; the KiCad land pattern keeps the hyphen form.
    # Both records are the same part and the same pair, deliberately separate
    # identities so a design may assert either documented order code.
    ReviewedPart(
        identity="12401610e4#2a",
        lcsc="C5119948",
        operating_limits={"positions":24,"contact_pitch_mm":0.5},
        family="usb-c-receptacle",
        package="Amphenol 12401610E4#2A (also documented as 12401610E4-2A) USB-C receptacle; the KiCad footprint below uses the hyphen spelling",
        bundle="kicad-standard",
        symbol="Connector:USB_C_Receptacle",
        footprint="Connector_USB:USB_C_Receptacle_Amphenol_12401610E4-2A",
        physical_features=frozenset({"usb-c-receptacle"}),
        contacts=(
            "A1",
            "A2",
            "A3",
            "A4",
            "A5",
            "A6",
            "A7",
            "A8",
            "A9",
            "A10",
            "A11",
            "A12",
            "B1",
            "B2",
            "B3",
            "B4",
            "B5",
            "B6",
            "B7",
            "B8",
            "B9",
            "B10",
            "B11",
            "B12",
            "S1",
        ),
        manufacturer_sources=(
            "https://cdn.amphenol-cs.com/media/wysiwyg/files/drawing/c12401610_c.pdf",
        ),
    ),
    # Advanced Monolithic AMS1117-5.0: the isolated RS-485 node's field-side
    # 5 V regulator.  It is a 5 V part, so it MUST NOT carry the 3.3 V class.
    # The vendored easyeda bundle is the identity the parts loader resolves for
    # MPN AMS1117-5.0 (_curated_part_indexes indexes the vendored copy and the
    # user-wide fetch cache by MPN), so the reviewed record must name that same
    # symbol/footprint pair: physical_inventory_record only classifies a part
    # whose (mpn, symbol, footprint) all match the reviewed record exactly.
    ReviewedPart(
        identity="ams1117-5.0",
        family="linear-regulator",
        package="Advanced Monolithic Systems AMS1117-5.0 SOT-223, 3.5 x 6.5 mm, tab is pin 2",
        bundle="ams1117-5v0-fixed",
        symbol="ams1117-5v0-fixed:AMS1117-5.0",
        footprint="ams1117-5v0-fixed:SOT-223_L6.5-W3.5-P2.30-LS7.0-BR",
        physical_features=frozenset({"voltage-regulator", "linear-regulator", "ldo-regulator"}),
        contacts=("1", "2", "3"),
        manufacturer_sources=(
            "https://www.advanced-monolithic.com/pdf/ds1117.pdf",
            "https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8756672206577377280",
        ),
        lcsc="C6187",
        operating_limits={
            # AMS1117 datasheet (Advanced Monolithic Systems DS1117): absolute
            # maximum input voltage 15 V, and the drop-out voltage (VIN-VOUT) is
            # guaranteed maximum 1.3 V at IOUT = 0.8 A.  A 5.0 V output therefore
            # needs at least 5.0 + 1.3 = 6.3 V in for guaranteed regulation; the
            # device conducts from its VIN pin to its VOUT pin (three-terminal
            # pass element), which is the reviewed source-to-load transfer §9.39
            # needs from a linear regulator.
            "input_voltage_min_v": 6.3,
            "input_voltage_max_v": 15.0,
            "output_voltage_v": 5.0,
            "output_current_a": 1.0,
        },
        power_transfer={"from_pin": "3", "to_pin": "2"},
        port_pins={"ground": "1", "output": "2", "input": "3"},
    ),
    # Kyocera AVX TAJB686K010RNJ tantalum, EIA 3528-21 case B.  The installed
    # KiCad library has no AVX-B land pattern; CP_EIA-3528-21_Kemet-B is the
    # installed 3528-21 B land pattern and is what the reference row now uses.
    ReviewedPart(
        identity="tajb686k010rnj",
        family="tantalum-capacitor",
        package="Kyocera AVX TAJ series 68 uF 10 V tantalum, EIA 3528-21 case B, 3.5 x 2.8 mm",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_Tantalum_SMD:CP_EIA-3528-21_Kemet-B",
        physical_features=frozenset({"tantalum-capacitor", "output-bulk-capacitor"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8588880875023319040",
        ),
        lcsc="C111253",
        operating_limits={
            "capacitance_uf": 68.0,
            "voltage_v": 10.0,
            "tolerance_fraction": 0.1,
        },
    ),
    ReviewedPart(
        identity="rc1206fr-07680rl",
        family="resistor-1206",
        package="YAGEO RC series 1206 (3216 metric) thick-film resistor, 250 mW",
        bundle="kicad-standard",
        symbol="Device:R",
        footprint="Resistor_SMD:R_1206_3216Metric",
        physical_features=frozenset({"resistor-1206"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://www.lcsc.com/datasheet/C137240.pdf",),
        lcsc="C137240",
        operating_limits={
            "resistance_ohm": 680.0,
            "tolerance_fraction": 0.01,
            "power_w": 0.25,
        },
    ),
    ReviewedPart(
        identity="ltst-c190kgkt",
        family="led-0603",
        package="Lite-On LTST-C190KGKT 0603 (1608 metric) yellow-green indicator LED",
        bundle="kicad-standard",
        symbol="Device:LED",
        footprint="LED_SMD:LED_0603_1608Metric",
        physical_features=frozenset({"led-0603", "indicator-led"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8588884651616583680",
        ),
        lcsc="C125094",
        operating_limits={"forward_voltage_v": 2.0, "forward_current_ma": 20.0},
        port_pins={"cathode": "1", "anode": "2"},
    ),
    # KENTO's drawing numbers the marked cathode "2" and the anode "1".
    # KiCad Device:LED instead numbers the cathode "1"; its 0603 land marks
    # pad 1 on that same physical end. These are KiCad, not vendor, pin numbers.
    ReviewedPart(
        identity="kt-0603r",
        family="led-0603",
        package="Hubei KENTO 0603 (1608 metric) red indicator LED",
        bundle="kicad-standard",
        symbol="Device:LED",
        footprint="LED_SMD:LED_0603_1608Metric",
        physical_features=frozenset({"led-0603", "indicator-led"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8763907065070653440",
            "https://www.lcsc.com/product-detail/C2286.html",
        ),
        lcsc="C2286",
        operating_limits={
            "forward_current_max_ma": 25.0,
            "power_max_w": 0.04,
            "reverse_voltage_max_v": 5.0,
        },
        port_pins={"cathode": "1", "anode": "2"},
    ),
    # ALPS EC11E15244G1: through-hole incremental encoder with an integral push
    # switch.  KiCad 9 renamed the old Switch:SW_Encoder / Encoder_Alps pair to
    # Device:RotaryEncoder_Switch / Rotary_Encoder:RotaryEncoder_Alps_...; the
    # ids below are the installed ones.  Contacts are the five signal contacts
    # (A/B/C quadrature plus S1/S2 switch); pad MP is the frame/bushing tab.
    ReviewedPart(
        identity="ec11e15244g1",
        family="rotary-encoder",
        package="ALPSALPINE EC11E15244G1 vertical through-hole incremental rotary encoder with push switch, 20 mm body land pattern",
        bundle="ec11e15244g1",
        symbol="ec11e15244g1:EC11E15244G1",
        footprint="ec11e15244g1:SW-TH_EC11E15244G1",
        physical_features=frozenset({"rotary-encoder", "through-hole-rotary-encoder"}),
        contacts=("A", "B", "C", "D", "E", "6", "7"),
        manufacturer_sources=(
            "https://lcsc.com/product-detail/Others_ALPS-Electric-EC11E15244G1_C370970.html",
            "https://tech.alpsalpine.com/prod/e/html/encoder/incremental/ec11/ec11e15244g1.html",
        ),
        lcsc="C370970",
        port_pins={
            "quadrature_a": "A",
            "quadrature_b": "B",
            "common": "C",
            "switch_1": "D",
            "switch_2": "E",
        },
        # Pads 6/7 are the 4.0 x 2.3 mm oval frame/bushing tabs.  They are
        # mechanical: whether they are grounded is a board-level decision, so no
        # grounding claim is asserted here.
        support_network={"mechanical_pads": ("6", "7")},
    ),
    ReviewedPart(
        identity="mcp6001t-i/ot",
        family="operational-amplifier",
        package="Microchip MCP6001T-I/OT SOT-23-5, 3.0 x 1.7 mm, 1.6 V to 6.0 V single op-amp",
        bundle="mcp6001",
        symbol="mcp6001:MCP6001T-I_OT",
        footprint="mcp6001:SOT-23-5_L3.0-W1.7-P0.95-LS2.8-BR",
        physical_features=frozenset({"operational-amplifier", "single-operational-amplifier"}),
        contacts=("1", "2", "3", "4", "5"),
        manufacturer_sources=(
            "https://lcsc.com/product-detail/Low-Power-OpAmps_MICROCHIP_MCP6001T-I-OT_MCP6001T-I-OT_C116490.html",
        ),
        lcsc="C116490",
        operating_limits={
            "supply_min_v": 1.8,
            "supply_max_v": 6.0,
            "gain_bandwidth_mhz": 1.0,
            "quiescent_current_ua": 100.0,
        },
        port_pins={"output": "1", "vss": "2", "vin_plus": "3", "vin_minus": "4", "vdd": "5"},
    ),
    ReviewedPart(
        identity="ch224k",
        family="usb-pd-controller",
        package="WCH CH224K USB PD sink/trigger controller, ESSOP-10 with exposed pad",
        bundle="ch224k",
        symbol="ch224k:CH224K",
        footprint="ch224k:ESSOP-10_L4.9-W3.9-P1.0-LS6.0-TL-EP",
        physical_features=frozenset({"usb-pd-controller", "voltage-selector"}),
        contacts=("1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11"),
        manufacturer_sources=(
            "https://datasheet.lcsc.com/datasheet/pdf/4f12eebccb4eda2c0038806df0155265.pdf?productCode=C970725",
            "https://components101.com/sites/default/files/component_datasheet/WCH_CH224K_ENG.pdf",
        ),
        lcsc="C970725",
        # WCH 1F §§2, 7.5: 4–22 V is the external source range,
        # not the VDD pin range. VDD is a 3.24–3.36 V shunt.
        operating_limits={"output_power_w": 100.0},
        support_network={
            "resistor_fed_shunt": {
                "supply_pin": "1", "ground_pin": "11", "sense_pin": "8",
                "source_min_v": 4.0, "source_max_v": 22.0,
                "shunt_min_v": 3.24, "shunt_max_v": 3.36,
                "shunt_max_a": 0.030,
                "feed_ohm": 1000.0, "feed_tolerance": 0.01,
                "sense_ohm": 10000.0, "bypass_f": 1e-6,
            },
        },
        port_pins={
            "vdd": "1",
            "cfg2": "2",
            "cfg3": "3",
            "usb_dp": "4",
            "usb_dm": "5",
            "cc2": "6",
            "cc1": "7",
            "vbus": "8",
            "cfg1": "9",
            "power_good": "10",
            "ground": "11",
        },
    ),
    ReviewedPart(
        identity="esp32-s3-mini-1-n8",
        family="esp32-s3-mini-1",
        package="Espressif ESP32-S3-MINI-1 65-contact SMD module, 15.4 x 20.5 mm, 3.0 to 3.6 V supply, 8 MB flash",
        bundle="esp32-s3-mini-1",
        symbol="esp32-s3-mini-1:ESP32-S3-MINI-1-N8",
        footprint="esp32-s3-mini-1:BULETM-SMD_ESP32-S3-MINI-1-N8",
        physical_features=frozenset(
            {"microcontroller", "wifi-module", "bluetooth-le-soc", "esp32-s3-module"}
        ),
        contacts=tuple(str(number) for number in range(1, 66)),
        manufacturer_sources=(
            "https://www.lcsc.com/datasheet/C2913206.pdf",
            "https://documentation.espressif.com/esp32-s3-mini-1_mini-1u_datasheet_en.pdf",
        ),
        lcsc="C2913206",
        operating_limits={
            "supply_min_v": 3.0,
            "supply_max_v": 3.6,
            # ESP32-S3-MINI-1 datasheet v1.7, Table 6-3 (p. 27).
            "output_high_min_v_at_3v3": 2.64,
            "output_low_max_v_at_3v3": 0.495,
            "flash_mb": 8,
        },
        # Table 6-3's loaded-output rows are per I/O/T GPIO pad with
        # PAD_DRIVER = 3. It does not state a simultaneous-output or aggregate
        # GPIO-current guarantee; do not infer either from the absolute maxima.
        support_network={
            "gpio_output_test_conditions": {
                "supply_v": 3.3,
                "source_sink_current_a": {"source": 0.040, "sink": 0.028},
                "source": "https://documentation.espressif.com/esp32-s3-mini-1_mini-1u_datasheet_en.pdf",
                "table": "6-3; DC Characteristics (3.3 V, 25 °C), p. 27; PAD_DRIVER = 3",
            },
        },
        port_pins={
            "ground": "1",
            "vdd": "3",
            "enable": "45",
            "io0": "4",
            "usb_dm": "23",
            "usb_dp": "24",
        },
    ),
    ReviewedPart(
        identity="esp32-s3-mini-1u-n4r2",
        family="esp32-s3-mini-1u",
        package="Espressif ESP32-S3-MINI-1U 65-contact SMD module, 15.4 x 15.4 mm, external antenna connector",
        bundle="esp32-s3-mini-1u-n4r2",
        symbol="esp32-s3-mini-1u-n4r2:ESP32-S3-MINI-1U-N4R2",
        footprint="esp32-s3-mini-1u-n4r2:BULETM-SMD_ESPRESSIF_ESP32-S3-MINI-1U-N8",
        # The connector does not include an antenna; MCU identity alone is not
        # evidence of a complete Wi-Fi or Bluetooth radio path.
        physical_features=frozenset({"microcontroller", "esp32-s3-module"}),
        contacts=tuple(str(number) for number in range(1, 66)),
        manufacturer_sources=(
            "https://documentation.espressif.com/esp32-s3-mini-1_mini-1u_datasheet_en.pdf",
        ),
        lcsc="C22356044",
        operating_limits={
            "supply_min_v": 3.0,
            "supply_max_v": 3.6,
            "output_high_min_v_at_3v3": 2.64,
            "output_low_max_v_at_3v3": 0.495,
            "flash_mb": 4,
            "psram_mb": 2,
        },
        port_pins={
            "ground": "1", "vdd": "3", "enable": "45", "io0": "4",
            "usb_dm": "23", "usb_dp": "24",
        },
    ),
    ReviewedPart(
        identity="tmp102aidrlr",
        family="tmp102-temperature",
        package="Texas Instruments DRL SOT-563 six-pin, 1.2 x 1.6 mm body, 1.6 mm lead span",
        bundle="tmp102aidrlr",
        symbol="Sensor_Temperature:TMP102xxDRL",
        footprint="tmp102aidrlr:TI_DRL0006A_TMP102",
        physical_features=frozenset({"temperature-sensor", "i2c-temperature-sensor"}),
        contacts=("1", "2", "3", "4", "5", "6"),
        manufacturer_sources=("https://www.ti.com/lit/ds/symlink/tmp102.pdf",),
        lcsc="C99269",
        operating_limits={"supply_min_v": 1.4, "supply_max_v": 3.6},
        port_pins={"scl": "1", "ground": "2", "alert": "3", "address": "4", "vdd": "5", "sda": "6"},
    ),
    ReviewedPart(
        identity="usblc6-2sc6",
        family="usb-esd-protection",
        package="UMW USBLC6-2SC6 USB ESD protection array, SOT-23-6, 2.9 x 1.6 mm",
        bundle="usblc6-2sc6",
        symbol="usblc6-2sc6:USBLC6-2SC6_C2687116",
        footprint="usblc6-2sc6:SOT-23-6_L2.9-W1.6-P0.95-LS2.8-BL",
        physical_features=frozenset({"usb-esd-protection", "tvs-diode-array"}),
        contacts=("1", "2", "3", "4", "5", "6"),
        manufacturer_sources=("https://datasheet.lcsc.com/datasheet/pdf/cb339b3dae40ca0f3986b4e9f6690755.pdf?productCode=C2687116",),
        lcsc="C2687116",
        port_pins={"io1": "1", "ground": "2", "io2": "3", "vbus": "5"},
        support_network={"usb_feed_through_pairs": (("1", "6"), ("3", "4"))},
    ),
    # Identical printed order codes do not merge manufacturers or bundle custody.
    # Physical lookup binds this ST record to its own exact source-library pair.
    ReviewedPart(
        identity="usblc6-2sc6",
        family="usb-esd-protection",
        package="STMicroelectronics USBLC6-2SC6, SOT23-6L",
        bundle="st-usblc6-2sc6",
        symbol="st-usblc6-2sc6:USBLC6-2SC6",
        footprint="st-usblc6-2sc6:SOT-23-6_L2.9-W1.6-P0.95-LS2.8-BL",
        physical_features=frozenset({"usb-esd-protection", "tvs-diode-array"}),
        contacts=("1", "2", "3", "4", "5", "6"),
        manufacturer_sources=("https://www.st.com/resource/en/datasheet/usblc6-2.pdf",),
        lcsc="C7519",
        operating_limits={"reverse_standoff_v": 5.25, "io_capacitance_max_pf": 3.5},
        port_pins={"io1": "1", "ground": "2", "io2": "3", "vbus": "5"},
        support_network={"usb_feed_through_pairs": (("1", "6"), ("3", "4"))},
    ),
    ReviewedPart(
        identity="ws2812b-b/t",
        family="ws2812b",
        package="Worldsemi WS2812B 5050 addressable RGB LED, 5.0 x 5.0 mm, 4-pad",
        bundle="ws2812b",
        symbol="ws2812b:WS2812B-B_W",
        footprint="ws2812b:LED-SMD_4P-L5.0-W5.0-TL_WS2812B-B",
        physical_features=frozenset({"addressable-led", "ws2812b", "rgb-led"}),
        contacts=("1", "2", "3", "4"),
        manufacturer_sources=("https://www.lcsc.com/datasheet/C2761795.pdf",),
        lcsc="C2761795",
        operating_limits={
            "supply_min_v": 3.7, "supply_max_v": 5.3,
            "input_high_min_v": 2.7, "input_low_max_v": 0.7,
            "input_leakage_max_a": 1e-6, "input_capacitance_max_pf": 15.0,
        },
        port_pins={"vdd": "1", "dout": "2", "vss": "3", "din": "4"},
    ),
    ReviewedPart(
        identity="24lc256t-i/sn",
        family="i2c-eeprom-256k",
        package="Microchip 24LC256T-I/SN SOIC-8, 3.9 x 4.9 mm, 1.27 mm pitch",
        bundle="kicad-standard",
        symbol="Memory_EEPROM:24LC256",
        footprint="Package_SO:SOIC-8_3.9x4.9mm_P1.27mm",
        physical_features=frozenset({"i2c-eeprom", "nonvolatile-storage"}),
        contacts=tuple(str(pin) for pin in range(1, 9)),
        manufacturer_sources=(
            "https://ww1.microchip.com/downloads/en/DeviceDoc/24AA256-24LC256-24FC256-Data-Sheet-20001203V.pdf",
        ),
        lcsc="C5458",
        operating_limits={"supply_min_v": 2.5, "supply_max_v": 5.5, "storage_bits": 262144},
        # Microchip DS20001203V, Device Addressing: A2:A0 select the low
        # three bits of the seven-bit address. WP is not an address bit.
        support_network={"address_strap": {"binary_ports": ("a0", "a1", "a2"), "base": 0x50}},
        port_pins={
            "a0": "1", "a1": "2", "a2": "3", "ground": "4",
            "sda": "5", "scl": "6", "wp": "7", "vdd": "8",
        },
    ),
    *(
        ReviewedPart(
            identity=mpn.casefold(),
            family="resistor-0603",
            package="Yageo RT 0603 thin-film precision resistor",
            bundle="kicad-standard",
            symbol="Device:R",
            footprint="Resistor_SMD:R_0603_1608Metric",
            physical_features=frozenset({"resistor-0603"}),
            contacts=("1", "2"),
            manufacturer_sources=(f"https://yageogroup.com/component-documentation/download/specsheet/{mpn}",),
            lcsc=order,
            operating_limits={"resistance_ohm": resistance, "tolerance_fraction": 0.001},
        )
        for mpn, resistance, order in (
            ("RT0603BRD071K1L", 1100.0, None),
            ("RT0603BRD072KL", 2000.0, None),
            ("RT0603BRD0710KL", 10000.0, "C95204"),
            ("RT0603BRD0720KL", 20000.0, "C723637"),
        )
    ),
    ReviewedPart(
        identity="tps3702cx33ddct",
        family="voltage-supervisor",
        package="Texas Instruments DDC SOT-23-6",
        bundle="kicad-standard",
        symbol="Power_Supervisor:TPS3702",
        footprint="Package_TO_SOT_SMD:SOT-23-6",
        physical_features=frozenset({"undervoltage-monitor", "overvoltage-monitor"}),
        contacts=("1", "2", "3", "4", "5", "6"),
        manufacturer_sources=("https://www.ti.com/lit/ds/symlink/tps3702.pdf",),
        port_pins={
            "undervoltage": "1", "ground": "2", "sense": "3",
            "threshold_select": "4", "supply": "5", "overvoltage": "6",
        },
    ),
    ReviewedPart(
        identity="tps2113apwr",
        family="auto-switching-power-mux",
        package="Texas Instruments TPS2113APWR TSSOP-8, 3.1 x 4.5 mm, 0.65 mm pitch",
        bundle="tps2113apwr",
        symbol="tps2113apwr:TPS2113APWR",
        footprint="tps2113apwr:TSSOP-8_3x4p4mm_P0.65mm",
        physical_features=frozenset({
            "power-mux", "reverse-conduction-blocking",
            "cross-conduction-blocking", "power-source-isolation",
        }),
        contacts=tuple(str(pin) for pin in range(1, 9)),
        manufacturer_sources=("https://www.ti.com/lit/ds/symlink/tps2113a.pdf",),
        lcsc="C130052",
        operating_limits={
            "input_min_v": 2.8, "input_max_v": 5.5,
            "rilim_400ohm_current_limit_min_a": 0.95,
            "rilim_400ohm_current_limit_nominal_a": 1.25,
            "rds_on_typ_ohm_25c_500ma": 0.084,
            "rds_on_max_ohm_125c_500ma": 0.150,
        },
        port_pins={
            "status": "1", "enable": "2", "source_select": "3", "limit": "4",
            "ground": "5", "input2": "6", "output": "7", "input1": "8",
        },
        power_transfer={
            "kind": "auto-power-mux", "input_ports": ("input1", "input2"),
            "output_port": "output", "control_port": "enable",
            "selection_port": "source_select",
            "reverse_conduction_blocking": True, "cross_conduction_blocking": True,
        },
    ),
    ReviewedPart(
        identity="ch32v003f4u6",
        family="ch32v003",
        package="WCH CH32V003F4U6 QFN-20 with exposed ground pad, 3 x 3 mm, 0.4 mm pitch",
        bundle="ch32v003f4u6",
        symbol="ch32v003f4u6:CH32V003F4U6",
        footprint="ch32v003f4u6:QFN-20_L3.0-W3.0-P0.40-TL-EP1.7",
        physical_features=frozenset({"microcontroller", "swio-programmable", "ch32v003"}),
        contacts=tuple(str(pin) for pin in range(1, 22)),
        manufacturer_sources=("https://www.wch-ic.com/download/file?id=359",),
        lcsc="C5299908",
        operating_limits={
            "supply_min_v": 2.7, "supply_max_v": 5.5, "maximum_cpu_mhz": 48,
            "output_high_min_v_at_3v3": 2.3, "output_low_max_v_at_3v3": 0.4,
        },
        port_pins={
            "vdd": "6", "vss": "4", "vss_ep": "21", "nrst": "1", "swio": "15",
            "uart_tx": "19", "uart_rx": "20", "i2c_sda": "8", "i2c_scl": "9",
            "spi_cs0": "7", "spi_sck": "12", "spi_mosi": "13", "spi_miso": "14",  # GPIO CS
            "adc0": "3", "adc1": "2", "adc2": "11", "adc3": "16",
            "adc4": "17", "adc5": "19", "adc6": "20", "adc7": "18",
        },
        support_network={
            "gpio_output_test_conditions": {
                "supply_min_exclusive_v": 2.7, "supply_max_exclusive_v": 5.5,
                "source_sink_current_a": 0.008, "simultaneous_pins": 8,
                "source": "https://www.wch-ic.com/download/file?id=359",
                "table": "3-17, V1.8; conservative CMOS-port bound",
            },
        },
    ),
    ReviewedPart(
        identity="ch32v003f4p6",
        family="ch32v003",
        package="WCH CH32V003F4P6 TSSOP-20, 4.4 x 6.5 mm, 0.65 mm pitch",
        bundle="ch32v003f4p6",
        symbol="ch32v003f4p6:CH32V003F4P6",
        footprint="ch32v003f4p6:TSSOP-20_L6.5-W4.4-P0.65-LS6.4-BL",
        physical_features=frozenset({"microcontroller", "swio-programmable", "ch32v003"}),
        contacts=tuple(str(number) for number in range(1, 21)),
        manufacturer_sources=("https://www.wch-ic.com/download/file?id=359",),
        lcsc="C5187096",
        operating_limits={
            "supply_min_v": 2.7, "supply_max_v": 5.5, "maximum_cpu_mhz": 48,
            "output_high_min_v_at_3v3": 2.3, "output_low_max_v_at_3v3": 0.4,
        },
        port_pins={
            "vdd": "9", "vss": "7", "nrst": "4", "swio": "18",
            "uart_tx": "2", "uart_rx": "3", "i2c_sda": "11", "i2c_scl": "12",
            "spi_cs0": "10", "spi_sck": "15", "spi_mosi": "16", "spi_miso": "17",  # GPIO CS
            "adc0": "6", "adc1": "5", "adc2": "14", "adc3": "19",
            "adc4": "20", "adc5": "2", "adc6": "3", "adc7": "1",
        },
        support_network={
            "gpio_output_test_conditions": {
                "supply_min_exclusive_v": 2.7, "supply_max_exclusive_v": 5.5,
                "source_sink_current_a": 0.008, "simultaneous_pins": 8,
                "source": "https://www.wch-ic.com/download/file?id=359",
                "table": "3-17, V1.8; conservative CMOS-port bound",
            },
        },
    ),
    ReviewedPart(
        identity="ch32v003j4m6",
        family="ch32v003",
        package="WCH CH32V003J4M6 SOP-8, 4.9 x 3.8 mm, 1.27 mm pitch",
        bundle="ch32v003j4m6",
        symbol="ch32v003j4m6:CH32V003J4M6",
        footprint="ch32v003j4m6:SOP-8_L4.9-W3.8-P1.27-LS6.0-BL",
        physical_features=frozenset({"microcontroller", "swio-programmable", "ch32v003"}),
        contacts=tuple(str(number) for number in range(1, 9)),
        manufacturer_sources=("https://www.wch-ic.com/download/file?id=359",),
        lcsc="C5346354",
        operating_limits={
            "supply_min_v": 2.7, "supply_max_v": 5.5, "maximum_cpu_mhz": 48,
            "output_high_min_v_at_3v3": 2.3, "output_low_max_v_at_3v3": 0.4,
        },
        port_pins={"vdd": "4", "vss": "2", "swio": "8", "uart_rx": "1", "i2c_sda": "5", "i2c_scl": "6",
                   "adc0": "3", "adc1": "1", "adc2": "7", "adc6": "1"},
        support_network={
            "gpio_output_test_conditions": {
                "supply_min_exclusive_v": 2.7, "supply_max_exclusive_v": 5.5,
                "source_sink_current_a": 0.008, "simultaneous_pins": 8,
                "source": "https://www.wch-ic.com/downloads/CH32V003DS0_PDF.html",
                "table": "3-17, V1.8; conservative CMOS-port bound",
            },
        },
    ),
    ReviewedPart(
        identity="a4988settr-t",
        family="a4988",
        package="Allegro A4988SETTR-T WQFN-28 with exposed pad, 5.0 x 5.0 mm, 0.50 mm pitch",
        bundle="a4988",
        symbol="a4988:A4988SETTR-T",
        footprint="a4988:WQFN-28_L5.0-W5.0-P0.50-BL-EP3.2",
        physical_features=frozenset({"stepper-driver"}),
        contacts=tuple(str(number) for number in range(1, 30)),
        manufacturer_sources=(
            "https://lcsc.com/product-detail/MOS-Drivers_ALLEGRO_A4988SETTR-T_A4988SETTR-T_C38437.html",
        ),
        lcsc="C38437",
        operating_limits={"motor_supply_max_v": 35.0, "output_current_a": 2.0},
        port_pins={
            "enable_n": "2",
            "ms1": "9",
            "ms2": "10",
            "ms3": "11",
            "reset_n": "12",
            "sleep_n": "14",
            "vdd": "15",
            "step": "16",
            "ref": "17",
            "dir": "19",
            "vbb1": "22",
            "vbb2": "28",
            "exposed_pad": "29",
        },
    ),
    ReviewedPart(
        identity="ch340c",
        family="usb-uart-bridge",
        package="WCH CH340C SOP-16, 10.0 x 3.9 mm, 1.27 mm pitch",
        bundle="ch340c",
        symbol="ch340c:CH340C",
        footprint="ch340c:SOP-16_L10.0-W3.9-P1.27-LS6.0-BL",
        physical_features=frozenset({"usb-uart-bridge"}),
        contacts=tuple(str(number) for number in range(1, 17)),
        manufacturer_sources=("https://www.wch-ic.com/download/file?id=79",),
        lcsc="C84681",
        operating_limits={
            "supply_min_v": 3.1, "supply_max_v": 5.3, "data_rate_mbps": 2.0,
            "supply_3v3_min_v": 3.1, "supply_3v3_max_v": 3.6,
            "supply_5v_min_v": 4.0, "supply_5v_max_v": 5.3,
        },
        port_pins={
            "ground": "1",
            "txd": "2",
            "rxd": "3",
            "v3": "4",
            "usb_dp": "5",
            "usb_dm": "6",
            "vcc": "16",
        },
    ),
    ReviewedPart(
        identity="cp2102n-a02-gqfn28",
        family="usb-uart-bridge",
        package="Silicon Labs CP2102N-A02-GQFN28, 5 x 5 mm 28-QFN with exposed ground pad",
        bundle="kicad-standard",
        symbol="Interface_USB:CP2102N-Axx-xQFN28",
        footprint="cp2102n:QFN-28-1EP_5x5mm_P0.5mm_EP3.35x3.35mm_SiliconLabs",
        physical_features=frozenset({"usb-uart-bridge", "usb-full-speed-phy"}),
        contacts=tuple(str(number) for number in range(1, 30)),
        manufacturer_sources=(
            "https://www.silabs.com/documents/public/data-sheets/cp2102n-datasheet.pdf",
            "https://www.silabs.com/documents/public/schematic-files/CP2102N-EB-SCH.pdf",
        ),
        lcsc="C964632",
        operating_limits={"supply_min_v": 3.0, "supply_max_v": 3.6, "usb_vbus_v": 5.0, "data_rate_mbps": 12.0},
        port_pins={"ground": "3", "usb_dp": "4", "usb_dm": "5", "vdd": "6", "regin": "7", "vbus": "8", "reset_n": "9", "rts_n": "24", "rxd": "25", "txd": "26", "dtr_n": "28", "exposed_pad": "29"},
        support_network={
            "vdd_bypass_uf_min": 4.7, "regin_bypass_uf_min": 4.7,
            "high_frequency_bypass_uf": 0.1, "reset_pullup_ohm": 1000.0,
            "vbus_divider_upper_ohm": 22100.0, "vbus_divider_lower_ohm": 47500.0,
            "exposed_pad_ground_required": True,
        },
    ),
    ReviewedPart(
        identity="esp32-wroom-32e-n4",
        family="esp32-wroom-32e",
        package="Espressif ESP32-WROOM-32E 39-contact SMD module, 18.0 x 25.5 mm, 3.0 to 3.6 V supply, 4 MB flash",
        bundle="esp32-wroom-32e-n4",
        symbol="esp32-wroom-32e-n4:ESP32-WROOM-32E",
        footprint="esp32-wroom-32e-n4:WIFI-SMD_ESP32-WROOM-32E",
        physical_features=frozenset({"microcontroller", "wifi-module", "bluetooth-le-soc"}),
        contacts=tuple(str(number) for number in range(1, 40)),
        manufacturer_sources=(
            "https://lcsc.com/product-detail/WIFI-Modules_Espressif-Systems-ESP32-WROOM-32E-4MB_C701341.html",
        ),
        lcsc="C701341",
        operating_limits={"supply_min_v": 3.0, "supply_max_v": 3.6, "flash_mb": 4},
        port_pins={
            "ground": "1",
            "vdd": "2",
            "enable": "3",
            "io0": "25",
            "rxd0": "34",
            "txd0": "35",
        },
    ),
    ReviewedPart(
        identity="s2b-ph-sm4-tb(lf)(sn)",
        family="wire-to-board-connector",
        package="JST PH series 1x02, 2.00 mm-pitch side-entry SMD wire-to-board receptacle",
        bundle="jst-ph-2p",
        symbol="jst-ph-2p:S2B-PH-SM4-TB",
        footprint="jst-ph-2p:CONN-SMD_P2.00_S2B-PH-SM4-TB-LF-SN",
        physical_features=frozenset({"wire-to-board-connector", "power-connector", "jst-ph"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://lcsc.com/product-detail/_JST-Sales-America_S2B-PH-SM4-TB-LF-SN_JST-Sales-America-S2B-PH-SM4-TB-LF-SN_C295747.html",
        ),
        lcsc="C295747",
        operating_limits={"pitch_mm": 2.0, "positions": 2, "current_a": 2.0, "voltage_v": 100.0},
        support_network={
            "mounting_pads": ("3", "4"),
            "mounting_pads_must_be_soldered": True,
        },
    ),
    # Analog conditioner defaults use stock KiCad symbols/land patterns whose
    # pin maps were checked against the cited manufacturer data sheets.  These
    # are exact order codes, not interchangeable family aliases.
    ReviewedPart(
        identity="mcp6002-i/sn",
        family="dual-operational-amplifier",
        package="Microchip MCP6002-I/SN narrow SOIC-8",
        bundle="kicad-standard",
        symbol="Amplifier_Operational:MCP6002-xSN",
        footprint="Package_SO:SOIC-8_3.9x4.9mm_P1.27mm",
        physical_features=frozenset({"operational-amplifier", "dual-operational-amplifier"}),
        contacts=tuple(str(number) for number in range(1, 9)),
        manufacturer_sources=("https://ww1.microchip.com/downloads/en/DeviceDoc/MCP6001-1R-1U-2-4-1-MHz-Low-Power-Op-Amp-DS20001733L.pdf",),
        lcsc="C116706",
        operating_limits={"supply_min_v": 1.8, "supply_max_v": 6.0, "supply_current_max_a": 0.00034, "rail_to_rail_io": True},
        port_pins={"output_a": "1", "input_a_minus": "2", "input_a_plus": "3", "vminus": "4", "input_b_plus": "5", "input_b_minus": "6", "output_b": "7", "vplus": "8"},
    ),
    ReviewedPart(
        identity="lm358dr",
        family="dual-operational-amplifier",
        package="Texas Instruments LM358DR narrow SOIC-8",
        bundle="kicad-standard",
        symbol="Amplifier_Operational:LM358",
        footprint="Package_SO:SOIC-8_3.9x4.9mm_P1.27mm",
        physical_features=frozenset({"operational-amplifier", "dual-operational-amplifier"}),
        contacts=tuple(str(number) for number in range(1, 9)),
        manufacturer_sources=("https://www.ti.com/lit/ds/symlink/lm358.pdf",),
        lcsc="C5423",
        operating_limits={"supply_min_v": 3.0, "supply_max_v": 30.0, "supply_current_max_a": 0.0012, "input_common_mode_high_headroom_v": 2.0},
        port_pins={"output_a": "1", "input_a_minus": "2", "input_a_plus": "3", "vminus": "4", "input_b_plus": "5", "input_b_minus": "6", "output_b": "7", "vplus": "8"},
    ),
    ReviewedPart(
        identity="tlv9062idr",
        family="dual-operational-amplifier",
        package="Texas Instruments TLV9062IDR narrow SOIC-8",
        bundle="kicad-standard",
        symbol="Amplifier_Operational:TLV9062",
        footprint="Package_SO:SOIC-8_3.9x4.9mm_P1.27mm",
        physical_features=frozenset({"operational-amplifier", "dual-operational-amplifier"}),
        contacts=tuple(str(number) for number in range(1, 9)),
        manufacturer_sources=("https://www.ti.com/lit/ds/symlink/tlv9062.pdf",),
        lcsc="C398355",
        operating_limits={"supply_min_v": 1.8, "supply_max_v": 5.5, "supply_current_max_a": 0.0016, "rail_to_rail_io": True, "unity_gain_stable": True},
        port_pins={"output_a": "1", "input_a_minus": "2", "input_a_plus": "3", "vminus": "4", "input_b_plus": "5", "input_b_minus": "6", "output_b": "7", "vplus": "8"},
    ),
    ReviewedPart(
        identity="mcp9700at-e/tt",
        family="analog-temperature-sensor",
        package="Microchip MCP9700AT-E/TT SOT-23-3",
        bundle="kicad-standard",
        symbol="Sensor_Temperature:MCP9700Ax-ETT",
        footprint="Package_TO_SOT_SMD:SOT-23",
        physical_features=frozenset({"analog-temperature-sensor", "temperature-sensor"}),
        contacts=("1", "2", "3"),
        manufacturer_sources=("https://ww1.microchip.com/downloads/aemDocuments/documents/MSLD/ProductDocuments/DataSheets/MCP9700-Family-Data-Sheet-DS20001942.pdf",),
        lcsc="C127949",
        operating_limits={"supply_min_v": 2.3, "supply_max_v": 5.5, "supply_current_max_a": 0.000015, "output_at_0c_v_typ": 0.5, "slope_v_per_c_typ": 0.01},
        port_pins={"ground": "3", "output": "2", "vdd": "1"},
    ),
    ReviewedPart(
        identity="hih-4010-001",
        family="analog-humidity-sensor",
        package="Honeywell HIH-4010-001 2.54 mm SIP, 4.17 x 8.59 x 2.03 mm body, 0.38 mm leads",
        bundle="hih-4010-001",
        symbol="hih-4010-001:HIH-4010-001",
        footprint="hih-4010-001:HIH-4010-001_P2.54mm",
        physical_features=frozenset({"analog-humidity-sensor", "humidity-sensor"}),
        contacts=("1", "2", "3"),
        manufacturer_sources=("https://prod-edam.honeywell.com/content/dam/honeywell-edam/sps/siot/en-us/products/sensors/humidity-with-temperature-sensors/hih-4010-4020-4021-series/documents/sps-siot-hih4010-4020-4021-series-product-sheets-009020-1-en-ciid-51481.pdf",),
        operating_limits={"supply_min_v": 4.0, "supply_max_v": 5.8, "supply_current_max_a": 0.0005, "output_load_min_ohm": 80_000.0, "pitch_mm": 2.54, "body_height_mm": 2.03},
        port_pins={"ground": "1", "output": "2", "vdd": "3"},
    ),
    ReviewedPart(
        identity="sht30-arp-b2.5ks",
        family="analog-humidity-sensor",
        package="Sensirion SHT30-ARP-B2.5KS, DFN-8 2.5 x 2.5 mm with VSS die pad",
        bundle="sht30-arp",
        symbol="sht30-arp:SHT30-ARP",
        footprint="sht30-arp:DFN-8_L2.5-W2.5-P0.50-TL-EP",
        physical_features=frozenset({"analog-humidity-sensor", "humidity-sensor"}),
        contacts=tuple(str(number) for number in range(1, 10)),
        manufacturer_sources=("https://sensirion.com/media/documents/EA647515/63A5A524/Datasheet_SHT3x_ARP.pdf",),
        lcsc="C86346",
        operating_limits={"supply_min_v": 2.4, "supply_max_v": 5.5,
                          "output_load_min_ohm": 50_000.0, "output_capacitance_min_nf": 1.0,
                          "output_capacitance_max_nf": 5.0, "reset_pulse_min_us": 1.0},
        port_pins={"output": "1", "temperature": "4", "vdd": "5",
                   "reset": "6", "ground": "8", "die_pad": "9"},
        support_network={"bypass_nf": 100.0, "reset_pullup_min_ohm": 2_000.0,
                         "reserved_ground_pins": ("2", "3", "7")},
    ),
    ReviewedPart(
        identity="temt6000x01",
        family="ambient-light-phototransistor",
        package="Vishay TEMT6000X01 1206 NPN phototransistor",
        bundle="kicad-standard",
        symbol="Sensor_Optical:SFH309",
        footprint="LED_SMD:LED_1206_3216Metric",
        physical_features=frozenset({"ambient-light-sensor", "phototransistor"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://www.vishay.com/docs/81579/temt6000.pdf",),
        lcsc="C94098",
        operating_limits={"collector_emitter_max_v": 6.0, "collector_current_max_a": 0.02},
        port_pins={"collector": "1", "emitter": "2"},
    ),
    ReviewedPart(
        identity="drv5055a3qdbzr",
        family="analog-hall-effect-sensor",
        package="Texas Instruments DRV5055A3QDBZR SOT-23-3",
        bundle="kicad-standard",
        symbol="Sensor_Magnetic:DRV5055A3xDBZxQ1",
        footprint="Package_TO_SOT_SMD:SOT-23",
        physical_features=frozenset({"analog-hall-effect-sensor", "hall-effect-sensor"}),
        contacts=("1", "2", "3"),
        manufacturer_sources=("https://www.ti.com/lit/ds/symlink/drv5055.pdf",),
        lcsc="C266128",
        operating_limits={"supply_min_v": 4.5, "supply_max_v": 5.5, "sensitivity_mv_per_mt_typ": 25.0, "linear_range_mt_min": 85.0},
        port_pins={"vcc": "1", "output": "2", "ground": "3"},
    ),
    ReviewedPart(
        identity="tsw-103-07-g-s",
        family="analog-output-header",
        package="Samtec TSW-103-07-G-S 1x03 vertical 2.54 mm through-hole header",
        bundle="kicad-standard",
        symbol="Connector_Generic:Conn_01x03",
        footprint="Connector_PinHeader_2.54mm:PinHeader_1x03_P2.54mm_Vertical",
        physical_features=frozenset({"analog-output-header", "pin-header", "header"}),
        contacts=("1", "2", "3"),
        manufacturer_sources=("https://www.samtec.com/products/tsw-103-07-g-s",),
        lcsc="C3335811",
    ),
    ReviewedPart(
        identity="640456-5",
        family="analog-output-header",
        package="TE Connectivity 640456-5 MTA 100 vertical partially shrouded 1x05 2.54 mm PCB header",
        bundle="te-640456-5",
        symbol="te-640456-5:640456-5",
        footprint="te-640456-5:TE_640456-5_MTA100_1x05_P2.54mm",
        physical_features=frozenset({"analog-output-header", "pin-header", "header"}),
        contacts=("1", "2", "3", "4", "5"),
        manufacturer_sources=("https://www.te.com/en/product-640456-5.html",),
        lcsc="C86505",
        operating_limits={"positions": 5, "pitch_mm": 2.54, "voltage_v": 250.0, "current_a": 5.0},
    ),
    ReviewedPart(
        identity="tsw-109-07-g-s",
        family="analog-output-header",
        package="Samtec TSW-109-07-G-S 1x09 vertical 2.54 mm through-hole header",
        bundle="kicad-standard",
        symbol="Connector_Generic:Conn_01x09",
        footprint="Connector_PinHeader_2.54mm:PinHeader_1x09_P2.54mm_Vertical",
        physical_features=frozenset({"analog-output-header", "pin-header", "header"}),
        contacts=tuple(str(number) for number in range(1, 10)),
        manufacturer_sources=("https://www.samtec.com/products/tsw-109-07-g-s",),
        lcsc="C3330058",
    ),
    ReviewedPart(
        identity="tps63070rnmr",
        family="buck-boost-regulator",
        package="Texas Instruments TPS63070RNMR RNM VQFN-15",
        bundle="tps63070",
        symbol="tps63070:TPS63070RNMR",
        footprint="tps63070:VQFN-15_L3.0-W2.5-P0.50-BL",
        physical_features=frozenset({"buck-boost-regulator"}),
        contacts=tuple(str(number) for number in range(1, 16)),
        manufacturer_sources=("https://www.ti.com/lit/ds/symlink/tps63070.pdf",),
        lcsc="C109322",
        operating_limits={"vin_min_v": 2.0, "vin_max_v": 16.0, "output_min_v": 2.5, "output_max_v": 9.0},
        port_pins={"ps_sync": "1", "pg": "2", "vaux": "3", "ground": "4",
                   "feedback": "5", "feedback2": "6", "vout": "7", "vout2": "8",
                   "l2": "9", "power_ground": "10", "l1": "11", "vin": "12",
                   "vin2": "13", "enable": "14", "vsel": "15"},
        support_network={"vaux_cap_nf": 100.0, "startup_current_limit_a_typ": 1.0},
    ),
    ReviewedPart(
        identity="tps2553dbvr",
        family="adjustable-current-limited-power-switch",
        package="Texas Instruments TPS2553DBVR DBV SOT-23-6",
        bundle="tps2553",
        symbol="tps2553:TPS2553DBVR",
        footprint="tps2553:SOT-23-6_L2.9-W1.6-P0.95-LS2.8-BR",
        physical_features=frozenset({"current-limited-power-switch"}),
        contacts=("1", "2", "3", "4", "5", "6"),
        manufacturer_sources=("https://www.ti.com/lit/ds/symlink/tps2553.pdf",),
        lcsc="C55266",
        operating_limits={"vin_min_v": 2.5, "vin_max_v": 6.5},
        port_pins={"vin": "1", "ground": "2", "enable": "3", "fault": "4",
                   "current_limit": "5", "vout": "6"},
        support_network={"input_cap_min_nf": 100.0, "ilim_resistor_min_ohm": 15000.0,
                         "ilim_resistor_max_ohm": 232000.0},
    ),
    # Manufacturer and exact catalog/retail order identities reviewed 2026-11-04.
    # These are individual device records, not aliases for other AO3401A makers
    # or for other package/voltage variants of the passives.
    ReviewedPart(
        identity="ltc4412es6#trpbf",
        family="ideal-diode-controller",
        package="Analog Devices LTC4412, 6-lead TSOT-23",
        bundle="kicad-standard",
        symbol="Power_Management:LTC4412xS6",
        footprint="Package_TO_SOT_SMD:TSOT-23-6",
        physical_features=frozenset({"ideal-diode-controller"}),
        contacts=("1", "2", "3", "4", "5", "6"),
        manufacturer_sources=("https://www.analog.com/media/en/technical-documentation/data-sheets/ltc4412.pdf",),
        lcsc="C514442",
        operating_limits={"vin_min_v": 2.5, "vin_max_v": 28.0,
                          "reverse_turnoff_min_v": 0.010, "reverse_turnoff_max_v": 0.032},
        port_pins={"input": "1", "ground": "2", "control": "3",
                   "status": "4", "gate": "5", "sense": "6"},
        support_network={"control_low_max_v": 0.35, "gate_clamp_max_v_at_12v": 7.7},
    ),
    ReviewedPart(
        identity="ao3401a",
        family="p-channel-mosfet",
        package="Alpha and Omega Semiconductor SOT-23, 0.95 mm pitch",
        bundle="kicad-standard",
        symbol="Transistor_FET:AO3401A",
        footprint="Package_TO_SOT_SMD:SOT-23",
        physical_features=frozenset({"p-channel-mosfet"}),
        contacts=("1", "2", "3"),
        manufacturer_sources=("https://www.aosmd.com/res/datasheets/AO3401A.pdf",
                              "https://www.aosmd.com/sites/default/files/res/package/SOT23.pdf"),
        lcsc="C15127",
        operating_limits={"drain_source_voltage_max_v": 30.0,
                          "gate_source_voltage_abs_max_v": 12.0,
                          "on_resistance_max_ohm_at_minus_2_5v": 0.085},
        port_pins={"gate": "1", "source": "2", "drain": "3"},
    ),
    *(
        ReviewedPart(
            identity=mpn.casefold(),
            family="resistor-0603",
            package="YAGEO RC 0603 (1608 metric) thick-film resistor",
            bundle="kicad-standard",
            symbol="Device:R",
            footprint="Resistor_SMD:R_0603_1608Metric",
            physical_features=frozenset({"resistor-0603"}),
            contacts=("1", "2"),
            manufacturer_sources=(f"https://www.lcsc.com/datasheet/{code}.pdf",),
            lcsc=code,
            operating_limits={"resistance_ohm": ohms, "tolerance_fraction": 0.01,
                              "power_w": 0.1, "voltage_v": 75.0},
        )
        for mpn, code, ohms in (
            ("RC0603FR-075K1L", "C105580", 5100.0),
            ("RC0603FR-0733KL", "C126359", 33000.0),
            ("RC0603FR-0710KL", "C98220", 10000.0),
            ("RC0603FR-071K5L", "C114668", 1500.0),
            ("RC0603FR-0718KL", "C114610", 18000.0),
            ("RC0603FR-0747KL", "C105579", 47000.0),
            ("RC0603FR-072K67L", "C185343", 2670.0),
            ("RC0603FR-0729K4L", "C137752", 29400.0),
            ("RC0603FR-0737K4L", "C163425", 37400.0),
            ("RC0603FR-07887KL", "C246015", 887000.0),
        )
    ),
    *(
        ReviewedPart(
            identity=mpn.casefold(),
            family=f"capacitor-{size}",
            package=f"Murata GRM {size} MLCC, {dielectric}",
            bundle="kicad-standard",
            symbol="Device:C",
            footprint=f"Capacitor_SMD:C_{size}_{metric}Metric",
            physical_features=frozenset({"capacitor", f"capacitor-{size}"}),
            contacts=("1", "2"),
            manufacturer_sources=(f"https://www.lcsc.com/datasheet/{code}.pdf",),
            lcsc=code,
            operating_limits={"capacitance_f": capacitance, "voltage_max_v": voltage,
                              "tolerance_fraction": tolerance, "dielectric": dielectric},
        )
        for mpn, code, size, metric, capacitance, voltage, tolerance, dielectric in (
            ("GRM1885C1H472JA01D", "C85980", "0603", "1608", 4.7e-9, 50, 0.05, "C0G"),
            ("GRM188R71H104KA93D", "C77055", "0603", "1608", 100e-9, 50, 0.10, "X7R"),
            ("GRM31CR71H225KA88L", "C77095", "1206", "3216", 2.2e-6, 50, 0.10, "X7R"),
        )
    ),
    ReviewedPart(
        identity="rc1206fr-07120rl",
        family="resistor-1206",
        package="YAGEO RC 1206 (3216 metric) thick-film resistor",
        bundle="kicad-standard",
        symbol="Device:R",
        footprint="Resistor_SMD:R_1206_3216Metric",
        physical_features=frozenset({"resistor-1206"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://www.lcsc.com/datasheet/C114928.pdf",),
        lcsc="C114928",
        operating_limits={"resistance_ohm": 120.0, "tolerance_fraction": 0.01, "power_w": 0.25},
    ),
    ReviewedPart(
        identity="c0603c330j5gactu",
        family="capacitor-0603",
        package="KEMET C0G 0603 (1608 metric)",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_SMD:C_0603_1608Metric",
        physical_features=frozenset({"capacitor-0603"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://www.lcsc.com/datasheet/C21390358.pdf",),
        lcsc="C21390358",
        operating_limits={"capacitance_pf": 33.0, "voltage_v": 50.0, "tolerance_fraction": 0.05},
    ),
    ReviewedPart(
        identity="grm21br71a106ke51l",
        family="capacitor-0805",
        package="Murata GRM X7R 0805 (2012 metric)",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_SMD:C_0805_2012Metric",
        physical_features=frozenset({"capacitor-0805"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://www.lcsc.com/datasheet/C86038.pdf",),
        lcsc="C86038",
        operating_limits={"capacitance_uf": 10.0, "voltage_v": 10.0, "tolerance_fraction": 0.1},
    ),
    ReviewedPart(
        identity="mcp1700t-3302e/tt",
        family="linear-regulator",
        package="Microchip MCP1700 fixed 3.3 V, TT SOT-23-3",
        bundle="kicad-standard",
        symbol="Regulator_Linear:MCP1700x-330xxTT",
        footprint="Package_TO_SOT_SMD:SOT-23",
        physical_features=frozenset({"linear-regulator", "voltage-regulator", "ldo-regulator", "smt-3v3-regulator"}),
        contacts=("1", "2", "3"),
        manufacturer_sources=("https://www.lcsc.com/datasheet/C39051.pdf",),
        lcsc="C39051",
        port_pins={"ground": "1", "output": "2", "input": "3"},
        # Fixed 3.3 V grade: reserve headroom above the 350 mV dropout limit.
        operating_limits={"input_voltage_min_v": 3.8, "input_voltage_max_v": 6.0, "output_voltage_v": 3.3,
                          "output_current_max_a": 0.25},
    ),
    ReviewedPart(
        identity="rc0603fr-0722rl",
        family="resistor-0603",
        package="YAGEO RC 0603 (1608 metric) thick-film resistor",
        bundle="kicad-standard",
        symbol="Device:R",
        footprint="Resistor_SMD:R_0603_1608Metric",
        physical_features=frozenset({"resistor-0603"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://yageogroup.com/component-documentation/download/specsheet/RC0603FR-0722RL",),
        lcsc="C107701",
        operating_limits={"resistance_ohm": 22.0, "tolerance_fraction": 0.01,
                          "power_w": 0.1, "voltage_v": 75.0},
    ),
    ReviewedPart(
        identity="ucm1e101mcl1gs",
        family="aluminum-electrolytic-capacitor",
        package="Nichicon UCM polarized chip, 6.3 mm diameter x 5.8 mm",
        bundle="kicad-standard",
        symbol="Device:C_Polarized",
        footprint="Capacitor_SMD:CP_Elec_6.3x5.8",
        physical_features=frozenset({"aluminum-electrolytic-capacitor", "output-bulk-capacitor"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://www.nichicon.com/getmedia/f527b3ab-1197-491e-9b2c-7ca4b61e1e20/e-ucm5-11.pdf",),
        lcsc="C729678",
        operating_limits={"capacitance_uf": 100.0, "tolerance_fraction": 0.2,
                          "voltage_v": 25.0, "ripple_current_a_at_100khz_105c": 0.3},
        port_pins={"positive": "1", "negative": "2"},
    ),
    # Cjiang's FXL0630 recommended lands have an 8.4 mm span, 3.7 mm
    # inner gap and 3.5 mm width; the dedicated footprint matches them.
    ReviewedPart(
        identity="fxl0630-2r2-m",
        family="power-inductor",
        package="Cjiang FXL0630 molded power inductor, 7.0 x 6.6 x 3.0 mm",
        bundle="cjiang-fxl0630-2r2-m",
        symbol="cjiang-fxl0630-2r2-m:FXL0630-2R2-M",
        footprint="cjiang-fxl0630-2r2-m:FXL0630_Cjiang_Recommended",
        physical_features=frozenset({"power-inductor"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://datasheet.lcsc.com/datasheet/pdf/40dfb6cb4606b2ccaa4e89438a42f563.pdf?productCode=C167218",),
        lcsc="C167218",
        operating_limits={"inductance_uh": 2.2, "tolerance_fraction": 0.2,
                          "dc_resistance_max_ohm": 0.015,
                          "saturation_current_typ_a": 12.0,
                          "heating_current_typ_a": 9.5},
    ),
    # Diodes DS36517 Rev. 2-2 pp. 1, 2, 5 and 9: the SOT-23-3
    # order's pinout and its recommended 3.6 mm land span are both
    # embodied by this dedicated source-owned bundle.
    ReviewedPart(
        identity="ah49entr-g1",
        family="analog-hall-effect-sensor",
        package="Diodes Incorporated AH49ENTR-G1 SOT-23-3",
        bundle="diodes-ah49entr-g1",
        symbol="diodes-ah49entr-g1:AH49ENTR-G1",
        footprint="diodes-ah49entr-g1:SOT-23-3_Diodes_AH49E",
        physical_features=frozenset({"analog-hall-effect-sensor", "hall-effect-sensor"}),
        contacts=("1", "2", "3"),
        manufacturer_sources=("https://www.diodes.com/datasheet/download/AH49E.pdf",),
        lcsc="C314698",
        operating_limits={"supply_min_v": 3.0, "supply_max_v": 6.5},
        port_pins={"vcc": "1", "output": "2", "ground": "3"},
    ),
)

# The ordering code and electrical ratings are identical. Keep the original
# imported pair recognizable for old artifacts; prefer the explicitly
# reviewed standard-fab land for new selections.
_TPS54331_DDA_NATIVE_RECORD = replace(
    next(record for record in REVIEWED_PARTS if record.identity == "tps54331ddar"),
    bundle=TPS54331_DDA_NATIVE_BUNDLE,
    symbol=TPS54331_DDA_NATIVE_SYMBOL,
    footprint=TPS54331_DDA_NATIVE_LAND,
)


# ------------------------------------------------------------- researched records
# A demanded class the vendored records cannot answer is researched once and stored as data
# (`kicraft.parts_library.researched_records`), never as another literal in this file: that is
# what makes it a one-time cost for every later run and every other project on the machine. The
# merge is cached on the file's own state, so a record added mid-run is visible to the very next
# check in the same process -- which is what lets one stage research a part and the next select it.
_RESEARCHED_CACHE: tuple[tuple[object, ...], tuple[ReviewedPart, ...]] | None = None


def _researched_parts() -> tuple[ReviewedPart, ...]:
    """Records this machine researched for itself, cached per state of the record file."""
    global _RESEARCHED_CACHE
    from kicraft.parts_library import researched_records

    path = researched_records.records_path()
    try:
        stat = path.stat()
        stamp: tuple[object, ...] = (str(path), stat.st_mtime_ns, stat.st_size)
    except OSError:
        stamp = (str(path), None, None)
    if _RESEARCHED_CACHE is not None and _RESEARCHED_CACHE[0] == stamp:
        return _RESEARCHED_CACHE[1]

    rows: list[ReviewedPart] = []
    for row in researched_records.load(path):
        try:
            rows.append(_reviewed_part_from_record(row))
        except (TypeError, ValueError):
            # A hand-edited row that cannot be read must not take the pipeline down: it is
            # skipped, and the demand it was meant to answer is researched again on demand.
            continue
    _RESEARCHED_CACHE = (stamp, tuple(rows))
    return _RESEARCHED_CACHE[1]


def reviewed_header_geometry(record: ReviewedPart) -> tuple[int, str] | None:
    """Proven 2.54 mm passive-header rows/gender, independent of default choices."""
    count = len(record.contacts)
    if (
        not count or not record.bundle or not record.symbol or not record.footprint
        or "pin-header" not in record.physical_features
        or set(record.contacts) != {str(pin) for pin in range(1, count + 1)}
    ):
        return None
    standard = re.search(
        r"(PinHeader|PinSocket)_(\d+)x(\d+)_P(\d+(?:\.\d+)?)mm", record.footprint
    )
    if standard:
        rows = int(standard.group(2))
        gender = "female" if standard.group(1) == "PinSocket" else "male"
        pitch = float(standard.group(4))
        if rows * int(standard.group(3)) != count:
            return None
    elif "single-row" in record.physical_features:
        rows = 1
        gender = (
            "female" if "female" in record.physical_features
            else "male" if "male" in record.physical_features else None
        )
        pitch = record.operating_limits.get("pitch_mm")
    else:
        return None
    return (rows, gender) if rows in (1, 2) and pitch == 2.54 and gender else None


# Equivalent spellings, unlike demand alternatives such as header/socket or
# wireless/Wi-Fi. Only equivalences may add facts to a researched part record.
_PHYSICAL_FEATURE_SYNONYMS = {
    "button": "momentary-button",
    "pushbutton": "momentary-button",
    "push-button": "momentary-button",
    "momentary-pushbutton": "momentary-button",
}


def _reviewed_part_from_record(row: Mapping[str, object]) -> ReviewedPart:
    """One stored record as a ReviewedPart. Raises ValueError when it names no part or class."""

    def _texts(key: str) -> tuple[str, ...]:
        value = row.get(key)
        if value is None:
            return ()
        if isinstance(value, (str, bytes)):
            return (value.decode() if isinstance(value, bytes) else value,)
        return tuple(str(item) for item in value)  # type: ignore[union-attr]

    def _mapping(key: str) -> dict:
        value = row.get(key)
        return dict(value) if isinstance(value, Mapping) else {}

    identity = str(row.get("identity") or "").strip().casefold()
    family = str(row.get("family") or "").strip().casefold()
    if not identity or not family:
        raise ValueError("a researched record needs an identity and a family")
    bundle = row.get("bundle")
    symbol = row.get("symbol")
    footprint = row.get("footprint")
    return ReviewedPart(
        identity=identity,
        family=family,
        package=str(row.get("package") or ""),
        bundle=None if bundle is None else str(bundle),
        symbol=None if symbol is None else str(symbol),
        footprint=None if footprint is None else str(footprint),
        physical_features=frozenset(
            name
            for feature in _texts("physical_features")
            for name in (feature, _PHYSICAL_FEATURE_SYNONYMS.get(feature, feature))
        ),
        function_keys=frozenset(_texts("function_keys")),
        contacts=_texts("contacts"),
        manufacturer_sources=_texts("manufacturer_sources"),
        lcsc=None if row.get("lcsc") is None else str(row["lcsc"]),
        current_feedback=_mapping("current_feedback"),
        power_transfer=_mapping("power_transfer"),
        operating_limits=_mapping("operating_limits"),
        bootstrap=_mapping("bootstrap"),
        port_pins={str(key): str(value) for key, value in _mapping("port_pins").items()},
        support_network=_mapping("support_network"),
    )


def reviewed_inventory() -> tuple[ReviewedPart, ...]:
    """Every reviewed record the pipeline may select a part from.

    The three vendored sets were kept apart for provenance -- device records, the stock KiCad
    pairs the lowerers emit, and the validated stock/common identities -- but the selection-facing
    lookups read only the first. That made 25 portable records invisible, the two reviewed
    Schottky order codes (B340A, SS34: symbol, footprint and ratings all recorded) among them: a
    brief that demanded a Schottky was told the library carried no such part while the library
    carried two. Selection now reads all of them plus anything this machine researched for itself;
    rows that are not placeable (an identity-only package boundary) are filtered by the caller's
    own ``is_portable_candidate`` test where a real part is required.
    """
    return (
        _TPS54331_DDA_NATIVE_RECORD,
        *REVIEWED_PARTS,
        *_STANDARD_LIBRARY_PARTS,
        *_STOCK_COMMON_PARTS,
        *_researched_parts(),
    )


def reviewed_part(identity: str) -> ReviewedPart | None:
    """Return the exact reviewed record, never a prefix or family inference."""
    key = identity.strip().casefold()
    return next((part for part in reviewed_inventory() if part.identity == key), None)


# A small number of reviewed rows are selected by an order-code spelling the
# inventory identity does not carry verbatim: the manufacturer's bare order code
# (Keystone 8734, Dayton LW18-50) or a shipping-suffix variant of the reviewed
# order code (ADI MAX31855KASA+T, whose trailing T is the tape-and-reel carrier
# of MAX31855KASA+).  Every key is an explicitly reviewed spelling of the SAME
# device, package, ratings and capabilities as its target -- same-family
# membership is never enough, and a different grade, package, or memory density
# is not an equivalent spelling.  These are explicit aliases, not normalization
# rules: physical_inventory_record() still requires the reviewed
# symbol/footprint pair (or a curated bundle whose own manifest names the same
# reviewed part) before accepting either spelling, so a coincidental catalog
# code cannot bless another part.
_REVIEWED_ORDER_CODE_IDENTITIES: dict[str, str] = {
    # TI D (SOIC-8) package on tape and reel, SN65HVD230 ordering addendum.
    "sn65hvd230dr": "sn65hvd230",
    # Keystone Electronics 8734 miniature metric PCB binding post.
    # kicraft/parts_library/keystone-8734-binding-post/manifest.json
    "8734": "keystone-8734",
    # Analog Devices MAX31855 data sheet, Ordering Information: "+" is the
    # lead-free/RoHS order code and the trailing "T" adds only the tape-and-reel
    # shipping carrier -- the same K-type, 8-pin SO device (SOIC-8 3.9 x 4.9 mm,
    # 1.27 mm pitch) with the same 3.0-3.6 V supply rating.  The MAX31855EASA+/
    # SASA+/NASA+ variants are OTHER thermocouple types and are deliberately not
    # equivalent spellings.
    # https://www.analog.com/en/products/max31855.html
    "max31855kasa+t": "max31855kasa+",
    # ADI MAX7219 order table: same commercial grade wide SO, lead-free finish.
    "max7219cwg+": "max7219cwg",
    # Microchip DS20001733L, Product Identification System: T changes only
    # the shipping carrier to tape-and-reel; I and SN retain the industrial
    # temperature grade and 8-lead, 3.90 mm SOIC package. E, MS and MC are
    # different grades/packages and are deliberately not equivalent.
    # https://ww1.microchip.com/downloads/en/DeviceDoc/MCP6001-1R-1U-2-4-1-MHz-Low-Power-Op-Amp-DS20001733L.pdf
    "mcp6002t-i/sn": "mcp6002-i/sn",
    # Dayton Audio's reviewed bundle manifest names the order code "LW18-50"
    # (kicraft/parts_library/dayton-lw18-50/manifest.json); the reviewed
    # inventory row keeps its vendor-qualified identity.
    "lw18-50": "dayton-lw18-50",
}


def reviewed_identity_for_order_code(identity: str) -> str:
    """Resolve one explicitly reviewed manufacturer order-code spelling."""
    key = identity.strip().casefold()
    return _REVIEWED_ORDER_CODE_IDENTITIES.get(key, key)


# These are the stock KiCad physical pairs emitted directly by the lowerers,
# plus the reviewed order codes the validated reference rows assert on those
# same stock pairs (the 2026-09-16 block at the end of the tuple, which also
# carries the two repository bundles those rows ship).  They are deliberately
# exact source-library identities, not text heuristics: a caller must supply
# the exact symbol and footprint below, and may not attach an incompatible
# explicit MPN.  The header shape is checked independently so that, for
# example, a 1x03 symbol cannot claim a 1x04 footprint.
_STANDARD_LIBRARY_PARTS: tuple[ReviewedPart, ...] = (
    ReviewedPart(
        identity="12401610e4-2a",
        family="usb-c-receptacle",
        package="Amphenol 12401610E4-2A USB-C receptacle",
        bundle="kicad-standard",
        symbol="Connector:USB_C_Receptacle",
        footprint="Connector_USB:USB_C_Receptacle_Amphenol_12401610E4-2A",
        physical_features=frozenset({"usb-c-receptacle"}),
        contacts=(
            "A1",
            "A2",
            "A3",
            "A4",
            "A5",
            "A6",
            "A7",
            "A8",
            "A9",
            "A10",
            "A11",
            "A12",
            "B1",
            "B2",
            "B3",
            "B4",
            "B5",
            "B6",
            "B7",
            "B8",
            "B9",
            "B10",
            "B11",
            "B12",
            "S1",
        ),
        manufacturer_sources=(
            "https://cdn.amphenol-cs.com/media/wysiwyg/files/drawing/c12401610_c.pdf",
        ),
    ),
    ReviewedPart(
        identity="ct-1005unwc-p4-d", family="warm-white-led",
        package="Chongtian CT-1005UNWC-P4-D, 1.0 × 0.5 mm top-view LED",
        bundle="ct-1005unwc-p4-d", symbol="ct-1005unwc-p4-d:CT-1005UNWC-P4-D",
        footprint="ct-1005unwc-p4-d:LED_CT-1005UNWC-P4-D",
        physical_features=frozenset({"warm-white-led", "led-0402", "indicator-led"}),
        contacts=("1", "2"),
        port_pins={"cathode": "1", "anode": "2"},
        manufacturer_sources=("https://www.lcsc.com/datasheet/C54741550.pdf",),
        lcsc="C54741550",
        operating_limits={"forward_voltage_min_v": 2.6, "forward_voltage_max_v": 3.1,
                          "forward_voltage_test_current_a": 0.005, "continuous_current_max_a": 0.020,
                          "reverse_voltage_max_v": 5.0},
    ),
    ReviewedPart(
        identity="ao3400a", family="n-channel-mosfet",
        package="Alpha & Omega AO3400A, SOT-23",
        bundle="kicad-standard", symbol="Transistor_FET:AO3400A",
        footprint="Package_TO_SOT_SMD:SOT-23",
        physical_features=frozenset({"n-channel-mosfet"}),
        contacts=("1", "2", "3"),
        port_pins={"gate": "1", "source": "2", "drain": "3"},
        manufacturer_sources=("https://www.aosmd.com/sites/default/files/res/datasheets/AO3400A.pdf",),
        lcsc="C20917",
        operating_limits={"drain_source_voltage_max_v": 30.0,
                          "gate_source_voltage_abs_max_v": 12.0,
                          "on_resistance_max_ohm_at_2_5v": 0.048},
    ),
    ReviewedPart(
        identity="mbr0520lt1g", family="schottky-diode",
        package="onsemi MBR0520LT1G, SOD-123 Case 425 Style 1",
        bundle="kicad-standard", symbol="Diode:MBR0520LT",
        footprint="Diode_SMD:D_SOD-123",
        physical_features=frozenset({"schottky-diode"}),
        contacts=("1", "2"),
        port_pins={"cathode": "1", "anode": "2"},
        manufacturer_sources=("https://www.onsemi.com/pdf/datasheet/mbr0520lt1-d.pdf",),
        lcsc="C23848",
        operating_limits={"reverse_voltage_max_v": 20.0,
                          "forward_voltage_max_v_at_0_5a_25c": 0.38},
    ),
    ReviewedPart(
        identity="bs-07-a1bj001",
        family="coin-cell-holder",
        package="MYOUNG BS-07-A1BJ001 CR2032 holder",
        bundle="kicad-standard",
        symbol="Device:Battery_Cell",
        footprint="Battery:BatteryHolder_MYOUNG_BS-07-A1BJ001_CR2032",
        physical_features=frozenset({"coin-cell-holder"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://www.lcsc.com/datasheet/C2979167.pdf",),
        lcsc="C2979167",
        operating_limits={"cell_format": "CR2032", "cell_diameter_mm": 20.0,
                          "cell_thickness_mm": 3.2},
    ),
    ReviewedPart(
        identity="usb4085-gf-a",
        family="usb-c-receptacle",
        package="GCT USB4085 USB-C right-angle through-hole receptacle",
        bundle="gct-usb4085",
        symbol="gct-usb4085:USB4085-GF-A_C7095263",
        footprint="gct-usb4085:USC-C-SMD_USB4085-GF-A",
        physical_features=frozenset({"usb-c-receptacle"}),
        contacts=("A1", "A4", "A5", "A6", "A7", "A8", "A9", "A12",
                  "B1", "B4", "B5", "B6", "B7", "B8", "B9", "B12", "S1"),
        manufacturer_sources=("https://media.onzuu.com/static/datasheets/gct/usb4085-gf-a.pdf",),
        lcsc="C7095263",
        operating_limits={"voltage_v": 48, "current_a": 5},
    ),
    ReviewedPart(
        identity="type-c-31-m-12",
        family="usb-c-receptacle",
        package="16-pin USB-C receptacle with shield retention tabs",
        bundle="usb-c-16p",
        symbol="usb-c-16p:TYPE-C-31-M-12",
        footprint="usb-c-16p:USB-C_SMD-TYPE-C-31-M-12_1",
        physical_features=frozenset({"usb-c-receptacle"}),
        contacts=(
            "1",
            "2",
            "3",
            "4",
            "A5",
            "A6",
            "A7",
            "A8",
            "B5",
            "B6",
            "B7",
            "B8",
            "A4B9",
            "B4A9",
            "A1B12",
            "B1A12",
        ),
        manufacturer_sources=("https://www.lcsc.com/datasheet/C165948.pdf",),
        lcsc="C165948",
        operating_limits={"voltage_v": 20, "current_a": 5},
    ),
    # --- Reviewed order codes on stock land patterns (2026-09-16) -------------
    # Each record below is an order code the validated reference rows already
    # assert, together with the exact stock KiCad symbol and footprint those
    # rows emit.  The rows carry the manufacturer, package, LCSC code and
    # ratings in their own part_inventory facts and sourcing notes: the URL on
    # each record is that row's recorded source, the LCSC code is the one the
    # row's note pins (the read-only JLC/LCSC dump re-checks it and agrees on
    # the stock figure), and no rating is carried across from a sibling order
    # code.  This is the identity the registry was missing, not a relaxation:
    # a caller still must supply the exact pair named here.
    #
    # Three rows assert a catalog spelling rather than a clean order code
    # ("CD54-100M 10UH", "RVT1H220M0605 22UF 50V" and
    # "JBLH2101M050C120RLM 100UF 50V").  Those are registered exactly as the
    # row writes them -- a re-spelling would not resolve the group -- while the
    # package text names the orderable series and the bundle/catalog source.
    ReviewedPart(
        identity="37205000001",
        family="fuse",
        package="Littelfuse 372 series radial lead cartridge fuse, 8.5 x 8 mm body, 5.08 mm pitch",
        bundle="kicad-standard",
        symbol="Device:Fuse",
        footprint="Fuse:Fuse_Littelfuse_372_D8.50mm",
        physical_features=frozenset({"fuse", "slow-blow-fuse", "input-fuse"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8588891356407713792",
        ),
        lcsc="C142835",
        operating_limits={
            "current_a": 0.5,
            "voltage_v": 250.0,
            "breaking_capacity_a": 35.0,
            "temperature_min_c": -40.0,
            "temperature_max_c": 85.0,
        },
    ),
    ReviewedPart(
        identity="ac0603fr-071kl",
        family="resistor-0603",
        package="YAGEO AC series 0603 (1608 metric) thick-film resistor",
        bundle="kicad-standard",
        symbol="Device:R",
        footprint="Resistor_SMD:R_0603_1608Metric",
        physical_features=frozenset({"resistor-0603"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8754852008425861120",
        ),
        lcsc="C116692",
        operating_limits={
            "resistance_ohm": 1000.0,
            "tolerance_fraction": 0.01,
            "power_w": 0.1,
            "voltage_v": 75.0,
            "temperature_min_c": -55.0,
            "temperature_max_c": 155.0,
        },
    ),
    ReviewedPart(
        identity="b340a",
        family="schottky-diode",
        package="MDD Microdiode B340A SMA (DO-214AC) Schottky rectifier",
        bundle="kicad-standard",
        symbol="Device:D_Schottky",
        footprint="Diode_SMD:D_SMA",
        physical_features=frozenset({"schottky-diode", "rectifier-diode"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8586175732742049792",
        ),
        lcsc="C64982",
        operating_limits={
            "forward_current_a": 3.0,
            "reverse_voltage_v": 40.0,
            "forward_voltage_v": 0.55,
            "temperature_min_c": -50.0,
            "temperature_max_c": 150.0,
        },
    ),
    ReviewedPart(
        identity="bzt52c10",
        family="zener-diode",
        package="MDD Microdiode BZT52C10 SOD-123 zener diode",
        bundle="kicad-standard",
        symbol="Device:D_Zener",
        footprint="Diode_SMD:D_SOD-123",
        physical_features=frozenset({"zener-diode"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8756679576573890560",
        ),
        lcsc="C173431",
        operating_limits={
            "zener_voltage_v": 10.0,
            "zener_voltage_min_v": 9.5,
            "zener_voltage_max_v": 10.5,
            "power_w": 0.5,
        },
    ),
    ReviewedPart(
        identity="cc0805kkx7r0bb105",
        family="capacitor-0805",
        package="YAGEO CC series 0805 (2012 metric) X7R MLCC",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_SMD:C_0805_2012Metric",
        physical_features=frozenset({"capacitor-0805"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8735625186459312128",
        ),
        lcsc="C5370002",
        operating_limits={
            "capacitance_uf": 1.0,
            "voltage_v": 100.0,
            "tolerance_fraction": 0.1,
            "dielectric": "X7R",
        },
    ),
    ReviewedPart(
        identity="cd54-100m 10uh",
        family="power-inductor",
        package=(
            "DMBJ CD54-100M unshielded SMD power inductor, 5.8 x 5.2 mm; the row "
            "asserts this catalog spelling of the bundle's own order code "
            "(bundle cd54-100m-inductor, manifest mpn 'CD54-100M 10UH')"
        ),
        bundle="cd54-100m-inductor",
        symbol="cd54-100m-inductor:CD54-100M",
        footprint="cd54-100m-inductor:IND-SMD_L5.8-W5.2",
        physical_features=frozenset({"power-inductor", "filter-inductor"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://www.lcsc.com/datasheet/C2826662.pdf",),
        lcsc="C2826662",
        operating_limits={
            "inductance_uh": 10.0,
            "tolerance_fraction": 0.2,
            "current_a": 1.44,
            "dc_resistance_ohm": 0.1,
        },
    ),
    # CONNFLY's primary DS1034 series page confirms the straight 9-contact,
    # 2.77 mm-pitch family.  The exact C77831-linked DS1034 drawing (page 1)
    # identifies the two extra positions as mounting holes in its 9-position
    # recommended PCB layout: B = 24.99 ±0.2 mm and 2 x Ø3.20 mm, with the
    # layout tolerance ±0.05 mm.  C77831's supplier-provided model likewise
    # labels the two non-electrical positions MH1/MH2 (pins 10/11).
    #
    # The selected stock `..._MountingHoles` footprint matches that layout:
    # 2.77 x 2.84 mm signal-contact pitch, pad-0 mounting holes at 25.00 mm
    # centres, and 3.2 mm drills.  The similarly named nine-pad-only footprint
    # cannot receive the posts and is not this part's reviewed pair.  This
    # establishes the PCB hole pattern, not physical assembly, mating-hardware,
    # 3D-clearance, or fab finished-hole validation.
    #
    # The can_h/can_l/gnd map is the CiA 303-1 CAN-over-DE-9 interface convention,
    # not a claim about an arbitrary serial D-Sub protocol.  It is stored with the
    # reviewed physical record so the lowerer can prove the contact mapping rather
    # than make an application-specific pin assignment from connector prose.
    ReviewedPart(
        identity="ds1034-09funsi44",
        family="de-9-connector",
        package=(
            "CONNFLY DS1034-09FUNSi44 through-hole female standard DE-9 socket: "
            "9 signal contacts and 2 mechanical mounting posts"
        ),
        bundle="kicad-standard",
        symbol="Connector:DE9_Socket",
        footprint="Connector_Dsub:DSUB-9_Socket_Vertical_P2.77x2.84mm_MountingHoles",
        physical_features=frozenset({"db9-connector", "d-sub-connector", "de-9-connector"}),
        contacts=tuple(str(number) for number in range(1, 10)),
        manufacturer_sources=(
            "https://www.connfly.com/static/upload/file/DS1034.pdf",
            "https://www.connfly.com/list_131/446.html",
            "https://datasheet.lcsc.com/datasheet/pdf/"
            "ae451d35fb59d99ccde45ddd856a4f83.pdf?productCode=C77831",
            "https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8563423381518241792",
            "https://www.lcsc.com/product-detail/"
            "D-Sub-VGA-connector_CONNFLY-Elec-DS1034-09FUNSi44_C77831.html",
        ),
        lcsc="C77831",
        operating_limits={"temperature_min_c": -40.0, "temperature_max_c": 105.0},
        port_pins={"can_h": "7", "can_l": "2", "gnd": "3"},
    ),
    ReviewedPart(
        identity="frc0603f1002ts",
        family="resistor-0603",
        package="FOJAN FRC series 0603 (1608 metric) thick-film resistor",
        bundle="kicad-standard",
        symbol="Device:R",
        footprint="Resistor_SMD:R_0603_1608Metric",
        physical_features=frozenset({"resistor-0603"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://jlcpcb.com/partdetail/FOJAN-FRC0603F1002TS/C2906982",
            "https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8763490791224557568",
        ),
        lcsc="C2906982",
        operating_limits={
            "resistance_ohm": 10000.0,
            "tolerance_fraction": 0.01,
            "power_w": 0.1,
            "voltage_v": 75.0,
        },
    ),
    ReviewedPart(
        identity="frc0603f5901ts",
        family="resistor-0603",
        package="FOJAN FRC series 0603 (1608 metric) thick-film resistor",
        bundle="kicad-standard",
        symbol="Device:R",
        footprint="Resistor_SMD:R_0603_1608Metric",
        physical_features=frozenset({"resistor-0603"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8763495553592778752",
        ),
        lcsc="C2933242",
        operating_limits={
            "resistance_ohm": 5900.0,
            "tolerance_fraction": 0.01,
            "power_w": 0.1,
            "voltage_v": 75.0,
        },
    ),
    ReviewedPart(
        identity="ptfr0603b680rp9",
        family="resistor-0603",
        package="RESI PTFR 0603 (1608 metric) thin-film resistor",
        bundle="kicad-standard",
        symbol="Device:R",
        footprint="Resistor_SMD:R_0603_1608Metric",
        physical_features=frozenset({"resistor-0603"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8758104450110644224",
            "https://www.lcsc.com/product-detail/C351634.html",
        ),
        lcsc="C351634",
        # 0.1 W at 70 C; the 100 V element limit is further limited by
        # sqrt(P*R) = 8.246 V. The manufacturer's land is not IPC nominal.
        operating_limits={"resistance_ohm": 680.0, "tolerance_fraction": 0.001, "power_w": 0.1, "voltage_v": 8.246},
    ),
    ReviewedPart(
        identity="1210w2f1001t5e",
        family="resistor-1210",
        package="UNI-ROYAL 1210 thick-film resistor; IPC nominal land",
        bundle="kicad-standard",
        symbol="Device:R",
        footprint="Resistor_SMD:R_1210_3225Metric",
        physical_features=frozenset({"resistor-1210"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8586191793700814848",
            "https://www.lcsc.com/product-detail/C52444.html",
        ),
        lcsc="C52444",
        operating_limits={
            "resistance_ohm": 1000.0, "tolerance_fraction": 0.01,
            "power_w": 0.5, "voltage_v": 22.36,
            "full_power_ambient_max_c": 70.0,
            "temperature_max_c": 155.0,
        },
    ),
    # UNI-ROYAL thick film datasheet pp. 2, 4-5: WA = 0.1 W at
    # 70 C, F = 1%, 0603 body 1.60 x 0.80 mm, and 75 V limiting
    # element voltage. Working voltage is min(75 V, sqrt(P * R)),
    # rounded down here; power must be derated above 70 C.
    # KiCad's IPC nominal 0603 land is not the manufacturer's exact
    # recommended land; assembly/thermal qualification remains necessary.
    ReviewedPart(
        identity="0603waf1003t5e",
        family="resistor-0603",
        package="UNI-ROYAL 0603 thick-film resistor",
        bundle="kicad-standard",
        symbol="Device:R",
        footprint="Resistor_SMD:R_0603_1608Metric",
        physical_features=frozenset({"resistor-0603"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8579706350726930432",
            "https://www.lcsc.com/product-detail/C25803.html",
        ),
        lcsc="C25803",
        operating_limits={"resistance_ohm": 100000.0, "tolerance_fraction": 0.01, "power_w": 0.1, "voltage_v": 75.0},
    ),
    ReviewedPart(
        identity="0603waf1002t5e",
        family="resistor-0603",
        package="UNI-ROYAL 0603 thick-film resistor",
        bundle="kicad-standard",
        symbol="Device:R",
        footprint="Resistor_SMD:R_0603_1608Metric",
        physical_features=frozenset({"resistor-0603"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8579706381320323072",),
        lcsc="C25804",
        operating_limits={"resistance_ohm": 10000.0, "tolerance_fraction": 0.01, "power_w": 0.1, "voltage_v": 31.622},
    ),
    ReviewedPart(
        identity="0603waf5901t5e",
        family="resistor-0603",
        package="UNI-ROYAL 0603 thick-film resistor",
        bundle="kicad-standard",
        symbol="Device:R",
        footprint="Resistor_SMD:R_0603_1608Metric",
        physical_features=frozenset({"resistor-0603"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8579706381320323072",),
        lcsc="C23071",
        operating_limits={"resistance_ohm": 5900.0, "tolerance_fraction": 0.01, "power_w": 0.1, "voltage_v": 24.289},
    ),
    ReviewedPart(
        identity="0603waf1132t5e",
        family="resistor-0603",
        package="UNI-ROYAL 0603 thick-film resistor",
        bundle="kicad-standard",
        symbol="Device:R",
        footprint="Resistor_SMD:R_0603_1608Metric",
        physical_features=frozenset({"resistor-0603"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8579706381320323072",),
        lcsc="C22860",
        operating_limits={"resistance_ohm": 11300.0, "tolerance_fraction": 0.01, "power_w": 0.1, "voltage_v": 33.615},
    ),
    ReviewedPart(
        identity="0603waf5361t5e",
        family="resistor-0603",
        package="UNI-ROYAL 0603 thick-film resistor",
        bundle="kicad-standard",
        symbol="Device:R",
        footprint="Resistor_SMD:R_0603_1608Metric",
        physical_features=frozenset({"resistor-0603"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8579706381320323072",),
        lcsc="C25973",
        operating_limits={"resistance_ohm": 5360.0, "tolerance_fraction": 0.01, "power_w": 0.1, "voltage_v": 23.151},
    ),
    # Fenghua RS-03K: 0603, 22.6k, 1%, 0.1 W at 70 C. The catalog
    # quotes a 50 V limit (the series sheet says 75 V); either exceeds
    # sqrt(0.1 W * 22.6k), so 47.539 V is the conservative rated voltage.
    ReviewedPart(
        identity="rs-03k2262ft",
        family="resistor-0603",
        package="Fenghua RS-03 0603 thick-film resistor",
        bundle="kicad-standard",
        symbol="Device:R",
        footprint="Resistor_SMD:R_0603_1608Metric",
        physical_features=frozenset({"resistor-0603"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8758069805239296000",),
        lcsc="C304721",
        operating_limits={"resistance_ohm": 22600.0, "tolerance_fraction": 0.01, "power_w": 0.1, "voltage_v": 47.539},
    ),
    # Cjiang FXL0630 common body and lands: datasheet pp. 3-4 specifies
    # 7.0 x 6.6 mm, 8.4 mm land span, 3.7 mm gap and 3.5 mm width.
    # The existing carrier has 8.684 mm span, 3.836 mm gap and 3.62 mm
    # width; its pad positions cover the same terminal areas.
    ReviewedPart(
        identity="fxl0630-4r7-m",
        family="power-inductor",
        package="Cjiang FXL0630 molded SMD power inductor, 7.0 x 6.6 x 2.8 mm",
        bundle="inductor-15uh-3a",
        symbol="Device:L",
        footprint="inductor-15uh-3a:IND-SMD_L7.0-W6.6_FXL0630",
        physical_features=frozenset({"power-inductor", "buck-inductor"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://xonstorage.z8.web.core.windows.net/pdf/changjiangmicroelectronics_fxl10501r0m_apr22_xonlink.pdf",),
        lcsc="C167220",
        operating_limits={
            "inductance_uh": 4.7, "tolerance_fraction": 0.2,
            "dc_resistance_ohm": 0.033,
            "saturation_current_30pct_drop_max_column_a": 7.5,
            "saturation_current_typ_a": 9.0,
            "current_20c_rise_max_column_a": 5.5,
            "rms_current_40c_rise_typ_a": 6.0,
            "test_ambient_c": 25.0, "part_temperature_max_c": 125.0,
        },
    ),
    ReviewedPart(
        identity="cl10b104kb8nnnc", family="capacitor-0603",
        package="Samsung CL 0603 X7R MLCC", bundle="kicad-standard",
        symbol="Device:C", footprint="Capacitor_SMD:C_0603_1608Metric",
        physical_features=frozenset({"capacitor-0603"}), contacts=("1", "2"),
        manufacturer_sources=("https://media.digikey.com/pdf/Data%20Sheets/Samsung%20PDFs/CL10B104KB8NNNC_Spec.pdf",),
        lcsc="C1591",
        operating_limits={"capacitance_uf": 0.1, "voltage_v": 50.0,
                          "tolerance_fraction": 0.1, "dielectric": "X7R"},
    ),
    ReviewedPart(
        identity="cl10b224kb8nnnc", family="capacitor-0603",
        package="Samsung CL 0603 X7R MLCC", bundle="kicad-standard",
        symbol="Device:C", footprint="Capacitor_SMD:C_0603_1608Metric",
        physical_features=frozenset({"capacitor-0603"}), contacts=("1", "2"),
        manufacturer_sources=("https://pdf.digi-electronics.com/pdf/2211/CL10B224KB8NNNC-datasheet.pdf",),
        lcsc="C64705",
        operating_limits={"capacitance_uf": 0.22, "voltage_v": 50.0,
                          "tolerance_fraction": 0.1, "dielectric": "X7R"},
    ),
    ReviewedPart(
        identity="tps26631rger", family="efuse",
        package="Texas Instruments RGE 24-pin VQFN, 4 x 4 mm, exposed pad",
        bundle="tps26631rger", symbol="tps26631rger:TPS26631RGER",
        footprint="tps26631rger:VQFN-24_L4.0-W4.0-P0.50-BL-EP2.5",
        physical_features=frozenset({"efuse", "power-path"}),
        contacts=tuple(str(n) for n in range(1, 26)),
        manufacturer_sources=("https://www.ti.com/lit/ds/symlink/tps2663.pdf",),
        lcsc="C1850273",
        port_pins={"input": "1", "output": "17", "gnd": "8"},
        operating_limits={"input_voltage_min_v": 4.5, "input_voltage_max_v": 60.0},
    ),
    ReviewedPart(
        identity="fxl0630-150-m",
        family="power-inductor",
        package=(
            "cjiang FXL0630 molded SMD power inductor, 7.0 x 6.6 mm "
            "(bundle inductor-15uh-3a, footprint IND-SMD_L7.0-W6.6_FXL0630)"
        ),
        bundle="inductor-15uh-3a",
        symbol="inductor-15uh-3a:FXL0630-150-M",
        footprint="inductor-15uh-3a:IND-SMD_L7.0-W6.6_FXL0630",
        physical_features=frozenset({"power-inductor", "buck-inductor"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8796426256431861760",
        ),
        lcsc="C177243",
        operating_limits={
            "inductance_uh": 15.0,
            "tolerance_fraction": 0.2,
            # Rev. 7 pp14/27: conditional 25 C test points, not unconditional
            # continuous-current ratings or guaranteed Isat lower bounds.
            "current_20c_rise_max_column_a": 2.6,
            "rms_current_40c_rise_typ_a": 3.0,
            "saturation_current_30pct_drop_max_column_a": 3.5,
            "saturation_current_typ_a": 4.0,
            "test_ambient_c": 25.0,
            "part_temperature_max_c": 125.0,
            "dc_resistance_ohm": 0.115,
        },
    ),
    ReviewedPart(
        identity="grm32dr71e106ka12l",
        family="capacitor-1210",
        package="Murata GRM32 series 1210 (3225 metric) X7R MLCC",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_SMD:C_1210_3225Metric",
        physical_features=frozenset({"capacitor-1210"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8588919302553030656",
        ),
        lcsc="C77100",
        operating_limits={
            "capacitance_uf": 10.0,
            "voltage_v": 25.0,
            "tolerance_fraction": 0.1,
            "dielectric": "X7R",
        },
    ),
    ReviewedPart(
        identity="jblh2101m050c120rlm 100uf 50v",
        family="electrolytic-capacitor",
        package=(
            "DMBJ JBLH series radial through-hole aluminium electrolytic, "
            "D6.3 x L12 mm, 2.50 mm pitch; the row asserts this catalog spelling"
        ),
        bundle="kicad-standard",
        symbol="Device:C_Polarized",
        footprint="Capacitor_THT:CP_Radial_D6.3mm_P2.50mm",
        physical_features=frozenset({"electrolytic-capacitor", "output-bulk-capacitor"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8602919826839531520",
        ),
        lcsc="C19270686",
        operating_limits={
            "capacitance_uf": 100.0,
            "voltage_v": 50.0,
            "tolerance_fraction": 0.2,
        },
    ),
    ReviewedPart(
        identity="mmbt3904lt1g",
        family="npn-transistor",
        package="onsemi SOT-23 NPN bipolar transistor",
        bundle="kicad-standard",
        symbol="Transistor_BJT:MMBT3904",
        footprint="Package_TO_SOT_SMD:SOT-23",
        physical_features=frozenset({"npn-transistor", "bjt"}),
        contacts=("1", "2", "3"),
        manufacturer_sources=("https://www.onsemi.com/pdf/datasheet/mmbt3904lt1-d.pdf",),
        lcsc="C81464",
        operating_limits={"vceo_v": 40.0, "collector_current_a": 0.2},
        port_pins={"base": "1", "emitter": "2", "collector": "3"},
    ),
    ReviewedPart(
        identity="mmbt3904",
        family="npn-transistor",
        package="SOT-23 NPN bipolar transistor (row manufacturer string: ST Semtech)",
        bundle="kicad-standard",
        symbol="Transistor_BJT:MMBT3904",
        footprint="Package_TO_SOT_SMD:SOT-23",
        physical_features=frozenset({"npn-transistor", "bjt"}),
        contacts=("1", "2", "3"),
        manufacturer_sources=(
            "https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8586176249693941760",
        ),
        lcsc="C84104",
        operating_limits={
            "vceo_v": 40.0,
            "collector_current_a": 0.2,
            "hfe_min": 100.0,
            "power_w": 0.35,
            "transition_frequency_mhz": 300.0,
        },
    ),
    # The nrf52-beacon row asserts an engineering value only for its LFXO
    # (32.768 kHz, 9 pF load, 20 ppm) on the stock two-pad 3215 land pattern and
    # names no order code, so this record comes from the read-only JLC/LCSC
    # catalog row for the order code itself: NDK NX3215SA-32.768K-STD-MUA-9,
    # SMD3215-2P, 9 pF, +/-20 ppm, LCSC C519280.  NDK's "-MUA-8" (12.5 pF) and
    # "-MUA-14" (6 pF) are different load-capacitance order codes and are NOT
    # members: only the 9 pF part matches the row's declared load.
    ReviewedPart(
        identity="nx3215sa-32.768k-std-mua-9",
        family="crystal-3215",
        package="NDK NX3215SA 3.2 x 1.5 mm two-pad SMD crystal, 9 pF load",
        bundle="kicad-standard",
        symbol="Device:Crystal",
        footprint="Crystal:Crystal_SMD_3215-2Pin_3.2x1.5mm",
        physical_features=frozenset({"crystal", "crystal-3215"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8588948980885827584",
        ),
        lcsc="C519280",
        operating_limits={
            "frequency_khz": 32.768,
            "load_capacitance_pf": 9.0,
            "tolerance_ppm": 20.0,
            "temperature_min_c": -40.0,
            "temperature_max_c": 85.0,
        },
    ),
    ReviewedPart(
        identity="rc0603fr-07100kl",
        family="resistor-0603",
        package="YAGEO RC series 0603 (1608 metric) thick-film resistor",
        bundle="kicad-standard",
        symbol="Device:R",
        footprint="Resistor_SMD:R_0603_1608Metric",
        physical_features=frozenset({"resistor-0603"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8755823835092664320",
        ),
        lcsc="C14675",
        operating_limits={
            "resistance_ohm": 100000.0,
            "tolerance_fraction": 0.01,
            "power_w": 0.1,
            "voltage_v": 75.0,
            "temperature_min_c": -55.0,
            "temperature_max_c": 155.0,
        },
    ),
    ReviewedPart(
        identity="rvt1h220m0605 22uf 50v",
        family="electrolytic-capacitor",
        package=(
            "DMBJ RVT series SMD aluminium electrolytic, D6.3 x L5.4 mm; the row "
            "asserts this catalog spelling"
        ),
        bundle="kicad-standard",
        symbol="Device:C_Polarized",
        footprint="Capacitor_SMD:CP_Elec_6.3x5.4",
        physical_features=frozenset({"electrolytic-capacitor", "output-ripple-capacitor"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8590164184962412544",
        ),
        lcsc="C970664",
        operating_limits={
            "capacitance_uf": 22.0,
            "voltage_v": 50.0,
            "tolerance_fraction": 0.2,
            "endurance_h_at_105c": 2800.0,
            "temperature_min_c": -55.0,
            "temperature_max_c": 105.0,
        },
    ),
    # The dual-rail-supply row's sourcing note is this record's evidence: CIN1 is
    # ROQANG RVT2A100M0607 (LCSC C72482, assembly stock 121902 at review), the
    # same order code and 6.3 x 7.7 mm land pattern as the DMBJ-sourced row
    # (LCSC C970659) whose stock fails the assembly floor.  The catalog row for
    # C72482 carries 100 V, 10 uF, +/-20 %, 2000 h at 105 C, -40 to +105 C.
    ReviewedPart(
        identity="rvt2a100m0607",
        family="electrolytic-capacitor",
        package="ROQANG RVT series SMD aluminium electrolytic, D6.3 x L7.7 mm (LCSC C72482)",
        bundle="kicad-standard",
        symbol="Device:C_Polarized",
        footprint="Capacitor_SMD:CP_Elec_6.3x7.7",
        physical_features=frozenset({"electrolytic-capacitor", "input-bulk-capacitor"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8756924718023237632",
        ),
        lcsc="C72482",
        operating_limits={
            "capacitance_uf": 10.0,
            "voltage_v": 100.0,
            "tolerance_fraction": 0.2,
            "endurance_h_at_105c": 2000.0,
            "temperature_min_c": -40.0,
            "temperature_max_c": 105.0,
        },
    ),
    ReviewedPart(
        identity="smdri127-220mt",
        family="power-inductor",
        package="SXN SMDRI127 shielded SMD power inductor, 12.3 x 12.3 mm",
        bundle="kicad-standard",
        symbol="Device:L",
        footprint="Inductor_SMD:L_12x12mm_H8mm",
        physical_features=frozenset({"power-inductor", "buck-inductor", "shielded-inductor"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8588918807184756736",
        ),
        lcsc="C9905",
        operating_limits={
            "inductance_uh": 22.0,
            "tolerance_fraction": 0.2,
            "current_a": 3.6,
            "saturation_current_a": 7.0,
            "dc_resistance_ohm": 0.043,
        },
    ),
    ReviewedPart(
        identity="spz1cm221e08o00raxxx",
        family="electrolytic-capacitor",
        package=(
            "AISHI SPZ series radial through-hole polymer aluminium electrolytic, "
            "D6.3 x L8 mm, 2.5 mm pitch"
        ),
        bundle="kicad-standard",
        symbol="Device:C_Polarized",
        footprint="Capacitor_THT:CP_Radial_D6.3mm_P2.50mm",
        physical_features=frozenset(
            {"electrolytic-capacitor", "polymer-capacitor", "output-capacitor"}
        ),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8588887533229125632",
        ),
        lcsc="C122241",
        operating_limits={
            "capacitance_uf": 220.0,
            "voltage_v": 16.0,
            "tolerance_fraction": 0.2,
            "esr_ohm_at_100khz": 0.02,
            "ripple_current_a_at_100khz": 2.7,
            "temperature_min_c": -55.0,
            "temperature_max_c": 105.0,
        },
    ),
    ReviewedPart(
        identity="ss34",
        family="schottky-diode",
        package="MDD Microdiode SS34 SMA (DO-214AC) Schottky rectifier",
        bundle="kicad-standard",
        symbol="Device:D_Schottky",
        footprint="Diode_SMD:D_SMA",
        physical_features=frozenset({"schottky-diode", "rectifier-diode"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8586172667489079296",
        ),
        lcsc="C8678",
        operating_limits={
            "forward_current_a": 3.0,
            "reverse_voltage_v": 40.0,
            "forward_voltage_v": 0.55,
            "temperature_min_c": -55.0,
            "temperature_max_c": 125.0,
        },
    ),
    # The nrf52-beacon user_button group names the E-Switch TL3342 series and
    # LCSC C2886894 (its datasheet link) on this stock pair; the read-only
    # JLC/LCSC catalog row for C2886894 is TL3342F260QG, 5.2 x 5.2 mm four-pad
    # SPST-NO tactile switch.  "TL3342" alone is the series designation, so
    # _DEVICE_MEMBERS routes that request here instead of the stock
    # kicad-tl3342-button land-pattern id, which is not orderable hardware.
    ReviewedPart(
        identity="tl3342f260qg",
        family="momentary-button",
        package="E-Switch TL3342 series four-pad SPST-NO SMD tactile switch, 5.2 x 5.2 mm",
        bundle="kicad-standard",
        symbol="Switch:SW_Push",
        footprint="Button_Switch_SMD:SW_SPST_TL3342",
        physical_features=frozenset({"momentary-button", "spst-switch", "tactile-switch"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://configured-product-images.s3.amazonaws.com/Datasheets/TL3342.pdf",
            "https://www.lcsc.com/datasheet/C2886894.pdf",
        ),
        lcsc="C2886894",
        operating_limits={
            "voltage_v": 12.0,
            "current_a": 0.05,
            "actuation_force_n": 2.6,
            "operating_life_cycles": 100000.0,
            "temperature_min_c": -20.0,
            "temperature_max_c": 70.0,
        },
    ),
    ReviewedPart(
        identity="kmr232ngulclfs",
        family="momentary-button",
        package="C&K KMR2 NG four-pad SPST-NO SMD tactile switch, 4.6 x 2.8 mm",
        bundle="kmr232ngulclfs",
        symbol="kmr232ngulclfs:KMR232NGULCLFS",
        footprint="kmr232ngulclfs:KMR232NGULCLFS",
        physical_features=frozenset({"momentary-button", "spst-switch", "tactile-switch"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://datasheet.lcsc.com/datasheet/pdf/b5da7fd4e81211d634f1332fb1486a1f.pdf",
            "https://www.lcsc.com/product-detail/C221681.html",
        ),
        lcsc="C221681",
        operating_limits={
            "voltage_v": 32.0,
            "current_a": 0.05,
            "power_va": 1.0,
            "minimum_voltage_v": 0.02,
            "ulc_min_current_a": 1e-6,
            "ulc_min_current_test_voltage_v": 1.8,
            "actuation_force_n": 3.0,
            "operating_life_cycles": 300000.0,
            "temperature_min_c": -40.0,
            "temperature_max_c": 85.0,
        },
    ),
    ReviewedPart(
        identity="wsl2512r1000fea",
        family="resistor-2512",
        package="Vishay WSL series 2512 (6332 metric) current-sense resistor",
        bundle="kicad-standard",
        symbol="Device:R",
        footprint="Resistor_SMD:R_2512_6332Metric",
        physical_features=frozenset({"resistor-2512", "current-sense-resistor"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8588893225277276160",
        ),
        lcsc="C844904",
        operating_limits={
            "resistance_ohm": 0.1,
            "tolerance_fraction": 0.01,
            "power_w": 1.0,
            "temperature_coefficient_ppm_per_c": 75.0,
        },
    ),
    ReviewedPart(
        identity="wsl2512r0220fea",
        family="resistor-2512",
        package="Vishay WSL series 2512 (6332 metric) current-sense resistor",
        bundle="kicad-standard",
        symbol="Device:R",
        footprint="Resistor_SMD:R_2512_6332Metric",
        physical_features=frozenset({"resistor-2512", "current-sense-resistor"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8589917278218592256",
        ),
        lcsc="C844081",
        operating_limits={
            "resistance_ohm": 0.022,
            "tolerance_fraction": 0.01,
            "power_w": 1.0,
            "temperature_coefficient_ppm_per_c": 75.0,
        },
    ),
    ReviewedPart(
        identity="c3225x7r1h106kt000e",
        family="capacitor-1210",
        package="TDK 1210 (3225 metric) X7R MLCC",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_SMD:C_1210_3225Metric",
        physical_features=frozenset({"capacitor", "capacitor-1210"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://datasheet.lcsc.com/datasheet/pdf/03dd569e57786ab73740ef12cd5c3bff.pdf?productCode=C432929",
        ),
        lcsc="C432929",
        operating_limits={
            "capacitance_f": 10e-6,
            "tolerance_fraction": 0.10,
            "voltage_max_v": 50.0,
            "temperature_min_c": -55.0,
            "temperature_max_c": 125.0,
        },
    ),
    ReviewedPart(
        identity="cga6p3x7r1e226mt000n",
        family="capacitor-1210",
        package="TDK 1210 (3225 metric) X7R MLCC",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_SMD:C_1210_3225Metric",
        physical_features=frozenset({"capacitor", "capacitor-1210"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://product.tdk.com/en/search/capacitor/ceramic/mlcc/info?part_no=CGA6P3X7R1E226M250AB",
        ),
        lcsc="C694521",
        operating_limits={
            "capacitance_f": 22e-6,
            "tolerance_fraction": 0.20,
            "voltage_max_v": 25.0,
            "temperature_min_c": -55.0,
            "temperature_max_c": 125.0,
        },
    ),
    ReviewedPart(
        identity="35svpf22m",
        family="polymer-capacitor",
        package="Panasonic SVPF C6, 6.3 mm diameter surface mount",
        bundle="kicad-standard",
        symbol="Device:C_Polarized",
        footprint="Capacitor_SMD:CP_Elec_6.3x5.9",
        physical_features=frozenset({"electrolytic-capacitor", "polymer-capacitor", "output-capacitor"}),
        contacts=("1", "2"),
        port_pins={"positive": "1", "negative": "2"},
        manufacturer_sources=("https://industrial.panasonic.com/cdbs/www-data/pdf/AAB8000/AAB8000C177.pdf",),
        lcsc="C88142",
        operating_limits={"capacitance_f": 22e-6, "tolerance_fraction": 0.20,
                          "voltage_max_v": 35.0, "temperature_min_c": -55.0,
                          "temperature_max_c": 105.0},
    ),
    # Exact native-reference pairs: the capacitor values below are nominal,
    # not effective capacitance under DC bias.  The header land is the owned
    # six-hole 1.02 mm drill revision, not the unmodified importer footprint.
    ReviewedPart(
        identity="grm155r61a106me11d",
        family="capacitor-0402",
        package="Murata 0402 (1005 metric) X5R MLCC",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_SMD:C_0402_1005Metric",
        physical_features=frozenset({"capacitor", "capacitor-0402"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://pim.murata.com/en-us/pim/details?partNum=GRM155R61A106ME11%23",
            "https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8588893771849748480",
        ),
        lcsc="C408132",
        operating_limits={"capacitance_f": 10e-6, "tolerance_fraction": 0.20,
                          "voltage_max_v": 10.0, "dielectric": "X5R"},
    ),
    ReviewedPart(
        identity="cl05a104ka5nnnc",
        family="capacitor-0402",
        package="Samsung Electro-Mechanics 0402 (1005 metric) X5R MLCC",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_SMD:C_0402_1005Metric",
        physical_features=frozenset({"capacitor", "capacitor-0402"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://product.samsungsem.com/mlcc/CL05A104KA5NNN.do",),
        lcsc="C100072",
        operating_limits={"capacitance_f": 100e-9, "tolerance_fraction": 0.10,
                          "voltage_max_v": 25.0, "dielectric": "X5R",
                          "temperature_min_c": -55.0, "temperature_max_c": 85.0},
    ),
    ReviewedPart(
        identity="cl10a105ka8nnnc",
        family="capacitor-0603",
        package="Samsung Electro-Mechanics 0603 (1608 metric) X5R MLCC",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_SMD:C_0603_1608Metric",
        physical_features=frozenset({"capacitor", "capacitor-0603"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://product.samsungsem.com/mlcc/CL10A105KA8NNN.do",),
        lcsc="C5673",
        operating_limits={"capacitance_f": 1e-6, "tolerance_fraction": 0.10,
                          "voltage_max_v": 25.0, "dielectric": "X5R",
                          "temperature_min_c": -55.0, "temperature_max_c": 85.0},
    ),
    ReviewedPart(
        identity="tps22918dbvr",
        family="slew-controlled-load-switch",
        package="Texas Instruments SOT-23-6 DBV0006A",
        bundle="tps22918dbvr",
        symbol="tps22918dbvr:TPS22918DBVR",
        footprint="tps22918dbvr:DBV0006A",
        physical_features=frozenset({"load-switch", "inrush-control"}),
        contacts=("1", "2", "3", "4", "5", "6"),
        manufacturer_sources=("https://www.ti.com/lit/ds/symlink/tps22918.pdf",),
        lcsc="C131941",
        operating_limits={"supply_min_v": 1.0, "supply_max_v": 5.5, "current_max_a": 2.0},
        port_pins={"input": "1", "gnd": "2", "enable": "3", "slew": "4", "discharge": "5", "output": "6"},
    ),
    ReviewedPart(
        identity="tps62162dsgr",
        family="synchronous-buck-regulator",
        package="Texas Instruments DSG0008A WSON-8, exposed ground pad",
        bundle="kicad-standard",
        symbol="Regulator_Switching:TPS62162DSG",
        footprint="Package_SON:WSON-8-1EP_2x2mm_P0.5mm_EP0.9x1.6mm",
        physical_features=frozenset({"regulator", "voltage-regulator", "switching-regulator", "buck-regulator"}),
        contacts=tuple(str(pin) for pin in range(1, 10)),
        manufacturer_sources=("https://www.ti.com/lit/ds/symlink/tps62162.pdf",),
        lcsc="C40256",
        operating_limits={"supply_min_v": 3.0, "supply_max_v": 17.0,
                          "output_voltage_v": 3.3, "rated_output_current_a": 1.0},
        port_pins={"power_ground": "1", "input": "2", "enable": "3", "analog_ground": "4",
                   "feedback": "5", "output_sense": "6", "switch_node": "7", "power_good": "8",
                   "exposed_ground": "9"},
        support_network={
            "topology": "buck-with-output-inductor",
            "reviewed_input_cap_mpns": ("CL21A106KAYNNNE",),
            "reference_output_cap_mpn": "EMK316BB7226ML-T",
            "reference_inductor_mpn": "FXL0630-2R2-M",
        },
    ),
    ReviewedPart(
        identity="cl05a105ka5nqnc",
        family="capacitor-0402",
        package="Samsung Electro-Mechanics 0402 (1005 metric) X5R MLCC",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_SMD:C_0402_1005Metric",
        physical_features=frozenset({"capacitor", "capacitor-0402"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://www.lcsc.com/datasheet/C52923.pdf",),
        lcsc="C52923",
        operating_limits={"capacitance_f": 1e-6, "tolerance_fraction": 0.10,
                          "voltage_max_v": 10.0, "dielectric": "X5R"},
    ),
    ReviewedPart(
        identity="grm188r60j226mea0d",
        family="capacitor-0603",
        package="Murata 0603 (1608 metric) X5R MLCC",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_SMD:C_0603_1608Metric",
        physical_features=frozenset({"capacitor", "capacitor-0603"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://pim.murata.com/en-us/pim/details?partNum=GRM188R60J226MEA0",),
        lcsc="C77042",
        operating_limits={"capacitance_f": 22e-6, "tolerance_fraction": 0.20,
                          "voltage_max_v": 6.3, "dielectric": "X5R"},
    ),
    ReviewedPart(
        identity="grm1885c1h102ja01d",
        family="capacitor-0603",
        package="Murata 0603 (1608 metric) C0G MLCC",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_SMD:C_0603_1608Metric",
        physical_features=frozenset({"capacitor", "capacitor-0603"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://pim.murata.com/en-us/pim/details?partNum=GRM1885C1H102JA01",),
        lcsc="C77026",
        operating_limits={"capacitance_f": 1e-9, "tolerance_fraction": 0.05,
                          "voltage_max_v": 50.0, "dielectric": "C0G"},
    ),
    ReviewedPart(
        identity="rc0603fr-07499rl",
        family="resistor-0603",
        package="Yageo RC 0603 (1608 metric) thick-film resistor",
        bundle="kicad-standard",
        symbol="Device:R",
        footprint="Resistor_SMD:R_0603_1608Metric",
        physical_features=frozenset({"resistor-0603"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://yageogroup.com/component-documentation/download/specsheet/RC0603FR-07499RL",),
        lcsc="C137714",
        operating_limits={"resistance_ohm": 499.0, "tolerance_fraction": 0.01,
                          "power_w": 0.1, "voltage_v": 75.0},
    ),
    ReviewedPart(
        identity="cl21a106kaynnne",
        family="capacitor-0805",
        package="Samsung Electro-Mechanics 0805 (2012 metric) X5R MLCC",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_SMD:C_0805_2012Metric",
        physical_features=frozenset({"capacitor", "capacitor-0805"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8579706853615591424",),
        lcsc="C15850",
        operating_limits={"capacitance_f": 10e-6, "tolerance_fraction": 0.10,
                          "voltage_max_v": 25.0, "dielectric": "X5R",
                          "temperature_min_c": -55.0, "temperature_max_c": 85.0},
    ),
    ReviewedPart(
        identity="cl32a107mqvnnne", family="capacitor-1210",
        package="Samsung Electro-Mechanics 1210 X5R MLCC",
        bundle="kicad-standard", symbol="Device:C",
        footprint="Capacitor_SMD:C_1210_3225Metric",
        physical_features=frozenset({"capacitor", "capacitor-1210"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://www.lcsc.com/datasheet/C49066.pdf",),
        lcsc="C49066",
        operating_limits={"capacitance_f": 100e-6, "tolerance_fraction": 0.20,
                          "voltage_max_v": 6.3, "dielectric": "X5R"},
    ),
    ReviewedPart(
        identity="cl31b106kbhnnne",
        family="capacitor-1206",
        package="Samsung Electro-Mechanics 1206 (3216 metric) X7R MLCC",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_SMD:C_1206_3216Metric",
        physical_features=frozenset({"capacitor", "capacitor-1206"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://product.samsungsem.com/mlcc/CL31B106KBHNNN.do",),
        lcsc="C89632",
        operating_limits={"capacitance_f": 10e-6, "tolerance_fraction": 0.10,
                          "voltage_max_v": 50.0, "dielectric": "X7R",
                          "temperature_min_c": -55.0, "temperature_max_c": 125.0},
    ),
    ReviewedPart(
        identity="cl31b106kbhnfne",
        family="capacitor-1206",
        package="Samsung Electro-Mechanics 1206 (3216 metric) X7R MLCC",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_SMD:C_1206_3216Metric",
        physical_features=frozenset({"capacitor", "capacitor-1206"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://product.samsungsem.com/mlcc/CL31B106KBHNFN.do",),
        lcsc="C913957",
        operating_limits={"capacitance_f": 10e-6, "tolerance_fraction": 0.10,
                          "voltage_max_v": 50.0, "dielectric": "X7R",
                          "temperature_min_c": -55.0, "temperature_max_c": 125.0},
    ),
    ReviewedPart(
        identity="68000-406hlf",
        family="pin-header",
        package="Amphenol ICC BergStik 1x6 vertical through-hole header, 2.54 mm pitch",
        bundle="amphenol-68000-406hlf",
        symbol="Connector_Generic:Conn_01x06",
        footprint="amphenol-68000-406hlf:HDR-TH_6P-P2.54-V-M-1",
        physical_features=frozenset({"connector", "header", "pin-header", "male", "single-row", "through-hole"}),
        contacts=("1", "2", "3", "4", "5", "6"),
        manufacturer_sources=("https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8588895884876242944",),
        lcsc="C178289",
        operating_limits={"pitch_mm": 2.54, "positions": 6},
    ),
    ReviewedPart(
        identity="grm31cr71h475ka12l",
        family="capacitor-1206",
        package="Murata 1206 (3216 metric) X7R MLCC",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_SMD:C_1206_3216Metric",
        physical_features=frozenset({"capacitor", "capacitor-1206"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8588893061610393600",),
        lcsc="C77096",
        operating_limits={"capacitance_f": 4.7e-6, "tolerance_fraction": 0.10, "voltage_max_v": 50.0},
    ),
    ReviewedPart(
        identity="grm31cr71e106ka12l",
        family="capacitor-1206",
        package="Murata 1206 (3216 metric) X7R MLCC",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_SMD:C_1206_3216Metric",
        physical_features=frozenset({"capacitor", "capacitor-1206"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8588932779736240128",),
        lcsc="C77093",
        operating_limits={"capacitance_f": 10e-6, "tolerance_fraction": 0.10, "voltage_max_v": 25.0},
    ),
    ReviewedPart(
        identity="cl31a476mqhnnne",
        family="capacitor-1206",
        package="Samsung Electro-Mechanics 1206 (3216 metric) X5R MLCC",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_SMD:C_1206_3216Metric",
        physical_features=frozenset({"capacitor", "capacitor-1206"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8586178714988662784",),
        lcsc="C68361",
        operating_limits={"capacitance_f": 47e-6, "tolerance_fraction": 0.20, "voltage_max_v": 6.3},
    ),
    ReviewedPart(
        identity="hgc1210r5476m250nsvk",
        family="capacitor-1210",
        package="Chinocera 1210 (3225 metric) X5R MLCC",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_SMD:C_1210_3225Metric",
        physical_features=frozenset({"capacitor", "capacitor-1210"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8590905388357402624",),
        lcsc="C7432791",
        operating_limits={"capacitance_f": 47e-6, "tolerance_fraction": 0.20, "voltage_max_v": 25.0},
    ),
    ReviewedPart(
        identity="emk316bb7226ml-t",
        family="capacitor-1206",
        package="Taiyo Yuden 1206 (3216 metric) X7R MLCC",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_SMD:C_1206_3216Metric",
        physical_features=frozenset({"capacitor", "capacitor-1206"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8590166435147653120",),
        lcsc="C385906",
        operating_limits={"capacitance_f": 22e-6, "tolerance_fraction": 0.20, "voltage_max_v": 16.0},
    ),
    ReviewedPart(
        identity="msase31lbb7226mtna01",
        family="capacitor-1206",
        package="Taiyo Yuden 1206 X7R MLCC",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_SMD:C_1206_3216Metric",
        physical_features=frozenset({"capacitor", "capacitor-1206"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://ds.yuden.co.jp/TYCOMPAS/or/detail?pn=MSASE31LBB7226MTNA01&u=M",),
        operating_limits={"capacitance_f": 22e-6, "tolerance_fraction": 0.20, "voltage_max_v": 16.0},
    ),
    ReviewedPart(
        identity="c0805c475k4ractu",
        family="capacitor-0805",
        package="KEMET 0805 X7R MLCC",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_SMD:C_0805_2012Metric",
        physical_features=frozenset({"capacitor", "capacitor-0805"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://www.digikey.com/en/products/detail/kemet/C0805C475K4RACTU/3317621",),
        operating_limits={"capacitance_f": 4.7e-6, "tolerance_fraction": 0.10, "voltage_max_v": 16.0},
    ),
    ReviewedPart(
        identity="spz1am471e08o00raxxx",
        family="electrolytic-capacitor",
        package="AISHI SPZ radial through-hole polymer aluminium electrolytic, D6.3 x L8 mm, 2.5 mm pitch",
        bundle="kicad-standard",
        symbol="Device:C_Polarized",
        footprint="Capacitor_THT:CP_Radial_D6.3mm_P2.50mm",
        physical_features=frozenset({"electrolytic-capacitor", "polymer-capacitor", "input-bulk-capacitor"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8588887533371731968",),
        lcsc="C122242",
        operating_limits={
            "capacitance_uf": 470.0, "voltage_v": 10.0, "tolerance_fraction": 0.2,
            "esr_ohm_at_100khz": 0.02, "ripple_current_a_at_100khz": 3.5,
            "temperature_min_c": -55.0, "temperature_max_c": 105.0,
        },
    ),
    ReviewedPart(
        identity="spz1em681f14000raxxx",
        family="electrolytic-capacitor",
        package="AISHI SPZ radial through-hole polymer aluminium electrolytic, D8 x L14 mm, 3.5 mm pitch",
        bundle="kicad-standard",
        symbol="Device:C_Polarized",
        footprint="Capacitor_THT:CP_Radial_D8.0mm_P3.50mm",
        physical_features=frozenset({"electrolytic-capacitor", "polymer-capacitor", "output-capacitor"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8590224766033965057",),
        lcsc="C724708",
        operating_limits={
            "capacitance_uf": 680.0, "voltage_v": 25.0, "tolerance_fraction": 0.2,
            "esr_ohm_at_100khz": 0.02, "ripple_current_a_at_100khz": 3.4,
            "temperature_min_c": -55.0, "temperature_max_c": 105.0,
        },
    ),
    ReviewedPart(
        identity="1n5821rlg",
        family="schottky-diode",
        package="onsemi 1N5821RLG DO-201AD Schottky rectifier",
        bundle="kicad-standard",
        symbol="Device:D_Schottky",
        footprint="Diode_THT:D_DO-201AD_P15.24mm_Horizontal",
        physical_features=frozenset({"schottky-diode", "rectifier-diode"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8588887000547512320",),
        lcsc="C9119",
        operating_limits={"forward_current_a": 3.0, "reverse_voltage_v": 30.0, "forward_voltage_v": 0.5},
    ),
    ReviewedPart(
        identity="b340a-13-f",
        family="schottky-diode",
        package="Diodes Incorporated B340A-13-F SMA (DO-214AC) Schottky rectifier",
        bundle="kicad-standard",
        symbol="Device:D_Schottky",
        footprint="Diode_SMD:D_SMA",
        physical_features=frozenset({"schottky-diode", "rectifier-diode"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://www.diodes.com/datasheet/download/B340A.pdf",),
        lcsc="C85098",
        operating_limits={"forward_current_a": 3.0, "reverse_voltage_v": 40.0, "forward_voltage_v": 0.5},
    ),
    ReviewedPart(
        identity="6tpe100mazb", family="polymer-tantalum-capacitor",
        package="Panasonic TPE-B B2, 3.5 x 2.8 x 1.9 mm",
        bundle="kicad-standard", symbol="Device:C_Polarized",
        footprint="Capacitor_Tantalum_SMD:CP_EIA-3528-21_Kemet-B",
        physical_features=frozenset({"capacitor", "polarized-capacitor"}),
        contacts=("1", "2"), port_pins={"positive": "1", "negative": "2"},
        manufacturer_sources=(
            "https://media.digikey.com/pdf/Data%20Sheets/Panasonic%20Capacitors%20PDFs/TPE_Series_POSCAP_Rev02_Oct_2017.pdf",
        ),
        lcsc="C79109",
        operating_limits={
            "capacitance_f": 100e-6, "tolerance_fraction": 0.20,
            "voltage_max_v": 6.3, "initial_esr_max_ohm_at_100khz": 0.035,
        },
    ),
    # Exact Samsung reference sheet: 1.60 x 0.80 x 0.80 mm, 1 uF,
    # 50 V, X5R. Applied-bias capacitance and assembly qualification are
    # not established by the nominal value or the standard KiCad land.
    ReviewedPart(
        identity="cl10a105kb8nnnc", family="capacitor-0603",
        package="Samsung Electro-Mechanics 0603 (1608 metric) X5R MLCC",
        bundle="kicad-standard", symbol="Device:C",
        footprint="Capacitor_SMD:C_0603_1608Metric",
        physical_features=frozenset({"capacitor", "capacitor-0603"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://www1.futureelectronics.com/doc/Samsung%20Electro-Mechanics/CL10A105KB8NNNC.pdf",
            "https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8556213788459761664",
            "https://www.lcsc.com/product-detail/C15849.html",
        ),
        lcsc="C15849",
        operating_limits={"capacitance_f": 1e-6, "tolerance_fraction": 0.10, "voltage_max_v": 50.0},
    ),
    ReviewedPart(
        identity="cl10a225ko8nnnc", family="capacitor-0603",
        package="Samsung Electro-Mechanics 0603 X5R MLCC",
        bundle="kicad-standard", symbol="Device:C",
        footprint="Capacitor_SMD:C_0603_1608Metric",
        physical_features=frozenset({"capacitor", "capacitor-0603"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://www.lcsc.com/datasheet/C23630.pdf",),
        lcsc="C23630",
        operating_limits={"capacitance_f": 2.2e-6, "tolerance_fraction": 0.10, "voltage_max_v": 16.0},
    ),
    ReviewedPart(
        identity="c2012c0g1h153jt000n", family="capacitor-0805",
        package="TDK 0805 C0G MLCC",
        bundle="kicad-standard", symbol="Device:C",
        footprint="Capacitor_SMD:C_0805_2012Metric",
        physical_features=frozenset({"capacitor", "capacitor-0805"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://www.lcsc.com/datasheet/C445728.pdf",),
        lcsc="C445728",
        operating_limits={"capacitance_f": 15e-9, "tolerance_fraction": 0.05, "voltage_max_v": 50.0},
    ),
    ReviewedPart(
        identity="cl10c330jb8nnnc", family="capacitor-0603",
        package="Samsung Electro-Mechanics 0603 C0G MLCC",
        bundle="kicad-standard", symbol="Device:C",
        footprint="Capacitor_SMD:C_0603_1608Metric",
        physical_features=frozenset({"capacitor", "capacitor-0603"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://www.lcsc.com/datasheet/C1663.pdf",),
        lcsc="C1663",
        operating_limits={"capacitance_f": 33e-12, "tolerance_fraction": 0.05, "voltage_max_v": 50.0},
    ),
    ReviewedPart(
        identity="cl10b104ko8nnnc",
        family="capacitor-0603",
        package="Samsung Electro-Mechanics 0603 (1608 metric) X7R MLCC",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_SMD:C_0603_1608Metric",
        physical_features=frozenset({"capacitor", "capacitor-0603"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8586178403602587648",),
        lcsc="C66501",
        operating_limits={"capacitance_f": 100e-9, "tolerance_fraction": 0.10, "voltage_max_v": 16.0},
    ),
    ReviewedPart(
        identity="cl10b473kb8nnnc",
        family="capacitor-0603",
        package="Samsung Electro-Mechanics 0603 (1608 metric) X7R MLCC",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_SMD:C_0603_1608Metric",
        physical_features=frozenset({"capacitor", "capacitor-0603"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8579707009123745792",),
        lcsc="C1622",
        operating_limits={"capacitance_f": 47e-9, "tolerance_fraction": 0.10, "voltage_max_v": 50.0},
    ),
    ReviewedPart(
        identity="cc0603krx7r8bb334",
        family="capacitor-0603",
        package="YAGEO 0603 (1608 metric) X7R MLCC",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_SMD:C_0603_1608Metric",
        physical_features=frozenset({"capacitor", "capacitor-0603"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8755242233409363968",),
        lcsc="C107070",
        operating_limits={"capacitance_f": 330e-9, "tolerance_fraction": 0.10, "voltage_max_v": 25.0},
    ),
    ReviewedPart(
        identity="cl10b823kb8nnnc",
        family="capacitor-0603",
        package="Samsung Electro-Mechanics 0603 (1608 metric) X7R MLCC",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_SMD:C_0603_1608Metric",
        physical_features=frozenset({"capacitor", "capacitor-0603"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8588948172350115840",),
        lcsc="C318651",
        operating_limits={"capacitance_f": 82e-9, "tolerance_fraction": 0.10, "voltage_max_v": 50.0},
    ),
    ReviewedPart(
        identity="cl10c390jb81pnc",
        family="capacitor-0603",
        package="Samsung Electro-Mechanics 0603 (1608 metric) C0G MLCC",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_SMD:C_0603_1608Metric",
        physical_features=frozenset({"capacitor", "capacitor-0603"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8590224160770056192",),
        lcsc="C472792",
        operating_limits={"capacitance_f": 39e-12, "tolerance_fraction": 0.05, "voltage_max_v": 50.0},
    ),
    ReviewedPart(
        identity="cga3e2c0g1h152jt0y0n",
        family="capacitor-0603",
        package="TDK 0603 (1608 metric) C0G MLCC",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_SMD:C_0603_1608Metric",
        physical_features=frozenset({"capacitor", "capacitor-0603"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8588933980334383104",),
        lcsc="C694221",
        operating_limits={"capacitance_f": 1.5e-9, "tolerance_fraction": 0.05, "voltage_max_v": 50.0},
    ),
    ReviewedPart(
        identity="grm188z71e225ke43d",
        family="capacitor-0603",
        package="Murata 0603 (1608 metric) X7R MLCC",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_SMD:C_0603_1608Metric",
        physical_features=frozenset({"capacitor", "capacitor-0603"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8588932123391119360",),
        lcsc="C415535",
        operating_limits={"capacitance_f": 2.2e-6, "tolerance_fraction": 0.10, "voltage_max_v": 25.0},
    ),
    ReviewedPart(
        identity="grm1885c1h222ja01j",
        family="capacitor-0603",
        package="Murata 0603 (1608 metric) C0G MLCC",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_SMD:C_0603_1608Metric",
        physical_features=frozenset({"capacitor", "capacitor-0603"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8551517156874334208",),
        lcsc="C2168957",
        operating_limits={"capacitance_f": 2.2e-9, "tolerance_fraction": 0.05, "voltage_max_v": 50.0},
    ),
    ReviewedPart(
        identity="cga3e2c0g1h821jt0y0n",
        family="capacitor-0603",
        package="TDK 0603 (1608 metric) C0G MLCC",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_SMD:C_0603_1608Metric",
        physical_features=frozenset({"capacitor", "capacitor-0603"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://jlcpcb.com/api/file/downloadByFileSystemAccessId/8588934303157243904",),
        lcsc="C694499",
        operating_limits={"capacitance_f": 820e-12, "tolerance_fraction": 0.05, "voltage_max_v": 50.0},
    ),
)

# These unbranded stock pairs are accepted only when no MPN is asserted.
# They evidence a finite, exact KiCad land-pattern/symbol contract; they are
# not manufacturer substitutions or a basis for inferring a part family.
_STOCK_COMMON_PARTS: tuple[ReviewedPart, ...] = (
    ReviewedPart(
        identity="kicad-resistor-0603",
        family="resistor-0603",
        package="0603 (1608 metric) two-pad resistor",
        bundle="kicad-standard",
        symbol="Device:R",
        footprint="Resistor_SMD:R_0603_1608Metric",
        physical_features=frozenset({"resistor-0603"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://gitlab.com/kicad/libraries/kicad-footprints",),
    ),
    ReviewedPart(
        identity="kicad-resistor-1210",
        family="resistor-1210",
        package="1210 (3225 metric) two-pad resistor",
        bundle="kicad-standard",
        symbol="Device:R",
        footprint="Resistor_SMD:R_1210_3225Metric",
        physical_features=frozenset({"resistor-1210"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://gitlab.com/kicad/libraries/kicad-footprints",),
    ),
    ReviewedPart(
        identity="kicad-capacitor-0603",
        family="capacitor-0603",
        package="0603 (1608 metric) two-pad capacitor",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_SMD:C_0603_1608Metric",
        physical_features=frozenset({"capacitor-0603"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://gitlab.com/kicad/libraries/kicad-footprints",),
    ),
    ReviewedPart(
        identity="kicad-led-0603",
        family="led-0603",
        package="0603 (1608 metric) two-pad LED",
        bundle="kicad-standard",
        symbol="Device:LED",
        footprint="LED_SMD:LED_0603_1608Metric",
        physical_features=frozenset({"led-0603"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://gitlab.com/kicad/libraries/kicad-symbols",
            "https://gitlab.com/kicad/libraries/kicad-footprints",
        ),
    ),
    ReviewedPart(
        identity="kicad-testpoint-pad-d1mm",
        family="test-point",
        package="1.00 mm single-pad test point",
        bundle="kicad-standard",
        symbol="Connector:TestPoint",
        footprint="TestPoint:TestPoint_Pad_D1.0mm",
        physical_features=frozenset({"test-point"}),
        contacts=("1",),
        manufacturer_sources=(
            "https://gitlab.com/kicad/libraries/kicad-symbols",
            "https://gitlab.com/kicad/libraries/kicad-footprints",
        ),
    ),
    ReviewedPart(
        identity="kicad-tl3342-button",
        family="momentary-button",
        package="TL3342-pattern four-pad SPST momentary button",
        bundle="kicad-standard",
        symbol="Switch:SW_Push",
        footprint="Button_Switch_SMD:SW_SPST_TL3342",
        physical_features=frozenset({"momentary-button", "spst-switch"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://gitlab.com/kicad/libraries/kicad-symbols",
            "https://gitlab.com/kicad/libraries/kicad-footprints",
        ),
    ),
    # 0402 passives and the installed SMD crystal land patterns.  These are
    # stock land-pattern contracts only: no manufacturer identity is asserted,
    # exactly like the 0603 entries above.  The 2.0 x 1.6 mm body ships as a
    # four-pad land pattern in the installed KiCad library (case pads 3 and 4
    # are not signal contacts) and that is the id registered below; the 2-pin
    # 2.0 x 1.6 mm id does not exist there and is deliberately NOT registered,
    # because it would name a library id that cannot be resolved.  The 2-pin
    # 3.2 x 1.5 mm body does exist and the lfxo NX3215SA uses it.
    ReviewedPart(
        identity="kicad-resistor-0402",
        family="resistor-0402",
        package="0402 (1005 metric) two-pad resistor",
        bundle="kicad-standard",
        symbol="Device:R",
        footprint="Resistor_SMD:R_0402_1005Metric",
        physical_features=frozenset({"resistor-0402"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://gitlab.com/kicad/libraries/kicad-footprints",),
    ),
    ReviewedPart(
        identity="kicad-capacitor-0402",
        family="capacitor-0402",
        package="0402 (1005 metric) two-pad capacitor",
        bundle="kicad-standard",
        symbol="Device:C",
        footprint="Capacitor_SMD:C_0402_1005Metric",
        physical_features=frozenset({"capacitor-0402"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://gitlab.com/kicad/libraries/kicad-footprints",),
    ),
    ReviewedPart(
        identity="kicad-inductor-0402",
        family="inductor-0402",
        package="0402 (1005 metric) two-pad inductor",
        bundle="kicad-standard",
        symbol="Device:L",
        footprint="Inductor_SMD:L_0402_1005Metric",
        physical_features=frozenset({"inductor-0402"}),
        contacts=("1", "2"),
        manufacturer_sources=("https://gitlab.com/kicad/libraries/kicad-footprints",),
    ),
    ReviewedPart(
        identity="kicad-crystal-3215-2pin",
        family="crystal-3215",
        package="3.2 x 1.5 mm two-pin SMD crystal land pattern",
        bundle="kicad-standard",
        symbol="Device:Crystal",
        footprint="Crystal:Crystal_SMD_3215-2Pin_3.2x1.5mm",
        physical_features=frozenset({"crystal", "crystal-3215"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://gitlab.com/kicad/libraries/kicad-symbols",
            "https://gitlab.com/kicad/libraries/kicad-footprints",
        ),
    ),
    ReviewedPart(
        identity="kicad-crystal-2016-4pin",
        family="crystal-2016",
        package=(
            "2.0 x 1.6 mm four-pad SMD crystal land pattern; pads 3 and 4 are "
            "the case pads, not signal contacts"
        ),
        bundle="kicad-standard",
        symbol="Device:Crystal",
        footprint="Crystal:Crystal_SMD_2016-4Pin_2.0x1.6mm",
        physical_features=frozenset({"crystal", "crystal-2016"}),
        contacts=("1", "2"),
        manufacturer_sources=(
            "https://gitlab.com/kicad/libraries/kicad-symbols",
            "https://gitlab.com/kicad/libraries/kicad-footprints",
        ),
        support_network={
            "case_pads": ("3", "4"),
            "case_pads_are_no_connect": True,
        },
    ),
    # A mounting hole is a bare-board feature, never orderable hardware: it is
    # registered only on the no-MPN path (an asserted MPN cannot reach this
    # tuple) and carries the reviewed mounting-hole feature the geometry gate
    # reads.  It asserts no manufacturer identity and no electrical contact.
    ReviewedPart(
        identity="kicad-mounting-hole-3.2mm-m3",
        family="mounting-hole",
        package="3.2 mm non-plated M3 mounting hole",
        bundle="kicad-standard",
        symbol="Mechanical:MountingHole",
        footprint="MountingHole:MountingHole_3.2mm_M3",
        physical_features=frozenset({"mounting-hole"}),
        contacts=(),
        manufacturer_sources=("https://gitlab.com/kicad/libraries/kicad-footprints",),
    ),
)

_STOCK_TERMINAL_SYMBOL_RE = re.compile(r"Connector:Screw_Terminal_01x(?P<pins>\d{2})")
# The installed KiCad library zero-pads the pole count in the footprint name
# ("..._1x03_P5.00mm") while the symbol uses two digits as well, so the two
# counts are captured independently and compared numerically rather than by a
# textual backreference.
_STOCK_TERMINAL_FOOTPRINT_RE = re.compile(
    r"TerminalBlock_Phoenix:TerminalBlock_Phoenix_MKDS-1,5-"
    r"(?P<positions>\d+)_1x(?P<pins>\d+)_P5\.00mm_Horizontal"
)

_STOCK_HEADER_SYMBOL_RE = re.compile(
    r"Connector_Generic:Conn_(?P<rows>01|02)x(?P<pins>\d{2})"
    r"(?:_(?:Odd_Even|Counter_Clockwise))?"
)
_STOCK_HEADER_FOOTPRINT_RE = re.compile(
    r"Connector_Pin(?P<kind>Header|Socket)_2\.54mm:"
    r"Pin(?P=kind)_(?P<rows>1|2)x(?P<pins>\d{2})_P2\.54mm_Vertical"
)

# The Arduino Uno shield template emits exactly these pin-socket pairs for its
# four stacking connectors (form_factors._ARDUINO_UNO_SHIELD.fixed_connectors,
# realized by lowering._connector's female branch: digital_high 1x10,
# digital_low 1x08, power 1x08, analog 1x06).  A pin socket in that template IS
# the stacking interface the shield brief asks for, so these three pairs carry
# the reviewed stacking-header feature.  A generic 2.54 mm socket does not.
_ARDUINO_SHIELD_STACKING_PAIRS = frozenset(
    {
        (
            "Connector_Generic:Conn_01x10",
            "Connector_PinSocket_2.54mm:PinSocket_1x10_P2.54mm_Vertical",
        ),
        (
            "Connector_Generic:Conn_01x08",
            "Connector_PinSocket_2.54mm:PinSocket_1x08_P2.54mm_Vertical",
        ),
        (
            "Connector_Generic:Conn_01x06",
            "Connector_PinSocket_2.54mm:PinSocket_1x06_P2.54mm_Vertical",
        ),
    }
)


# The physical features each stock pattern record below can carry. They live here, not
# inline in the builder, because reviewed_feature_vocabulary() (and through it the
# realizable-class gate) must know every feature a reviewed record can carry without
# re-deriving these regexes.
_TERMINAL_PATTERN_FEATURES = frozenset({"screw-terminal", "terminal-block", "power-connector"})
_HEADER_PATTERN_FEATURES = frozenset({"pin-header", "header"})
_STACKING_HEADER_FEATURE = "stacking-header"
_LED0805_PATTERN_FEATURES = frozenset({"led-0805"})


def _stock_library_physical_record(symbol: str, footprint: str) -> ReviewedPart | None:
    """Return an evidence-backed stock KiCad record for a canonical pair."""
    common = next(
        (
            candidate
            for candidate in _STOCK_COMMON_PARTS
            if candidate.symbol == symbol and candidate.footprint == footprint
        ),
        None,
    )
    if common is not None:
        return common

    terminal_symbol = _STOCK_TERMINAL_SYMBOL_RE.fullmatch(symbol)
    terminal_footprint = _STOCK_TERMINAL_FOOTPRINT_RE.fullmatch(footprint)
    if terminal_symbol and terminal_footprint:
        contacts_count = int(terminal_symbol["pins"])
        if contacts_count != int(terminal_footprint["pins"]) or not 2 <= contacts_count <= 12:
            return None
        return ReviewedPart(
            identity=f"kicad-phoenix-mkds-1,5-{contacts_count:02d}",
            family="screw-terminal",
            package=f"Phoenix MKDS-1,5 1x{contacts_count:02d}, 5.00 mm-pitch terminal",
            bundle="kicad-standard",
            symbol=symbol,
            footprint=footprint,
            physical_features=_TERMINAL_PATTERN_FEATURES,
            contacts=tuple(str(number) for number in range(1, contacts_count + 1)),
            manufacturer_sources=(
                "https://gitlab.com/kicad/libraries/kicad-symbols",
                "https://gitlab.com/kicad/libraries/kicad-footprints",
            ),
        )

    header_symbol = _STOCK_HEADER_SYMBOL_RE.fullmatch(symbol)
    header_footprint = _STOCK_HEADER_FOOTPRINT_RE.fullmatch(footprint)
    if header_symbol and header_footprint:
        rows = int(header_symbol["rows"])
        pins_per_row = int(header_symbol["pins"])
        contact_count = rows * pins_per_row
        if (
            rows != int(header_footprint["rows"])
            or pins_per_row != int(header_footprint["pins"])
            or not 1 <= contact_count <= 40
        ):
            return None
        contacts = tuple(str(number) for number in range(1, contact_count + 1))
        features = set(_HEADER_PATTERN_FEATURES)
        if (symbol, footprint) in _ARDUINO_SHIELD_STACKING_PAIRS:
            features.add(_STACKING_HEADER_FEATURE)
        return ReviewedPart(
            identity=f"kicad-{header_footprint['kind'].casefold()}-{header_symbol['rows']}x{header_symbol['pins']}",
            family="pin-header",
            package=f"2.54 mm {header_footprint['kind'].casefold()} {header_symbol['rows']}x{header_symbol['pins']}",
            bundle="kicad-standard",
            symbol=symbol,
            footprint=footprint,
            physical_features=frozenset(features),
            contacts=contacts,
            manufacturer_sources=(
                "https://gitlab.com/kicad/libraries/kicad-symbols",
                "https://gitlab.com/kicad/libraries/kicad-footprints",
            ),
        )
    if symbol == "Device:LED" and footprint == "LED_SMD:LED_0805_2012Metric":
        return ReviewedPart(
            identity="kicad-led-0805",
            family="led-0805",
            package="0805 (2012 metric) LED",
            bundle="kicad-standard",
            symbol=symbol,
            footprint=footprint,
            physical_features=_LED0805_PATTERN_FEATURES,
            contacts=("1", "2"),
            manufacturer_sources=(
                "https://gitlab.com/kicad/libraries/kicad-symbols",
                "https://gitlab.com/kicad/libraries/kicad-footprints",
            ),
        )
    return None


# Obligation classes the model names that the reviewed feature vocabulary spells differently. Only
# pairs verified to denote the same physical class belong here: `usb-connector` is a USB-A part, so
# it is deliberately NOT an alias for a USB-C demand; `opto-isolator` is not a `digital-isolator`.
#
# Both consumers of the reviewed vocabulary resolve a demanded class through this one map — the BOM
# work-unit obligation check and the §9.42 physical-realization commit gate — so a class can never be
# aliased in one gate and unknown in the other (three-position-selector-switch passed neither until
# it was aliased here).
_DEMANDED_CLASS_ALIASES: dict[str, frozenset[str]] = {
    **{key: frozenset({value}) for key, value in _PHYSICAL_FEATURE_SYNONYMS.items()},
    # The model's own shorthands for a class it names elsewhere in full.
    "fpc": frozenset({"fpc-connector"}),
    "header": frozenset({"pin-header", "pin-socket"}),
    "wireless-module": frozenset({"wifi-module"}),
    "selector": frozenset({"three-position-selector", "sp3t-selector"}),
    "usb-c-connector": frozenset({"usb-c-receptacle"}),
    "usb-a-connector": frozenset({"usb-a-receptacle", "usb-connector"}),
    "usb_c_receptacle": frozenset({"usb-c-receptacle"}),
    # The corpus names the DC input connector both ways; both denote the one
    # physical class the reviewed DC005 carries.  `dc-power-jack` is the LCSC
    # category spelling of the same part.
    "barrel-jack": frozenset({"barrel-jack-connector"}),
    "dc-barrel-jack": frozenset({"barrel-jack-connector"}),
    "dc-power-jack": frozenset({"barrel-jack-connector"}),
    "fpc-ffc-connector": frozenset({"fpc-connector", "ffc-connector"}),
    "voltage-regulator-ic": frozenset({"voltage-regulator"}),
    "status-led": frozenset({"indicator-led", "led-0603", "led-0805"}),
    "led": frozenset({"indicator-led", "led-0603", "led-0805"}),
    "power-led": frozenset({"indicator-led", "led-0603", "led-0805", "high-power-led"}),
    "power-screw-terminal": frozenset({"screw-terminal", "terminal-block", "screw-clamp-terminal"}),
    "binding-post-terminal": frozenset({"binding-post", "screw-clamp-terminal"}),
    "buck-converter-ic": frozenset({"buck-converter", "buck-regulator"}),
    # One physical class, two reviewed spellings: the LCSC category spelling `buck-converter`
    # (TPS5430/TPS54331/AP63203/AP63205) and the reviewed `buck-regulator` (TLV62569DBVR and
    # the AP63x parts) that `buck-converter-ic` above already equates. Held-out rp1
    # `stm32-four-adc-usb` (2026-09-30) classed the brief's TLV62569DBVR buck as
    # `buck-converter`; its reviewed record carries `buck-regulator`, so the design committed at
    # architecture and then died at BOM commit with `E_PHYSICAL_REALIZATION 'buck': requires 1
    # reviewed 'buck-converter' physical part(s), found 0` -- a class spelling, not a missing
    # part. Declaring the pair here is the one place every gate reads.
    "buck-converter": frozenset({"buck-converter", "buck-regulator"}),
    "thermocouple-input": frozenset({"thermocouple-converter"}),
    "high-side-load-switch": frozenset({"highside-switch"}),
    "opto-isolator": frozenset({"optocoupler"}),
    "lora-radio-module": frozenset({"lora-module", "spi-radio-module", "sx1276-module"}),
    "logic-input-header": frozenset({"header", "pin-header"}),
    "three-position-selector-switch": frozenset({"three-position-selector", "sp3t-selector"}),
    # The 2026-09-24 coverage audit (every `physical` obligation class across the
    # 2 826 saved states, joined with `has_reviewed_coverage`) found 190 demanded
    # classes with no carrier.  These are the ones that are a plain second spelling
    # of a class the library already implements, and that `reviewed_class_variants`
    # does NOT already repair (a class whose tokens are a superset of a reviewed
    # feature is told to use the reviewed name at the intent stage; an alias here
    # would suppress that repair and silently accept a looser demand).  Each target
    # below is verified to have at least one emittable record — an alias to a
    # feature with no symbol/footprint pair would turn the class's real-part
    # fallback into a permanent refusal, which is worse than the gap it closes.
    # The rest of the audit's list (jst-connector, and the device/board classes with
    # no reviewed carrier at all) is deliberately NOT aliased: no reviewed record
    # implements them, so the fallback is the honest route.
    "op-amp": frozenset({"operational-amplifier"}),
    "gpio-expander": frozenset({"io-expander", "i2c-gpio-expander"}),
    "gpio-expander-ic": frozenset({"io-expander", "i2c-gpio-expander"}),
    "dc-dc-converter": frozenset(
        {"buck-converter", "isolated-dc-dc-converter", "dual-output-dc-dc-converter"}
    ),
    "qwiic-receptacle": frozenset({"qwiic-connector"}),
    "uln2003-driver": frozenset({"darlington-array"}),
    "rs-485-transceiver": frozenset({"rs485-transceiver"}),
    "current-limiting-switch": frozenset({"current-limited-power-switch"}),
    "current-limiter": frozenset({"current-limited-power-switch"}),
    "load-switch": frozenset({"highside-switch"}),
    "selector-switch": frozenset({"three-position-selector", "sp3t-selector"}),
    "audio-jack-3p5mm": frozenset({"audio-jack-3-5mm"}),
    # The brief says "four 3.5 mm jacks"; the intent carries the class as `audio-jack-3-5mm`.
    # Without these two keys the count row cannot bind and the intent stage refuses a count it
    # can enforce, on a board that shipped (replay 2026-09-26: the top fully-committed
    # `intent_quantity_subject_unbound` group; Jev labelled 11 of 12 "already carries that class
    # under a different spelling" at 0.85-0.93).
    "3-5-mm-audio-jack": frozenset({"audio-jack-3-5mm"}),
    "audio-jack": frozenset({"audio-jack-3-5mm"}),
    "temperature-humidity-pressure-sensor": frozenset({"environmental-sensor", "i2c-sensor"}),
    # The A4988SETTR-T is a bipolar stepper motor driver; its reviewed record carries
    # `stepper-driver` as its ONLY physical feature, and a stepper driver IS a motor driver.
    # Live walkthrough (stepper-a4988, 2026-09-29): the architecture pinned the exact reviewed
    # part A4988SETTR-T in family `a4988-stepper-driver` and claimed `motor-driver`, but the raw
    # carrier lookup knew only the DRV8833, so the family-mismatch audit and §9.42 both refused a
    # board whose reviewed part implements the demand -- and pushed the model to a different
    # family it did not choose.
    "motor-driver": frozenset({"motor-driver", "stepper-driver"}),
    # A tactile button IS a momentary push button, and the reviewed records prove both spellings of
    # the same physical class: `ts-1088-ar02016` carries `tactile-button`, while the momentary
    # button our own RP2040/ESP32 recipes emit (`kicad-tl3342-button`, `tl3342f260qg`) carries
    # `momentary-button`. Without this, a demand for `tactile-button` could not be proven for the
    # button the compiler itself places (held-out rp2040-dual-adc-usb, all three trials:
    # `requires 1 reviewed 'tactile-button' physical part(s), found 0`).
    "tactile-button": frozenset({"tactile-button", "momentary-button"}),
    # The adjustment contract names a removable two-contact shunt in natural language; these
    # spellings all denote the reviewed header-plus-removable-shunt assembly, not a solder jumper.
    "removable-jumper": frozenset({"jumper"}),
    "two-pin-jumper": frozenset({"jumper"}),
    "2-pin-jumper": frozenset({"jumper"}),
    # An analog-to-digital converter *is* an ADC. The reviewed ADS1115IDGSR carries `adc` and
    # `i2c-adc` and nothing else, so a held-out brief that demands the class in full words got
    # `requires 1 real 'analog-to-digital-converter', found 0` on the very part it asked for
    # (measured: 9 saved states demand the full spelling, 6 demand `ads1115-adc`).
    "analog-to-digital-converter": frozenset({"adc", "i2c-adc"}),
    "analog-digital-converter": frozenset({"adc", "i2c-adc"}),
    "a/d-converter": frozenset({"adc", "i2c-adc"}),
    "ads1115-adc": frozenset({"adc", "i2c-adc"}),
    # The corpus also spells the same demand in full. The reviewed A4988SETTR-T carries
    # `stepper-driver`, and 30 saved states demand `stepper-motor-driver`; without this the
    # demand has no carrier at all and the parts stage can only refuse it.
    "stepper-motor-driver": frozenset({"stepper-driver", "motor-driver"}),
    "stepper-driver-ic": frozenset({"stepper-driver", "motor-driver"}),
    # `switch` is the writer's word for a board's own selector. The usb-pd-trigger brief asks for
    # a "switch-selectable" output and its reviewed part is SS13D07VG4 (family
    # `three-position-selector`); the stepper-a4988 brief names its microstep "DIP switches" and
    # its reviewed part is DSHP03TSGET (`dip-switch`). Both are switches. The momentary spellings
    # (`momentary-button`, `tactile-switch`, `spst-switch`) are deliberately NOT targets: a
    # momentary part cannot realize a generic `switch` demand that may have to latch, and those
    # momentary classes are already the targets of the `button`/`pushbutton` aliases.
    "switch": frozenset(
        {
            "switch",
            "three-position-selector",
            "sp3t-selector",
            "dip-switch",
            "three-channel-selector",
        }
    ),
    # The usb-a-power-splitter brief asks for "per-port current limiting"; the physical
    # realization is the reviewed TPS2553DBVR, which the library spells
    # `current-limited-power-switch` -- the same target as `current-limiting-switch` above.
    # `current-limiting-circuit` is the third spelling of that one class (the corpus's
    # per-port limiter rows), so it resolves to the same reviewed feature.
    "per-port-current-limiting": frozenset({"current-limited-power-switch"}),
    "current-limiting-circuit": frozenset({"current-limited-power-switch"}),
    # A plain `mosfet` demand (highside-switch-10a) is realized by the only reviewed MOSFET:
    # AONR21357, whose reviewed features are `p-channel-mosfet`/`highside-switch`. No n-channel
    # MOSFET is reviewed, so `mosfet` resolves to the one physical class the library carries.
    "mosfet": frozenset({"p-channel-mosfet"}),
    # The 2026-09-29 demanded-class scan (2 205 saved states, 10 169 `physical` obligation
    # occurrences, 264 distinct demanded classes) found the top uncovered classes are the
    # library's OWN reviewed part under a purpose name: the design pins the exact reviewed
    # part that implements the demand and the realization gate refuses it because the demand's
    # spelling resolves to no reviewed feature. Each target below is carried by an emittable
    # record (identity + symbol + footprint), named on the line, so the alias never turns a
    # class's real-part fallback into a permanent refusal; and each demand is realized by a
    # specific reviewed record through `reviewed_record_realizes_class`, never by a spelling
    # heuristic. Classes with no reviewed carrier (`snowman-shaped-board`, `qfn-56-package`,
    # `hang-hole`, `capacitive-touch-pad`, `ground-connector`, ...) are deliberately NOT
    # aliased: they are board fabrication features, package descriptors or wiring facts, not a
    # part the library carries.
    # -- QSPI NOR flash ----------------------------------------------------------
    "qspi-flash": frozenset({"flash-memory"}),
    "qspi-flash-memory": frozenset({"flash-memory"}),
    "qspi-nor-flash": frozenset({"flash-memory"}),
    # -- PCA9685PW,118: a 16-channel I2C PWM driver IC IS a servo/PWM driver -------
    "servo-driver-ic": frozenset({"pwm-driver", "i2c-pwm-driver"}),
    "servo-controller-ic": frozenset({"pwm-driver", "i2c-pwm-driver"}),
    "pwm-controller": frozenset({"pwm-driver", "i2c-pwm-driver"}),
    "pwm-controller-ic": frozenset({"pwm-driver", "i2c-pwm-driver"}),
    "pca9685-controller": frozenset({"pwm-driver", "i2c-pwm-driver"}),
    "pca9685-pwm-controller": frozenset({"pwm-driver", "i2c-pwm-driver"}),
    "pca9685-ic": frozenset({"pwm-driver", "i2c-pwm-driver"}),
    # -- MAX31855KASA+ (K-type thermocouple amplifier), ULN2003ADR (Darlington
    #    transistor array), PC817C-S (the one-word spelling of `opto-isolator`) ----
    "thermocouple-amplifier": frozenset({"thermocouple-converter"}),
    "thermocouple-amplifier-ic": frozenset({"thermocouple-converter"}),
    "k-type-thermocouple-input": frozenset({"thermocouple-converter"}),
    "optoisolator": frozenset({"optocoupler"}),
    "transistor-array": frozenset({"darlington-array"}),
    "smt-uln2003-driver": frozenset({"darlington-array"}),
    "smt-uln2003": frozenset({"darlington-array"}),
    # A relay's DRIVER is the ULN2003, not the relay: `smt-relay-driver` must not be repaired
    # to the `relay` variant (`srd-05vdc-sl-c`), which is the switched load.
    "smt-relay-driver": frozenset({"darlington-array"}),
    # The corpus's `driver-ic` is always the ULN2003ADR (the relay-quad/stepper briefs).
    "driver-ic": frozenset({"darlington-array"}),
    # -- DL-RFM95-868M (the library's only standalone radio module), NRF52840-QIAA-R
    "radio-module": frozenset({"sx1276-module", "lora-module", "spi-radio-module"}),
    "bluetooth-low-energy-radio": frozenset({"bluetooth-le-soc"}),
    "ble-radio": frozenset({"bluetooth-le-soc"}),
    # -- Connectors.  A motor's flying leads land on a wire-to-board header; the live
    #    stepper-a4988 run declared its requirement family `pin-header`, and the reviewed
    #    JST-PH (S2B-PH-SM4-TB) is `wire-to-board-connector`, so both must resolve rather
    #    than the token-subset rename to the generic `connector`.
    "motor-connector": frozenset({"pin-header", "wire-to-board-connector"}),
    # Qwiic is a 1.0 mm JST-SH 4-pin (SM04B-SRSS-TB), not a 0.1 in header: pre-empts the
    # `header` rename.
    "qwiic-header": frozenset({"qwiic-connector", "i2c-connector"}),
    # -- Passives.  A bare demand is under-specified, but every target IS that passive:
    #    Dayton LW18-50 (air-core), CD54-100M (power), kicad-inductor-0402, ERJ-3EKF1002V
    #    (resistor-0603), C0805C103J5GACTU, GRM188R71C104KA01D, MKP1848510924K2 (film).
    "inductor": frozenset(
        {
            "air-core-inductor",
            "power-inductor",
            "filter-inductor",
            "buck-inductor",
            "inductor-0402",
        }
    ),
    "resistor": frozenset(
        {
            "resistor-0603",
            "resistor-0402",
            "resistor-1206",
            "resistor-1210",
            "resistor-2512",
        }
    ),
    "capacitor": frozenset(
        {
            "capacitor-0603",
            "capacitor-0402",
            "capacitor-0805",
            "capacitor-1210",
            "film-capacitor",
            "timing-capacitor",
            "electrolytic-capacitor",
            "tantalum-capacitor",
        }
    ),
    "termination-resistor": frozenset({"resistor-0603", "resistor-1206"}),
    # -- Electromechanical.  The EC11 encoder carries an integrated push switch, so the
    #    demand must not be repaired to a momentary `push-button` (`yza-032-5.0w`); the
    #    SS13D07VG4 is a latching 3-position selector, not a momentary `switch`.
    "rotary-encoder-push-button": frozenset({"rotary-encoder"}),
    "three-position-switch": frozenset({"three-position-selector", "sp3t-selector"}),
    # -- MCU modules and power.  A module is the reviewed SoM (ESP32-C3-MINI-1 /
    #    ESP32-S3-WROOM-1 / NRF52840), not a bare `microcontroller` ATtiny.
    "microcontroller-module": frozenset(
        {"esp32-c3-module", "esp32-s3-module", "wifi-module", "bluetooth-le-soc"}
    ),
    # A brief that says only "an ESP32 module" names the family, not which SoC: any reviewed ESP32
    # module realizes it, and a reviewed wifi SoC that is not an ESP32 never does. Measured over the
    # live store: 4 designs demanded `esp32-module` and all 4 failed, because no record carried it.
    "esp32-module": frozenset({"esp32-c3-module", "esp32-s3-module"}),
    "isolated-power-supply": frozenset({"isolated-dc-dc-converter"}),
    "switching-regulator-ic": frozenset({"buck-regulator", "voltage-regulator"}),
    "buck-regulator-ic": frozenset({"buck-regulator"}),
    # -- Display, LED and power-path classes.
    "smt-i2c-oled": frozenset({"i2c-oled-display"}),
    "constant-current-driver": frozenset({"constant-current-led-driver"}),
    "pd-trigger-controller": frozenset({"usb-pd-controller"}),
    "per-port-current-limiter": frozenset({"current-limited-power-switch"}),
    # The space spelling (`0805 led`) resolves through `class_key` in
    # `canonical_physical_features`; this key carries the hyphenated one.
    "0805-led": frozenset({"led-0805"}),
    "warm-white-led-group": frozenset({"warm-white-led"}),
    # -- The CR2032 cell itself is off-board; the board carries its holder (BS-07-A1BJ001).
    "cr2032-holder": frozenset({"coin-cell-holder"}),
    "cr2032-battery-holder": frozenset({"coin-cell-holder"}),
}


def canonical_physical_features(feature: str) -> frozenset[str]:
    """The reviewed feature names a demanded obligation class may be realized by.

    The demand is the caller's own wording (a brief says "a three-position selector switch"); the
    reviewed vocabulary spells the class its own way. A class with no verified alias is itself.

    The lookup resolves through ``class_key`` -- the same fold (case, separators, a trailing
    plural per token) the rest of the vocabulary uses -- so a plural or space spelling reaches the
    alias key it denotes (``0805 led`` -> ``0805-led``) or the reviewed feature itself
    (``warm-white leds`` -> ``warm-white-led``). The caller's own spelling is kept alongside the
    folded one: two reviewed features differ from their folded key (``2.4ghz-antenna``,
    ``jst-xh connector``), and folding must never turn a demand the library already answers into
    an uncovered one.
    """
    raw = str(feature or "").strip().casefold()
    aliased = _DEMANDED_CLASS_ALIASES.get(raw)
    if aliased is not None:
        return aliased
    key = class_key(raw)
    if key and key != raw:
        aliased = _DEMANDED_CLASS_ALIASES.get(key)
        if aliased is not None:
            return aliased
        return frozenset({raw, key})
    return frozenset({raw})


def reviewed_record_realizes_class(record: ReviewedPart | None, component_class: str) -> bool:
    """Whether ONE reviewed record's own evidence implements a demanded obligation class.

    The library's records decide, never text similarity: a demand is realized when the record's
    reviewed family IS the class, or when any of the reviewed physical features the class
    resolves to (through :func:`canonical_physical_features`) is one the record carries. Both
    consumers of the vocabulary -- the architecture family audit and the §9.42 physical
    realization gate -- ask this one question, so a class can never be realized in one gate and
    unknown in the other.

    A record with no such evidence does not implement the class, whoever emitted it: known
    hardware must not become an unrelated component merely because its MPN and library assets
    resolve.
    """
    if record is None:
        return False
    key = str(component_class or "").strip().casefold()
    if not key:
        return False
    return record.family == key or bool(
        canonical_physical_features(key) & record.physical_features
    )


# A topology lowerer can prove only the physical class its independently
# regenerated graph implements.  This vocabulary is shared by the bounded BOM
# work-unit gate and canonical §9.42 commit validation; it is never inferred
# from resistor count, reference prefix, or private payload metadata.
_TRUSTED_LOWERER_PHYSICAL_WITNESSES = frozenset(
    {
        ("r2r-ladder@1", "resistorladder"),
        ("r2r-ladder@1", "resistornetwork"),
        # `r-2r-resistor-ladder` folds to `r2rresistorladder`, which the witness keys above
        # (exact normalised strings) do not match, so a demand spelled that way was refused a
        # topology the lowerer implements. The lowerer's own `families` gained the same two
        # spellings, so `lowerer_witnesses_physical_class` and `_FAMILIES` agree.
        ("r2r-ladder@1", "r2rresistorladder"),
        ("screw-terminal@1", "thermocoupleinput"),
        ("reverse-polarity-pmos@2", "reversepolarityprotection"),
        ("fused-power-distribution@1", "fusedpowerdistribution"),
        # A momentary-switch input builds its button: `_switch_input` emits the SW_Push symbol on
        # the tactile-button footprint, with the pull the requirement asks for. Live seed-43 run
        # (2026-09-25): the architecture stage refused `switch-input` for a `pushbutton`
        # obligation -- the class had just been researched and its carrier's family was
        # `pushbutton` -- and spent its repair rounds asking for that carrier, while the parts
        # stage then bound exactly this lowerer's SW1 and the board was right.
        ("switch-input@1", "pushbutton"),
        # The same lowerer emits a reviewed two-contact header for an adjustability obligation
        # whose mechanism is a removable jumper, plus the external pull that proves its open state.
        ("switch-input@1", "jumper"),
        # The adjustable RC filter builds its own trimmer: `_adjustable_rc_filter` emits the
        # reviewed 3296W-1-103LF (family `trim-potentiometer`, physical feature
        # `adjustable-resistor`) as its RV group. Live replay (2026-09-26): the architecture
        # stage refused requirement `rc_filter` -- "claims 'trim-potentiometer' but its family
        # 'adjustable-rc-lowpass' cannot realize it" -- on the passive RC low-pass breakout that
        # shipped, spending the repair round asking for a carrier the lowering already contains.
        ("adjustable-rc-lowpass@1", "trimpotentiometer"),
    }
)


def lowerer_witnesses_physical_class(lowerer_id: str, component_class: str) -> bool:
    """Whether a registered lowerer topology proves this exact physical class."""
    return (
        str(lowerer_id).strip().casefold(),
        re.sub(r"[^a-z0-9]+", "", str(component_class).casefold()),
    ) in _TRUSTED_LOWERER_PHYSICAL_WITNESSES


# Every physical feature a reviewed record can carry. Both consumers of the reviewed
# vocabulary — the BOM work-unit obligation check (_group_has_physical_feature) and the
# §9.42 physical-realization gate — match a demand against a record's physical_features,
# so this union is exactly the set of demands some reviewed part can satisfy.
#
# Researched records join the union (a class this pipeline answered for itself is covered from
# then on), and the result is recomputed when the record file changes rather than fixed at import:
# a class researched mid-run must be visible to the next check in the same process.
_VOCABULARY_CACHE: tuple[tuple[ReviewedPart, ...], frozenset[str]] | None = None


def reviewed_feature_vocabulary() -> frozenset[str]:
    """Every physical feature a reviewed record carries, researched records included."""
    global _VOCABULARY_CACHE
    researched = _researched_parts()
    if _VOCABULARY_CACHE is not None and _VOCABULARY_CACHE[0] is researched:
        return _VOCABULARY_CACHE[1]
    vocabulary = frozenset().union(
        _TERMINAL_PATTERN_FEATURES,
        _HEADER_PATTERN_FEATURES,
        _LED0805_PATTERN_FEATURES,
        {_STACKING_HEADER_FEATURE},
        *(
            part.physical_features
            for part in (
                *REVIEWED_PARTS,
                *_STANDARD_LIBRARY_PARTS,
                *_STOCK_COMMON_PARTS,
                *researched,
            )
        ),
    )
    _VOCABULARY_CACHE = (researched, vocabulary)
    return vocabulary


def realizable_physical_features(component_class: str) -> frozenset[str]:
    """The reviewed features that could satisfy a demanded obligation class.

    An empty result means NO reviewed part can implement the demanded class, so the
    demand is unsatisfiable wherever it is checked (`physical-obligation-unfulfilled`
    at BOM, `E_PHYSICAL_REALIZATION` at commit) and must be re-worded by the stage that
    wrote it, not discovered later as an unrepairable work-unit defect.
    """
    features = canonical_physical_features(component_class) & reviewed_feature_vocabulary()
    if features:
        return features
    # Match the exact-family branch of reviewed_record_realizes_class.
    # Do not rename a specific registered family to a broader feature or
    # add its name to the token vocabulary used for approximate suggestions.
    key = component_class.strip().casefold()
    if key and any(record.family == key and record.is_portable_candidate for record in reviewed_inventory()):
        return frozenset((key,))
    return features


#: Demanded classes whose reviewed parts are an array of interchangeable *positions* rather
#: than one indivisible commodity: an N-position terminal block IS N screw terminals, so a
#: count of the class counts contacts. Every other class realizes one unit per part whatever
#: its pin count (two ADS1115 are two parts; two JST-XH connectors are two connectors, not
#: their four contacts). The reviewed vocabulary carries exactly these as multi-position
#: blocks -- WJ126V-5.0-{02,03,04}P and the KiCad-stock MKDS-1,5 1x02..1x12 -- so a demand
#: of N terminals is realized by the N positions one block publishes, never by N parts.
_POSITION_ARRAY_FEATURES = frozenset(
    {"screw-terminal", "terminal-block", "screw-clamp-terminal", "binding-post"}
)


def class_counts_contacts(component_class: str) -> bool:
    """Whether a quantity demand on this class counts contacts, not whole parts.

    One question, one answer, for both count consumers -- the BOM work-unit obligation check
    and the §9.42 physical-realization gate -- so a count can never bind in one gate and
    dangle in the other.
    """
    return bool(canonical_physical_features(component_class) & _POSITION_ARRAY_FEATURES)


def reviewed_realization_units(record: ReviewedPart | None, component_class: str) -> int:
    """How many units of ``component_class`` ONE reviewed part realizes.

    A position-array terminal block realizes one unit per reviewed contact (a 4-position
    block is four screw terminals); every other part realizes exactly one unit, whatever
    its pin count. A record that publishes no contacts is one unit: the count is evidence
    the record itself carries, never inferred from a symbol name.
    """
    if not class_counts_contacts(component_class):
        return 1
    contacts = getattr(record, "contacts", ()) if record is not None else ()
    return len(contacts) if contacts else 1


def has_reviewed_coverage(component_class: str) -> bool:
    """Whether the reviewed library can answer for a demanded obligation class.

    False means no reviewed part carries the class: the demand is new ground, and every
    check that would otherwise demand reviewed evidence must fall back to
    :func:`resolved_part_evidence` instead of refusing it.
    """
    return bool(realizable_physical_features(component_class))


def _class_plural_singular(token: str) -> str:
    """``connectors`` -> ``connector``, ``terminals`` -> ``terminal``; ``bus`` stays ``bus``."""
    return token[:-1] if len(token) > 3 and token.endswith("s") and not token.endswith("ss") else token


def class_key(value: str) -> str:
    """Comparable key for a part class or a phrase that names one.

    Folds case, separators and a trailing plural "s" per token, so the model's natural
    spelling of a class compares equal to the class itself: "JST-XH connectors" and
    "screw terminals" key to "jst-xh-connector" and "screw-terminal".

    Deliberately does NOT fall back to token overlap or substring matching. A quantity
    row's subject is often a *property* of one part rather than a count of that part
    ("pins on the 0.1 inch header", "fpc/ffc connector contacts"): those share a token
    with the class but mean eight pins on one header, so a fuzzy rule would demand eight
    headers. A phrase whose key differs from every class key is reported to the writer
    instead (:func:`quantity_subject_binds` consumers), never guessed at.
    """
    text = re.sub(r"[^a-z0-9]+", "-", str(value).strip().casefold()).strip("-")
    return "-".join(_class_plural_singular(token) for token in text.split("-") if token)


#: Words a count's subject uses to describe a property OF something ("pins on the header",
#: "digits of the display") instead of naming a part class. A subject carrying one is the
#: writer's own property count: it never resolves to a class, and intent does not police it.
PROPERTY_PREPOSITIONS = frozenset({"of", "on", "in", "per", "for", "from", "within", "across"})


def _describes_a_property(subject: str) -> bool:
    tokens = set(re.findall(r"[a-z0-9]+", str(subject).casefold()))
    return bool(tokens & PROPERTY_PREPOSITIONS)


def quantity_subject_binds(subject: str, component_class: str) -> bool:
    """Whether a ``quantity`` row's subject names ``component_class``.

    Both consumers of a count (the BOM work-unit obligation check and the §9.42
    physical-realization gate) ask this one question, so a count can never bind in one
    gate and dangle in the other.
    """
    return quantity_class_for(subject, [component_class]) == component_class


def _alias_targets(value: str) -> frozenset[str]:
    """The reviewed classes a demanded-class spelling resolves to ("status led" -> led)."""
    key = class_key(value)
    targets: set[str] = set()
    for alias in (key, key.split("-")[-1]):
        for target in _DEMANDED_CLASS_ALIASES.get(alias, ()):
            targets.add(class_key(target))
    return frozenset(targets)


def quantity_class_for(subject: str, classes) -> str | None:
    """The ONE class in ``classes`` a quantity row's subject counts, else ``None``.

    Resolution order, most specific first:

    1. the same key -- case, separators and a trailing plural are folded ("screw terminals",
       "JST-XH connectors");
    2. the same reviewed class through the demanded-class alias map ("status led" and "led"
       both denote the reviewed LED classes).

    A subject that describes a property OF something ("pins on the 0.1 inch header") is never
    resolved through the alias map: its head noun names the container the property belongs to,
    not a class to count, so eight pins stay eight pins on one header. An ambiguous subject
    (two classes it could count) or one naming no class resolves to ``None``: the count binds
    to nothing, and the stage that wrote it is asked to name the class
    (``intent_quantity_subject_unbound``) rather than the pipeline guessing which class a
    count was for.
    """
    keys = class_key(subject)
    if not keys:
        return None
    exact = [value for value in classes if class_key(value) == keys]
    if len(exact) == 1:
        return exact[0]
    if exact:
        return None
    if _describes_a_property(subject):
        return None
    forms = {keys, *_alias_targets(subject)}
    matches = [
        value
        for value in classes
        if class_key(value) in forms or (_alias_targets(value) & forms)
    ]
    return matches[0] if len(matches) == 1 else None


#: How a reviewed supply limit domain reads in a message. A record names its supply domain
#: consistently, not identically: a logic part's `vin`/`input_voltage`, a motor driver's `vm`
#: (published as `motor_supply_*_v`).
_SUPPLY_DOMAIN_LABELS = {
    "motor_supply": "motor supply",
    "input_voltage": "input",
    "vin": "input",
    "vdd": "logic supply",
    "output_voltage": "output",
}


#: Which reviewed port carries each published limit domain. A record names its limit domain
#: and its supply port independently ("motor_supply_*_v" on "vm"; "supply_*_v" on "vdd"), so
#: the check maps the domain onto the port the record actually declares instead of trusting
#: either spelling alone. Ports the map does not know stay unrated: silence, never a guess.
_DOMAIN_PORT_CANDIDATES = {
    "motor_supply": ("vm", "motor_supply", "vs", "vmm"),
    "input_voltage": ("vin", "input", "input_positive"),
    "vin": ("vin", "input", "input_positive"),
    "input": ("vin", "input", "input_positive"),
    "supply": ("vdd", "vcc", "vin", "input", "vm", "vs"),
    "io_supply": ("vddio", "iovdd", "vdd", "vcc"),
    "output_voltage": ("vout", "output", "output_positive"),
}


def _record_field(record, name: str) -> dict:
    """A reviewed record's field, whether the caller holds the ``ReviewedPart`` or its ``vars()``."""
    value = record.get(name) if isinstance(record, dict) else getattr(record, name, None)
    return value if isinstance(value, dict) else {}


def reviewed_supply_voltage_limits(
    record,
) -> list[tuple[str, float | None, float | None]]:
    """Every supply domain a reviewed record publishes, as ``(label, min_v, max_v)``.

    Read straight from ``operating_limits`` so a record's own spelling reaches the checks:
    the DRV8833's ``motor_supply_min_v``/``motor_supply_max_v`` pair is exactly the fact that
    makes 18 V on its VM pin a fault, and the input-range check used to skip it because it
    only knew ``vin``/``input`` spellings. Sorted most restrictive first.
    """
    limits = _record_field(record, "operating_limits")
    rows: list[tuple[str, float | None, float | None]] = []
    for key, value in limits.items():
        if not str(key).endswith("_max_v"):
            continue
        try:
            maximum = float(value)
        except (TypeError, ValueError):
            continue
        domain = str(key)[: -len("_max_v")]
        try:
            minimum = float(limits[f"{domain}_min_v"])
        except (KeyError, TypeError, ValueError):
            minimum = None
        rows.append((_SUPPLY_DOMAIN_LABELS.get(domain, domain.replace("_", " ")), minimum, maximum))
    return sorted(rows, key=lambda row: (row[2], row[0]))


def reviewed_supply_port_limits(
    record,
) -> list[tuple[str, str, float | None, float | None]]:
    """``(port_key, label, min_v, max_v)`` for each rated supply domain the record also declares
    a port for. The record's ports decide which domain a rail is compared against, so a motor
    supply is checked against its motor rating rather than a logic rating."""
    limits = _record_field(record, "operating_limits")
    ports = _record_field(record, "port_pins")
    declared = {str(key).casefold(): str(key) for key in ports}
    rows: list[tuple[str, str, float | None, float | None]] = []
    for key, value in limits.items():
        if not str(key).endswith("_max_v"):
            continue
        domain = str(key)[: -len("_max_v")]
        try:
            maximum = float(value)
        except (TypeError, ValueError):
            continue
        port_key = next(
            (
                declared[candidate]
                for candidate in _DOMAIN_PORT_CANDIDATES.get(domain, ())
                if candidate in declared
            ),
            None,
        )
        if port_key is None:
            continue
        try:
            minimum = float(limits[f"{domain}_min_v"])
        except (KeyError, TypeError, ValueError):
            minimum = None
        label = _SUPPLY_DOMAIN_LABELS.get(domain, domain.replace("_", " "))
        rows.append((port_key, label, minimum, maximum))
    return sorted(rows, key=lambda row: (row[3], row[0]))


@lru_cache(maxsize=1)
def reviewed_class_heads() -> frozenset[str]:
    """The head nouns of the reviewed class vocabulary ("connector", "terminal", "led").

    A quantity subject ending in one of these reads as a part class ("JST-XH connectors",
    "3.5 mm audio jacks"); one that does not ("relay channels", "temperature settings") is a
    property or a design fact. The intent detector uses this to tell a lost part class from
    a count it should stay out of.
    """
    heads = set()
    for feature in reviewed_feature_vocabulary():
        key = class_key(feature)
        if key:
            heads.add(key.split("-")[-1])
    return frozenset(heads)


def resolved_part_evidence(*, mpn: str | None, symbol: str | None, footprint: str | None) -> bool:
    """Whether a BOM group is a real part that resolves, with no reviewed record.

    The evidence a demanded class the library has never covered is allowed to accept: an
    exact orderable identity (a named MPN, never a family label or a bare value) plus a
    symbol whose pin inventory resolves and a footprint to draw it with. A new part
    category is then built from a real part — the same standard the pipeline already
    applies to a part's declared wiring — instead of being refused.
    """
    if (
        not str(mpn or "").strip()
        or not str(symbol or "").strip()
        or not str(footprint or "").strip()
    ):
        return False
    # Local import: the symbol pinout layer sits above this one.
    from kicraft.design.synthesis.symbol_pinout import SymbolNotFoundError, lookup_pins

    try:
        pins = lookup_pins(str(symbol))
    except (SymbolNotFoundError, ValueError, OSError):
        return False
    return bool(pins.get("pins"))


def _class_tokens(value: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", str(value).strip().casefold()))


# Tokens that name a fact about the board or its wiring rather than a physical class: a bus
# ("i2c-interface"), a board format ("arduino-uno-format-board"), a package style, a
# printed-copper feature ("thermal-via-copper-pour"), a region/section label
# ("base-led-section"), a net-level connection ("vbus-connection"), a dielectric property
# ("isolation-barrier"), or a switchable network named by its function
# ("switchable-can-termination"). A demand carrying one belongs in constraints, a
# `fabrication` row, or a `negative` row instead.
#
# Every token below is safe only because the caller first proves the class is unrealizable:
# `class_is_not_a_part` is consulted AFTER `realizable_physical_features`, so a reviewed part
# that legitimately carries one of these words stays a part class (`thermal-pad` is the
# AONR21357's own land; `mounting-hole` is a reviewed mechanical part). The list is a
# vocabulary of readings, never a filter on its own.
_NOT_A_PART_CLASS_TOKENS = frozenset(
    {
        "interface",
        "bus",
        "protocol",
        "format",
        "outline",
        "layout",
        "shape",
        "package",
        "footprint",
        "pour",
        "plane",
        "via",
        "vias",
        "net",
        "netlist",
        # A region or section of the board, said as a label ("base-led-section",
        # "analog-region"): the place the parts go, never a part.
        "section",
        "region",
        # A net-level wiring fact ("vbus-connection", "cc-signal-connection"): the wiring stage
        # draws it, and no BOM line implements it. `connector` is deliberately absent.
        "connection",
        # A dielectric/clearance property of the build ("isolation-barrier",
        # "galvanic-isolation"). `isolated` is deliberately absent: an isolated converter and a
        # digital isolator are real parts.
        "isolation",
        "barrier",
        # A network named by what it does rather than by the parts that build it
        # ("switchable-can-termination", "switchable-termination-network"). `termination` alone
        # is deliberately absent: a termination resistor and a termination switch are parts.
        "switchable",
    }
)


def class_is_not_a_part(component_class: str) -> tuple[str, ...]:
    """The tokens that mark a demanded class as a board/wiring fact, not a part class."""
    return tuple(sorted(_class_tokens(component_class) & _NOT_A_PART_CLASS_TOKENS))


# Tokens naming the *source* of power rather than a part the board places: a pack, a cell, a bare
# battery. The board carries the mate -- a holder, a connector, a terminal -- and the source stays
# off-board, so no placed part can ever implement the demand. The real-part fallback cannot rescue
# it either: the group that honestly implements the input is a generic header or terminal, and a
# generic lowerer group carries no MPN to prove. Live run KC-5CNKJ3 asked a 2S Li-ion pack's BOM
# unit for `battery-pack` and exhausted all four attempts on it, while the corpus's battery-input
# designs that pass carry no such obligation at all -- the connector requirement alone.
_OFF_BOARD_SOURCE_TOKENS = frozenset(
    {"battery", "batteries", "cell", "cells", "pack", "packs", "accumulator"}
)

#: Tokens that name the board-side *mate* of a source rather than the source itself.
_SOURCE_MATE_TOKENS = frozenset(
    {
        "holder",
        "socket",
        "connector",
        "receptacle",
        "terminal",
        "clip",
        "tray",
        "retainer",
        "contacts",
        "spring",
        "header",
        "pins",
    }
)


def off_board_source_class(component_class: str) -> tuple[str, ...]:
    """The tokens that mark a demanded class as a power source the board does not carry.

    Distinct from :func:`class_is_not_a_part`, which names a board or wiring fact: this class
    names a real product, just not one that is placed on the board. Empty for every class the
    library can realize (`coin-cell-holder`) and for every class naming the mate the board does
    carry (`battery-connector`, `coin-cell-socket`).
    """
    canonical = str(component_class or "").strip().casefold().replace("_", "-")
    tokens = _class_tokens(canonical)
    if not (tokens & _OFF_BOARD_SOURCE_TOKENS) or (tokens & _SOURCE_MATE_TOKENS):
        return ()
    if realizable_physical_features(canonical) or reviewed_class_variants(canonical):
        return ()
    return tuple(sorted(tokens & _OFF_BOARD_SOURCE_TOKENS))


# Board words that say WHERE the demanded thing is, not what it is.
_BOARD_NOUN_TOKENS = frozenset({"board", "pcb"})

# The bare board-outline noun. It states the outline on its own ("arduino-uno-shield-outline"):
# on a PCB brief an outline is the board's, and the reviewed-spelling guard below still keeps a
# realizable class that happens to carry the word. A shape word states the outline only when it
# sits ON the board noun ("round-pcb", "snowman-shaped-board"), because a part can have a shape
# and a class can merely contain the word ("heart-rate-sensor-pcb", "gear-motor-board").
_BOARD_OUTLINE_TOKENS = frozenset({"outline"})
_BOARD_SHAPE_WORDS = frozenset(
    {
        "shaped",
        "shape",
        "circular",
        "circle",
        "round",
        "oval",
        "ellipse",
        "elliptical",
        "hexagon",
        "hexagonal",
        "octagon",
        "octagonal",
        "pentagon",
        "pentagonal",
        "triangle",
        "triangular",
        "square",
        "rectangular",
        "rectangle",
        "rounded",
        "chamfered",
        "beveled",
        "bevelled",
        "star",
        "heart",
        "snowman",
        "gear",
        "cog",
        "disc",
        "disk",
        "coaster",
        "puck",
        "diamond",
    }
)

# A hole the BOARD carries ("hang-hole"): the class names the hole noun plus a board, hanging or
# fixing context. `mounting-hole` matches here too and is kept physical by the reviewed-carrier
# guard below, because a reviewed mechanical part implements it; `through-hole-relay` does not
# match at all (no context word), and is a reviewed part besides.
_BOARD_HOLE_TOKENS = frozenset({"hole", "holes"})
_BOARD_HOLE_CONTEXT_TOKENS = frozenset(
    {
        "hang",
        "hanging",
        "mount",
        "mounting",
        "screw",
        "drill",
        "mechanical",
        "fixing",
        "board",
        "pcb",
    }
)

# Plating the board's own edge ("castellated-gpio", "castellated-gpio-pads"). The castellation is
# the edge treatment the PCB side owns -- `models.FabricationObligation` names `castellated-edge`
# among its canonical features -- so it is never a BOM line. `castellated-pin-header` carries the
# same word and is excluded by the reviewed-spelling guard below: it IS a longer spelling of the
# reviewed `pin-header`, so it keeps its rename.
_CASTELLATED_TOKENS = frozenset({"castellated", "castellation", "castellations"})

# Copper the board itself carries: a pour, a plane, a thermal-via field ("thermal-via",
# "thermal-via-copper-pour"), or an area named as a heatsink ("copper-heatsink-area",
# "heatsink-copper-area", "pcb-copper-heatsink-area"). `thermal-pad` is deliberately not matched
# by the copper rule -- and is a reviewed feature of the AONR21357 either way.
_BOARD_COPPER_TOKENS = frozenset({"pour", "plane", "heatsink", "via", "vias"})
_BOARD_COPPER_AREA_TOKENS = frozenset({"area", "field", "zone", "region", "pad", "plane", "pour"})

# The words that make a demanded class an ABSENCE of a class ("no-microcontroller"). `non` is
# here because "non-isolated-dc-dc-converter" states exactly the negated build.
_CLASS_NEGATION_TOKENS = frozenset({"no", "not", "without", "non", "none"})


def board_fabrication_feature(component_class: str) -> str | None:
    """Return a physical row's board fabrication feature only when that reading is proven.

    Four wordings name something the BOARD carries rather than a part the design places: its
    outline or shape ("snowman-shaped-board", "round-pcb", "arduino-uno-shield-outline"), a
    mechanical hole ("hang-hole"), its own edge plating ("castellated-gpio"), and its own copper
    ("copper-heatsink-area", "thermal-via-copper-pour"). None of them can be satisfied by a BOM
    line, and every later gate treats them as unsatisfiable part demands, so the intent retypes
    them to `fabrication` (see :func:`kicraft.design.stage_semantics.complete_intent_classification`
    and `normalize_non_part_obligations`) instead of asking the writer to repair a wording the
    compiler can read.

    The reading must be PROVEN: the class names one of the board facts above, and no reviewed
    record and no reviewed spelling may realize it. That guard is what keeps `mounting-hole` (a
    reviewed mechanical part) and `castellated-pin-header` (a longer spelling of the reviewed
    `pin-header`) physical. `shape` alone is never enough -- a part can have a shape.

    The feature is the class's own canonical spelling: it is the board's, so no part classifier
    will read it again, and keeping the writer's wording preserves what the brief asked for.
    """
    canonical = str(component_class or "").strip().casefold().replace("_", "-")
    ordered = re.findall(r"[a-z0-9]+", canonical)
    tokens = set(ordered)
    if not tokens:
        return None
    # A shape word says the outline only when it SITS ON the board noun ("round-pcb",
    # "snowman-shaped-board") -- otherwise "heart-rate-sensor-pcb" and "gear-motor-board" would
    # read as outlines, and both name hardware. `outline` states it on its own.
    board_positions = [index for index, token in enumerate(ordered) if token in _BOARD_NOUN_TOKENS]
    shape_positions = [index for index, token in enumerate(ordered) if token in _BOARD_SHAPE_WORDS]
    is_board_shape = bool(tokens & _BOARD_OUTLINE_TOKENS) or any(
        abs(board - shape) == 1 for board in board_positions for shape in shape_positions
    )
    is_board_fact = (
        is_board_shape
        or (bool(tokens & _BOARD_HOLE_TOKENS) and bool(tokens & _BOARD_HOLE_CONTEXT_TOKENS))
        or bool(tokens & _CASTELLATED_TOKENS)
        or bool(tokens & _BOARD_COPPER_TOKENS)
        or ("copper" in tokens and bool(tokens & _BOARD_COPPER_AREA_TOKENS))
    )
    if not is_board_fact:
        return None
    if realizable_physical_features(canonical) or reviewed_class_variants(canonical):
        return None
    return canonical


def absent_class_of_negation(component_class: str) -> str | None:
    """The class a demanded class's leading negation forbids, or None when it is not one.

    "no microcontroller" is the absence of a class, and the typed vocabulary states that as a
    `negative` row with its `absent_class`, never as a `physical` demand: no BOM line implements
    an absence, so the demand can never be satisfied. Only a LEADING negation reads this way --
    "no-microcontroller" is entirely the absence, while "passive-rc-filter-no-microcontroller"
    is a function that also states an absence, and the writer has to split that row.

    The rest of the class is returned in the reviewed class spelling (`class_key` folds a plural
    to its singular), so `no-edge-connectors` forbids `edge-connector`. Nothing is invented: the
    forbidden class is the writer's own wording minus the negation.
    """
    canonical = str(component_class or "").strip().casefold().replace("_", "-")
    tokens = re.findall(r"[a-z0-9]+", canonical)
    if len(tokens) < 2 or tokens[0] not in _CLASS_NEGATION_TOKENS:
        return None
    rest = tokens[1:]
    if set(rest) & _CLASS_NEGATION_TOKENS:
        return None
    return class_key("-".join(rest))


# The IC package families a designer names to state the LAND PATTERN rather than a device. A
# class built from one of these plus only its pin count or a size is a package descriptor
# ("lqfp-48" is the same row as "lqfp-48-package" with the noun dropped, and the noun-carrying
# spelling already reads as a package through the `package` token). The set is matched only when
# it accounts for EVERY word of the class, so a class that names a device beside its package
# ("soic-8-op-amp", "dip-switch") is never read this way.
_PACKAGE_FAMILY_TOKENS = frozenset(
    {
        "bga",
        "csp",
        "dfn",
        "dip",
        "hsop",
        "lga",
        "lqfp",
        "mlf",
        "msop",
        "pdip",
        "plcc",
        "pqfn",
        "qfn",
        "qfp",
        "so",
        "soic",
        "sop",
        "sot",
        "sot23",
        "sot89",
        "sot223",
        "ssop",
        "to",
        "tqfp",
        "tssop",
        "ufqfp",
        "uqfn",
        "vqfn",
        "wlcsp",
    }
)


def package_descriptor_class(component_class: str) -> bool:
    """Whether a demanded class is nothing but a package descriptor, never a part class.

    A package is an attribute of the part that carries it, so a demand for the package alone is
    unsatisfiable: nothing in the BOM is "an LQFP-48". Only a class built ENTIRELY from a package
    family word plus its pin count or size reads this way; a device named beside the package does
    not.
    """
    tokens = re.findall(r"[a-z0-9]+", str(component_class or "").strip().casefold())
    # A pin count ("48") or a size ("0.5mm", "5x5") is not a word of the class.
    words = {
        token
        for token in tokens
        if not re.fullmatch(r"\d+(?:\.\d+)?(?:x\d+(?:\.\d+)?)?(?:mm)?", token)
    }
    return bool(words) and words <= _PACKAGE_FAMILY_TOKENS


def negation_names_a_reviewed_class(absent: str) -> bool:
    """Whether the class a leading negation names is one the pipeline reads as a class at all.

    "no-microcontroller" forbids a class the reviewed library carries, and "no-edge-connector"
    forbids one it can spell (`connector`). "not-gate-ic" reads as a leading negation too, but
    "gate-ic" is no class this pipeline knows, so the row is left to the writer's own refusal
    instead of being silently converted: a NOT gate is a part, and an absence of an unknown class
    is the writer's to state.
    """
    if realizable_physical_features(absent) or reviewed_class_variants(absent):
        return True
    # Recognizing a noun in an absence does not rename it or assert a carrier:
    # "no-edge-connector" must retain the entire forbidden class. Positive
    # demands still use the stricter reviewed_class_variants substitution rule.
    tokens = _class_tokens(absent)
    return any(_class_tokens(feature) < tokens for feature in reviewed_feature_vocabulary())


def non_part_obligation_row(obligation) -> dict | None:
    """The typed row a demanded `physical` class really states, or None when it is a part class.

    One decision, shared by the intent completion
    (:func:`kicraft.design.stage_semantics.complete_intent_classification`) and by the commit-time
    normalizer (`kicraft.server.stage_contracts.normalize_non_part_obligations`), so the candidate
    the writer is diagnosed against and the row that is committed can never disagree.

    Returns the `negative` row an absence states, then the `fabrication` row a board fact states.
    Every genuine part class -- a reviewed one, a longer spelling of one, or a category the
    library has never covered -- returns None and is left exactly as written.
    """
    if not isinstance(obligation, Mapping) or str(obligation.get("kind") or "") != "physical":
        return None
    source_id = obligation.get("original_obligation_id")
    component_class = str(obligation.get("component_class") or "")
    absent = absent_class_of_negation(component_class)
    if absent is not None and negation_names_a_reviewed_class(absent):
        return {
            "kind": "negative",
            "original_obligation_id": source_id,
            "absent_class": absent,
        }
    feature = board_fabrication_feature(component_class)
    if feature is not None:
        return {
            "kind": "fabrication",
            "original_obligation_id": source_id,
            "feature": feature,
        }
    return None


def reviewed_class_variants(component_class: str) -> tuple[str, ...]:
    """Reviewed class names the demanded class is a longer spelling of, best first.

    Only a superset relation is safe to act on: "smt-voltage-regulator" contains the
    reviewed "voltage-regulator", and "stacking-through-hole-header" contains
    "stacking-header". A single shared token is deliberately NOT a relation —
    "battery-connector" is not just any connector, and "led-ring-pcb" is not
    just an LED. Renaming either would silently substitute a different part.
    """
    demanded = _class_tokens(component_class)
    if not demanded:
        return ()
    scored = sorted(
        (
            (-len(tokens), feature)
            for feature in reviewed_feature_vocabulary()
            if (tokens := _class_tokens(feature)) and len(tokens) >= 2 and tokens < demanded
        )
    )
    return tuple(feature for _, feature in scored[:6])


def physical_inventory_record(
    *,
    mpn: str | None,
    symbol: str | None,
    footprint: str | None,
    datasheet: str | None = None,
    sourcing_note: str | None = None,
) -> ReviewedPart | None:
    """Resolve a physical class only from an exact, evidence-backed pair.

    ``datasheet`` and ``sourcing_note`` are intentionally ignored: they can
    aid human review but cannot classify a part.  An explicit MPN takes
    precedence and MUST match an exact reviewed or standard-library identity;
    it never falls back to a symbol/footprint family.  A part with no MPN
    resolves to a stock pattern, or to a uniquely owned nonstandard bundle
    pair. A standard land or an ambiguous bundle pair does not identify an
    orderable manufacturer part.
    """
    del datasheet, sourcing_note
    normalized_mpn = (mpn or "").strip().casefold()
    exact_symbol = (symbol or "").strip()
    exact_footprint = (footprint or "").strip()
    if not exact_symbol or not exact_footprint:
        return None
    if normalized_mpn:
        identity = reviewed_identity_for_order_code(normalized_mpn)
        return next(
            (
                record for record in reviewed_inventory()
                if record.identity == identity
                and record.symbol == exact_symbol
                and record.footprint == exact_footprint
            ),
            None,
        )
    pattern = _stock_library_physical_record(exact_symbol, exact_footprint)
    if pattern is not None:
        return pattern
    candidates = tuple(
        candidate for candidate in reviewed_inventory()
        if candidate.symbol == exact_symbol and candidate.footprint == exact_footprint
        and candidate.bundle not in (None, "kicad-standard")
    )
    return candidates[0] if len(candidates) == 1 else None


def reviewed_parts_for_feature(feature: str) -> tuple[ReviewedPart, ...]:
    """Portable reviewed parts implementing one exact physical feature."""
    key = feature.strip().casefold()
    return tuple(
        part for part in reviewed_inventory()
        if part.is_portable_candidate and key in part.physical_features
    )


# Manufacturer evidence reviewed 2026-09-11. These are explicit memberships,
# not interchangeable-device claims and not rules for decoding other suffixes.
# ADI MAX485 ordering table: MAX485ESA+ and MAX485ESA+T, 8-lead narrow SO;
# +T changes the shipping carrier, not the package or device.
# https://www.analog.com/en/products/max485.html
# Nordic nRF52840 Product Specification, Ordering information: QIAA is the
# aQFN-73 variant. R and R7 are separately reviewed order codes; R7 specifies
# a 7-inch reel and MUST NOT be inferred from another suffix.
# https://docs.nordicsemi.com/r/bundle/ps_nrf52840/page/ordering_info.html
# TI ULN2003A orderable device: ULN2003ADR, D/SOIC-16, large tape-and-reel.
# ULN2003 is the brief's unqualified device-series designation, not ULN2004.
# https://www.ti.com/product/ULN2003A/part-details/ULN2003ADR
# Microchip DS21952A, Product Identification System (p. 45), example (b):
# MCP23017-E/SO, extended-temperature 28-lead SOIC (not SPI MCP23S17).
# https://ww1.microchip.com/downloads/en/DeviceDoc/21952a.pdf
# Microchip ATtiny402 ordering information: SSN and SSNR are the same
# SOIC150, -40..105 C, 1.8–5.5 V device grade; R is tape-and-reel only.
# SSFR has a different speed/voltage grade and is intentionally excluded.
# https://onlinedocs.microchip.com/oxy/GUID-5A56DB3A-31E1-4F46-984F-39186535C84E-en-US-7/GUID-CC06B137-262F-43C8-90FD-A14C59BF9C29.html

_DEVICE_MEMBERS: dict[str, frozenset[str]] = {
    # DreamLNK's product page states DL-RFM95 is built on the Semtech SX1276 and
    # publishes the same 16-contact module interface (SPI, RESET, DIO0-DIO5, ANT,
    # 3.3 V, GND); the module is the reviewed physical realization of the
    # brief's unqualified "SX1276 module". Other SX1276 carriers and bare
    # SX1276 order codes are NOT members until separately reviewed.
    # https://www.dreamlnk.com/en/DL-RFM95.html
    "sx1276": frozenset({"dl-rfm95-868m"}),
    "max485": frozenset({"max485esa+", "max485esa+t"}),
    "max485esa+": frozenset({"max485esa+t"}),
    "nrf52840": frozenset({"nrf52840-qiaa-r", "nrf52840-qiaa-r7"}),
    "attiny402": frozenset({"attiny402-ssn", "attiny402-ssnr"}),
    "tps5430": frozenset({"tps5430dda", "tps5430ddar"}),
    # TI SCPS207H orderable addendum: only the PW reel code is qualified here.
    "tca9548a": frozenset({"tca9548apwr"}),
    # TI's device is the ULN2003A; "ULN2003" is the brief's unqualified series
    # designation (see the sourcing comment above). A group naming either the
    # series or the A-variant is the same reviewed device, so both own the
    # requirement; the curated bundle still supplies the orderable identity.
    "uln2003": frozenset({"uln2003adr", "uln2003a"}),
    "uln2003a": frozenset({"uln2003a", "uln2003adr"}),
    # Microchip DS21952A orders MCP23017 in more than one package.  Only the
    # 28-lead SOIC order code is the reviewed member of this device relation;
    # the SSOP-28 MCP23017T-E/SS record above is a different package and is
    # deliberately NOT a member, so it can never satisfy an "MCP23017" request.
    "mcp23017": frozenset({"mcp23017-e/so"}),
    # Espressif ESP32-S3-WROOM-1 datasheet v1.8, Table 1-1 "Series Comparison":
    # N8R8 and N16R8 are the same module — 18.0 x 25.5 x 3.1 mm package, the
    # same pin map, the same -40 ~ 65 C ambient grade and the same 8 MB
    # Octal-SPI PSRAM — differing only in Quad-SPI flash capacity (8 vs 16 MB).
    # Neither is the other's base device or a different package, so serving one
    # with the other is a memory-capacity deviation the BOM must LEDGER
    # (bom.substitutions, §9.33); it must never be a silent substitution.
    # https://documentation.espressif.com/esp32-s3-wroom-1_wroom-1u_datasheet_en.pdf
    "esp32-s3-wroom-1-n16r8": frozenset({"esp32-s3-wroom-1-n8r8"}),
    "esp32-s3-wroom-1-n8r8": frozenset({"esp32-s3-wroom-1-n16r8"}),
    # Reviewed 2026-09-16.  Each member below exists in REVIEWED_PARTS with its
    # own exact symbol/footprint pair, so a device request resolves to concrete
    # hardware instead of a family label.  Family self-equality stays false:
    # these keys name devices, and matches_part_identity still refuses a family
    # label as construction evidence.
    "max31855": frozenset({"max31855kasa+"}),
    "rp2040": frozenset({"rp2040"}),
    "sn65hvd230": frozenset({"sn65hvd230"}),
    "pca9685": frozenset({"pca9685pw,118"}),
    "esp32-s3": frozenset({
        "esp32-s3-wroom-1-n8r8", "esp32-s3-wroom-1-n16r8",
        "esp32-s3-mini-1-n8", "esp32-s3-mini-1u-n4r2",
    }),
    "esp32-c3": frozenset({"esp32-c3-mini-1-n4", "esp32-c3-mini-1-h4x"}),
    "ads1115": frozenset({"ads1115idgsr"}),
    "drv8833": frozenset({"drv8833pwpr"}),
    # The analog generator names these device families, while the conditioner
    # owns exactly the SOIC-8 orders and documented default sensor packages.
    "mcp6002": frozenset({"mcp6002-i/sn"}),
    "lm358": frozenset({"lm358dr"}),
    "tlv9062": frozenset({"tlv9062idr"}),
    "mcp9700": frozenset({"mcp9700at-e/tt"}),
    "hih-4010": frozenset({"hih-4010-001"}),
    "temt6000": frozenset({"temt6000x01"}),
    "drv5055": frozenset({"drv5055a3qdbzr"}),
    # ME6211C33M5G-N and TLV62569DBVR are the exact order codes the reviewed
    # me6211-3v3@3 and tlv62569-3v3@4 recipes emit for their published
    # families; AP2112K-3.3TRG1 is the 3.3 V order code of the AP2112K device.
    "me6211-3v3": frozenset({"me6211c33m5g-n"}),
    "tlv62569": frozenset({"tlv62569dbvr"}),
    "tlv62569-3v3": frozenset({"tlv62569dbvr"}),
    "ap2112k-3.3": frozenset({"ap2112k-3.3trg1"}),
    # Recipe-emitted identities (2026-09-16).  Each member is a record above;
    # a recipe that names the device or the module series resolves to the exact
    # order code its own data sheet documents.
    "attiny1614": frozenset({"attiny1614-ssnr"}),
    "attiny412": frozenset({"attiny412-ssn"}),
    "ch32v003": frozenset({"ch32v003j4m6", "ch32v003f4p6", "ch32v003f4u6"}),
    "a4988": frozenset({"a4988settr-t"}),
    "ws2812b": frozenset({"ws2812b-b/t"}),
    "tb6612": frozenset({"tb6612fng"}),
    "tb6612fng": frozenset({"tb6612fng"}),
    "a4988-driver-socket": frozenset({"a4988-carrier-socket"}),
    "a4988-carrier-socket": frozenset({"a4988-carrier-socket"}),
    "esp32-s3-mini-1": frozenset({"esp32-s3-mini-1-n8"}),
    "esp32-wroom-32e": frozenset({"esp32-wroom-32e-n4"}),
    # "TL3342" is E-Switch's switch series, not an order code: the member is the
    # reviewed TL3342F260QG record (5.2 x 5.2 mm SPST-NO tactile switch).  The
    # stock kicad-tl3342-button id is a land-pattern contract with no
    # manufacturer identity and is deliberately NOT a member, so a device-level
    # "TL3342" requirement can never be satisfied by it.
    "tl3342": frozenset({"tl3342f260qg"}),
}


# ST's STM32L031K6 product page lists STM32L031K6T6 in the STM32L0 series;
# ordering scheme: K=32 pins, 6=32-Kbyte flash, T=LQFP, 6=-40..85 Celsius.
# STM32L072CZU6 is independently reviewed as a UFQFPN-48 package and is NOT
# package-equivalent to the LQFP candidates. No inference is made for other L0
# devices, densities, or package codes.
# https://www.st.com/en/microcontrollers-microprocessors/stm32l031k6.html
# https://www.st.com/resource/en/datasheet/stm32l031k4.pdf
# https://www.st.com/resource/en/datasheet/stm32l072cz.pdf
_FAMILY_MEMBERS: dict[str, frozenset[str]] = {
    "stm32l0": frozenset({"stm32l031k6t6", "stm32l072czu6"}),
    # Independently reviewed 20- and 32-contact devices; family membership
    # does not make either exact ordering code interchangeable with the other.
    "stm32g0": frozenset({"stm32g030f6p6", "stm32g030k6t6"}),
    "stm32g030": frozenset({"stm32g030f6p6", "stm32g030k6t6"}),
    # "STM32F103" and "STM32" are design-level family selectors, never
    # construction hardware: every member below is an independently reviewed
    # STM32 identity.  stm32l072czu6 is reviewed identity-only (no library
    # pair), so it can satisfy an identity request but can never be selected
    # for a BOM.  No package, density, or order code is inferred for any other
    # STM32 device or for the family label itself.
    "stm32f103": frozenset({"stm32f103c8t6"}),
    "stm32": frozenset({"stm32f103c8t6", "stm32l031k6t6", "stm32l072czu6"}),
}


def accepted_part_identities(family: str) -> tuple[str, ...]:
    """Exact reviewed concrete identities accepted for a family/device key.

    The tuple is sorted for deterministic feedback. Unknown keys return no
    candidates rather than widening through punctuation or name prefixes.
    """
    key = family.strip().casefold()
    return tuple(sorted(_FAMILY_MEMBERS.get(key, _DEVICE_MEMBERS.get(key, ()))))


def is_part_family(identity: str) -> bool:
    """Whether this exact identity is a reviewed non-device family selector."""
    return identity.strip().casefold() in _FAMILY_MEMBERS


def declares_package(declared: str, reviewed: str) -> bool:
    """Whether a reviewed package/footprint description declares this package.

    The comparison is token-exact: the declared designation (for example
    ``LQFP-48``) must appear as a whole delimited token in the reviewed
    description, so ``LQFP-48 7x7mm 0.50mm`` or a library footprint path
    ``LQFP-48_L7.0-...`` satisfy it while ``LQFP-144`` or ``LQFP-48X`` do not.
    A reviewed record is still required independently; this never widens the
    accepted identity set.
    """
    declared_key = declared.strip().casefold()
    if not declared_key:
        return False
    tokens = {token for token in re.split(r"[^0-9a-z+.\-]+", reviewed.strip().casefold()) if token}
    return declared_key in tokens


def matches_part_identity(requested: str, candidate: str) -> bool:
    """Whether candidate satisfies requested identity, without broadening it.

    Family self-equality is deliberately false: a family can own a typed
    architecture requirement, but cannot serve as that requirement's hardware.
    Callers must prefer an explicitly declared MPN over display values/labels.
    """
    requested_key = reviewed_identity_for_order_code(requested)
    candidate_key = reviewed_identity_for_order_code(candidate)
    if not requested_key or not candidate_key:
        return False
    family_members = _FAMILY_MEMBERS.get(requested_key)
    if family_members is not None:
        return candidate_key in family_members
    if requested_key == candidate_key:
        return True
    return candidate_key in _DEVICE_MEMBERS.get(requested_key, ())


_EMITTED_SHIPPING_EQUIVALENTS = {
    "max485esa+t": "max485esa+",
    "attiny402-ssnr": "attiny402-ssn",
}


def matches_emitted_part(requested: str, emitted: str) -> bool:
    """Directional device membership, with no concrete-order-code deviations."""
    demand = reviewed_identity_for_order_code(requested)
    actual = reviewed_identity_for_order_code(emitted)
    demand = _EMITTED_SHIPPING_EQUIVALENTS.get(demand, demand)
    actual = _EMITTED_SHIPPING_EQUIVALENTS.get(actual, actual)
    if not demand or not actual:
        return False
    if demand in _FAMILY_MEMBERS:
        return actual in _FAMILY_MEMBERS[demand]
    if demand == actual:
        return True
    return (
        actual in _DEVICE_MEMBERS.get(demand, ())
        and reviewed_part(demand) is None
    )
