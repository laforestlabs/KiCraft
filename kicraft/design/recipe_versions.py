"""Legacy recipe identities whose derived artifacts require regeneration."""

RP2040_PINNED_RECIPE = "rp2040-minimal@4"
RP2040_ACTIVE_RECIPE = "rp2040-minimal@5"
RP2040_RECIPE_IDS = frozenset({RP2040_PINNED_RECIPE, RP2040_ACTIVE_RECIPE})
MCU_OWNED_USB_SERIES_RECIPES = frozenset({
    "esp32-s3-mini-1-minimal@1",
    "esp32-s3-mini-1u-n4r2-minimal@1",
    "esp32-s3-wroom-1-minimal@1",
    "esp32-s3-wroom-1-n16r8-minimal@1",
    "esp32-c3-mini-1-minimal@2",
    "esp32-c3-mini-1-h4x-minimal@2",
    *RP2040_RECIPE_IDS,
})
K7803M_PRODUCTION_RECIPE = "ylptec-k7803m-1000r3@2"
K7803M_REVERSE_BLOCKED_RECIPE = "k7803m-3v3-reverse-blocked@2"


_LEGACY_RECIPE_REPLACEMENTS = {
    "max7219-four-digit-seven-segment@1": "max7219-four-digit-seven-segment@2",
    "hub75-sn74hct245-interface@1": "hub75-sn74hct245-interface@2",
    "usb-c-pd-receptacle@1": "usb-c-pd-receptacle@2",
    "ch224k-pd-trigger@1": "ch224k-pd-trigger@2",
    "rp2040-minimal@1": RP2040_ACTIVE_RECIPE,
    "rp2040-minimal@2": RP2040_ACTIVE_RECIPE,
    "rp2040-minimal@3": RP2040_ACTIVE_RECIPE,
    "drv8833-dual-motor@1": "drv8833-dual-motor@6",
    "drv8833-dual-motor@2": "drv8833-dual-motor@6",
    "drv8833-dual-motor@3": "drv8833-dual-motor@6",
    "drv8833-dual-motor@4": "drv8833-dual-motor@6",
    "drv8833-dual-motor@5": "drv8833-dual-motor@6",
    "esp32-c3-mini-1-minimal@1": "esp32-c3-mini-1-minimal@2",
    "esp32-c3-mini-1-h4x-minimal@1": "esp32-c3-mini-1-h4x-minimal@2",
    "stm32g030f6p6-minimal@1": "stm32g030f6p6-minimal@2",
    "stm32g030k6t6-minimal@1": "stm32g030k6t6-minimal@3",
    "stm32g030k6t6-minimal@2": "stm32g030k6t6-minimal@3",
    "tlv62569-3v3@1": "tlv62569-3v3@3",
    "tlv62569-3v3@2": "tlv62569-3v3@3",
    "ap63205-5v@1": "ap63205-5v@2",
    "me6211-3v3@1": "me6211-3v3@2",
    "mcp1700-3v3@1": "mcp1700-3v3@2",
    "ams1117-3v3@1": "ams1117-3v3@2",
    "tps54331-adjustable@1": "tps54331-adjustable@4",
    "tps54331-adjustable@2": "tps54331-adjustable@4",
    "tps54331-adjustable@3": "tps54331-adjustable@4",
    "tps54331-3v3-shunt-controls@1": "tps54331-3v3-shunt-controls@3",
    "tps54331-3v3-shunt-controls@2": "tps54331-3v3-shunt-controls@3",
    "tps54331-12v-1a@1": "tps54331-12v-1a@2",
    "ylptec-k7803m-1000r3@1": K7803M_PRODUCTION_RECIPE,
    "k7803m-3v3-reverse-blocked@1": K7803M_REVERSE_BLOCKED_RECIPE,
}


def legacy_recipe_replacement(value: object) -> str | None:
    """Return a replacement identity, without interpreting the old graph."""
    return _LEGACY_RECIPE_REPLACEMENTS.get(value) if isinstance(value, str) else None


def is_legacy_recipe_id(value: object) -> bool:
    """Identify old ownership IDs in raw state without loading design models."""
    return legacy_recipe_replacement(value) is not None


def legacy_recipe_requires_new_architecture(value: object) -> bool:
    """Identify obsolete graphs whose replacement needs a new external control."""
    return value == "hub75-sn74hct245-interface@1" or value in {
        "rp2040-minimal@1", "rp2040-minimal@2", "rp2040-minimal@3",
    }
