"""Legacy recipe identities whose derived artifacts require regeneration."""

RP2040_PINNED_RECIPE = "rp2040-minimal@4"
RP2040_ACTIVE_RECIPE = "rp2040-minimal@6"
RP2040_RECIPE_IDS = frozenset({RP2040_PINNED_RECIPE, RP2040_ACTIVE_RECIPE})
RP2040_CASTELLATED_RECIPE = "rp2040-castellated@1"
MCU_OWNED_USB_SERIES_RECIPES = frozenset({
    "esp32-s3-mini-1-minimal@2",
    "esp32-s3-mini-1u-n4r2-minimal@2",
    "esp32-s3-wroom-1-minimal@2",
    "esp32-s3-wroom-1-n16r8-minimal@2",
    "esp32-c3-mini-1-minimal@3",
    "esp32-c3-mini-1-h4x-minimal@3",
    *RP2040_RECIPE_IDS,
    RP2040_CASTELLATED_RECIPE,
})
K7803M_PRODUCTION_RECIPE = "ylptec-k7803m-1000r3@3"
K7803M_REVERSE_BLOCKED_RECIPE = "k7803m-3v3-reverse-blocked@3"


# A changed supply, pin assignment or control contract invalidates the host,
# even if the saved state only retained part ownership.
_REQUIRES_ARCHITECTURE = {
    "a4988-carrier-socket@1": "a4988-carrier-socket@2",
    "al8860-3w-power-led@1": "al8860-3w-power-led@2",
    "ams1117-3v3@1": "ams1117-3v3@3",
    "ams1117-3v3@2": "ams1117-3v3@3",
    "ap63203-3v3@1": "ap63203-3v3@2",
    "ap63205-5v@1": "ap63205-5v@3",
    "ap63205-5v@2": "ap63205-5v@3",
    "attiny1604-ssn-minimal@1": "attiny1604-ssn-minimal@2",
    "attiny1614-updi-minimal@1": "attiny1614-updi-minimal@2",
    "attiny402-ssnr-updi-minimal@1": "attiny402-ssnr-updi-minimal@2",
    "attiny402-updi-minimal@1": "attiny402-updi-minimal@2",
    "attiny412-updi-minimal@1": "attiny412-updi-minimal@2",
    "ch224k-pd-selectable@1": "ch224k-pd-selectable@2",
    "ch32v003f4p6-minimal@1": "ch32v003f4p6-minimal@2",
    "ch32v003f4u6-minimal@1": "ch32v003f4u6-minimal@2",
    "ch32v003j4m6-minimal@1": "ch32v003j4m6-minimal@2",
    "ch340c-usb-uart@1": "ch340c-usb-uart@2",
    "cp2102n-usb-uart@1": "cp2102n-usb-uart@2",
    "drv8833-dual-motor@1": "drv8833-dual-motor@7",
    "drv8833-dual-motor@2": "drv8833-dual-motor@7",
    "drv8833-dual-motor@3": "drv8833-dual-motor@7",
    "drv8833-dual-motor@4": "drv8833-dual-motor@7",
    "drv8833-dual-motor@5": "drv8833-dual-motor@7",
    "drv8833-dual-motor@6": "drv8833-dual-motor@7",
    "dual-source-battery-power@1": "dual-source-battery-power@2",
    "esp32-c3-mini-1-h4x-minimal@1": "esp32-c3-mini-1-h4x-minimal@3",
    "esp32-c3-mini-1-h4x-minimal@2": "esp32-c3-mini-1-h4x-minimal@3",
    "esp32-c3-mini-1-h4x-uart-minimal@1": "esp32-c3-mini-1-h4x-uart-minimal@2",
    "esp32-c3-mini-1-minimal@1": "esp32-c3-mini-1-minimal@3",
    "esp32-c3-mini-1-minimal@2": "esp32-c3-mini-1-minimal@3",
    "esp32-s3-mini-1-minimal@1": "esp32-s3-mini-1-minimal@2",
    "esp32-s3-mini-1u-n4r2-minimal@1": "esp32-s3-mini-1u-n4r2-minimal@2",
    "esp32-s3-mini-1u-n4r2-uart-minimal@1": "esp32-s3-mini-1u-n4r2-uart-minimal@2",
    "esp32-s3-wroom-1-minimal@1": "esp32-s3-wroom-1-minimal@2",
    "esp32-s3-wroom-1-n16r8-minimal@1": "esp32-s3-wroom-1-n16r8-minimal@2",
    "esp32-wroom-32e-minimal@1": "esp32-wroom-32e-minimal@2",
    "hub75-sn74hct245-interface@1": "hub75-sn74hct245-interface@3",
    "hub75-sn74hct245-interface@2": "hub75-sn74hct245-interface@3",
    "led-matrix-hub75-interface@1": "led-matrix-hub75-interface@2",
    "max7219-four-digit-seven-segment@1": "max7219-four-digit-seven-segment@3",
    "max7219-four-digit-seven-segment@2": "max7219-four-digit-seven-segment@3",
    "mcp1700-3v3@1": "mcp1700-3v3@4",
    "mcp1700-3v3@2": "mcp1700-3v3@4",
    "tps62162-usb-bench-buck@1": "tps62162-usb-bench-buck@2",
    "me6211-3v3@1": "me6211-3v3@3",
    "me6211-3v3@2": "me6211-3v3@3",
    "pam8302a-pwm-speaker@1": "pam8302a-pwm-speaker@2",
    "pca9685-servo-bank@1": "pca9685-servo-bank@2",
    "reverse-polarity-pmos@1": "reverse-polarity-pmos@2",
    "rp2040-minimal@1": RP2040_ACTIVE_RECIPE,
    "rp2040-minimal@2": RP2040_ACTIVE_RECIPE,
    "rp2040-minimal@3": RP2040_ACTIVE_RECIPE,
    "stm32f103c8t6-minimal@1": "stm32f103c8t6-minimal@2",
    "stm32g030f6p6-minimal@1": "stm32g030f6p6-minimal@3",
    "stm32g030f6p6-minimal@2": "stm32g030f6p6-minimal@3",
    "stm32g030k6t6-minimal@1": "stm32g030k6t6-minimal@4",
    "stm32g030k6t6-minimal@2": "stm32g030k6t6-minimal@4",
    "stm32g030k6t6-minimal@3": "stm32g030k6t6-minimal@4",
    "tlv62569-3v3@1": "tlv62569-3v3@4",
    "tlv62569-3v3@2": "tlv62569-3v3@4",
    "tlv62569-3v3@3": "tlv62569-3v3@4",
    "tp4056-1s-charger@1": "tp4056-1s-charger@2",
    "tps26631-pd-inrush-power-path@1": "tps26631-pd-inrush-power-path@2",
    "tps54331-12v-1a@1": "tps54331-12v-1a@3",
    "tps54331-12v-1a@2": "tps54331-12v-1a@3",
    "tps61088-2s-12v-1a@1": "tps61088-2s-12v-1a@2",
    "tps61088-host5-12v-1a@1": "tps61088-host5-12v-1a@2",
    "ws2812-external-strip-header-interface@1": "ws2812-external-strip-header-interface@2",
    "ws2812-external-strip-interface@1": "ws2812-external-strip-interface@2",
    "ws2812-output@1": "ws2812-output@2",
}

_LEGACY_RECIPE_REPLACEMENTS = {
    **_REQUIRES_ARCHITECTURE,
    "24lc256-i2c-eeprom@1": "24lc256-i2c-eeprom@2",
    "ads1115-i2c-adc@1": "ads1115-i2c-adc@2",
    "ah49entr-g1-analog-hall@1": "ah49entr-g1-analog-hall@2",
    "ch224k-pd-trigger@1": "ch224k-pd-trigger@3",
    "ch224k-pd-trigger@2": "ch224k-pd-trigger@3",
    "k7803m-3v3-reverse-blocked@1": K7803M_REVERSE_BLOCKED_RECIPE,
    "k7803m-3v3-reverse-blocked@2": K7803M_REVERSE_BLOCKED_RECIPE,
    "lm2577t-adj-12v-boost@1": "lm2577t-adj-12v-boost@2",
    "lm2577t-adj-2s-12v-boost@1": "lm2577t-adj-2s-12v-boost@2",
    "max3485-rs485-node@1": "max3485-rs485-node@2",
    "mcp6001-follower@1": "mcp6001-follower@2",
    "rp2040-minimal@5": RP2040_ACTIVE_RECIPE,
    "sn65hvd230-can-node@1": "sn65hvd230-can-node@2",
    "tca9555-gpio-expander@1": "tca9555-gpio-expander@2",
    "tps54331-3v3-shunt-controls@1": "tps54331-3v3-shunt-controls@4",
    "tps54331-3v3-shunt-controls@2": "tps54331-3v3-shunt-controls@4",
    "tps54331-3v3-shunt-controls@3": "tps54331-3v3-shunt-controls@4",
    "tps54331-adjustable@1": "tps54331-adjustable@5",
    "tps54331-adjustable@2": "tps54331-adjustable@5",
    "tps54331-adjustable@3": "tps54331-adjustable@5",
    "tps54331-adjustable@4": "tps54331-adjustable@5",
    "tps552892-12v-2a@1": "tps552892-12v-2a@2",
    "tps552892-5v-2a@1": "tps552892-5v-2a@2",
    "usb-c-5v-sink@1": "usb-c-5v-sink@2",
    "usb-c-pd-receptacle@1": "usb-c-pd-receptacle@3",
    "usb-c-pd-receptacle@2": "usb-c-pd-receptacle@3",
    "usb-c-usb2-device@1": "usb-c-usb2-device@2",
    "ylptec-k7803m-1000r3@1": K7803M_PRODUCTION_RECIPE,
    "ylptec-k7803m-1000r3@2": K7803M_PRODUCTION_RECIPE,
}


def legacy_recipe_replacement(value: object) -> str | None:
    """Return a replacement identity, without interpreting the old graph."""
    return _LEGACY_RECIPE_REPLACEMENTS.get(value) if isinstance(value, str) else None


def is_legacy_recipe_id(value: object) -> bool:
    """Identify old ownership IDs in raw state without loading design models."""
    return legacy_recipe_replacement(value) is not None


def legacy_recipe_requires_new_architecture(value: object) -> bool:
    """Reject saved graphs incompatible with the current host contract."""
    return isinstance(value, str) and value in _REQUIRES_ARCHITECTURE
