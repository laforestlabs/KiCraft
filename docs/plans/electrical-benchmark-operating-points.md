# Reviewed operating points for the frozen electrical benchmark

These choices exercise the 18 supported reference designs. They are not answers inferred from a customer’s prompt, component availability promises, or authorization to manufacture. The other 16 references retain their original dispositions. A real reviewed session must stop for material unanswered questions; selecting another operating point requires a separate qualification. The runner supplies the following explicit answers only after the session has parked.

The source dossier is indexed by supplier code in `kicraft/design/filter_assets.json`; exact selections, minimum purchase quantities, supplier timestamps, rejected alternatives, and approved graph hashes belong to each candidate report. Recheck both inventories at commitment and before a build. Do not substitute a family name for an exact order. Native DRC cannot certify voltage drop, current capacity, thermal rise, firmware, radio tuning, battery endurance, or user delivery.

## rc-lowpass-bnc

A passive RC low-pass filter breakout with two BNC connectors and a cutoff-setting trim pot, no microcontroller.

**Ask before compilation:** Which source, load and cutoff requirement should the passive filter use?

**Benchmark choice:** High-impedance load, low-impedance source; no 50 Ω termination. Nominal unloaded cutoff range 1.59–159.2 kHz for 10 kΩ down to 100 Ω and 10 nF. Component tolerances and source/load impedances shift these endpoints.

## r2r-dac

An R-2R resistor-ladder DAC breakout: eight logic inputs on a header into an op-amp buffered analog output, no microcontroller.

**Ask before compilation:** What input logic levels, buffer supply, and output span and load should the DAC use?

**Benchmark choice:** Eight low-impedance push-pull inputs at 0/3.3 V, sharing ground with an external regulated 5 V supply; static or slowly changing codes; a ground-referenced resistive output load of at least 100 kΩ. Nominal full scale is 3.287 V, with neither exact zero nor 8-bit accuracy guaranteed. Logic header contacts 1–8 are D0 (LSB) through D7 (MSB); the four-contact header has 5 V input, ground, analog output, and a second shared ground, in that order.

## usb-c-full-breakout

A USB-C receptacle breakout exposing VBUS, GND, the CC and SBU pins, and the high-speed pairs to 0.1-inch headers.

**Ask before compilation:** Which Type-C contact mapping should the passive headers expose?

**Benchmark choice:** All 16 signal and rail groups on 2.54 mm headers; floating shell, no CC termination or power negotiation

## usb-a-power-splitter

A USB-C input to dual USB-A host-power splitter with per-port current limiting and status LEDs.

**Ask before compilation:** Can you confirm a dedicated 5 V, 3 A source and rated cable, power-only loads at up to 650 mA per port, and LEDs indicating each port's switched voltage rather than faults?

**Benchmark choice:** Engineering assessment only: use a dedicated, prequalified 5 V source and rated USB-C cable, guaranteed to supply 3 A with 4.75–5.25 V at the board in steady operation. The two passive CC pull-downs identify a sink; they neither measure available current nor negotiate USB PD. Do not use an arbitrary host, charger, or other supply and do not apply higher voltages. Use only static resistive loads up to 650 mA each (including load and supply tolerances), no external capacitance, inductance, or backfeed, at 0–40 °C ambient. Install cable and loads with the source disabled; no hot plugging. The source must provide controlled startup, overvoltage and overcurrent protection, and be qualified with both loads present for startup inrush, short-circuit transients, cable drop and ringing. Each green LED indicates voltage on its own switched output, not current, successful attachment, or fault status. The outputs are not regulated. All data and sideband contacts are unconnected; no USB data, charging protocol, or USB compliance is claimed. Current-limit headroom is a settled-current calculation, not a peak/inrush clamp. Verify thermal performance, copper capacity, connector fit, and transients on the actual board.

## rs485-terminal

An isolated RS-485 transceiver board (MAX485) with screw-terminal A/B/GND lines and a DE/RE jumper.

**Ask before compilation:** Can you confirm mutually isolated external regulated 5 V supplies, 5 V host logic, and a short bench link with fixed manual receive/transmit selection and external termination and bias, without a required insulation or working-voltage rating?

**Benchmark choice:** Hypothetical bench assessment only: two independent, externally isolated, regulated, current-limited SELV supplies, neither return bonded across the barrier. At the ICs both supplies must stay within 4.75–5.25 V including tolerance, wiring drop and ripple; allow at least 0.2 A per supply for the link. Host header pins 1–4: +5 V in, host return, host TX input, host RX output. Use 5 V push-pull host TX (≤0.4 V low, ≥4.0 V high, within host rails; sink ≥0.55 mA), and a 5 V host RX input (VIL ≥0.8 V, VIH ≤3.5 V, ≤20 μA DC loading). Isolated power terminal pins 1–2: +5 V in and field return; bus terminal pins 1–3: MAX485 A (noninverting), B (inverting), field return. At 0–40 °C, test with both rails established, a ≤1 m twisted-pair point-to-point bench link and ≤9600 bit/s. The remote endpoint must share the field reference, not the host return. Provide cable termination and a single compatible idle-bias network externally as required: verify A−B ≥250 mV at the receiving end when all drivers are off and compliant driver loading with termination and bias connected. Do not assume open-input fail-safe also covers a terminated idle bus. Neither termination nor bias is populated on this board. With power off, remove the shunt to receive (default; bus driver high impedance), or fit it for transmit (bus driver enabled; receiver off and host RX held at idle high). In transmit mode the remote driver must be disabled before power is applied and remain disabled; host TX idles high. No live direction switching, automatic turnaround, hot plugging, or unpowered signaling. Keep both ground pins on each isolator side connected close to the package and keep each isolator bypass loop within the manufacturer's 20 mm lead-length limit. Separately verify layout, startup, noise margins and bus behavior. This is signal-domain isolation, not a PCB insulation, working-voltage, protection, surge or safety rating.

## stm32-min

A minimal STM32F103 development board (LQFP-48) with USB-C, an 8 MHz crystal, an SWD header, and boot/reset buttons.

**Ask before compilation:** Should USB-C be the sole 5 V power source and also carry native full-speed USB data?

**Benchmark choice:** USB-C supplies 5 V and native full-speed USB data; no USB PD, alternate power or external loads. SWD VTref is sense only.

## rp2040-min

A minimal RP2040 board (QFN-56) with QSPI flash, USB-C, a 12 MHz crystal, and castellated GPIO.

**Ask before compilation:** Should USB-C supply the board and carry native USB data, and may we choose the castellated pinout, or is a particular mating footprint required?

**Benchmark choice:** USB-C is the sole 5 V supply and native full-speed programming port. Two 2.54 mm edge banks expose GPIO0–29 and four grounds; no drop-in footprint, external supply or USB PD.

## esp32-s3-sensor

An ESP32-S3 environmental sensor node: BME280 temp/humidity/pressure, USB-C, and a status LED.

**Ask before compilation:** Can USB-C be power-only from a dedicated 5 V, 1.5 A Type-C supply, with a separate 3.3 V UART programmer? If the connector must carry data or use arbitrary USB hosts, the reviewed bench profile does not apply.

**Benchmark choice:** Bench sensor: dedicated regulated, current-limited 5 V Type-C supply advertised at 1.5 A, 4.75–5.25 V at the board steady state, never above 5.5 V including transients. Use only a qualified dedicated supply and cable; no arbitrary host, USB data, PD, external loads, alternate feed or USB compliance claim. Slew-controlled VBUS feeds a synchronous 3.3 V buck; 0.60 A design budget, 0.50 A reserved for the module and 10 mA for sensor, LED and bias; 15–40 °C local ambient in still air. Confirm rise time, EN sequencing, burst droop, inrush and thermals before use. Program through the 3.3 V UART0 header with manual BOOT/RESET, not through USB-C; never drive or feed the unpowered board. Use onboard I2C at 100 kHz, BME280 address 0x76; GPIO4 drives the active-high status LED. Leave the sensor port unobstructed and away from heat. Overhang the ESP32 module antenna at the PCB edge and keep 15 mm clear of other hardware, metal and cables around the antenna; verify the installed RF performance.

## nrf52-beacon

An nRF52840 BLE beacon with an onboard chip antenna, a coin-cell holder, and a single user button.

**Ask before compilation:** Can you use a primary CR2032 for low-duty-cycle BLE advertising at room temperature, with no battery-life or RF performance guarantee before testing?

**Benchmark choice:** Prototype only: one correctly inserted 3 V primary lithium CR2032 (never rechargeable, no charging circuit), at 15–30 °C. BLE advertising only, at 0 dBm or less; use short, low-duty-cycle bursts. Qualify pulse sag with the chosen cell, including end of life; keep 2.0–3.3 V at the board during all operating transients. Battery life is not specified. Nordic QIAA normal-voltage configuration 6, both DC/DC regulators disabled, no USB or NFC, external 32 MHz and 32.768 kHz crystals. Configure P0.11 as an active-low input with firmware debounce and P0.18 as nRESET. SWD 1–6: VTref sense only, GND, SWDIO, SWCLK, nRESET, NC. Never power the board through the debugger. Use the Nordic QIAA matching and return layout, followed by a top-layer 50 Ω launch sized from the actual two-layer 1.2 mm stack. Treat the stocked 0.8 pF ±0.1 pF bin and the Walsin 6.8 nH series inductor as starting populations for bench tuning. Reserve the dimensioned 6 × 6 mm antenna corner on both copper layers; only the specified top feed, matching launch and isolated land may enter it. Keep the coin cell, holder, enclosure metal and other hardware clear. Check 0.7–1.3 µF effective capacitance at DEC4, crystal load and startup, then conducted match and harmonics with the installed cell and enclosure before RF use; range, radiated performance and regulatory compliance are not established.

## lora-node

A LoRa node: an SX1276 module with an SMA antenna connector, an STM32L0 MCU, and a screw-terminal sensor input.

**Ask before compilation:** Can you use the 868 MHz module with two tracking 3.3 V regulators and a short 3.3 V I2C sensor cable?

**Benchmark choice:** Conducted bench evaluation only, 868 MHz DL-RFM95, no regional or radiated operation approval. Use a rated 50 ohm load on the SMA. Two external protected tracking 3.3 V regulators, common return, separately rated 300 mA radio and 150 mA logic including a 20 mA maximum sensor. Both rails 3.20–3.40 V at pins including ripple, within 0.1 V of each other throughout sequencing, powered simultaneously; never backfeed through a programmer or sensor. No hot-plug. Sensor terminal 1–4: logic 3V3, GND, SDA, SCL; open drain 100 kHz, total bus ≤100 pF, 3 mA sink, no external pulls. Internal HSI, SPI1 mode 0 ≤1 MHz. Configure radio reset open drain. SWD 1–6: VTref sense, ground, SWDIO, SWCLK, NRST, NC. Keep SWD active. Use a 1.57 mm edge, short 50 ohm trace, continuous return and ground stitching, no routing under the module. Check the SMA launch, impedance, supply transients and EMC separately.

## highside-switch-10a

A high-side load switch: a logic-controlled P-channel MOSFET driving a 10 A load on screw terminals, with a thermal pad.

**Ask before compilation:** Can you confirm a protected 15 V supply, common-return 3.3 V logic, and an intermittent 10 A resistive load with IEC-rated terminals (not 10 A UL)?

**Benchmark choice:** External regulated 15 V supply (14.75–15.25 V operating, 0–16 V at the board including transients), externally fused/current-limited and protected against reverse polarity; coordinate fault energy with the switch and wiring. The board does not provide that protection. Purely resistive load, no inrush, inductance, stored energy or output backfeed; at most 10 A including supply and load tolerances. Static on/off only: ≤1 s on, ≥9 s off, no PWM, ambient ≤40 °C. Active-high push-pull 3.3 V control sharing the supply return (2.9–3.6 V high into 4 mA, 0–0.2 V low); open control defaults off in steady state. Hold control low while connecting or powering up. Supply, load and control screw terminals: positive/switch output/enable on pin 1, common return on pin 2. For the power terminals use the 18 A IEC rating and rated 2.5 mm² wire at 0.3 N·m; their 8 A UL rating does not qualify for 10 A. Verify PCB copper, drain-pad thermal layout, return paths, terminal temperature rise, absence of startup turn-on, switching transients and SOA on the actual board before operating at 10 A.

## led-cc-driver

A 1 A constant-current driver for a single power LED, USB-C input, with a heatsink copper area, no microcontroller.

**Ask before compilation:** Is the single LED on-board or external, and what is its forward voltage over current and temperature? Can the USB-C source and cable deliver 4.95–5.25 V at the board while advertising 1.5 A or 3 A at 5 V, without Power Delivery?

**Benchmark choice:** Use one external LED with 1.9–2.6 V forward voltage over the operating current ripple and temperature, a 1 A nominal setpoint, a separate LED heatsink and short leads on the ± terminal (neither contact is ground). Connect the LED before applying power. Operate from 4.95–5.25 V loaded at the USB-C receptacle with a compliant C-to-C cable and a source advertising 1.5 A or 3 A at 5 V. No Power Delivery is requested: the load stays off on default-current/legacy sources. Input cutoff protects against elevated VBUS alone within the stated 0–22 V raw excursion limit; it is not a surge or USB compliance rating. Lay out two-sided 2 oz ground spreading for the driver and verify temperatures, startup, and actual current on the assembled board.

## dual-rail-supply

A plus/minus 12 V dual-rail supply from a 24 V input using a DC-DC converter, output on screw terminals.

**Ask before compilation:** What input protection, operating voltage range, and balanced load on each isolated ±12 V rail can you guarantee?

**Benchmark choice:** Use a regulated external 24 V DC SELV supply (22.8–25.2 V in steady operation), rated at least 0.25 A continuously, with reverse-polarity, overvoltage, and overcurrent/short protection coordinated with the source wiring and startup inrush. Use natural convection at 0–40 °C ambient and connect with power off; no hot plugging. Each rail has an equal, continuously connected static load of 100 mA relative to the isolated output common (2.4 W nominal total); no unloaded, single-rail, asymmetric or dynamic-load operation. The module's rated load envelope is 12.5–125 mA per rail, not the approved board operating range. Limit external capacitance from each rail to isolated common to 47 µF including tolerance. Do not bond the isolated output common to the input return. The module's 1.5 kV DC isolation test is not a board working-voltage or safety rating. PCB spacing and routing, copper capacity, thermal derating, inrush, ripple and EMC require separate verification.

## can-node

A CAN bus node: an STM32 MCU, an SN65HVD230 transceiver, a DB9 connector, and a switchable bus terminator.

**Ask before compilation:** Can the node use a female CiA 303-1 DE-9, removable solder termination and separate regulated 3.3 V bench power?

**Benchmark choice:** Non-isolated bench CAN, female DE-9: 2 CANL, 3 common ground, 7 CANH; no cable power. Use common ground and an external protected 3.3 V supply (3.20–3.40 V including ripple, 250 mA available, current limit 300 mA), terminal 1 positive, 2 return. No hot-plug, field transients, external loads or vehicle use. Power off to bridge TERM only at a bus end; remove solder to open. Two 120 ohm end terminations total. Short twisted pair, ≤125 kbit/s. Remap CAN1 to PB8 RX and PB9 TX, use 8 MHz HSE, keep TX recessive at startup. SWD 1–6: SWDIO, SWCLK, NRST, BOOT0, ground, VTref sense only.

## servo-driver-16

A 16-channel servo driver: a PCA9685 with sixteen 3-pin servo headers along the board edge and a power screw terminal.

**Ask before compilation:** Which servo supply, current limits, servo pinout and powered I²C host should this board use?

**Benchmark choice:** External protected 5 V servo supply, 8 A maximum combined and 0.5 A maximum per servo, including simultaneous start and stall; locally bulk-decoupled supply and rated harness. Sixteen 2.54 mm male headers: GND, 5 V, 3.3 V-compatible PWM. Separately powered 3.3 V ±5% I²C host with a common return: GND, 3.3 V logic input, SDA, SCL; host supplies PCA9685 logic power and the only pull-up pair (2.2 kΩ ±5% to the same 3.3 V rail, ≤100 kHz, ≤200 pF total bus capacitance). Reserve 0x40 and power-on All Call 0x70. Keep the logic rail powered whenever SDA or SCL is driven. PCB copper, return-current routing, thermal limits and board-edge placement require separate verification.

## hex-env-sensor

A hexagonal environmental sensor board: a BME280 temperature/humidity/pressure sensor on an I2C Qwiic header, with a power LED.

**Ask before compilation:** Can the Qwiic host supply regulated 3.3 V and both pull-ups, with address 0x76 available?

**Benchmark choice:** Qwiic host supplies 3.20–3.40 V at the board, common return and at least 15 mA. Host controller with external 4.7 kΩ ±5% effective pull-ups to the same rail, 100 kHz maximum, ≤100 pF total per line. No hot insertion or 5 V. One BME280 at 0x76; CSB high, SDO low. Green LED indicates supply presence. Keep the sensor vent clear of coating, moisture and heat from the power indicator.

## star-ornament

A star-shaped holiday ornament: five warm-white LEDs at the points driven by an ATtiny402, powered by a CR2032 coin cell, with a hang hole at the top.

**Ask before compilation:** Is a dim, simultaneous flash (not continuous illumination) acceptable, with a fresh CR2032, a separately programmed ATtiny402 and prototype brightness and battery checks?

**Benchmark choice:** Dim decorative flash only; no guaranteed brightness, animation, runtime or full cell discharge. Fit a correctly oriented Panasonic CR2032 separately (3.30 V maximum, 20–30 °C). The 18 kΩ supply ballast limits cell current to 0.186 mA even at startup or a short downstream. Remove the cell and independently power VDD at 3.0–3.3 V for programming via UPDI; preserve the UPDI fuse and never power the header with the cell installed. Firmware not supplied: arrange low-power sleep, clock ≤1 MHz, keep PA7 low while PA6 is low and charging the flying capacitor, then bring PA6 high before asserting PA7. Turn PA7 off before returning PA6 low. Start only with VDD ≥3.15 V; at most one 0.5 ms flash per second, with ≥100 ms recharge; verify VDD stays ≥3.0 V throughout the pulse. Measure ≤5 µA sleep current, ≥80 µF reservoir, ≥3.3 µF flying capacitance at operating bias, and while lit verify PA7 ≥2.5 V, BOOST ≥4.0 V and acceptable visibility. The LED data sheet bins light output only at 5 mA.

## snowman-ornament

A snowman-shaped LED ornament in three stacked sections (base, body, head) with warm-white LEDs in each, driven by an ATtiny402 from a CR2032 coin cell.

**Ask before compilation:** Is a dim, simultaneous flash (not continuous illumination) acceptable, with a fresh CR2032, a separately programmed ATtiny402 and prototype brightness and battery checks?

**Benchmark choice:** Dim decorative flash only; no guaranteed brightness, animation, runtime or full cell discharge. Fit a correctly oriented Panasonic CR2032 separately (3.30 V maximum, 20–30 °C). The 18 kΩ supply ballast limits cell current to 0.186 mA even at startup or a short downstream. Remove the cell and independently power VDD at 3.0–3.3 V for programming via UPDI; preserve the UPDI fuse and never power the header with the cell installed. Firmware not supplied: arrange low-power sleep, clock ≤1 MHz, keep PA7 low while PA6 is low and charging the flying capacitor, then bring PA6 high before asserting PA7. Turn PA7 off before returning PA6 low. Start only with VDD ≥3.15 V; at most one 0.5 ms flash per second, with ≥100 ms recharge; verify VDD stays ≥3.0 V throughout the pulse. Measure ≤5 µA sleep current, ≥80 µF reservoir, ≥3.3 µF flying capacitance at operating bias, and while lit verify PA7 ≥2.5 V, BOOST ≥4.0 V and acceptable visibility. The LED data sheet bins light output only at 5 mA.
