# First action per circuit

**Hold** = do not use the affected layout, feature or rating as advertised. **Revise** = correct the listed issue before promoting the reference. **Qualify** = verify the listed assumption for the target assembly, not a pass. These are engineering recommendations, not changes to live publication status. See [the index](Review.md) for full family reviews, limitations and evidence.

| Recipe | Disposition | First action |
|---|---|---|
| 24lc256-i2c-eeprom@1 | Revise | Move C1 toward U1.8; budget 4.7 kΩ bus pulls and lock the LC supply range. |
| a4988-carrier-socket@1 | Hold | Correct 12.70 mm row centers, startup bias, C1 and socket BOM; replace motor and VM routing. |
| ads1115-i2c-adc@1 | Qualify | Specify host I²C pull-ups, input bounds, source impedance and analog return path. |
| ah49entr-g1-analog-hall@1 | Qualify | Confirm magnet orientation, sensor gap and ratiometric ADC range with nearby current paths active. |
| al8860-3w-power-led@1 | Hold | Give D1 a real heat path and Kelvin pickup at R1; set the VIN and capacitor ratings. |
| ams1117-3v3@2 | Hold | Derate the 1 A claim by dissipation and select the output capacitor for the actual regulator. |
| ap63203-3v3@1 | Qualify | Validate 4.7 µH and the fitted output bank at high-line ripple, low-line dropout and load steps. |
| ap63205-5v@2 | Hold | Remove the 3.8 V lower bound for 5 V output; verify 2 A headroom and peak limit over tolerance. |
| attiny1604-ssn-minimal@1 | Hold | Do not assign native TWI to PA2/PA3. Correct the bus and PWM map, then move C1. |
| attiny1614-updi-minimal@1 | Revise | Restrict peripheral choices to bonded pins and coherent PORTMUX groups. |
| attiny402-ssnr-updi-minimal@1 | Hold | Correct the reversed PA0/PA3 symbol and connect J1.2 to U1.6, not U1.7. |
| attiny402-updi-minimal@1 | Hold | Reserve U1.6 for UPDI; move J1.2 there and correct the GPIO map. |
| attiny412-updi-minimal@1 | Hold | Move UPDI from U1.7 to U1.6 and recheck the peripheral assignments. |
| ch224k-pd-selectable@1 | Qualify | Test selector states and fallback with the intended source; verify R3 thermal margin and switch fit. |
| ch224k-pd-trigger@2 | Qualify | Verify 9 V request and fallback with both plug orientations; qualify small CC drill and ESD behavior. |
| ch32v003f4p6-minimal@1 | Revise | Tighten the C1 loop and reset route; don't allocate PC1 to NSS and SDA concurrently. |
| ch32v003f4u6-minimal@1 | Qualify | Approve QFN paste and the 0.15 mm drill; resolve shared PC1 when composing buses. |
| ch32v003j4m6-minimal@1 | Hold | Add a return and target reference to PROGRAM; correct shared-pad capabilities. |
| ch340c-usb-uart@1 | Revise | Define VBUS-dependent attach; keep 3.3 V V3 wiring distinct from the 5 V case. |
| cp2102n-usb-uart@1 | Revise | Rework bypass and QFN land/mask/stencil geometry; move or qualify vias at solder lands. |
| drv8833-dual-motor@6 | Revise | Constrain nominal VM to the fitted TVS, shorten VM and charge-pump loops, test stall and regeneration. |
| dual-source-battery-power@1 | Hold | Recalculate R5 for non-Q1 U1; verify switchover before the host crosses the load's minimum. |
| esp32-c3-mini-1-h4x-minimal@2 | Revise | Route USB as a pair; eliminate D+ layer detour and verify boot straps. |
| esp32-c3-mini-1-h4x-uart-minimal@1 | Revise | Move C3 to EN and check the manual UART and strap state during reset. |
| esp32-c3-mini-1-minimal@2 | Revise | Resolve N4 sourcing, correct USB skew and shorten the EN path. |
| esp32-s3-mini-1-minimal@1 | Qualify | Review antenna overhang against the finished enclosure and complete the host USB pair. |
| esp32-s3-mini-1u-n4r2-minimal@1 | Revise | Specify an external antenna and cable envelope; verify the completed USB path. |
| esp32-s3-mini-1u-n4r2-uart-minimal@1 | Revise | Supply or explicitly require the external antenna and check coax clearance and manual boot. |
| esp32-s3-wroom-1-minimal@1 | Revise | Correct USB skew and reserve octal-memory pins for the actual N8R8 module. |
| esp32-s3-wroom-1-n16r8-minimal@1 | Revise | Correct USB skew and verify the real VDD feed rather than relying on the zone outline. |
| esp32-wroom-32e-minimal@1 | Qualify | Verify voltage at U1 during RF bursts over the long header feed and check boot strap loads. |
| hub75-sn74hct245-interface@2 | Revise | Cite the fitted logic vendor and limit panel compatibility to A–D addressing. |
| k7803m-3v3-reverse-blocked@2 | Qualify | Test startup and reverse energy; the output ideal diode is not an input reversal or motor clamp. |
| led-matrix-hub75-interface@1 | Hold | Remove conventional 1/32 scan support or add E; define startup blanking and move both bypasses. |
| lm2577t-adj-12v-boost@1 | Qualify | Check low-line UVLO margin including cable drop; reduce switching loop and local input bypass distances. |
| lm2577t-adj-2s-12v-boost@1 | Revise | Widen the long 0.28 mm protected feed; require a protected pack independent of eFuse UVLO. |
| max3485-rs485-node@1 | Revise | Make R1 endpoint-selectable and specify the idle bias and common reference. |
| max7219-four-digit-seven-segment@2 | Revise | Relocate both bypasses to U1.19, budget display current and meet the selected solder-process clearance. |
| mcp1700-3v3@2 | Hold | Constrain 250 mA versus input and temperature; guarantee effective output capacitance. |
| mcp6001-follower@1 | Qualify | Keep local feedback and test the real capacitive load, output swing and settling. |
| me6211-3v3@2 | Hold | Replace the full-range 500 mA assumption with a package- and temperature-limited rating. |
| pam8302a-pwm-speaker@1 | Revise | Shorten and balance class-D outputs and check PWM residue, startup noise and cable emissions. |
| pca9685-servo-bank@1 | Revise | Mark PWM as output only; specify external bus pulls and a separate servo power design. |
| reverse-polarity-pmos@1 | Qualify | Specify voltage, load and precharged-output limits; remove isolated copper. |
| rp2040-minimal@5 | Hold | Restore regulator/core bypasses and redo clock, USB and reference-plane layout. |
| sn65hvd230-can-node@1 | Revise | Move bypass close to U1.3; close termination only at a bus end. |
| stm32f103c8t6-minimal@1 | Hold | Add SWD reference contacts, supply bypasses and a compact correctly loaded HSE circuit. |
| stm32g030f6p6-minimal@2 | Revise | Restrict PWM to actual timer alternate functions; check shared pad aliases. |
| stm32g030k6t6-minimal@3 | Qualify | Confirm underside bypass assembly, effective C2, debug harness and low-drive pin constraints. |
| tca9555-gpio-expander@1 | Revise | Use the UMW data sheet for U1 and document host pulls and bank current limits. |
| tlv62569-3v3@3 | Hold | Disallow inputs too low for 3.3 V regulation and shorten the 0.20 mm SW path. |
| tp4056-1s-charger@1 | Hold | Reconcile RPROG with the exact vendor; provide thermal copper before increasing current. |
| tps26631-pd-inrush-power-path@1 | Revise | Guarantee effective bypass, then verify fast recovery and load against the actual PD contract. |
| tps54331-12v-1a@2 | Qualify | Check rail tolerance, output transient margin, and EN jumper behavior at the specified input. |
| tps54331-3v3-shunt-controls@3 | Qualify | Check EN shunt/reset interaction, high-line component limits and compensation. |
| tps54331-adjustable@4 | Revise | Make the fixed 3.3 V scope clear and shorten output routing; qualify high-line load steps. |
| tps552892-12v-2a@1 | Hold | Replace the shared ISP power run with Kelvin sensing and move L1, C5, C10 and C13 to the IC. |
| tps552892-5v-2a@1 | Hold | Reroute both switch nodes and shunt pickup; recalculate the compensation rationale. |
| tps61088-2s-12v-1a@1 | Hold | Recalculate R6 for non-Q1 silicon, shorten the eFuse feed and require pack protection. |
| tps61088-host5-12v-1a@1 | Hold | Recalculate R6, size the switch path and guarantee sufficient source current at the board. |
| usb-c-5v-sink@1 | Qualify | Treat Rd as attachment rather than a current grant; verify the actual current return. |
| usb-c-pd-receptacle@2 | Qualify | Require external CC control and preserve VBUS fill and finished slot geometry. |
| usb-c-usb2-device@1 | Revise | Shorten orientation stubs and remove the asymmetric D+ detour before the TVS. |
| ws2812-external-strip-header-interface@1 | Revise | Label the reversible plug and specify external bulk, power and protection. |
| ws2812-external-strip-interface@1 | Revise | Match J1 finished holes to the vendor drawing, shorten the data run and require strip bulk. |
| ws2812-output@1 | Revise | Scale power reservations and distribution with pixel count; verify effective capacitance. |
| ylptec-k7803m-1000r3@2 | Qualify | Verify module drawing and source, input transients and total load capacitance. |
