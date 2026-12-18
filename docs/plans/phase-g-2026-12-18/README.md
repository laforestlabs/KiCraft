# Phase G — engineering knowledge audit

**Baseline:** `ae4fb52d1decc2fa7d412b29487846560c4eab17`. Public, offline worktree. This is an audit of available evidence, not proof of generalization. The [Phase A matrix](../phase-a-2026-12-18/README.md) classifies earlier examples; the [Phase F comparison](../phase-f-2026-12-18/README.md) is the current outcome baseline. Do not count multiple instances, aliases, test variants or alternate versions as independent families.

## Inventory

Regenerate [inventory.json](inventory.json) from the repository root with `python -B -m kicraft.eval.engineering_inventory`. The report contains exact versioned examples, denominators, sources and caveats. These are field-presence counts, not a success rate.

| Observation | Count | Engineering consequence |
|---|---:|---|
| Reviewed records / distinct identities | 313 / 310 | Excludes the workstation's research cache (17 additional records). A second library pairing need not be a second order. Only 54 records publish support-network facts. |
| Selectable / registered recipe versions | 77 / 83 | 75 selectable versions are production. Keep pinned-only versions out of search. |
| Selectable recipe supply ports with planning reservations | 29 / 81 | The remainder include interfaces and missing evidence, not necessarily 52 unbudgeted loads. |
| Lowerer supply ports with planning reservations | 0 / 33 | Across 46 lowerer versions, a parameter such as output current does not specify the named input load. |
| Production converter screening records with a device transfer fact | 12 / 18 | AP63203's VIN→SW fact is not the recipe's input→output transfer. TPS22918 has a series recipe but no such device fact. |
| Selectable versions with allocatable pins / fixed maps | 22 / 12 | Neither proves simultaneous assignment or escape routing. |

The inventory exposes a repeated distinction: device behavior, circuit ratings and planning assumptions are not interchangeable. Preserve full-input floors such as TPS62162's 0.6 A. Publish the LDO transfer convention at its recipe factory rather than repeating three device lists in the budget. Do not default an unqualified interface to a 0 A load.

## Which representation is authoritative?

| Layer | Authoritative evidence | Limits and duplication |
|---|---|---|
| Requirements | `requirements.py` canonicalizes units, scope and provenance. `engineering_ir.py` retains owner IDs, normalized quantities, resources, transfers and open claims. | A transfer is a required behavior, not a physical source edge. A bare count can refer to contacts rather than housings. A current requirement is not a measured consumption or a source contract. |
| Component facts | `part_identity.py` binds reviewed orders, physical features, package, pin map, operating limits and evidence. `sourcing_policy.py` checks actual assembly and retail identity and stock separately. | Exact device limits do not qualify the support circuit. Missing provenance, wrong-order inventory and explicit substitutions are different failure classes. E1 stopped on both exact orders being dry. |
| Capability discovery | `capability_index.py` projects registered parts, lowerers and recipes. `recipes/resolver.py` checks exact mandates, direction, input envelope, output setpoint and owned current. | The index is a projection, not another source of truth. GPIO counts overlap. A selectable record does not prove that the solver can find, power, place or source it. |
| Local circuitry | `recipes/models.py` and `recipes/registry.py` bind versioned support components, contact ownership, assertions and placement constraints. `lowering.py` computes smaller circuits. | Local evidence varies by constructor. A rated source, a load reservation and an inclusive input reservation have different meanings. Recipe text about startup or heat is not a machine-checked operating bound. |
| Composition | `server/composition.py` selects reviewed assemblies. `server/resolution.py` invokes `topology_solver.py` or validates a scoped proposal. `architecture_intent.py` maps rail names to actual source contacts; `stage_semantics.py` checks operating conditions. | The solver originally flattened all loads onto one output. Architecture checks separately estimated converter inputs, then adjusted certain protected outputs, then propagated series paths. Three traversals cannot reliably resolve arbitrary alternating stages. |
| Acceptance | `server/electrical_session.py` stages semantic checks and rebinds accepted decisions, source versions, assets and graph digests before publication. `synthesis/validation.py` checks actual polarity and power transfer. `eval/composition_witness.py` separately observes device contacts. | A solver assignment is neither Wiring nor a manufacturing receipt. Keep the independent witness separate. Neither current planning nor DRC proves a complete thermal or transient envelope. |
| Physical | Recipe constraints, `synthesis/bench_power.py`, native placement, `cli_app.py` promotion and archive gates, and independent delivered-board evidence. | The two Phase F exports were diagnostic retries of one topology. No controller, high-current, RF or enclosure result follows from them. |

## Two traces and a counterexample

- D1/D2: reviewed input and delivery demand → two terminal owners on a shared rail → exact sourcing and operating-profile consent → Wiring → contact witness. Different voltages share a connectivity digest. A graph comparison alone misses the change; retain voltage evidence and approval. Both first physical attempts failed before synthesis, both separate diagnostics exported.
- P7: 1 A external plus two limited indicators → 1.00534 A against a 1 A ceiling → reject before Wiring. `topology_solver.solve` accounts for that load; an independent branch must not spend or borrow the same budget. The solver's success on this early rejection does not prove an arbitrary submitted architecture safe.
- Counterexample at the architecture boundary: an upstream converter feeds a series switch which feeds two known loads. Before H, the converter input was estimated before the switch forwarded its downstream demand. Only select LED/pixel outputs had a general aggregate converter check. A valid switch rating cannot justify overloading a smaller upstream converter. The same problem occurs when two downstream converters share a supply. Use one order-independent graph, not a switch-specific exception.

## Ranked changes and boundary for H

1. **Power correctness first.** Use a net identity, not voltage or sheet, as the resource key. Traverse converters and series devices together. Sum concurrent consumers by port; for an inclusive reservation use the greater of the registered floor and transferred demand. Keep unknown demand visible; do not reduce an allocation on incomplete evidence. Reject unqualified paralleling, loops and proven overloads. Preserve stricter strip, pixel, series, PD and device-specific checks. Bind the implementation to replay.
2. **Ownership and search.** Repeated regulators and terminals must retain one source per independent branch. Never divide an unowned load, duplicate a count or silently change a requested physical bank. Preserve typed conflicts, then generalize joint assignment in I.
3. **Qualification data.** Separate planning constants from guaranteed efficiency, quiescent current, minimum load, input tolerance, thermal derating, protection and sequencing. Treat unsupported envelopes as such. Do not infer these values from a family name or copy review prose into a rating. Version and independently qualify additions in J.
4. **Delivery.** Propagate obligations into layout and inspect board-backed evidence in K. Retain frozen approvals and affected-owner diagnostics for L. Measure transfer only under M's independent custody.

No device integration was attempted in this audit. Historical per-device engineering hours and qualification hours are unknown. For new devices record exact order and revision, primary evidence, local and shared edits, exceptions, hours by activity, independent surrounding designs and resulting regressions separately.
