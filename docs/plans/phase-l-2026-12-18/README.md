# Phase L — Scoped electrical recovery

**Revision:** base `93bd530fb6d019b9b826084ab54c39a9b786136d`; comparison is the Phase L working-tree change. No independent evaluation, deployment, or paid calls.

## Decision and evidence

- **Repair authority comes from the accepted graph.** A build report must agree on a single model-owned BOM or wiring unit. Conflicting requirement, reference, or pin coordinates stop before dispatch. When the evidence identifies contacts, only those contacts may change; when it identifies BOM references, other accepted components in that unit must survive. Accepted named order occurrences cannot be silently removed or changed. BOM edits revalidate dependent wiring and rebind unchanged siblings by proven part identity and exact pin set. Existing aggregate and publication gates still decide acceptance.
- **Useful differences:** on the existing two-owner terminal/control fixture, changing terminal count renumbered the control header. The control wiring was rebound with zero control requests and the final graph replayed with no provider. A separate wiring control fixed a single contact but rejected both an unrelated contact on the same part and a contact on another part. A separate BOM control kept an unrelated bias component inside the affected unit.
- **Terminal controls:** two materially different drafts that both left four of eight required contacts stopped after two calls with the same scoped finding. Offline replay produced the same receipt. Equivalent proposals, malformed responses, conflicting owners, missing qualification, stock, proven pin infeasibility and bounded pin-search exhaustion have distinct evidence; none grants a whole-stage redraft. A measured courtyard violation with two overlaps and a −0.2 mm gap stopped with no electrical redesign. The procedure does not automatically move footprints, reroute copper, select an alternative order, or qualify a part.
- **Accounting:** each resolver receipt binds the input, baseline and validated resulting unit sets to digests. It records the build trigger, local proposal and defect fingerprints, proven sibling reference maps, terminal cause, logical drafts, settled USD and unresolved exposure separately. The receipt follows the caller outcome and is stored as a typed `proposal_recovery_receipt` diagnostic in build recovery history. Stopped, parked and budget-refused redrives consume the durable recovery allowance; provider refusals before dispatch add no logical draft. The recorded example costs are synthetic meter receipts, not real charges.

A successful receipt can be checked against the saved unit set without a provider; replaying **rejected trials** requires the original accepted proposals and captured structured replies (the receipt stores hashes, not raw prompts, reasoning, or discarded drafts). This does not establish full-board recovery, a failure-class coverage rate, or convergence when the failing check cannot furnish an unambiguous local owner. Automatically repairing a physical region remains outside this change.

## Reproduce

From the comparison worktree, with the repository virtualenv:

```sh
h=$(mktemp -d)
trap 'rm -rf "$h"' EXIT
HOME="$h" PYTHONPATH="$PWD" KICRAFT_OFFLINE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  /home/kicraft/KiCraft/.venv/bin/python -B -m pytest -q -p no:cacheprovider \
  --basetemp "$h/tests" tests/test_bom_reconcile_deterministic.py \
  tests/test_build_recovery.py tests/test_stage_driver_retry.py \
  -k 'typed_bom_recovery or recovery_from_owned_ref or recovery_requires_all or non_electrical_or_unproven or repeated_deficit or named_order or preserves_other_contacts or preserves_unrelated_parts or runtime_budget_refusal or invalid_response_cannot or equivalent_bom_recovery or aggregate_sibling_defect or not_grant_first or measured_physical_failure or stopped_redrive_accounts or repeated_failure_stops or readable or repeated_bom_deficit or wiring_gate_is_wiring_owned'
```

Observed: **26 passed**, 173 deselected, 14.67 s; one KiCad SWIG deprecation warning. No full build or full-suite run.
