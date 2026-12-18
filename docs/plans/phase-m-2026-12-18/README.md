# Phase M — public evaluator custody and spending dry run

**Decision: public infrastructure exercised; independent custody and a paid pilot remain on hold.** This run used two immutable public rule declarations and three dimensionless capacity checks, not KiCad boards, private briefs, fresh users or qualified devices. No external calls, provider keys, real charges, deployment or confirmation. The public diagnostic ran under one OS account; the roles were distinct credentials, not independently operated teams.

## Reproduce

From the worktree on Linux with Python, SQLite and `libseccomp.so.2` (`pytest` for the scoped checks):

```sh
root=$(mktemp -d)
export HOME="$root" TMPDIR="$root" PYTHONPATH="$PWD" KICRAFT_LLM_MODE=offline
python=/home/kicraft/KiCraft/.venv/bin/python   # or the local test interpreter
"$python" -B -m kicraft.eval.custodian_public "$root/public"
"$python" -B -m pytest -q -p no:cacheprovider tests/test_custodian.py
```

The `public` directory must not exist. The command prints the aggregate and denial checks and leaves `public/ledger.sqlite` for inspection of this **public** evidence. Remove the disposable root when finished. The individual artifacts, diagnostics, charge history and exposure receipts are not part of the release. The worker receives one public input and one revision over stdin, in a fresh home and working directory with no inherited credentials or descriptors, using the existing network-denial guard. It executes a fixed checker; it is not a filesystem sandbox for untrusted revisions.

## Observed

- Public freeze `2d099a2ee775f9017f7a5d5922d4d1e73bca750d31b5a8956e0fd8641aa29386` pins both revision payloads, public evidence, policy, oracle, denominator, retry limit and charges. Baseline `ee21be2f0665507bcb8286d94c28d9ce7e9dc7611b356c37090b0352f6d90ad7`; candidate `904ccd7ca7129235d9c075dcba4a67021e6b3489fc37932197f8bec8f6ce3f5f`.
- Of three cases per revision, baseline passed one, produced one wrong artifact instead of the required stop, and failed twice on the empty-load case. Both worker failures remain in the ledger; the case counts as one failure. Candidate passed all three. Paired outcome: one unchanged pass and two gains. These are exact checks of public artifacts, not an engineering-transfer result or a raw-brief fulfilment measurement.
- Seven dry-run units booked under a cap of 16. A six-unit unresolved charge and two live four-unit reservations denied a six-unit retry. Settling the other two at one unit each made room for the retry while the first charge remained held. The first charge blocked release after both runs and a complete adjudication. It was then reconciled at one unit; no monetary spend occurred.
- Fifteen scripted denials cover incorrect revision, role misuse, unreviewed/duplicate exposure, undeclared work, unreserved or replayed dispatch, voiding dispatched work, an over-cap retry, retirement and premature or unreconciled release. Eleven scoped tests passed, including concurrent transactions at the cap, duplicate charge receipts, a bound breach that stops new dispatch and release, missing/false dispositions, permanent retirement and separate lane denominators.

## Operator boundary

Use `kicraft.eval.custodian.Custody` only within a custodian-owned process and directory. Initialize one authoritative ledger with an independently pinned public plan and distinct role secret hashes. The submitter only uploads the two pinned byte sequences. The reviewer receives the input packet without revision bytes, answers or outcomes. Reviewer approval and both submissions gate each exposure. Only the gateway can reserve the declared worst case and consume a reservation once; every retry reserves separately against booked charges plus all outstanding holds. Unknown charges stay held without expiry. Only a never-dispatched reservation can be voided; a definitive settlement needs its own unique receipt. An actual charge above its bound is preserved and stops dispatch and release. The runner records artifact bytes or typed failures and closes the entire denominator; the judge checks the frozen artifact pin without accepting runner pass flags. The curator retires the cohort, including partial exposure. The release authority then atomically checks both runs, each judgement and the charges, and emits counts by lane.

SQLite serialization and role checks apply to one authoritative ledger, not copies or independent roots. They do not protect against the account that owns the database, provide independent identity, validate billing receipts with a provider, or prevent a provider call outside the gate. Do not use this public harness as a paid boundary. The real gate requires separate accounts and operating custody (including backups and logs), externally enforced per-request maxima with all provider credentials exclusively behind one non-bypassable cumulative gateway, durable charge reconciliation and independent audit of privacy and release. The unchanged Phase E pilot must also be authorized and frozen before exposure: 30 novel feasible inputs across three families, 30 familiar matches, ten additional pairs and ten distinct stops (90 cases per revision). The three public cases do not satisfy any pilot or confirmation threshold.
