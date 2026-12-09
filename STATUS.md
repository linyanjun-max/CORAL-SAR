# Checked private preparation snapshot

Repository: https://github.com/linyanjun-max/CORAL-SAR. Keep visibility **Private**.

The missing saved-candidate materials have been consolidated into 21 portable ZIP archives: six primary repeats, six historical repeats, eight external detectors, and the complete Gulf held-date replay population. `provenance.json` binds 985 original source files and every portable archive.

The independent JavaScript replay computes the allocation and scalar metrics for all 184 fold/request records, generates 21 native-candidate allocation ledgers, and compares the results with the original archived anchors. `allocation_ledgers/verification.json` records the final saved-output check. `release_completion.json` is written only after that check and the final file hashes pass.

The primary strict-support contrasts match the archived results:

| Calibration request | CORAL − per-crop K2 | CORAL − score pooling |
|---|---:|---:|
| 5% | +25.50 | +10.50 |
| 1% | +24.33 | −0.67 |

Original archived summaries and selected-row ledgers are also included under `archived_results/`.

## Exact verification scope

- Native candidates, protected sets, alarm identities, exact realized quota and deterministic tie rules are checked during replay.
- The scalar implementation recomputes support counts, AP and area-related metrics and matches the archived anchors.
- Gulf native selected-row lists are matched against the original ledgers.
- Primary acquisition-component statistics and mean effects are recomputed and matched.
- Bootstrap intervals are retained from the original statistical archive. Their acquisition-component inputs are independently recomputed, but the JavaScript verifier does not regenerate the 20,000 bootstrap draws.
- The small Python self-test passed. A complete Python run was interrupted by local execution approval controls. The full checked entry point is `replay.mjs`, which does not load that Python environment.

No detector was trained, no model was run, and no original image pixels or new test data were accessed.

## Before a public release

The owner still needs to choose the software license and final citation/DOI plan. Any legacy `raw_exports/` from the first private import is outside the checked portable snapshot and should be reviewed for local-path metadata before publication.
