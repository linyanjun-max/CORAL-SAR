# Private preparation status

The owner requested private archival first. Repository: https://github.com/linyanjun-max/CORAL-SAR.

| Material | Included form |
|---|---|
| Acquisition-disjoint DARTIS: 6 seeds × 4 folds | Portable candidate ZIPs with native scores, coordinates, references, calibration scores and archived results |
| Historical R50: 6 seeds × 4 folds | Portable candidate ZIPs |
| DEIM, D-FINE, Wholly-WOOD, YOLOv12-L, DEIMv2-S, Grounding DINO-T | Portable ZIPs, four folds each |
| YOLOv10-B and RTMDet-L | Original JSON exports, thresholds, metrics and completion receipts under `raw_exports/additional_detectors/` |
| Historical references | Original four-fold bundles under `raw_exports/historical_references/` |
| Gulf of Mexico | Part of the original saved JSON inputs copied; completeness and remaining receipts are pending |
| Existing allocation ledgers | Not yet copied into this folder; original locations are listed in the handoff note |
| Selection and evaluation code | Portable draft plus archived implementation references |

## Checks actually performed

- A small selector self-test passed: linked product identifiers, closed gates, overlap discount, deterministic zero-priority ties and exact quota.
- Copied files were checked against their source SHA256 during transfer. The final transfer manifest, full-folder checksums and ZIP readability pass were not reached.
- The frozen data sources were not modified. No training, model forward or new image inference was performed.

## Pending before a verified public release

- Convert the remaining raw exports into the portable package schema.
- Finish copying Gulf inputs and archived summaries/ledgers. See the handoff note outside this repository folder for source locations.
- Consolidate the original-source hash ledger into the final provenance file.
- Complete a full end-to-end portable replay and check the archived per-fold metrics and primary bootstrap values.
- Generate the complete portable per-candidate allocation ledgers.
- Remove machine-specific source paths from original JSON metadata before publication.
- Finalize software/data licensing and the manuscript repository citation. No archival DOI exists yet.

This snapshot is suitable for private transfer and continued preparation. It is not labeled as a verified public reproducibility release.

Handoff inventory: 537 files, 161,217,603 bytes before subsequent documentation edits. All eight additional detectors are represented: six portable detector archives plus all four folds of YOLOv10-B and RTMDet-L in original JSON form.
