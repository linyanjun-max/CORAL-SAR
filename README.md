# CORAL-SAR

**CORAL: A Coverage-Oriented Residual Allocation Layer for Fixed-Alarm SAR Oil Spill Localization**

CORAL allocates a fixed number of residual localization boxes across crops linked by source provenance. It reads frozen detector candidates and preserves alarm identities, every above-threshold box, and the realized additional-box budget. Native coordinates and confidence scores remain unchanged.

This repository provides the manuscript's **selection code, frozen exports, and allocation ledgers**. It is currently private. No public release or archival DOI has been issued.

## Reproduce the saved-candidate results

The checked entry point is a dependency-free JavaScript implementation. It requires Node.js 18 or later (checked locally with Node.js 24.18.0), and does not require a GPU, Python packages, model weights, or original imagery.

```bash
node replay.mjs --stage PlanOnly
node replay.mjs --stage SelfTest
node replay.mjs --stage Verify --output allocation_ledgers
```

`Verify` recomputes selection and metrics from all 21 archives and checks the supplied ledgers and archived metric anchors. To regenerate outputs in a separate directory:

```bash
node replay.mjs --stage Run --output replay_output
node replay.mjs --stage Verify --output replay_output
```

Existing unequal outputs are rejected. The frozen exports are never modified. `SHA256SUMS` and `release_completion.json` identify the checked preparation snapshot.

## Included materials

| Files | Contents |
|---|---|
| `acquisition_seed*.zip` | Six acquisition-disjoint DARTIS repeats, four folds each; candidates, reference rectangles, calibration scores, frozen gates, and archived statistics |
| `historical_seed*.zip` | Six historical DARTIS repeats, four folds each; native candidates, references, gates and archived metric anchors |
| `detector_*.zip` | All eight comparison detectors, four folds each, at seed 20260916 |
| `gulf_of_mexico.zip` | All 24 held-date/teacher records for the two eligible Gulf detector sets, including source references and original selected-row anchors |
| `allocation_ledgers/*_ledgers.json.gz` | 21 allocation ledgers; native candidate indices, protected output, crop membership, group quotas, and greedy decisions with native scores, overlap and utility |
| `allocation_ledgers/results.json` | Replayed per-fold/request metrics, acquisition-component statistics and primary mean effects |
| `allocation_ledgers/verification.json` | Actual verification scope, engine, output hashes and statistical provenance |
| `archived_results/` | Original summaries, Gulf allocation results, and the historical nine-method selected-row records; receipts identify original-file hashes |
| `provenance.json` | SHA256 lineage for 985 original source files, plus compressed and uncompressed archive hashes |
| `replay.mjs` | Checked independent scalar implementation of grouping, allocation, strict/weak support, area metrics and delivered-box AP |
| `coral.py`, `replay.py`, metric helpers | Python implementation and archived metric functions; NumPy is listed in `requirements.txt` |

Each ZIP contains a single UTF-8 `pack.json`. Candidate indices are zero-based positions in the original exported list. Original coordinates, confidence values and export order are retained without rounding. Portable archives replace machine-specific paths with public identifiers or logical source locations.

The eight detectors are DEIM, D-FINE, Wholly-WOOD, YOLOv12-L, DEIMv2-S, Grounding DINO-T, YOLOv10-B and RTMDet-L. Their historical comparison uses each detector's protected output at its frozen gate. Other policy outputs in the ledgers are saved-candidate replay outputs, not additional detector training or a newly tuned benchmark.

## Allocation rule

The frozen gate separates protected candidates $H_i=\{c:q(c)\geq\tau\}$ from residual candidates $L_i$. Only crops with a nonempty protected set contribute residual candidates. Compound Sentinel-1 product identifiers are joined transitively, with a trailing `.SAFE` ignored.

The group quota preserves the allowance available under per-crop K2:

$$B_g(K)=\sum_{i\in g}\min(K,|L_i|),\qquad K=2.$$

At each greedy step:

$$u_i(c)=q(c)\left[1-\max_{h\in H_i\cup S_i}\mathrm{IoU}(c,h)\right].$$

Overlap is updated only within the selected crop. Ties use native score, crop index and native candidate index. The discounted utility is used for selection; delivered detections retain the original confidence score.

The five policies are `protected`, `K2`, `crop_geometry`, `pool`, and `geometry` (CORAL). Reference annotations are used only by the evaluation functions and do not enter selection.

## Cohorts and metric definitions

| Cohort | Population | Role |
|---|---|---|
| Acquisition-disjoint DARTIS | 1,553 crops, 1,486 XML records, 965 no-oil crops | Primary experiment: six four-fold repeats, seeds 20260915–20260920 |
| Historical DARTIS | 1,243 crops, 1,163 XML records, 769 no-oil crops | Historical allocation and eight-detector comparisons; reported separately |
| Gulf of Mexico | 290 physical crops and 129 crop-local reference components | Two eligible detector sets; 258 model–target readings |

At the 5% calibration request, the primary strict-support gain is **25.50 records over per-crop K2** and **10.50 over score-ranked pooling**. At 1%, the corresponding gains are **24.33** and **−0.67**. Cohort counts are not combined.

Strict support counts reference rectangles with at least one delivered box at IoU ≥ 0.5. It is distinct from one-to-one true positives and AP. Delivered-box AP uses native scores and the 101-point precision envelope, macro-averaged over folds. A 5% calibration request does not force the evaluation false-alarm rate to equal 5%.

The protected-only policy uses fewer boxes than the allocation policies. Equal box budgets apply among K2, per-crop geometry, score pooling and CORAL. The eight-detector comparison uses each detector's own gated output and therefore has different delivered-box counts.

## What was checked

The independent scalar replay checks all 184 fold/request records against available archived metric anchors, the primary acquisition-component counts, all protected/alarm/quota invariants, and the Gulf selected native candidate lists. The final `Verify` pass checks the saved output ledgers as well. The source implementations used NumPy; the checked JavaScript implementation computes the selection and metrics independently.

The 20,000-draw bootstrap intervals in the JavaScript output are **retained from the archived statistical summary**. Every acquisition-component input to that calculation is independently recomputed and matched. The JavaScript check does not claim to regenerate the bootstrap draws. This is recorded as `bootstrap_recomputed: false` in the verification receipt.

The Python implementation contains the archived crossed-bootstrap procedure and can regenerate its draws with NumPy:

```bash
python -m pip install -r requirements.txt
python replay.py --stage Run --output python_replay_output
python replay.py --stage Verify --output python_replay_output
```

Its small self-test passed locally. The complete Python run was interrupted by the execution environment's approval controls, so the supplied full-run verification receipt is from the independent JavaScript implementation. This limitation concerns that execution path; it does not change the frozen detector exports or original statistical results.

## Dataset attribution

- Yang and Singha (2025), *Oil Slicks, Look-Alikes and Other Remarkable SAR Signatures in Sentinel-1 Imagery in the Eastern Mediterranean Sea in 2019*, PANGAEA: [doi:10.1594/PANGAEA.980773](https://doi.org/10.1594/PANGAEA.980773). The manuscript identifies the source data as CC BY 4.0. Reference metadata and rectangles retain this attribution.
- Ramirez (2021), *Oil Spill Segmentation*, Zenodo: [doi:10.5281/zenodo.4672426](https://doi.org/10.5281/zenodo.4672426). Gulf crop-local reference components are derived evaluation records. Original imagery and its source terms remain with the dataset provider.

Detector implementations, pretrained checkpoints and original satellite imagery remain with their respective providers. Training, image preprocessing and detector forward passes are outside this saved-candidate replay package. Replaying previously exposed evaluation exports is not new independent scientific confirmation.

## Publication status

Keep the repository private until the owner chooses to publish. The portable files listed in `release_completion.json` form the checked snapshot. Any `raw_exports/` left from the initial private import is a separate archival copy and is outside this snapshot; it may retain machine-specific metadata and should be reviewed before publication.

Software licensing and the final manuscript repository citation still need an author decision before public release. No archival DOI has been created, and no placeholder DOI should be presented as a real identifier.
