# Track B surface evaluation protocol v1

The [Pair A plan](context/pair-a-plan.md) requires an unchanged preoperative baseline,
per-structure numbers, colour maps and interactive inspection. The primary metric follows the
[project summary of Bano et al., section 6](context/bano-2012.md). Sampling, boundary handling,
diagnostics and sensitivity analyses below are project decisions. Freeze these before scoring runs.

## Candidate policy

Record the anatomical decision in ignored outputs/track_b/protocol/selection.json before looking
at errors. Refined is the provisional primary where explicitly selected after visual review.
Residual posterior soft tissue may still include paraspinal muscle. The diaphragm label is thin
and uncertain, with unresolved overlap at the cranial interface. Bone removal cannot establish
correct muscle separation. Kidney coverage is a safeguard, not evidence that the whole posterior
envelope is correct. Neither segmentation nor registration has final anatomical approval.

Keep the original nnInteractive candidate and the shared frozen-annotation fallback separate.
In a case without manual labels run the same three annotation-guided model predictions and fallback,
skip label-guided refinement and keep the primary unset pending review. These variants share
anatomical information, including a pelvic limit inherited indirectly from Track A. They are
correlated alternatives. Never assign a primary by lowest geometric error. Never fill missing
targets from another candidate. The earlier threshold-only candidate lacks two required structures.

## Metric and scope

- Report skin, inner_wall and abdominal_viscera separately in pre CT LPS millimetres. The wall is
  the compartment proxy. Gas is diagnostic only. No vessel landmark score without paired landmarks.
- For every eligible referenced source vertex, compute unsigned Euclidean distance to the nearest
  point of the corresponding dense post-segmentation cloud. Include referenced target vertices
  plus one area-uniform sample per mm² rounded up, seed 413. Exclude faces touching marked scan
  or pelvic caps before sampling. Sample in the saved rigid frame once per structure and apply
  the inverse rigid transform to those same samples for the identity sensitivity arm.
- Use the unweighted arithmetic mean as primary. Report population SD, minimum, Q1, median,
  Q3, P95, maximum, valid count and coverage. Use linear quantiles. Preserve source vertex order,
  NaN for excluded vertices and a separate valid mask. No clipping in statistics. This measures
  sampled surface proximity, not tissue correspondence. Density, smoothing and one-way coverage
  affect results. A reverse-direction check, if added, must stay separate.
- Keep source points in the pre abdominal-to-thoracic interval from the first abdominal to last
  thoracic slice of the pre labels. Use a 5 mm lower guard on internal structures to limit pelvic
  cap contamination. Require 20 mm clearance from axial scan ends in both native grids, lateral
  field of view in both, and common support under identity and rigid alignment. For internal
  structures also apply the same 5 mm clearance above the most restrictive candidate pelvic
  plane in both alignments. Keep a fixed eligible source set across candidate comparisons.
  Search the full uncapped target so ROI cropping does not introduce artificial nearest edges.
- Generate the unchanged pre baseline from the shared pre model labels with Track B marching
  cubes. Body is labels > 0. The abdominal block (3) approximates both internal surfaces.
  This coincidence assumption can be wrong with pre-existing gas. Do not equate it with a
  gravity-adjusted simulation start. Mark scan caps and the abdominal cut plane.
- For each later run, use identical metric settings and report baseline minus run mean per
  structure. Positive means improvement. Separate strict pass and usable status, anatomy and
  geometric accuracy. Retain failed runs as flagged diagnostics. Never pool vertices across pigs.
- Later compare prespecified candidates under the same registration, then rigid vs scanner
  identity for each fixed candidate. Keep both residuals and paired changes. Do not refit,
  optimize, or select based on these differences. Store all numerical results and maps locally.
  Interactive error maps must use the same vertex errors, common colour limits in mm and a
  distinct excluded colour. No simulation results are required to test the baseline.

## Simulation handover extension (v1.1)

Score the archived Track A final and available start surfaces without changing them.
Retain all referenced skin components for the primary protocol. With no explicit cap
flags in the handover, proxy scan caps by proximity within one pre-label cell of the
working grid edges at start (or current state if start is absent), and internal pelvic
caps by proximity to the pre caudal plane at start. Exclude incident faces. Use the
intersection of start and final eligible vertices for a paired comparison when archived
topology matches. The gravity-only endpoint is diagnostic. Use Track A's archived
status reports for final states and leave start and baseline status inapplicable.

For the reverse diagnostic, query eligible referenced uncapped target vertices
against a dense, uncapped source cloud with the same deterministic sampling rule.
Build the source clouds once per case. The symmetric mean of the two directional
means weights the directions equally. Neither diagnostic represents correspondence.
Report final-state rankings by case, structure and candidate/alignment, regardless of
strict status, alongside strict and usable flags. Pig 10 may receive a provisional
designation based on the native CT audit before scoring. Keep the alternative.
