# Track B evaluation and handover

[Protocol v1.1](evaluation-protocol.md) specifies the frozen scoring rules. The
evaluation reads Track A's archived surfaces, status tables and frozen masks.
The preliminary Track A numbers enter only the post-scoring comparison. The
work requires the shared handover and the existing Step 5 and registration
archives in ignored cluster storage.

## Run on the cluster

Set `TRACK_A_HANDOVER_ROOT` to the shared handover through the environment or
the ignored `.env` file. Check the handover against its local SHA256SUMS.
Keep the candidate decisions in the ignored
`outputs/track_b/protocol/selection.json`. Run from the repository root.

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -v
umask 077
eval_job=$(sbatch --parsable slurm/evaluate.sbatch)
sbatch --dependency=afterok:"${eval_job%%;*}" slurm/compare_evaluation.sbatch
```

The evaluation publishes a complete case directory by atomic rename and rejects
an existing output path. For a repeat use
`python -m scripts.evaluate --case "$CASE" --output "$IGNORED_REPEAT_PATH"`
inside a compute allocation. Retain the Python lockfile and the input checksums
with any comparison of results across environments. The comparison job checks
cached map coverage and statistics, validates archived mesh and mask consistency
and repeats one primary forward distance query per case against regenerated
samples. It writes the repeat outcome with the private report.

- `outputs/track_b/evaluation/$CASE/metrics.json` contains distributions,
  geometric improvement, provenance and separate archived strict/usable states
  for every candidate, alignment, run and structure.
- The adjoining NPZ files hold vertex-order errors, eligibility, and source
  and target geometry in LPS mm. NaNs mark excluded source vertices.
- `outputs/track_b/reports/$CASE/{comparison.json,summary.md}` contains
  sensitivity ranks, paired changes, verification and the Track A comparison.
  Each comparison step changes a defined evaluation choice. The change from
  Track A's frozen mask extraction to the Track B target combines segmentation
  differences with working grid and pelvic exclusion. The source step includes the switch to the Track B pre baseline mesh and
  skin component handling. The boundary step includes source eligibility and
  removal of the Track A target search collar.
  These sequential effects can interact.

The pre-CT block supplies both internal baseline surfaces. The projected source
cap flags approximate cuts in the simulation archives. Run meshes have
different vertex densities and the reported forward mean weights vertices equally.
The surface distances are unsigned. They cannot establish organ correspondence
or diagnose interpenetration. The usable criterion was extended to insufflation
runs after the Track A results were available. Variant A applies pressure to
viscera as well as the wall. The paper's evaluation region and sampling are
insufficiently specified for a benchmark-equivalence claim.

## Viewer

```bash
sbatch --partition=students --mem=8G --cpus-per-task=2 --time=02:00:00 \
  slurm/viewer.sbatch 211116_animal_trial_10 8095 --evaluation
```

Use the SSH tunnel printed in `outputs/logs/viewer-JOBID.out`. Check for an
existing evaluation viewer before submitting. The evaluation mode loads only
cached geometry and metrics. It shares the debug viewer's launcher and Viser
scene controls. Toggle the target mesh, source mesh and error points separately.
The viewer shows the requested and displayed selections while preparing an update.
Rapid changes replace pending requests, and the scene and table update together.
The post CT overlay uses a simplified display mesh. The 0–30 mm colour scale
is fixed for both cases and all structures. Grey means
excluded and errors above 30 mm saturate only in the display.

For native post CT review use the existing `--ground-truth` mode with
`--candidate-source refined` for the label-guided candidate or
`--candidate-source nninteractive` for the unlabelled case and its fallback
comparison. Use the registration mode to inspect vertebrae and both iliac
wings. Approval needs review of the wall opening and thin regions, the
cranial diaphragm interface, the caudal cutoff, posterior muscle and kidney
inclusion, and separation of bowel gas, intraperitoneal gas and external air.
The Pig 10 fallback shares Track A annotation guidance. The bone and exterior
checks are heuristics. The remaining anatomical uncertainty applies to the
entire evaluation.

## Track A integration

Agree on the handover schema and delegate benchmark scoring to Track B while
retaining Track A mechanical checks and simulation-specific diagnostics. For
future exports, include authoritative CT/pelvic cap masks, typed run QC, and
frame/grid metadata alongside the surfaces. Review the merged environment
and run the synthetic and cached handover tests in a separate integration
branch before opening a merge. Keep the final simulation outputs read-only.
