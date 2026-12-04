# scripts

Entry points that run one step on one or more cases, e.g.
`uv run scripts/vision/run_depth.py --cohort porcine --case P01`.
Keep logic in `src/insufflation/`; scripts only parse arguments, load configs and call it.
Each run writes to `outputs/<cohort>/<case>/<step>/`.
