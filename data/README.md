# data

Nothing in here is committed except this file. On the cluster each case is a symlink to its folder
in the ATLAS export, straight under `data/`:

```bash
for c in /path/to/atlas/*_animal_trial_*; do ln -s "$c" data/; done
```

Or set `data_root` in `configs/paths.yaml` to point somewhere else.

## Layout

```
data/
├── README.md                          this file (committed)
├── ATLAS_README.md                    the export's own README: formats, frames, time sync, case notes
└── <case>/                            symlink, e.g. 211116_animal_trial_10
    └── <case>_training/               pass this folder as --case / CASE_DIR
        ├── <case>.h5                  one row per frame of every lap clip: poses, status, timestamps
        ├── clips/lap_NNNN.mp4         laparoscope clips (also room_/ego_NNNN.mp4 if present)
        ├── ct/ct.json                 CT manifest: series, pre/post insufflation, registration
        ├── ct/<series>.nrrd           CT volume, HU, DICOM patient space (LPS, mm)
        ├── ct/<series>.obj            body surface mesh, same space
        └── atlas_sidecars/            review provenance (edits, OoBNet scores, sync.json)
```

Cases on the cluster: 01–05, 07, 09–18 (`<yymmdd>_animal_trial_NN`). 06 has no usable registration
and 08 was never exported; see the case notes in `ATLAS_README.md`.

Example, from the repo root:

```bash
CASE_DIR=data/211116_animal_trial_10/211116_animal_trial_10_training \
  sbatch cluster/slurm/unproject_to_ct.sbatch --frame 0:56
```

Anything derived from the data (resampled CTs, extracted frames, meshes, depth maps) goes to
`outputs/`, not here.
