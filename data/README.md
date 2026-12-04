# data

Nothing in here is committed. On the cluster, symlink the dataset: `ln -s /path/to/dataset data/raw`
(or set `data_root` in `configs/paths.yaml`).

- `raw/` the dataset as delivered, read-only
- `interim/` converted/cached intermediates (resampled CTs, extracted frames, meshes)
- `processed/` per-case inputs ready for the pipeline

Proposed per-case layout for `processed/` (to be fixed once we've looked at the raw data):

```
processed/<cohort>/<case_id>/
  ct_pre.nii.gz  ct_post.nii.gz (porcine only)
  seg/           label maps + meshes
  video/         frames (stereo: left/ right/)
  poses.csv      tracked scope poses, synced to frames
  calib.yaml     intrinsics, distortion, hand-eye, stereo baseline
```
