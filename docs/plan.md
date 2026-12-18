# Plan

Goal: simulate insufflation from the pre-insufflation CT, compare with the real post-insufflation CT,
and use laparoscope video to make the simulation patient-specific.

| Step | What | Who | Code |
|---|---|---|---|
| 1 | Reproduce Bano et al. on the porcine cases, benchmark | Pair A | `simulation/`, `evaluation/` |
| 2 | Run it on the human cases (qualitative) | Pair A | `simulation/` |
| 3 | Reconstruct the real insufflation from video; tune the simulation to it | Pair B | `vision/`, `geometry/` |
| 4 | Evaluate on porcine: simulation with vs without video refinement | all | `evaluation/` |

## Pair B next steps

- [ ] Get to know the dataset: one porcine and one human case end to end
- [ ] Video <-> CT visualiser (`viz/video_ct.py`, `scripts/vision/visualize_case.py`)
- [ ] Check: tracked camera positions lie inside the gas in the post-insufflation CT (`evaluation/checks.py`)
- [x] Run DA3 on porcine frames; give it metric scale from the poses (`scripts/vision/run_depth.py`)
- [ ] Unproject into the CT, compare with the post-insufflation CT surface (`run_depth.py` per window, `reconstruct_case.py` whole case; `evaluation/metrics.py`)
- [ ] FoundationStereo on the human stereo video

## Open questions
