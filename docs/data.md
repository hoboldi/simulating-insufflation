# Data

All data stays on the chair's cluster.

**Porcine**: 16 procedures, CT before and after insufflation, monocular tracked laparoscope video.
Segmentations of procedure-specific structures (vessels, ureters, tumour mimic); organ segmentations coming.
Ground truth: the post-insufflation CT, and the laparoscope poses, which should all lie inside the gas.

**Human**: 3 cases so far, more on the way. Preoperative contrast CT, organ segmentations,
tracked stereo laparoscopes (robotic and conventional) giving metric depth.
No insufflated CT, so no ground truth; registration quality differs from case to case.

## Notes from looking at the data
