# Hand-over track A to track B (2026-12-28)

What the evaluation (track B, Daria) needs from the simulation (track A). Pigs: case 03 and case 10. The files are **not in git** (animal data); they are in
`outputs/bano03/` and `outputs/bano10/` of the track A folder on the cluster (path from Adrian; his home folder is closed
for other users, so the files have to be copied to a shared folder or opened first). `<out>` = one of the two; same structure, names and formats in both.

## 1. Files

| File in `<out>` | Content |
|---|---|
| `sim/<run>/surfaces_final.npz` | **main input:** simulated surfaces at 12 mmHg. `surfaces_start.npz` = the same surfaces before the gas (gravity on) |
| `eval_final/gt_surfaces.npz`, `pre_surfaces.npz` | real post CT surfaces, already moved into the pre CT frame; surfaces of the pre CT |
| `final_masks/pre_labels.npz` | frozen pre mask, `labels`: 0 outside, 1 wall, 2 diaphragm, 3 abdominal viscera, 4 thoracic viscera |
| `final_masks/post_eval.npz` | frozen post masks (bool): `body`, `cavity` (gas + viscera), `abdo` (viscera), `gas`. In the **post** CT frame |
| `final_masks/registration.json` | `T_post_to_pre` (4x4) |
| `sim/<run>/result.npz`, `mesh/contact_coarse_smooth4_iw.npz` | all node positions over time; the tet mesh (`points`, `tets`, `tet_label`, same numbers as the mask) |

Runs: `nw_tied` (Bano, bonded), `sc_contact` (Bano with contact), `sc_contact_A` (variant A), `sc_gravity` (gravity step only).

**Format.** Surfaces: `<name>_v` (N x 3, float64) and `<name>_f` (M x 3, vertex index), names `skin`, `inner_wall`, `abdominal_viscera`, in runs also `thoracic_viscera`.
Load: `z = np.load(f); trimesh.Trimesh(z["skin_v"], z["skin_f"], process=False)`. Masks: array `[i, j, k]` plus `spacing`, `origin`; position = `origin + index * spacing`.

**Units and frame.** Millimetres, **pre CT, LPS** (x to the left, y to the back, z to the head). Only `post_eval.npz` is in the post CT frame.
**Registration.** `p_pre = T_post_to_pre[:3,:3] @ p_post + T_post_to_pre[:3,3]`. Rigid, fitted on spine and pelvis only. The ATLAS poses (`T_pig_CT`) belong to the **post** CT.

## 2. Results

Mean distance simulated to real post CT surface in mm (skin / inner wall / viscera).

| Run | Case 03 | Case 10 | Strict pass (03, 10) | Usable (03, 10) |
|---|---|---|---|---|
| Do nothing (pre CT) | 9.3 / 15.1 / 6.6 | 12.2 / 17.8 / 7.9 | – | – |
| Bano, bonded | 5.7 / 6.1 / 8.8 | 6.6 / 9.9 / 10.7 | yes, yes | yes, yes |
| Bano, contact | 4.4 / 5.8 / 7.0 | 6.0 / 9.0 / 8.8 | **no, no** | yes, yes |
| Variant A, contact (gas also presses on the viscera, **deviation from Bano**) | 3.4 / 4.8 / 5.6 | 4.8 / 7.9 / 7.9 | **no, no** | yes, yes |

- **Strict pass** (rule fixed before the runs): 12 mmHg reached, at rest, no inverted tets, no viscera point more than 1 mm inside the wall.
- **Usable:** same, but at most 5 points in the wall, none deeper than 3 mm. This was **extended to the main runs after seeing the results**. Always report both states.
- The bonded run has no contact, so penetration is not judged there. Both gravity steps pass both rules. Script: `scripts/bano_two_states.py` (writes `eval_final/states.md`).

## 3. Run one pig

`DRY=1 bash slurm/bano_case_chain.sh runs NN` prints the jobs, without `DRY=1` it submits them; then `... eval NN <4 job IDs>`. **Never `runs 03` or `runs 10`: this overwrites the final runs.**

| A new pig needs | Time (jobs measured on both pigs, manual work estimated) |
|---|---|
| `configs/bano_caseNN.yaml` (copy, change case and paths; check with `bano_same_params.py`), CT cache (`bano_prepare.py`) | 15 min |
| Masks: nnInteractive prompts by hand on pre and post CT, pelvic limit, registration, `bano_mask_check.py` (GPU 11 GB) | 1 to 3 h work |
| Look at the overlays, approve, freeze (`final_masks/` read-only, checksums in `configs/`) | 30 min work |
| Meshes, table and gravity check | 10 min |
| Gravity (12 CPUs, 16 GB) / then Bano and variant A (12 CPUs each) / bonded in parallel (4 CPUs) | 14 to 15 h / 2.5 to 4 h each / 15 min |
| Evaluation and report | 5 min |

Total: about half a day of work and 17 to 23 h of computing, plus waiting in the queue. About 1.5 GB per pig.

## 4. Limitations

- No contact run passes the strict rule: in each, one single point slipped through the wall.
- The viscera are the weak point: one block with one stiffness, and they sink less than in reality. Part of the error comes from a smaller viscera mask in the post CT, which the model cannot reproduce.
- Masks come from nnInteractive plus our review, not from an expert. Case 10 has free air in the pre CT (counted as viscera), an opening in the abdominal wall, and lies rolled.
- Two pigs only. Own assumptions (Poisson ratio of the viscera, no friction, attachment at the kidneys) are marked [A] in `configs/`.

## 5. Merge

`insufflation/quick_eval.py` + `scripts/bano_eval.py` are a small stand-in for track B's evaluation. On 2026-12-28 there was no track B branch on `origin`, so nothing could be compared; details in `docs/phase-1-track-a.md`, point 26.
