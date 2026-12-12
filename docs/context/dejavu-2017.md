# DejaVu: Intra-operative Simulation for Surgical Gesture Rehearsal (2017)

N. Haouchine, D. Stoyanov, F. Roy, S. Cotin. MICCAI 2017. Inria Mimesis (Strasbourg), UCL CMIC (London).
Open access: https://hal.science/hal-01542395

Summary written for this project. Not a copy of the paper: read the original for exact wording and figures.

**Role in our project:** reference for how a FEM organ model is set up (material, attachments, dynamics) and how a simulation is combined with a real surgical image. It also names our gap: rigid registration fails under insufflation-scale deformation.

---

## 1. Idea

- "Just-in-time" simulation **during** surgery: the surgeon picks a frame from the live endoscope, a preoperative organ model is aligned to it, and the surgeon can virtually grasp, pull or cut the organ to rehearse the next gesture.
- The output image should look like the real scene (correct texture, lighting) while the organ deforms physically.

## 2. Notation and composition function

- `I`: intra-operative image chosen by the surgeon (ideally no instruments in view).
- `M`: labelled 3D mesh from preoperative CT/MRI (organ surface, internal structures such as vessels or tumours, surrounding anatomy).
- `K`: stiffness matrix of the physical model.
- `q`: binary vector per node. `q(j) = 1` means node j is attached (ligament, stiff muscle), `q(j) = 0` means free.
- `R, t`: rigid 3D/2D registration (rotation, translation) of the model to the image.
- `Θ`: appearance and illumination parameters.

Composition (Eq. 1):

`J = Ω_(R,t)(I, M, K, q, Θ)`

`J` is the rendered composite image. In practice a sequence of images is produced as the surgeon interacts.

## 3. Pipeline

1. **Pre-op:** segment tomographic images (ITK-SNAP), build volume mesh (CGAL, from a voxelisation of M), set material law, parameters and attachments `q` (SOFA).
2. **Intra-op frame selection:** pick image `I`.
3. **3D/2D registration:** done **manually** by the surgeon or an assistant, average **34 s**. Rigid only.
4. **Appearance + illumination:** inverse rendering estimates `Θ`.
5. **Composition:** simulate interaction, ray-trace the deformed organ onto an inpainted background.

## 4. Physical model and dynamics

- Spatial discretisation with FEM on a volumetric mesh of polyhedral elements (tetrahedral P1 in all experiments).
- Material behaviour can range from quasi-rigid (kidney, uterus) to hyperelastic (liver).
- Stress-strain relation linearised so nodal forces follow from displacements:

  `f(x + δx) = K(x) · δx`

  with `x` the current node positions and `δx` the displacements.

- Newton's second law for organ motion:

  `M · v̇ = g(x, v) + P`

  - `M`: mass matrix (here M is the mass matrix, not the mesh)
  - `v`, `v̇`: node velocities, accelerations
  - `g(x, v)`: internal forces depending on positions and velocities (elasticity, damping)
  - `P`: external forces (gravity, abdominal pressure, instruments)

- Time integration: fixed time steps `h = t_f - t_i`, **implicit (backward) Euler** for stability with large steps. With `δx = h · v_f` and `δv = v_f - v_i`, linearising `g` gives the linear system (Eq. 2):

  `(M - h ∂g/∂v - h² ∂g/∂x) · δv = h² (∂g/∂x) v_i + h (g_i + p_f) + h H(x)^T λ`

  - Left matrix: mass, damping and stiffness of the organ.
  - `h (g_i + p_f)`: internal forces at step start and external forces (instrument interactions).
  - `H^T λ`: attachments (boundary conditions). `H` holds the constraint directions for the attached nodes (from `q`), `λ` are **Lagrange multipliers** = unknown constraint force intensities. Attached nodes are forced to zero displacement.

- Time step used: **h = 0.01 s**. All simulations run interactively at **≥ 19 fps**.
- Tool interaction: grasping/pulling = external forces after tool-tissue contact detection. Cutting = re-meshing.
- **Bi-directional mapping:** surface motion is propagated to internal structures (vessels, tumours), and their mechanical response is fed back into the whole system.

## 5. Organ models used

All with tetrahedral P1 elements.

| Organ | Material law | Elements | Parameters | Attachments / notes |
|---|---|---|---|---|
| Eye (sclera) | Linear co-rotational elastic | 3600 | E = 150 kPa, ν = 0.45, m = 0.007 kg | Sphere-shaped, attached by stiff muscles (rotation + elastic deformation). Trocar contact on conjunctiva |
| Kidney | Linear elastic | 4219 | Parenchyma E = 250 kPa, ν = 0.40, m = 0.115 kg. Vessels E = 3200 kPa, ν = 0.45 | Vessels mapped into parenchyma as stiffer heterogeneity. Suspended through its veins (main ligaments) |
| Liver | Hyperelastic, Saint Venant-Kirchhoff | 3391 | Parenchyma E = 27 kPa, ν = 0.40, m = 1.2 kg. Vessels E = 0.62 "mPa" in the paper (most likely MPa), ν = 0.45 | Hepatic and portal veins add heterogeneity and anisotropy. Ligaments hard to set, depend on abdominal pressure |
| Uterus | Quasi-rigid, small linear elasticity | 550 | E = 400 kPa, ν = 0.35, m = 0.08 kg | Small deformations and rotations around attachments. Myomas mapped visually |

Default parameters exist for non-expert users and can be changed during simulation.

## 6. Appearance and illumination

### 6.1 Reflection model (Eq. 3, simplified Torrance-Sparrow)

Per pixel i and colour channel c ∈ {r, g, b}:

`J_c(i) = k_d,c · cos θ_i / r² + k_s,c / (r² cos θ_r) · exp(-α² / (2σ²))`

- `θ_i`: angle between light direction and surface normal
- `θ_r`: angle between viewing direction and surface normal
- `α`: angle between surface normal and the halfway direction of view and light
- `r`: distance light source to surface point (endoscope light is very close, so 1/r² falloff matters)
- `k_d`, `k_s`: diffuse and specular coefficients (include light intensity)
- `σ`: surface roughness

### 6.2 Estimation (Eq. 4)

- `θ_r` from registered geometry and camera pose.
- Assume **one light source** and a **convex organ**. Light direction from back-projecting **specular peaks** onto mesh normals, giving `α` and `θ_i`.
- Specular regions and a specular-free (diffuse) image `I_D` separated with Tan & Ikeuchi 2005.
- Assume **Lambertian** material with **constant albedo**.
- Staged optimisation: first light position `r` (with `k_d`), then `k_d`, then `k_s` and `σ`, finally all `(r, k_d, k_s, σ)` jointly, minimising the squared error between observed pixels and the model over a region of interest `χ`, with a per-pixel compensation factor `τ_i`.
  - Diffuse image `I_D` used for light position and diffuse term, original image `I` for specular term.
- Rendering: ray tracing onto a background image `I_B` produced by **inpainting** (PatchMatch, Barnes et al. 2009) along the registered contour. The inpainted background also fills areas revealed when the organ is moved.

### 6.3 Estimated values (Table 1)

| Case | Light position r (mm) | "diffuse k_s" | "specular k_d" | σ |
|---|---|---|---|---|
| Eye | (-0.043, 0.23, 76.65) | (0.27, 0.29, 0.30) | (0.87, 0.91, 0.95) | 0.041 |
| Kidney | (0.13, -0.45, 72.17) | (0.89, 0.99, 0.99) | (0.99, 0.97, 0.95) | 0.007 |
| Uterus | (0, 0, 87.77) | (1, 1, 1) | (1, 1, 1) | 0 |
| Liver | (-0.18, -0.001, 85.43) | (0.12, 0.11, 0.12) | (0.94, 0.93, 0.90) | 0.035 |

Caveats visible in the paper: the k_s/k_d column labels look swapped. For the liver, specular regions were not detected reliably, so light was manually initialised at r = (0, 0, 100) and the result is effectively plain texture mapping. The uterus values (all 1, σ = 0) suggest no real estimation.

## 7. Experiments

- Four recorded in vivo cases: **eye** (retina, trocar placement through conjunctiva), **liver** (laparoscopic, tumour location and resection), **kidney** (laparoscopic partial nephrectomy), **uterus** (laparoscopic fibroid localisation).
- Feasibility demo, no quantitative accuracy evaluation and no user study.

## 8. Limitations and future work (from the paper)

- **Registration** is rigid and manual and must cope with **large deformations, for example from insufflation in laparoscopic liver surgery**. Suggested: organ silhouettes, anatomical landmarks, better surgeon integration.
- Model parameters are not patient-specific. Idea: estimate mass and stiffness from tissue vibrations.
- Extend to stereo or moving-scope images to model surrounding tissue and improve texture.
- User study with experienced and novice surgeons needed.

## 9. Links to our project

- DejaVu starts from the **pre-op** shape and only registers rigidly. Under insufflation the organ/abdomen shape changes, which is exactly what a Bano-style simulation predicts. Our project: physics (Bano) tuned by video (DejaVu-style image coupling).
- Reusable concepts for us: attachments as fixed nodes / Lagrange constraints, implicit Euler, per-organ material choices, mapping of internal structures into a volume mesh.
- Weak points worth noting: hand-tuned illumination with strong assumptions, manual registration.
