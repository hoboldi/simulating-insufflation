# EndoGSim: Physics-Aware 4D Dynamic Endoscopic Scene Simulations via MLLM-Guided Gaussian Splatting

C. Liu, Y. Huang (co-first), L. Bai, B. Cui, H. Ren. The Chinese University of Hong Kong. MICCAI 2026.
Paper page: https://papers.miccai.org/miccai-2026/0347-Paper3071.html
Code: https://github.com/ChangjingLiu/EndoGSim

Summary written for this project. Not a copy of the paper: read the original for exact wording and figures.

**Role in our project:** example of the **Material Point Method (MPM)** in surgical scenes, as the contrast to FEM (Bano, DejaVu). Also relevant for Step 3: it estimates material parameters (E, ν) from endoscopic video by differentiable simulation, which is close to our idea of tuning simulation parameters from video.

---

## 1. Problem

- Endoscopic scene reconstruction (NeRF, 3DGS, 4DGS) recovers appearance but not **material properties**, so you cannot physically simulate the reconstructed scene.
- Existing physics + Gaussian methods (PhysGaussian, GIC, Physics3D, PhysFlow, PhysGen) either need manual parameter initialisation, cannot use dynamic video input, or assume one material for the whole scene. Surgical scenes have **several objects** (rigid tools, soft tissues) with very different stiffness.

## 2. Pipeline (Fig. 1)

1. **Data:** monocular endoscopic video + (for their in-house set) measured material parameters.
2. **4DGS reconstruction** of the deforming scene, with pretrained depth (π³) and segmentation (Surgical-SAM-2).
3. **Material estimation:** object-wise material field, initialised by a multimodal LLM (GPT-4o), refined by gradient descent through a **differentiable MPM** using rendering loss + optical flow loss.
4. **Simulation** of the scene with the optimised materials (e.g. tool-tissue interaction).

## 3. 4D Gaussian Splatting (Sec. 2.1)

- Based on Endo-4DGS (Huang et al., MICCAI 2024).
- Scene = static 3D Gaussians `G` plus time-dependent deformation `ΔG = F(G, t)` from a deformation network `F`.
- A spatio-temporal encoder `H` parameterises each Gaussian's 4D trajectory. A multi-head decoder `D` (five tiny MLPs) predicts changes of position µ, rotation R, scale S, opacity o and spherical harmonics SH (Eq. 1):

  `G' = {µ + Δµ, R + ΔR, S + ΔS, o + Δo, SH + ΔSH}`

- Depth from **π³** (permutation-equivariant visual geometry model), segmentation of tissues and instruments from **Surgical-SAM-2**.

## 4. Continuum mechanics (Sec. 2.2)

- Motion as a map `x = φ(X, t)` from undeformed material space X to deformed space x.
- **Deformation gradient** `F = ∇_X φ(X, t)`: local rotation, stretch, shear.
- **Hyperelastic** material with parameters `θ_p = {E, ν}` (Young's modulus, Poisson ratio).
- Mass conservation, and momentum conservation (Eq. 2):

  `ρ(x, t) · v̇(x, t) = ∇ · σ(x, t) + f_ext`

  `ρ` density, `σ` Cauchy stress, `f_ext` external forces (tool-tissue interaction).
- Multiplicative split `F = F_E · F_P` into elastic and plastic parts, to model elastic recoil and permanent tearing.

## 5. Material Point Method (Sec. 2.3)

MPM solves Eq. 2 with **Lagrangian particles** (carry the material state) and a **background Eulerian grid** (where forces and velocities are computed). It fits Gaussians naturally: each Gaussian can act as a particle (as in PhysGaussian).

Each particle p carries: volume `V_p`, mass `m_p`, position `x_p`, velocity `v_p`, deformation gradient `F_p`, affine momentum `C_p` (APIC/MLS style).

One time step:

1. **P2G (particle to grid), Eq. 3:** scatter mass and momentum to grid nodes i with B-spline weights `w_ip`:

   `m_i = Σ_p w_ip m_p`
   `m_i v_i = Σ_p w_ip m_p (v_p + C_p (x_i - x_p))`

2. **Grid update, Eq. 4:** integrate internal (stress) and external forces on the grid:

   `v_i^{n+1} = v_i^n - (Δt / m_i) Σ_p τ_p ∇w_ip V_p^0 + Δt f_ext / m_i`

   (`τ_p` stress of particle p, `∇w_ip` kernel gradient, `V_p^0` initial particle volume)

3. **G2P (grid to particle), Eq. 5:** gather velocities back, `v_p^{n+1} = Σ_i w_ip v_i^{n+1}`, update positions and `F_p` (with plasticity correction if needed).

- Implementation: **differentiable MLS-MPM** (Hu et al. 2018), using **NVIDIA Warp**. Differentiable means gradients of a loss w.r.t. material parameters can be back-propagated through the simulation.

## 6. Object-wise material field (Sec. 2.4)

**Initialisation:**
- Segment a frame with Surgical-SAM-2 into tissue and tool masks.
- Prompt **GPT-4o** with the masked images to get initial `θ_p^init = {E, ν}` per object (prompts in their supplementary material).

**Optimisation:**
- **Rigid tools / negligibly deforming objects:** parameters **frozen** at the initial value.
- **Deformable tissues:** parameters optimised by gradient descent.
- Optical flow from pretrained **RAFT** for real frames `U(I_t, I_{t+1})` and rendered frames `Û(Î_t, Î_{t+1})`.
- Joint loss (Eq. 6):

  `L = Σ_t ||I_t - Î_t||² + λ Σ_t ||U(I_t, I_{t+1}) - Û(Î_t, Î_{t+1})||²`

  first term = appearance, second = motion, λ balances them.

## 7. Implementation details (Sec. 3.2)

- Hardware: one NVIDIA A6000, PyTorch.
- Simulation grid: typically **50³**.
- **25 sub-steps** between rendered frames, sub-step **Δt = 2×10⁻⁴ s**. Only the gradient of the **last sub-step** is used in optimisation.
- Material estimation: about **15 minutes per scene**.
- Baselines started from the same boundary settings (grid resolution, external force) per scene.

## 8. Data (Sec. 3.1)

- Public: **EndoNeRF** and **CholecSeg8K** sequences, with ground-truth material parameters assigned to simulated scenes.
- In-house **PorcineEndo**: ex vivo porcine **stomach** and **gallbladder**, monocular endoscope video. Young's modulus measured by **uniaxial tensile tests** (digital force gauge), E from a 30-point linear least-squares fit in the elastic region (average R² > 0.99). Poisson ratio set to incompressible.

## 9. Metrics and results

- **RE** (relative error) of estimated E, ν, shear modulus G and bulk modulus K (E, G, K in log space).
- **EPE** (end-point error) of optical flow.
- **FID** for visual realism.
- **Surgeon rating** (33 surgeons, 5-point Likert, physical realism).

Average over scenes (Table 2, RE / EPE, lower is better):

| PhysGaussian | Physics3D | GIC | PhysFlow | EndoGSim |
|---|---|---|---|---|
| 0.810 / 0.657 | 1.031 / 1.803 | 0.348 / 0.533 | 2.157 / 1.898 | **0.139 / 0.184** |

- Best on most scenes. On "stomach" slightly worse EPE than GIC (uniform colour + large deformation make optical flow unreliable).
- Surgeon realism score: **4.02** (others 3.26-3.77), smallest standard deviation.

Ablations:
- Initialisation (Table 4, PorcineEndo): manual init worst. Any MLLM init (Gemini 3 Pro, Claude Sonnet 4.5, GPT-4o) better without optimisation. MLLM init + optimisation best (GPT-4o + opt: RE 0.063, EPE 0.397, FID 13.35).
- Material field (Fig. 4): with per-object field RE 0.178 / EPE 0.132 / FID 4.01, without 0.433 / 0.366 / 8.81. Example values: tool E = 5×10⁷, tissue E = 1×10⁵ (vs. a wrong single-material assignment).

## 10. MPM vs. FEM: what matters for us

| | FEM (Bano, DejaVu) | MPM (EndoGSim) |
|---|---|---|
| Discretisation | Mesh (tetrahedra) with fixed connectivity | Particles + temporary background grid |
| Geometry input | Needs a clean volume mesh (from CT segmentation) | Works directly on point sets (e.g. Gaussians from video) |
| Large deformation / topology change (tearing, cutting) | Hard, needs re-meshing | Natural, particles can separate |
| Accuracy for small/moderate elastic deformation | Very good, well understood | Good, but grid resolution limits detail (50³ here) |
| Boundary conditions / contact | Explicit (fixed nodes, collision between surface meshes) | Handled on the grid, multi-object contact comes almost for free |
| Differentiability | Possible but less common in classic tools (SOFA) | Differentiable MLS-MPM in Warp is standard in recent work |
| Typical use | Patient-specific organ models from CT | Reconstructed scenes from video, system identification |

For insufflation: geometry comes from CT (meshes easy), deformation is large but without cutting, and we have ground truth CTs, so FEM à la Bano is the natural first step. MPM/differentiable simulation becomes interesting for Step 3 (fit parameters from video), and NVIDIA Newton/Warp offers both worlds.

## 11. Limitations (our reading, the paper does not have a limitations section)

- Ground truth material parameters only for the in-house ex vivo set, synthetic assignment for public sets.
- No CT, no organ-scale anatomy: scenes are local endoscopic views.
- Optical-flow supervision weak for textureless tissue with large deformation (stomach case).
