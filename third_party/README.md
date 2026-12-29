# third_party

External model repos, tracked as git submodules pinned to a commit. Our edits to them live in `patches/`, because a submodule records only the upstream commit, not local changes.

| Repo | Used for | Commit | Patch |
|---|---|---|---|
| Depth Anything 3 | monocular depth (`vision/depth/mono.py`) | `3d835ec1a5802d64a8b8b15f817a1ab54809bfe4` (submodule) | `patches/depth-anything-3.patch` |
| FoundationStereo | stereo depth (`vision/depth/stereo.py`) | `6e8806816b533e4d13ddbb95ffa907b797060a62` (submodule) | none |

## Depth Anything 3

`pyproject.toml` installs DA3 as an editable path dependency from the `third_party/depth-anything-3` submodule, so the submodule must be checked out and patched before `uv sync --group vision`. Do this once per machine (Mac and cluster), from the repo root:

```bash
git submodule update --init third_party/depth-anything-3
git -C third_party/depth-anything-3 apply ../patches/depth-anything-3.patch
uv sync --group vision
```

`.gitmodules` sets `ignore = dirty`, so the patched files don't show up as changes in `git status`. Running `git submodule update` again does not remove the patch. A fresh `git submodule update --init` (for example after deleting the folder) needs the `apply` step again.

The patch drops DA3's `numpy<2` pin (its code runs on numpy 2, and we need numpy>=2). DA3 is installed without its `[all]` extras, so the Gradio app and the gsplat Gaussian head are not available.

If you change the DA3 code, regenerate the patch so the change is tracked:

```bash
git -C third_party/depth-anything-3 diff > third_party/patches/depth-anything-3.patch
```

## FoundationStereo

NVIDIA's stereo model (Wen et al., CVPR 2025): one rectified stereo pair in, a dense disparity map out. Used
unchanged, so there is no patch. It is not a Python package (no `pyproject.toml`); `vision/depth/stereo.py`
puts the submodule on `sys.path` and imports its `core` module directly. Set up once per machine:

```bash
git submodule update --init third_party/FoundationStereo
```

The weights are not in git (4.6 GB; FoundationStereo's own `.gitignore` already ignores `pretrained_models/`).
Download them from the links in `third_party/FoundationStereo/readme.md` ("Model Weights"), keep the folder
structure `<run>/cfg.yaml` + `<run>/model_best_bp2.pth`, and point the code at the `.pth`, first match wins:

1. `--ckpt` on the command line,
2. the `FOUNDATION_STEREO_CKPT` environment variable,
3. `foundation_stereo_ckpt:` in `configs/paths.yaml` (gitignored, per machine),
4. `third_party/FoundationStereo/pretrained_models/23-51-11/model_best_bp2.pth`.

`23-51-11` is the ViT-L model (best, the default); `11-33-40` is the smaller ViT-S one. On the IFL cluster a copy
of both is in `/home/guests/emilian_denkov/fstereo/FoundationStereo/pretrained_models/`.

On first use the model downloads two backbones: `timm/edgenext_small` from the Hugging Face hub (cached in
`HF_HOME`) and DINOv2 through `torch.hub` from GitHub (cached in `~/.cache/torch/hub`). The compute node needs
internet for that once.
