# third_party

External model repos, tracked as git submodules pinned to a commit. Our edits to them live in `patches/`, because a submodule records only the upstream commit, not local changes.

| Repo | Used for | Commit | Patch |
|---|---|---|---|
| Depth Anything 3 | monocular depth (`vision/depth/mono.py`) | `3d835ec1a5802d64a8b8b15f817a1ab54809bfe4` (submodule) | `patches/depth-anything-3.patch` |
| FoundationStereo | stereo depth (`vision/depth/stereo.py`) | | |

## Depth Anything 3

`pyproject.toml` installs DA3 as an editable path dependency from the `third_party/depth-anything-3` submodule, so the submodule must be checked out and patched before `uv sync --group vision`. Do this once per machine (Mac and cluster), from the repo root:

```bash
git submodule update --init third_party/depth-anything-3
git -C third_party/depth-anything-3 apply ../patches/depth-anything-3.patch
uv sync --group vision
```

`.gitmodules` sets `ignore = dirty`, so the patched files don't show up as changes in `git status`. Running `git submodule update` again does not remove the patch. A fresh `git submodule update --init` (for example after deleting the folder) needs the `apply` step again.

The patch drops DA3's `numpy<2` pin (its code runs on numpy 2, and we need numpy>=2). DA3 is installed without its `[all]` extras, so the Gradio app and the gsplat Gaussian head are not available.

Weights come from Hugging Face. Download them once on the login node; the Slurm job runs offline:

```bash
uv run --no-sync hf download depth-anything/DA3NESTED-GIANT-LARGE-1.1   # default (configs/vision/depth_mono.yaml)
uv run --no-sync hf download depth-anything/DA3-SMALL                   # small, for CPU smoke tests
```

If you change the DA3 code, regenerate the patch so the change is tracked:

```bash
git -C third_party/depth-anything-3 diff > third_party/patches/depth-anything-3.patch
```
