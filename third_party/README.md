# third_party

External model repos, cloned here (gitignored). Our edits to them live in `patches/`, which is tracked. Record the commit you used so runs are reproducible.

| Repo | Used for | Commit | Patch |
|---|---|---|---|
| Depth Anything 3 | monocular depth (`vision/depth/mono.py`) | `3d835ec1a5802d64a8b8b15f817a1ab54809bfe4` | `patches/depth-anything-3.patch` |
| FoundationStereo | stereo depth (`vision/depth/stereo.py`) | | |

## Depth Anything 3

`pyproject.toml` installs DA3 as an editable path dependency from `third_party/depth-anything-3`, so the clone must exist before `uv sync --group vision`. Set it up once per machine (Mac and cluster), from the repo root:

```bash
git clone https://github.com/ByteDance-Seed/Depth-Anything-3 third_party/depth-anything-3
git -C third_party/depth-anything-3 checkout 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
git -C third_party/depth-anything-3 apply ../patches/depth-anything-3.patch
uv sync --group vision
```

The patch drops DA3's `numpy<2` pin (its code runs on numpy 2, and we need numpy>=2). DA3 is installed without its `[all]` extras, so the Gradio app and the gsplat Gaussian head are not available.

If you change the DA3 code, regenerate the patch so the change is tracked:

```bash
git -C third_party/depth-anything-3 diff > third_party/patches/depth-anything-3.patch
```
