# third_party

External model repos (cloned here, gitignored). Record the commit you used so runs are reproducible.

| Repo | Used for | Commit |
|---|---|---|
| Depth Anything 3 | monocular depth (`vision/depth/mono.py`) | `3d835ec` (installed by `uv sync --group vision` from git, pinned in `pyproject.toml`; no clone needed) |
| FoundationStereo | stereo depth (`vision/depth/stereo.py`) | |
