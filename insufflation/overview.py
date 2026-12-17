"""Data overview for one case: metadata tables, charts and the camera-in-gas check.

Used by the viewer's "Datenüberblick" tab. Nothing here writes files.
"""

from __future__ import annotations

import h5py
import numpy as np
import plotly.graph_objects as go

from . import rough_regions
from .data import LPS_MM_TO_PIG_SCALE, Case, CTVolume

# Categorical slots 1 and 2 of the validated default palette (dataviz skill); fixed per phase.
PHASE_COLOR = {"pre": "#257de0", "post": "#f47230"}
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


def _layout(fig: go.Figure, title: str, x: str, y: str) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=TEXT)),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(size=11, color=TEXT_2),
        margin=dict(l=50, r=10, t=40, b=40),
        hovermode="x unified",
        legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom"),
    )
    fig.update_xaxes(title=x, gridcolor=GRID, zeroline=False, linecolor=GRID)
    fig.update_yaxes(title=y, gridcolor=GRID, zeroline=False, linecolor=GRID)
    return fig


# ---------------------------------------------------------------- tables


def metadata_markdown(case: Case, meta: dict, cts: dict[str, CTVolume], rr: dict) -> str:
    rows = []
    for ph, ct in cts.items():
        s = rr[ph].stats
        rows.append(
            f"| {ph} | {' × '.join(map(str, ct.data.shape))} | {' × '.join(f'{x:.3f}' for x in ct.spacing)} "
            f"| {ct.extent_mm[2]:.0f} | {s['body_volume_l']:.1f} | {s['air_inside_body_l']:.2f} "
            f"| {s['largest_gas_component_l']:.2f} |"
        )
    clips = meta["clips"]
    dur_min = sum(c["n_frames"] for c in clips) / 50 / 60
    reg = case.ct_manifest["registration"]
    return "\n".join(
        [
            "#### CT",
            "| | Voxel | Spacing mm | Länge mm | Körper L | Luft im Körper L | größte Gaskomp. L |",
            "|---|---|---|---|---|---|---|",
            *rows,
            "",
            "Volumina aus groben Schwellwerten (Platzhalter, keine Segmentierung). "
            "Pre und post liegen in getrennten Frames (`shared_frame_of_reference: "
            f"{case.ct_manifest['shared_frame_of_reference']}`).",
            "",
            "#### Video / Tracking",
            "| | |",
            "|---|---|",
            f"| Frames | {meta['n_frames']:,} ({meta['n_tracked'] / meta['n_frames']:.1%} getrackt) |",
            f"| Clips | {len(clips)}, zusammen {dur_min:.1f} min (50 fps) |",
            f"| Bild | {meta['width']} × {meta['height']}, verzerrt |",
            f"| Intrinsics | fx {meta['fx']:.1f}, fy {meta['fy']:.1f}, cx {meta['cx']:.1f}, cy {meta['cy']:.1f} |",
            f"| Distortion | {', '.join(f'{x:.4f}' for x in np.ravel(meta['dist_coeffs']))} |",
            f"| sync_offset_ms | {meta['sync_offset_ms']} (nicht angewendet) |",
            "",
            "#### Registrierung (gegen das Post-CT)",
            f"Kandidat `{reg['candidate']}`",
        ]
    )


# ---------------------------------------------------------------- charts


def hu_histogram(cts: dict[str, CTVolume], bins: int = 200) -> go.Figure:
    edges = np.linspace(-1024, 1500, bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    fig = go.Figure()
    for ph, ct in cts.items():
        h, _ = np.histogram(ct.data[::2, ::2, ::2], bins=edges)
        frac = h / h.sum() * 100
        fig.add_trace(
            go.Scatter(
                x=centers, y=frac, name=ph, mode="lines",
                line=dict(color=PHASE_COLOR[ph], width=2),
                hovertemplate="%{y:.3f} %<extra>" + ph + "</extra>",
            )
        )
    fig.update_yaxes(type="log")
    return _layout(fig, "HU-Verteilung (jeder 2. Voxel)", "HU", "Anteil Voxel %")


def clip_tracking(meta: dict) -> go.Figure:
    clips = meta["clips"]
    start = np.array([c["case_start_s"] for c in clips]) / 60
    frac = np.array([c["n_tracked"] / max(c["n_frames"], 1) for c in clips]) * 100
    dur = np.array([c["n_frames"] / 50 for c in clips])
    custom = np.c_[[c["clip"] for c in clips], dur, [c["n_frames"] for c in clips]]
    fig = go.Figure(
        go.Bar(
            x=start, y=frac, marker=dict(color=PHASE_COLOR["pre"], line=dict(width=0)),
            customdata=custom,
            hovertemplate="Clip %{customdata[0]}<br>Start %{x:.1f} min<br>Dauer %{customdata[1]:.0f} s"
            "<br>%{customdata[2]} Frames<br>getrackt %{y:.0f} %<extra></extra>",
        )
    )
    fig.update_layout(bargap=0.15, hovermode="closest")
    fig.update_yaxes(range=[0, 100])
    return _layout(fig, "Tracking-Anteil pro Clip", "Start im Fall (min)", "getrackt %")


# ---------------------------------------------------------------- camera vs. post CT


def camera_positions_post_lps(case: Case, step: int = 25) -> tuple[np.ndarray, np.ndarray]:
    """Tracked camera centres (every `step`-th frame) in post-CT LPS mm, plus their clip ids.

    p_pig = inv(T_pig_CT) @ S @ p_lps  =>  p_lps = inv(S) @ T_pig_CT @ p_pig.
    Positions only, so the ~200 ms video/tracking offset does not matter here.
    """
    with h5py.File(case.h5_path, "r") as f:
        T = f["T_cam_pig"][::step]
        clip = f["clip_id"][::step]
    ok = np.isfinite(T[:, 0, 3])
    p_pig = np.c_[T[ok, :3, 3], np.ones(ok.sum())]
    p_lps = (np.linalg.inv(LPS_MM_TO_PIG_SCALE) @ case.T_pig_CT @ p_pig.T).T[:, :3]
    return p_lps, clip[ok]


def camera_in_gas(p_lps: np.ndarray, ct: CTVolume, rr: rough_regions.RoughRegions) -> dict:
    idx = np.floor((p_lps - ct.origin) / rr.spacing).astype(int)
    inside_grid = np.all((idx >= 0) & (idx < np.array(rr.labels.shape)), axis=1)
    lab = np.zeros(len(p_lps), np.uint8)
    lab[inside_grid] = rr.labels[tuple(idx[inside_grid].T)]
    n = len(p_lps)
    # HU at full resolution, independent of the rough masks (-1024 = outside the volume)
    fidx = np.round(ct.lps_to_index(p_lps)).astype(int)
    in_vol = np.all((fidx >= 0) & (fidx < np.array(ct.data.shape)), axis=1)
    hu = np.full(n, -1024, np.int16)
    hu[in_vol] = ct.data[tuple(fidx[in_vol].T)]
    return {
        "n": n,
        "labels": lab,
        "hu": hu,
        "in_volume": float(np.mean(in_vol)) if n else 0.0,
        "hu_below_-900": float(np.mean(in_vol & (hu < -900))) if n else 0.0,
        "in_largest_gas": float(np.mean(lab == 4)) if n else 0.0,
        "in_any_air": float(np.mean((lab == 4) | (lab == 2))) if n else 0.0,
        "in_tissue": float(np.mean((lab == 1) | (lab == 3))) if n else 0.0,
        "outside_body": float(np.mean(lab == 0)) if n else 0.0,
    }


def camera_markdown(res: dict) -> str:
    return "\n".join(
        [
            "#### Kamera vs. Post-CT",
            f"{res['n']:,} getrackte Kamerapositionen (jeder 25. Frame), mit `T_pig_CT` ins Post-CT gelegt. "
            "Erwartung: fast alle in der Gashöhle.",
            "",
            "| Lage | Anteil |",
            "|---|---|",
            f"| größte Gaskomponente | **{res['in_largest_gas']:.1%}** |",
            f"| irgendeine Luft im Körper | {res['in_any_air']:.1%} |",
            f"| Gewebe / Knochen | {res['in_tissue']:.1%} |",
            f"| außerhalb des Körpers | {res['outside_body']:.1%} |",
            "",
            f"Unabhängig von den Masken: {res['in_volume']:.1%} liegen im CT-Volumen, "
            f"{res['hu_below_-900']:.1%} auf einem Voxel < -900 HU (Gas/Luft), "
            f"Median-HU an der Kamera {np.median(res['hu']):.0f}.",
            "",
            "Grobe Prüfung: Gas aus Schwellwerten auf einem ~4 mm-Raster. Punkte direkt an der "
            "Höhlenwand können falsch zugeordnet sein.",
        ]
    )
