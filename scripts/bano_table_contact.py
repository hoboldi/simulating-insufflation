"""Stage 6 result table (markdown): do nothing, tied runs, contact runs. Usage: python scripts/bano_table_contact.py [contact run] [variant A run]"""
# Final table for stage 6: do nothing, tied runs (reference), contact runs. "Inside wall" recomputed for all runs
# with the exact test (viscera-side slit nodes inside wall-side tets, depth = distance to the inner wall surface).
import json, os, sys
import numpy as np
sys.path.insert(0, '.')
from insufflation.contact_mesh import body_of, points_in_tets
from insufflation.sim.sofa_scene import penetration_depth
MAIN = sys.argv[1] if len(sys.argv) > 1 else 'full_contact_g'
VARA = sys.argv[2] if len(sys.argv) > 2 else 'full_contact_g_pvisc'
rows = [('baseline_pre', 'do nothing (pre CT surfaces)', None, None),
        ('full_smooth2', 'Bano, tied (stage 4 main run)', 'full_smooth2', 'tied_coarse_smooth2'),
        ('full_smooth2_pvisc2', 'A, tied [deviation]', 'full_smooth2_pvisc2', 'tied_coarse_smooth2'),
        (MAIN, '**Bano with contact** (12 mmHg on free inner wall)', MAIN, None),
        (VARA, '**A with contact** [deviation]', VARA, None)]
def inside(sim, mesh):
    mesh = mesh or json.load(open(f'outputs/bano03/sim/{sim}/checks.json'))['mesh']
    m = np.load(f'outputs/bano03/mesh/{mesh}.npz'); t, lab = m['tets'], m['tet_label']
    fa, fw = m['crack_free_abdo'], m['crack_free_wall']; aw = m['crack_attached_wall']
    x = np.load(f'outputs/bano03/sim/{sim}/result.npz')['final']
    if len(x) != len(m['points']): return None
    sh = np.intersect1d(fa.ravel(), fw.ravel()); q = np.setdiff1d(np.unique(fa), sh)
    ins = points_in_tets(x, t[body_of(lab) == 0], x[q])
    d = np.where(ins, np.abs(penetration_depth(x, np.vstack([fw, aw]), x[q])), 0.0)
    return d.max(), int((d > 1).sum()), len(q)
S = ('skin', 'inner_wall', 'abdominal_viscera')
print('| Run | skin: median / mean ± SD / mean incl. pelvis | inner wall | viscera | gas L | lift mean/max mm | inside wall: max mm (nodes > 1 mm) | checks |')
print('|---|---|---|---|---|---|---|---|')
print('| Bano 2012 pig 1 [Bano] | 2.7 / 3.2 ± 2.2 | 2.4 / 3.4 ± 3.0 | 1.5 / 2.9 ± 3.5 | – | – | – | – |')
for k, lab, sim, mesh in rows:
    f = f'outputs/bano03/eval/result_{k}.json'
    if not os.path.exists(f):
        print(f'| {lab} | (not available) |'); continue
    r = json.load(open(f)); m = r['metric']; mp = r.get('metric_incl_pelvis', {})
    def c(s):
        if s not in m: return '–'
        d = m[s]['sim_to_gt']; e = mp.get(s, {}).get('sim_to_gt')
        return f"{d['q2']:.1f} / {d['mean']:.1f} ± {d['sd']:.1f}" + (f" / {e['mean']:.1f}" if e else '')
    pen, ck = '–', '–'
    if sim:
        res = inside(sim, mesh)
        if res: pen = f'{res[0]:.1f} ({res[1]} of {res[2]})'
        cj = json.load(open(f'outputs/bano03/sim/{sim}/checks.json'))
        ins = cj['runs'].get('insufflation', {}).get('checks', {})
        ck = f"{ins.get('inverted', '?')} inv., p99 {ins.get('final_speed_p99', float('nan')):.1f} mm/s"
    fl = r.get('front_lift_mm', {})
    lift = f"{fl['sim_mean']:.0f} / {fl['sim_max']:.0f}" if 'sim_mean' in fl else '–'
    print(f"| {lab} | {c('skin')} | {c('inner_wall')} | {c('abdominal_viscera')} | {r.get('gas_ml', 0)/1000:.1f} | {lift} | {pen} | {ck} |")
r = json.load(open('outputs/bano03/eval/result_full_smooth2.json'))
print(f"| real post CT (r2 masks) | | | | {r['gt_gas_ml']/1000:.1f} | {r['front_lift_mm']['gt_mean']:.0f} / {r['front_lift_mm']['gt_max']:.0f} | | |")
