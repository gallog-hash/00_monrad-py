# Session outline: ambiguous probe-hit recovery (`--recover-ambiguous`)

Status: IMPLEMENTED and committed as `52d2436` on local branch
`feat/recover-ambiguous-probe-hits` (one commit on top of `main` at `d816b9e`).
Not pushed, no pull request. At that commit: 562 passed, 10 skipped; Ruff clean.

Where things are written down (not repeated here):

- Algorithm, measured bias and limits: `DESIGN.md` §8.9.
- Flags and user-facing behaviour: `README.md`, "Recovering ambiguous probe hits".
- What changed: `git show 52d2436`. Core in `src/monrad/pose/recovery.py`.
- Tests: `tests/test_recover_ambiguous.py` (probe at 300 mm, all drivers) and
  `tests/test_recover_ambiguous_far.py` (5000 mm).

## What happened

1. Read the plan handoff of 2026-12-22. The user accepted the suggested
   defaults: `--min-fit` counts resolved hits only; flag `--recover-ambiguous`
   with `--recover-max-dist-mm` defaulting to 20.
2. Added ghost bits to the generator (`probe_ambiguous_rate`), the recovery
   function, and wiring in `run_pipeline.py`, `monrad-monitor` (both modes) and
   `monrad-multiprobe`.
3. Measured bias on synthetic data at 300, 2000 and 5000 mm. The user asked for
   the 5000 mm case as a test.
4. The user approved a second warning, for a track error comparable to the
   candidate spacing. It fires from sigma = 10 mm per axis (half the closest
   spacing); 20 mm had been mentioned first.
5. The user asked for the plan handoff to be removed once done. It was never
   committed, so it is not in git history.

## Real-data result

`../darkroom_20261209/` (relative to the repo root), telescope
`muon-telescope-17`, probe `muon-probe-15/J11`, options `--z-tel -630 -1250 0
--tot-thresh 2 --chi2-track 20 --max-rigidity-resid-mm 100 --max-off-probe-mm 50`,
errors from `run_pipeline.py`:

| | Resolved only | With recovery |
|---|---|---|
| Inliers | 51 | 337 |
| z_p (mm) | 37.3 ± 2.2 | 37.7 ± 0.9 |

286 of 334 ambiguous hits recovered; match rate 86 %, chance 4 %. With the flag
off, the `monrad-monitor` CSVs were byte-identical to `main` in both modes
(checked before the last warning was added, which only touches recovery).

## Open points

- **Other machine's data:** the run that prompted this work has not been seen.
  Run it with `--recover-ambiguous` and compare the match rate with the chance
  rate in the log line. The `muon-probe-16` folders here lack complete file sets.
- **Default `chi2_track=4`:** `run_pipeline.py` still skips the fit on the
  darkroom run, since fewer than 30 resolved hits survive. By design, recovery
  does not help there.
- **Around 2000 mm** the reported errors are about 1.2-1.3 times too small even
  at a 30 mm distance. By estimate sigma is just under 10 mm there, so the
  second warning should not fire (not run).
- **Far probe:** wrong seeds were only tested at the 20 mm distance, not 80 mm.
- Rejecting events with two candidates close to the track was not tried; it
  might reduce wrong choices at depth.
- Push and pull request: not requested so far.

`pipeline_out/` is untracked and the user wants it kept out of commits.

## Suggested skills

- `code-review`: on the branch before a pull request.
- `astral:ruff`, `astral:uv`: lint, format and test runs.
- `dataviz`: only if a figure is added or changed.

## Appendix: bias study script

Not in the repo. Compares a fit with every hit resolved, the resolved-only fit
and recovery at several distances against the known pose. Usage:
`uv run python pulls.py <datasets> <tracks> <z_p_mm> <processes> <dist,dist,...>`.
`120 10000 5000 4 20,80,120` took 100 s with another study running alongside.
`_n` prints the resolved and ambiguous counts, `_sig` the median track sigma,
`_rates` the match and chance rates at the last distance, `_bad` a displaced seed.

```python
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[k]="1"
import sys, tempfile, time, dataclasses, numpy as np
from multiprocessing import Pool
from pathlib import Path
from monrad.alignment import AlignmentCorrection
from monrad.monitor.io import load_detector, build_cluster_stream
from monrad.pose import *
from monrad.synthetic.generate import generate, Z_TEL
N=int(sys.argv[1]); NT=int(sys.argv[2]); ZP=float(sys.argv[3])
D=tuple(float(x) for x in sys.argv[5].split(","))
def decode(seed, rate, td):
    g=generate(td,t_x=300,t_y=300,theta=.3,z_p=ZP,n_tracks=NT,seed=seed,probe_ambiguous_rate=rate)
    t,p=load_detector(g['tel_dir']),load_detector(g['probe_dir']); amb=[]
    al=AlignmentCorrection.identity()
    f=PoseFitter(tel_z=Z_TEL,alignment=al,tel_id=0,prb_id=1,tel_pos_paths=t.pos_paths,prb_pos_paths=p.pos_paths,on_ambiguous=amb.append)
    return [c for cl in build_cluster_stream(t,[p]) if (c:=f.decode_cluster(cl))],amb,al,g['pose']
def pull(p,truth):
    d=np.array([p.t_x,p.t_y,p.theta,p.z_p])-truth
    return d/np.sqrt(np.diag(p.cov)), d
def job(seed):
    out={}
    with tempfile.TemporaryDirectory() as td: full,_,al,truth=decode(seed,0.,td)
    with tempfile.TemporaryDirectory() as td: good,amb,al,truth=decode(seed,.86,td)
    key={c.t_ns:(c.u,c.v) for c in full}
    out['oracle']=(*pull(fit_probe_pose(full,Z_TEL,al),truth),len(full),0,0)
    s=fit_probe_pose(good,Z_TEL,al); out['resolved']=(*pull(s,truth),s.n_inliers,0,0)
    for d in D:
        r=recover_ambiguous(good,amb,s,Z_TEL,al,probe_size_mm=400,max_dist_mm=d)
        wrong=np.mean([np.hypot(c.u-key[c.t_ns][0],c.v-key[c.t_ns][1])>7.5 for c in r.recovered if c.t_ns in key]) if r.recovered else np.nan
        out[f'd{d:g}']=(*pull(r.pose,truth),r.pose.n_inliers,wrong,r.n_iter if r.converged else -1)
    out['_rates']=(True,)+tuple(np.array([(q.match_rate,q.chance_rate) for q in [recover_ambiguous(good,amb,s,Z_TEL,al,probe_size_mm=400,max_dist_mm=D[-1])]])[0])
    out['_n']=(True,len(good),len(amb))
    out['_sig']=(True,float(np.median([np.sqrt(c.cov_ab_x[0]+2*ZP*c.cov_ab_x[1]+ZP*ZP*c.cov_ab_x[2]) for c in full])),0)
    bad=dataclasses.replace(s,t_x=s.t_x+90,t_y=s.t_y-70)
    r=recover_ambiguous(good,amb,bad,Z_TEL,al,probe_size_mm=400)
    out['_bad']=(r.accepted,r.match_rate,r.chance_rate)
    return out
if __name__=='__main__':
    t0=time.time()
    with Pool(int(sys.argv[4])) as P: R=P.map(job,range(N),chunksize=1)
    for k in R[0]:
        if k[0]=='_': print(k,'accepted',sum(r[k][0] for r in R),'match %.2f chance %.2f'%tuple(np.nanmean([r[k][1:] for r in R],axis=0))); continue
        pl=np.array([r[k][0] for r in R]); d=np.array([r[k][1] for r in R])
        print(f"{k:9s} n={np.mean([r[k][2] for r in R]):.0f} pull mean {pl.mean(0).round(2)} std {pl.std(0).round(2)} rms err {np.sqrt((d**2).mean(0)).round(4)} wrong {np.nanmean([r[k][3] for r in R]):.3f} iters {sorted(set(r[k][4] for r in R))}")
    print('s',round(time.time()-t0))
```
