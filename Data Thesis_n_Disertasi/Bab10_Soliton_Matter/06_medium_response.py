#!/usr/bin/env python3
"""Probe-wave scattering from the chi(r) profile and report a phase-index proxy.

Linear probe equation used: u'' + [Omega^2 - m^2 - g*h(r)]u=0, u=r*deltaPsi.
This does not identify chi with a refractive index; it measures scattering and
the local wave-number shift implied by the linearized candidate equation.
"""
import argparse,csv,json
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from bab10_common import load_branch,select_profile

def main():
    here=Path(__file__).resolve().parent; ap=argparse.ArgumentParser(description=__doc__); ap.add_argument("--profile",type=Path,default=here/"output/profile_branch.npz"); ap.add_argument("--omega",type=float,default=.89); ap.add_argument("--probe-min",type=float,default=1.05); ap.add_argument("--probe-max",type=float,default=2.0); ap.add_argument("--count",type=int,default=12); ap.add_argument("--output-dir",type=Path,default=here/"output/medium_response"); a=ap.parse_args()
    b=load_branch(a.profile); q=select_profile(b,a.omega); par=np.asarray(b["params"],float); m,alpha,beta,M,lam,g=par
    if a.probe_min<=m or a.probe_max<=a.probe_min: raise SystemExit("Probe harus memenuhi probe_min > m dan probe_max > probe_min.")
    r=q["r"]; h=q["h"]; out=a.output_dir; out.mkdir(parents=True,exist_ok=True); records=[]; probe=np.linspace(a.probe_min,a.probe_max,a.count)
    for W in probe:
        k=np.sqrt(W*W-m*m); eps=max(r[1],1e-5)
        def fun(x,y):
            hh=np.interp(x,r,h,left=h[0],right=0); return [y[1],-(W*W-m*m-g*hh)*y[0]]
        sol=solve_ivp(fun,(eps,r[-1]),[eps,1.0],rtol=1e-8,atol=1e-10,dense_output=False,max_step=max((r[-1]-eps)/3000,eps))
        u,up=sol.y[:,-1]; raw=np.arctan2(k*u,up)-k*r[-1]; delta=(raw+np.pi/2)%np.pi-np.pi/2
        kloc2=W*W-m*m-g*h; propagating=kloc2>0; ratio=np.sqrt(np.maximum(kloc2,0))/k
        records.append({"probe_frequency":float(W),"vacuum_wavenumber":float(k),"s_wave_phase_shift_rad":float(delta),"s_wave_cross_section_model_units":float(4*np.pi*np.sin(delta)**2/k**2),"max_local_k_ratio":float(np.max(ratio)),"min_local_k_ratio_propagating":float(np.min(ratio[propagating])) if np.any(propagating) else None,"nonpropagating_grid_fraction":float(np.mean(~propagating)),"integrator_success":bool(sol.success)})
    with (out/"medium_probe.csv").open("w",newline="",encoding="utf-8") as f:
        wr=csv.DictWriter(f,fieldnames=list(records[0])); wr.writeheader(); wr.writerows(records)
    summary={"profile_omega":q["omega"],"parameters":par.tolist(),"probe_range":[a.probe_min,a.probe_max],"chi_center":float(h[0]),"chi_tail":float(h[-1]),"model_equation":"u''+[Omega^2-m^2-g*h(r)]u=0 for l=0, with u=r*deltaPsi","index_interpretation":"sqrt(k_local^2)/k_vac is reported only as a phase-index proxy; it is not yet an independently established optical index or gravity law.","long_range_note":"For Mchi>0 the far-field chi tail is expected to decay exponentially. Test Mchi -> 0 separately only if the vacuum and energy remain acceptable.","outputs":["medium_probe.csv","medium_response_summary.json"]}
    (out/"medium_response_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n",encoding="utf-8"); print(json.dumps({"probe_count":len(records),"chi_center":summary["chi_center"],"output_dir":str(out),"index_interpretation":summary["index_interpretation"]},indent=2,ensure_ascii=False))
if __name__=="__main__":main()
