#!/usr/bin/env python3
"""Recompute E,Q and branch diagnostics from profiles produced by script 01."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from scipy.integrate import trapezoid

def main():
    here=Path(__file__).resolve().parent; ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile",type=Path,default=here/"output/profile_branch.npz"); ap.add_argument("--output-dir",type=Path,default=here/"output"); ap.add_argument("--s-max",type=float,default=8.0); ap.add_argument("--chi-max",type=float,default=8.0); ap.add_argument("--scan-points",type=int,default=401); a=ap.parse_args()
    with np.load(a.profile) as d: w,r,f,h,E,Q,ok,par=[np.array(d[k]) for k in ("omega","r","f","h","E","Q","success","params")]
    # Exclude vacuum-like profiles retained by archives produced before this filter.
    core=np.max(np.where(np.isfinite(f),np.abs(f),0.0),axis=1)
    raw_ok=ok.astype(bool).copy()
    near_vacuum_count=int(np.count_nonzero(raw_ok&(core<1e-4)))
    ok=raw_ok&(core>=1e-4)&np.isfinite(E)&np.isfinite(Q)
    m,alpha,beta,M,lam,g=par; rows=[]
    for j in np.flatnonzero(ok):
        rr=r[j]; ff=f[j]; hh=h[j]; dr=rr[1]-rr[0]; fp=np.gradient(ff,dr,edge_order=2); hp=np.gradient(hh,dr,edge_order=2); s=ff**2
        energy_density=w[j]**2*s+fp**2+.5*hp**2+m*m*s-alpha*s*s+beta*s**3+.5*M*M*hh**2+.25*lam*hh**4+g*hh*s
        Echeck=float(trapezoid(4*np.pi*rr**2*energy_density,rr)); Qcheck=float(8*np.pi*w[j]*trapezoid(rr**2*s,rr))
        rows.append({"omega":float(w[j]),"E_profile":float(E[j]),"E_recomputed":Echeck,"Q_profile":float(Q[j]),"Q_recomputed":Qcheck,"E_over_absQ":Echeck/max(abs(Qcheck),1e-30),"below_free_particle_threshold":bool(Echeck<m*abs(Qcheck)),"f_center":float(ff[0]),"h_center":float(hh[0]),"tail_ratio":float(abs(ff[-1])/max(abs(ff[0]),1e-30))})
    # Estimate dQ/domega only on contiguous accepted pieces of the branch. Gaps,
    # failed BVP points, and the old near-vacuum root must not create false slopes.
    slopes={}
    accepted=np.flatnonzero(ok)
    if accepted.size>1:
        groups=np.split(accepted,np.where(np.diff(accepted)>1)[0]+1)
        row_by_index={j:x for j,x in zip(accepted,rows)}
        for group in groups:
            if len(group)<2: continue
            ww=np.array([w[j] for j in group]); qq=np.array([row_by_index[j]["Q_recomputed"] for j in group])
            dq=np.gradient(qq,ww)
            for j,slope in zip(group,dq): slopes[int(j)]=float(slope)
    for j,x in zip(accepted,rows):
        x["dQ_domega_screening_only"]=slopes.get(int(j))
    # Finite-box potential scan: diagnostic only; increase scan range to check stability of the minimum.
    sv=np.linspace(0,a.s_max,a.scan_points); cv=np.linspace(-a.chi_max,a.chi_max,a.scan_points); S,C=np.meshgrid(sv,cv,indexing="ij")
    V=m*m*S-alpha*S**2+beta*S**3+.5*M*M*C**2+.25*lam*C**4+g*C*S; ii=np.unravel_index(np.argmin(V),V.shape)
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    with (out/"energy_charge_audit.csv").open("w",newline="",encoding="utf-8") as fcsv:
        keys=list(rows[0]) if rows else ["omega"]; wr=csv.DictWriter(fcsv,fieldnames=keys); wr.writeheader(); wr.writerows(rows)
    summary={"parameter_order":["m","alpha","beta","Mchi","lambda_chi","g"],"parameters":par.tolist(),"accepted_nontrivial_profiles":len(rows),"rejected_near_vacuum_profiles":near_vacuum_count,"finite_box_potential_minimum":{"V":float(V[ii]),"s":float(S[ii]),"chi":float(C[ii]),"scan_s_max":a.s_max,"scan_abs_chi_max":a.chi_max,"warning":"Finite scan cannot prove global boundedness or locate an out-of-box minimum."},"absolute_stability_screen":"E<m|Q| is a decay-threshold comparison, not a proof of classical/dynamical stability.","slope_screen":"dQ/domega is estimated only along contiguous accepted profile points and remains a screening diagnostic; coupled spectrum and nonlinear evolution are also needed.","outputs":["energy_charge_audit.csv","energy_charge_summary.json"]}
    (out/"energy_charge_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n",encoding="utf-8"); print(json.dumps({"profiles_audited":len(rows),"output_dir":str(out),"potential_min_on_finite_scan":summary["finite_box_potential_minimum"]},indent=2,ensure_ascii=False))
if __name__=="__main__":main()
