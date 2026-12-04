#!/usr/bin/env python3
"""Numerically search stationary radial profiles for the coupled Psi-chi candidate.

This is a boundary-value solver, not proof that the candidate is physical or stable.
"""
from __future__ import annotations
import argparse, csv, json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.integrate import solve_bvp, trapezoid
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

@dataclass
class Params:
    m: float; alpha: float; beta: float; Mchi: float; lambdachi: float; g: float

def main():
    here=Path(__file__).resolve().parent
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--m",type=float,default=1.0); ap.add_argument("--alpha",type=float,default=1.0); ap.add_argument("--beta",type=float,default=0.5)
    ap.add_argument("--Mchi",type=float,default=0.8); ap.add_argument("--lambdachi",type=float,default=0.1); ap.add_argument("--g",type=float,default=0.05)
    ap.add_argument("--omega-min",type=float,default=0.72); ap.add_argument("--omega-max",type=float,default=0.97); ap.add_argument("--count",type=int,default=12)
    ap.add_argument("--rmax",type=float,default=30.0); ap.add_argument("--points",type=int,default=500); ap.add_argument("--output-dir",type=Path,default=here/"output")
    ap.add_argument("--min-core-amplitude",type=float,default=1e-4,
                    help="Reject near-vacuum BVP solutions whose central |Psi| is below this value.")
    a=ap.parse_args(); p=Params(a.m,a.alpha,a.beta,a.Mchi,a.lambdachi,a.g)
    if min(p.m,p.Mchi,a.rmax,a.min_core_amplitude)>0 and p.beta>0 and p.lambdachi>=0: pass
    else: raise SystemExit("Syarat awal script: m>0, Mchi>0, beta>0, lambda_chi>=0, rmax>0.")
    if not (0<a.omega_min<a.omega_max<p.m): raise SystemExit("Rentang omega harus memenuhi 0 < omega_min < omega_max < m.")
    out=a.output_dir.expanduser().resolve(); out.mkdir(parents=True,exist_ok=True)
    # Avoid the coordinate singularity; regularity is approximated by f'=h'=0 at epsilon.
    r=np.linspace(1e-4,a.rmax,a.points); omegas=np.linspace(a.omega_min,a.omega_max,a.count)
    fs=np.full((len(omegas),len(r)),np.nan); hs=fs.copy(); Es=np.full(len(omegas),np.nan); Qs=Es.copy(); tails=Es.copy()
    ok=np.zeros(len(omegas),bool); solver_ok=np.zeros(len(omegas),bool); messages=[]; rejection_reasons=[]
    previous=None
    for j,w in enumerate(omegas):
        if previous is None:
            width=min(5.0,1.5/np.sqrt(max(p.m*p.m-w*w,1e-4)))
            f0=1.0/np.cosh(r/width); h0=-p.g*f0*f0/max(p.Mchi*p.Mchi,1e-6)
            y=np.vstack([f0,np.gradient(f0,r),h0,np.gradient(h0,r)])
        else: y=previous.sol(r)
        def fun(x,yv):
            f,fp,h,hp=yv; inv=1.0/x
            fpp=-2*inv*fp+(p.m*p.m-w*w-2*p.alpha*f*f+3*p.beta*f**4+p.g*h)*f
            hpp=-2*inv*hp+p.Mchi*p.Mchi*h+p.lambdachi*h**3+p.g*f*f
            return np.vstack([fp,fpp,hp,hpp])
        def bc(ya,yb): return np.array([ya[1],ya[3],yb[0],yb[2]])
        try:
            sol=solve_bvp(fun,bc,r,y,tol=2e-4,max_nodes=max(12000,a.points*16),verbose=0)
            solver_ok[j]=bool(sol.success)
            reason=""
            if not sol.success:
                reason="BVP solver did not converge"
            elif not np.all(np.isfinite(sol.y)):
                reason="non-finite field values"
            messages.append(sol.message)
            if reason:
                rejection_reasons.append(reason); previous=None; continue
            vals=sol.sol(r); f,h=vals[0],vals[2]
            # Reject sign-changing/excited solutions in this first ground-state scan.
            if np.min(f)<-1e-5 or f[0]<=0:
                rejection_reasons.append("profile is sign-changing or has non-positive core"); previous=None; continue
            if float(np.max(np.abs(f))) < a.min_core_amplitude:
                rejection_reasons.append("near-vacuum profile rejected by min-core-amplitude")
                previous=None; continue
            tail_value=float(sol.sol(np.array([0.95*a.rmax]))[0,0])
            tail_ratio=float(abs(tail_value)/max(abs(f[0]),1e-30))
            if tail_ratio > 1e-4:
                rejection_reasons.append("profile tail is too large at the outer boundary")
                previous=None; continue
            fs[j]=f; hs[j]=h; tails[j]=tail_ratio; ok[j]=True; previous=sol
            rejection_reasons.append("")
            fp,hp=vals[1],vals[3]; s=f*f
            density=w*w*f*f+fp*fp+0.5*hp*hp+p.m*p.m*s-p.alpha*s*s+p.beta*s**3+0.5*p.Mchi**2*h*h+0.25*p.lambdachi*h**4+p.g*h*s
            weight=4*np.pi*r*r
            Es[j]=trapezoid(density*weight,r); Qs[j]=8*np.pi*w*trapezoid(r*r*s,r)
        except Exception as e:
            messages.append(f"omega={w:.8g}: {type(e).__name__}: {e}"); rejection_reasons.append(f"{type(e).__name__}: {e}"); previous=None
    np.savez_compressed(out/"profile_branch.npz",omega=omegas,r=np.tile(r,(len(omegas),1)),f=fs,h=hs,E=Es,Q=Qs,success=ok,solver_success=solver_ok,tail_ratio=tails,
                        params=np.array([p.m,p.alpha,p.beta,p.Mchi,p.lambdachi,p.g]))
    with (out/"profile_branch.csv").open("w",newline="",encoding="utf-8") as f:
        wr=csv.writer(f); wr.writerow(["omega","solver_converged","accepted_nontrivial_profile","rejection_reason","E","Q","E_over_absQ","f_center","h_center","tail_ratio"])
        for j,w in enumerate(omegas): wr.writerow([w,bool(solver_ok[j]),bool(ok[j]),rejection_reasons[j] if j<len(rejection_reasons) else "unknown",Es[j],Qs[j],Es[j]/abs(Qs[j]) if ok[j] and Qs[j]!=0 else "",fs[j,0] if ok[j] else "",hs[j,0] if ok[j] else "",tails[j] if ok[j] else ""])
    if ok.any():
        j=int(np.flatnonzero(ok)[len(np.flatnonzero(ok))//2]); fig,ax=plt.subplots(); ax.plot(r,fs[j],label="f(r)"); ax.plot(r,hs[j],label="h(r)"); ax.set(xlabel="r",ylabel="field",title=f"Example converged profile, omega={omegas[j]:.5g}"); ax.grid(alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig(out/"example_profile.png",dpi=160); plt.close(fig)
    summary={"model":"coupled complex Psi and real chi; radial stationary ansatz","parameters":vars(p),"omega_scan":omegas.tolist(),"accepted_nontrivial_profile_count":int(ok.sum()),"bvp_solver_converged_count":int(solver_ok.sum()),"rejected_or_failed_omegas":[{"omega":float(omegas[j]),"solver_converged":bool(solver_ok[j]),"reason":rejection_reasons[j] if j<len(rejection_reasons) else "unknown"} for j in range(len(omegas)) if not ok[j]],"solver_messages":messages,"min_core_amplitude":a.min_core_amplitude,"outputs":["profile_branch.npz","profile_branch.csv","example_profile.png"],"warning":"Only accepted nontrivial profiles are marked success; BVP convergence does not establish stability or physical validity."}
    (out/"profile_scan_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps({"success_count":int(ok.sum()),"scan_count":len(omegas),"output_dir":str(out),"warning":summary["warning"]},indent=2,ensure_ascii=False))
if __name__=="__main__": main()
