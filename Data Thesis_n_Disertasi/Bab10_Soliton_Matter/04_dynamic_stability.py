#!/usr/bin/env python3
"""Evolve a coupled radial profile with velocity-Verlet and monitor E,Q and size."""
import argparse,csv,json,math
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from scipy.integrate import trapezoid
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bab10_common import load_branch,select_profile,radial_laplacian,compute_energy_charge

@dataclass
class P: m:float; alpha:float; beta:float; Mchi:float; lambdachi:float; g:float

def main():
    here=Path(__file__).resolve().parent; ap=argparse.ArgumentParser(description=__doc__); ap.add_argument("--profile",type=Path,default=here/"output/profile_branch.npz"); ap.add_argument("--omega",type=float,default=.89); ap.add_argument("--tmax",type=float,default=20); ap.add_argument("--points",type=int,default=900); ap.add_argument("--perturb",choices=["none","scale_plus","scale_minus","phase_bump","noise"],default="scale_plus"); ap.add_argument("--amplitude",type=float,default=.01); ap.add_argument("--output-dir",type=Path,default=here/"output/dynamics"); a=ap.parse_args()
    b=load_branch(a.profile); q=select_profile(b,a.omega); m,al,be,M,la,g=np.asarray(b["params"],float); p=P(m,al,be,M,la,g)
    core=max(float(q["r"][-1])*.25,4.0); rmax=max(float(q["r"][-1]),core+a.tmax+8); r=np.linspace(0,rmax,a.points); dr=r[1]-r[0]; dt=min(.16*dr,.15); steps=int(np.ceil(a.tmax/dt)); dt=a.tmax/steps
    f=np.interp(r,q["r"],q["f"],left=q["f"][0],right=0); h=np.interp(r,q["r"],q["h"],left=q["h"][0],right=0)
    env=np.exp(-(r/max(core,1))**2)
    if a.perturb=="scale_plus": f*=1+a.amplitude*env
    elif a.perturb=="scale_minus": f*=1-a.amplitude*env
    elif a.perturb=="phase_bump": f=f*np.exp(1j*a.amplitude*env)
    elif a.perturb=="noise":
        rng=np.random.default_rng(20261204); noise=np.convolve(rng.normal(size=len(r)),np.ones(11)/11,mode="same"); noise/=max(np.max(np.abs(noise)),1e-30); f*=1+a.amplitude*noise*env
    psi=np.asarray(f,dtype=complex); chi=np.asarray(h,float); pi=-1j*q["omega"]*psi; chidot=np.zeros_like(chi); psi[-1]=chi[-1]=pi[-1]=chidot[-1]=0
    def accel(z,c):
        s=np.abs(z)**2; az=radial_laplacian(z,dr)-(p.m*p.m-2*p.alpha*s+3*p.beta*s*s+p.g*c)*z
        ac=radial_laplacian(c,dr)-(p.Mchi*p.Mchi*c+p.lambdachi*c**3+p.g*s)
        az[-1]=ac[-1]=0; return az,ac
    def diagnostics(z,v,c,cv):
        E,Q=compute_energy_charge(r,z,v,c,cv,p); density=np.abs(v)**2+np.abs(np.gradient(z,dr))**2+p.m*p.m*np.abs(z)**2-p.alpha*np.abs(z)**4+p.beta*np.abs(z)**6+.5*cv**2+.5*np.gradient(c,dr)**2+.5*p.Mchi**2*c**2+.25*p.lambdachi*c**4+p.g*c*np.abs(z)**2
        wt=4*np.pi*r*r; R=math.sqrt(max(float(trapezoid(r*r*density*wt,r))/max(E,1e-30),0)); return E,Q,R,float(abs(z[0])),float(trapezoid(4*np.pi*r*r*(.5*cv**2+.5*np.gradient(c,dr)**2+.5*p.Mchi**2*c**2+.25*p.lambdachi*c**4),r))
    E0,Q0,R0,A0,H0=diagnostics(psi,pi,chi,chidot); rows=[]; stride=max(1,steps//200)
    for n in range(steps+1):
        if n%stride==0 or n==steps:
            E,Q,R,A,H=diagnostics(psi,pi,chi,chidot); rows.append([n*dt,E,Q,R,A,H])
        if n==steps: break
        ap0,ac0=accel(psi,chi); ph=pi+.5*dt*ap0; ch=chidot+.5*dt*ac0; pn=psi+dt*ph; cn=chi+dt*ch; pn[-1]=cn[-1]=0
        ap1,ac1=accel(pn,cn); pi=ph+.5*dt*ap1; chidot=ch+.5*dt*ac1; pi[-1]=chidot[-1]=0; psi,chi=pn,cn
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    with (out/"dynamic_diagnostics.csv").open("w",newline="",encoding="utf-8") as fo:
        wr=csv.writer(fo); wr.writerow(["time","energy","charge","rms_radius","center_amplitude","chi_energy"]); wr.writerows(rows)
    arr=np.asarray(rows); summary={"profile_omega":q["omega"],"perturbation":a.perturb,"amplitude":a.amplitude,"dt":dt,"dr":dr,"rmax":rmax,"steps":steps,"relative_energy_drift":float(np.max(np.abs(arr[:,1]-E0))/max(abs(E0),1e-30)),"relative_charge_drift":float(np.max(np.abs(arr[:,2]-Q0))/max(abs(Q0),1e-30)),"radius_ratio":[float(arr[:,3].min()/max(R0,1e-30)),float(arr[:,3].max()/max(R0,1e-30))],"center_ratio":[float(arr[:,4].min()/max(A0,1e-30)),float(arr[:,4].max()/max(A0,1e-30))],"chi_energy_initial":H0,"chi_energy_final":float(arr[-1,5]),"boundary":"Dirichlet at finite rmax; inspect reflected radiation; enlarge domain and refine dt/dr for convergence","warning":"A single run is not proof of nonlinear stability."}
    (out/"dynamic_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    fig,ax=plt.subplots(2,2,figsize=(10,7)); t=arr[:,0]
    for axis,col,title in [(ax[0,0],1,"E/E0"),(ax[0,1],2,"Q/Q0"),(ax[1,0],3,"R/R0"),(ax[1,1],4,"|Psi(0)|/A0")]: axis.plot(t,arr[:,col]/(E0 if col==1 else Q0 if col==2 else R0 if col==3 else A0)); axis.set_title(title); axis.set_xlabel("t"); axis.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out/"dynamic_diagnostics.png",dpi=160); plt.close(fig); print(json.dumps(summary,indent=2,ensure_ascii=False))
if __name__=="__main__":main()
