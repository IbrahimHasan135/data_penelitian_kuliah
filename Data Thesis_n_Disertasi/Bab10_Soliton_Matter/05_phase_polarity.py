#!/usr/bin/env python3
"""Test global phase symmetry, charge conjugation, and relative phase of two lumps.

Default mode checks the exact one-lump transformations and reports initial pair
energies. Add --execute for exploratory 3D time evolution of the pair setups.
"""
import argparse,csv,json,math
from pathlib import Path
import numpy as np
from scipy.integrate import trapezoid
from types import SimpleNamespace
from bab10_common import load_branch,select_profile,compute_energy_charge

def lap3(u,dx):
    return sum(np.roll(u,1,axis=i)+np.roll(u,-1,axis=i)-2*u for i in range(3))/dx**2

def energy_charge(psi,pi,chi,chidot,dx,p):
    grads=[(np.roll(psi,-1,axis=i)-np.roll(psi,1,axis=i))/(2*dx) for i in range(3)]
    cg=[(np.roll(chi,-1,axis=i)-np.roll(chi,1,axis=i))/(2*dx) for i in range(3)]
    s=np.abs(psi)**2; V=p[0]**2*s-p[1]*s**2+p[2]*s**3+.5*p[3]**2*chi**2+.25*p[4]*chi**4+p[5]*chi*s
    rho=np.abs(pi)**2+sum(np.abs(x)**2 for x in grads)+.5*chidot**2+.5*sum(x*x for x in cg)+V
    qden=np.real(1j*(np.conj(psi)*pi-psi*np.conj(pi)))
    return float(np.sum(rho)*dx**3),float(np.sum(qden)*dx**3)

def make_pair(profile,grid,dx,separation,phase,polarity,p):
    n=grid; coords=(np.arange(n)-n//2)*dx; X,Y,Z=np.meshgrid(coords,coords,coords,indexing="ij")
    r1=np.sqrt((X+separation/2)**2+Y**2+Z**2); r2=np.sqrt((X-separation/2)**2+Y**2+Z**2)
    f1=np.interp(r1,profile["r"],profile["f"],left=profile["f"][0],right=0); f2=np.interp(r2,profile["r"],profile["f"],left=profile["f"][0],right=0)
    h1=np.interp(r1,profile["r"],profile["h"],left=profile["h"][0],right=0); h2=np.interp(r2,profile["r"],profile["h"],left=profile["h"][0],right=0)
    c1=1+0j; c2=np.exp(1j*phase); psi=c1*f1+c2*f2; chi=h1+h2
    # polarity +1 has pi=-i omega Psi; polarity -1 has the opposite internal rotation.
    pi=-1j*profile["omega"]*(c1*f1+polarity*c2*f2); chidot=np.zeros_like(chi)
    return coords,psi,pi,chi,chidot

def evolve(profile,case,grid,dx,separation,tmax,dt,p,out):
    phase=case["relative_phase_rad"]; pol=case["second_lump_polarity"]
    coords,psi,pi,chi,chidot=make_pair(profile,grid,dx,separation,phase,pol,p)
    dt=min(dt,0.12*dx); steps=int(math.ceil(tmax/dt)); dt=tmax/steps; stride=max(1,steps//100); rows=[]
    def acc(z,c):
        s=np.abs(z)**2; az=lap3(z,dx)-(p[0]**2-2*p[1]*s+3*p[2]*s*s+p[5]*c)*z; ac=lap3(c,dx)-(p[3]**2*c+p[4]*c**3+p[5]*s); return az,ac
    for k in range(steps+1):
        if k%stride==0 or k==steps:
            E,Q=energy_charge(psi,pi,chi,chidot,dx,p); dens=np.abs(psi)**2; xbar=float(np.sum(dens*coords[:,None,None])/max(np.sum(dens),1e-30)); x2=float(np.sum(dens*(coords[:,None,None]-xbar)**2)/max(np.sum(dens),1e-30)); rows.append([k*dt,E,Q,xbar,math.sqrt(max(x2,0)),float(np.max(dens))])
        if k==steps: break
        a1,a2=acc(psi,chi); ph=pi+.5*dt*a1; ch=chidot+.5*dt*a2; pn=psi+dt*ph; cn=chi+dt*ch; b1,b2=acc(pn,cn); pi=ph+.5*dt*b1; chidot=ch+.5*dt*b2; psi,chi=pn,cn
    with (out/f"phase_pair_{case['name']}.csv").open("w",newline="",encoding="utf-8") as fo:
        wr=csv.writer(fo); wr.writerow(["time","energy","charge","x_density_centroid","x_rms_about_centroid","max_density"]); wr.writerows(rows)
    return rows

def main():
    here=Path(__file__).resolve().parent; ap=argparse.ArgumentParser(description=__doc__); ap.add_argument("--profile",type=Path,default=here/"output/profile_branch.npz"); ap.add_argument("--omega",type=float,default=.89); ap.add_argument("--grid",type=int,default=48); ap.add_argument("--dx",type=float,default=.6); ap.add_argument("--separation",type=float,default=12); ap.add_argument("--tmax",type=float,default=3); ap.add_argument("--dt",type=float,default=.05); ap.add_argument("--execute",action="store_true"); ap.add_argument("--output-dir",type=Path,default=here/"output/phase_polarity"); a=ap.parse_args()
    branch=load_branch(a.profile); prof=select_profile(branch,a.omega); p=np.asarray(branch["params"],float); out=a.output_dir; out.mkdir(parents=True,exist_ok=True)
    # Exact symmetry controls on a single isolated profile.
    f=prof["f"]; h=prof["h"]; omega=prof["omega"]; q0=8*np.pi*omega*trapezoid(prof["r"]**2*f**2,prof["r"])
    p_obj=SimpleNamespace(m=p[0],alpha=p[1],beta=p[2],Mchi=p[3],lambdachi=p[4],g=p[5])
    one_psi=f.astype(complex); one_pi=-1j*omega*one_psi; one_chidot=np.zeros_like(h)
    Ebase,Qbase=compute_energy_charge(prof["r"],one_psi,one_pi,h,one_chidot,p_obj)
    rotation_checks=[]
    for angle in [0,np.pi/2,np.pi,3*np.pi/2]:
        phase_factor=np.exp(1j*angle); Er,Qr=compute_energy_charge(prof["r"],phase_factor*one_psi,phase_factor*one_pi,h,one_chidot,p_obj)
        rotation_checks.append({"global_phase_rad":float(angle),"energy_difference":Er-Ebase,"charge_difference":Qr-Qbase})
    Econj,Qconj=compute_energy_charge(prof["r"],np.conj(one_psi),np.conj(one_pi),h,one_chidot,p_obj)
    phases=[0,np.pi/2,np.pi,3*np.pi/2]; cases=[]
    for ph in phases: cases.append({"name":f"same_phase_{ph/np.pi:.2g}pi","relative_phase_rad":float(ph),"second_lump_polarity":1})
    for ph in [0,np.pi]: cases.append({"name":f"opposite_charge_phase_{ph/np.pi:.0f}pi","relative_phase_rad":float(ph),"second_lump_polarity":-1})
    initial=[]
    for c in cases:
        _,psi,pi,chi,chidot=make_pair(prof,a.grid,a.dx,a.separation,c["relative_phase_rad"],c["second_lump_polarity"],p)
        E,Q=energy_charge(psi,pi,chi,chidot,a.dx,p); c.update({"initial_energy":E,"initial_total_Noether_charge":Q}); initial.append(c)
    summary={"profile_omega":omega,"isolated_lump_charge_formula":float(q0),"isolated_lump_energy_from_grid":Ebase,"isolated_lump_charge_from_grid":Qbase,"global_phase_rotation_checks":rotation_checks,"charge_conjugation_check":{"energy_difference":Econj-Ebase,"charge_sum_should_be_zero":Qconj+Qbase,"original_charge":Qbase,"conjugate_charge":Qconj},"interpretation_of_polarity":"The sign of global Noether charge is tested. It is not yet identified as electric polarity and the scalar model has no vector polarization degree of freedom.","pair_cases":initial,"pair_interpretation":"Pair fields are superposed approximate initial data. Relative-phase energy differences are interaction diagnostics, not a derived force law.","evolved":bool(a.execute),"boundary":"3D periodic box; increase box size and vary dx/dt to check wraparound and discretization."}
    if a.execute:
        evolved=[]
        for c in cases:
            rows=evolve(prof,c,a.grid,a.dx,a.separation,a.tmax,a.dt,p,out)
            evolved.append({"case":c["name"],"initial_E":rows[0][1],"final_E":rows[-1][1],"initial_Q":rows[0][2],"final_Q":rows[-1][2],"initial_width":rows[0][4],"final_width":rows[-1][4]})
        summary["evolution_summary"]=evolved
    (out/"phase_polarity_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n",encoding="utf-8"); print(json.dumps({"profile_omega":omega,"pair_configurations":len(cases),"evolved":a.execute,"output_dir":str(out),"interpretation":summary["pair_interpretation"]},indent=2,ensure_ascii=False))
if __name__=="__main__":main()
