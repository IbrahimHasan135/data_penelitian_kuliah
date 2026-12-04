#!/usr/bin/env python3
"""Compute a radial (ell=0) linearized eigenvalue screening for one coupled profile.

Positive real growth rates flag instability. Neutral modes and finite-box artifacts
must be interpreted; this is not a complete nonspherical stability proof.
"""
import argparse,csv,json
from pathlib import Path
import numpy as np
from scipy.sparse import lil_matrix, bmat, identity, diags
from scipy.sparse.linalg import eigs
from bab10_common import load_branch,select_profile

def laplacian_matrix(n,dr):
    L=lil_matrix((n,n),dtype=float); L[0,0]=-6/dr**2; L[0,1]=6/dr**2
    for i in range(1,n):
        r=i*dr; L[i,i-1]=1/dr**2-1/(r*dr); L[i,i]=-2/dr**2
        if i+1<n: L[i,i+1]=1/dr**2+1/(r*dr)
        # At the last retained point, its right neighbor is the removed zero boundary.
    return L.tocsr()

def main():
    here=Path(__file__).resolve().parent; ap=argparse.ArgumentParser(description=__doc__); ap.add_argument("--profile",type=Path,default=here/"output/profile_branch.npz"); ap.add_argument("--omega",type=float,default=.89); ap.add_argument("--modes",type=int,default=12); ap.add_argument("--output-dir",type=Path,default=here/"output"); a=ap.parse_args()
    b=load_branch(a.profile); q=select_profile(b,a.omega); par=np.asarray(b["params"],float); m,alpha,beta,M,lam,g=par
    # Drop the outer Dirichlet node; retain the regular-origin node.
    r=q["r"][:-1]; f=q["f"][:-1]; h=q["h"][:-1]; dr=r[1]-r[0]; n=len(r); L=laplacian_matrix(n,dr)
    s=f*f; A=m*m-2*alpha*s+3*beta*s*s+g*h; B=-2*alpha+6*beta*s; w=q["omega"]
    I=identity(n,format="csr"); Z=I*0.0
    Kuu=L+diags(-A+w*w-2*B*s); Kvv=L+diags(-A+w*w); Kzz=L-diags(M*M+3*lam*h*h)
    Kuf=diags(-g*f); Kfu=diags(-2*g*f)
    K=bmat([[Kuu,Z,Kuf],[Z,Kvv,Z],[Kfu,Z,Kzz]],format="csr")
    C=bmat([[Z,(-2*w)*I,Z],[(2*w)*I,Z,Z],[Z,Z,Z]],format="csr")
    Z3=identity(3*n,format="csr")*0.0
    I3=identity(3*n,format="csr")
    Astate=bmat([[Z3,I3],[K,C]],format="csr")
    nev=min(max(2,a.modes),Astate.shape[0]-2)
    vals=eigs(Astate,k=nev,which="LR",return_eigenvectors=False,tol=1e-7,maxiter=20000)
    vals=sorted(vals,key=lambda z:z.real,reverse=True); out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    with (out/"linear_stability_eigenvalues.csv").open("w",newline="",encoding="utf-8") as fcsv:
        wr=csv.writer(fcsv); wr.writerow(["mode","growth_rate_real","frequency_imag","classification"])
        for i,z in enumerate(vals): wr.writerow([i,float(z.real),float(z.imag),"growing candidate" if z.real>1e-6 else "non-growing at this resolution"])
    summary={"profile_omega":w,"profile_index":q["index"],"angular_sector":"spherical ell=0 only","largest_real_growth_rate":float(max(z.real for z in vals)),"unstable_candidate_detected":bool(max(z.real for z in vals)>1e-6),"eigenvalues":[{"real":float(z.real),"imag":float(z.imag)} for z in vals],"limitations":["No ell>0 modes.","Finite radial box and discretization can create spurious eigenvalues.","A nonpositive growth rate for the returned modes is not a proof of full stability."],"output":"linear_stability_eigenvalues.csv"}
    (out/"linear_stability_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n",encoding="utf-8"); print(json.dumps(summary,indent=2,ensure_ascii=False))
if __name__=="__main__":main()
