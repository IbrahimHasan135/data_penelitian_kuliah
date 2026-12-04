#!/usr/bin/env python3
"""Compare independently generated profile branches at different resolutions/domains."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from bab10_common import load_branch,select_profile

def main():
    here=Path(__file__).resolve().parent; ap=argparse.ArgumentParser(description=__doc__); ap.add_argument("profiles",nargs="+",type=Path,help="At least two profile_branch.npz files generated with distinct --points or --rmax."); ap.add_argument("--omega",type=float,default=.89); ap.add_argument("--output-dir",type=Path,default=here/"output/convergence"); a=ap.parse_args()
    if len(a.profiles)<2: raise SystemExit("Berikan minimal dua file profil untuk dibandingkan.")
    selected=[]
    for path in a.profiles:
        b=load_branch(path); q=select_profile(b,a.omega); selected.append((str(path),q))
    ref_path,ref=selected[-1]; common_max=min(q["r"][-1] for _,q in selected); grid=np.linspace(0,common_max,1500); fr=np.interp(grid,ref["r"],ref["f"]); hr=np.interp(grid,ref["r"],ref["h"]); rows=[]
    for path,q in selected:
        f=np.interp(grid,q["r"],q["f"]); h=np.interp(grid,q["r"],q["h"])
        rows.append({"profile_file":path,"omega_selected":q["omega"],"E":q["E"],"Q":q["Q"],"relative_E_to_reference":(q["E"]-ref["E"])/max(abs(ref["E"]),1e-30),"relative_Q_to_reference":(q["Q"]-ref["Q"])/max(abs(ref["Q"]),1e-30),"relative_L2_f_to_reference":float(np.sqrt(np.trapz((f-fr)**2*grid**2,grid)/max(np.trapz(fr**2*grid**2,grid),1e-30))),"relative_L2_h_to_reference":float(np.sqrt(np.trapz((h-hr)**2*grid**2,grid)/max(np.trapz(hr**2*grid**2,grid),1e-30)))})
    out=a.output_dir; out.mkdir(parents=True,exist_ok=True)
    with (out/"resolution_comparison.csv").open("w",newline="",encoding="utf-8") as fo:
        wr=csv.DictWriter(fo,fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    summary={"reference_profile":ref_path,"omega_target":a.omega,"common_radial_domain":float(common_max),"comparisons":rows,"interpretation":"Differences estimate sensitivity to the chosen resolution/domain among supplied runs; no universal pass threshold is assumed. Compare profiles at matched omega and vary points and rmax separately."}
    (out/"resolution_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n",encoding="utf-8"); print(json.dumps({"runs_compared":len(rows),"reference_profile":ref_path,"output_dir":str(out)},indent=2,ensure_ascii=False))
if __name__=="__main__":main()
