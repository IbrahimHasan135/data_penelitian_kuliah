#!/usr/bin/env python3
"""Compare independently generated profile branches at different resolutions/domains."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from scipy.integrate import trapezoid
from bab10_common import load_branch,select_profile

def main():
    here=Path(__file__).resolve().parent; ap=argparse.ArgumentParser(description=__doc__); ap.add_argument("profiles",nargs="+",type=Path,help="At least two profile_branch.npz files generated with distinct resolution and/or domain."); ap.add_argument("--omega",type=float,default=.89); ap.add_argument("--dr-relative-tolerance",type=float,default=1e-3); ap.add_argument("--output-dir",type=Path,default=here/"output/convergence"); a=ap.parse_args()
    if len(a.profiles)<2: raise SystemExit("Berikan minimal dua file profil untuk dibandingkan.")
    selected=[]
    for path in a.profiles:
        b=load_branch(path); q=select_profile(b,a.omega); selected.append((str(path),q))
    parameter_sets=[]; grid_meta=[]
    for path,_ in selected:
        branch=load_branch(Path(path))
        parameter_sets.append(np.asarray(branch["params"],float))
        rr=np.asarray(branch["r"][0],float)
        grid_meta.append({"profile_file":path,"points":int(len(rr)),"rmax":float(rr[-1]),"dr":float(rr[1]-rr[0])})
    if any(not np.allclose(parameter_sets[0],p,rtol=0,atol=1e-12) for p in parameter_sets[1:]):
        raise SystemExit("Parameter model berbeda. Samakan m, alpha, beta, Mchi, lambda_chi, dan g sebelum audit.")
    chosen_omegas=[q["omega"] for _,q in selected]
    if max(chosen_omegas)-min(chosen_omegas)>1e-8:
        raise SystemExit(f"Profil terpilih tidak pada omega yang sama: {chosen_omegas}. Jalankan scan dengan omega grid yang sama atau pilih target yang cocok.")
    points_same=len({x["points"] for x in grid_meta})==1
    domain_same=max(x["rmax"] for x in grid_meta)-min(x["rmax"] for x in grid_meta)<1e-10
    drs=np.array([x["dr"] for x in grid_meta]); dr_reference=max(float(np.mean(np.abs(drs))),1e-30)
    spacing_same=(float(np.max(drs)-np.min(drs))/dr_reference)<=a.dr_relative_tolerance
    if domain_same and not points_same: comparison_kind="resolution_only"
    elif not domain_same and spacing_same: comparison_kind="domain_only_at_matched_spacing"
    elif points_same and not domain_same: comparison_kind="domain_and_spacing_changed_together"
    elif points_same and domain_same: comparison_kind="identical_grid_check"
    else: comparison_kind="resolution_and_domain_changed_together"
    ref_path,ref=selected[-1]; common_max=min(q["r"][-1] for _,q in selected); grid=np.linspace(0,common_max,1500); fr=np.interp(grid,ref["r"],ref["f"]); hr=np.interp(grid,ref["r"],ref["h"]); rows=[]
    for path,q in selected:
        f=np.interp(grid,q["r"],q["f"]); h=np.interp(grid,q["r"],q["h"])
        rows.append({"profile_file":path,"omega_selected":q["omega"],"E":q["E"],"Q":q["Q"],"relative_E_to_reference":(q["E"]-ref["E"])/max(abs(ref["E"]),1e-30),"relative_Q_to_reference":(q["Q"]-ref["Q"])/max(abs(ref["Q"]),1e-30),"relative_L2_f_to_reference":float(np.sqrt(trapezoid((f-fr)**2*grid**2,grid)/max(trapezoid(fr**2*grid**2,grid),1e-30))),"relative_L2_h_to_reference":float(np.sqrt(trapezoid((h-hr)**2*grid**2,grid)/max(trapezoid(hr**2*grid**2,grid),1e-30)))})
    out=a.output_dir; out.mkdir(parents=True,exist_ok=True)
    with (out/"resolution_comparison.csv").open("w",newline="",encoding="utf-8") as fo:
        wr=csv.DictWriter(fo,fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    summary={"reference_profile":ref_path,"omega_target":a.omega,"omega_selected":chosen_omegas[0],"parameters":parameter_sets[0].tolist(),"grid_metadata":grid_meta,"dr_relative_tolerance":a.dr_relative_tolerance,"comparison_kind":comparison_kind,"common_radial_domain":float(common_max),"comparisons":rows,"interpretation":"Differences estimate numerical sensitivity. A domain-only comparison requires approximately matched radial spacing; otherwise the effects are confounded."}
    (out/"resolution_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n",encoding="utf-8"); print(json.dumps({"runs_compared":len(rows),"reference_profile":ref_path,"output_dir":str(out)},indent=2,ensure_ascii=False))
if __name__=="__main__":main()
