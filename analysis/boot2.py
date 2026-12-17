import numpy as np, pandas as pd, json, sys
z=np.load(sys.argv[1], allow_pickle=True)
Y=z["Y"]; sc=z["scale"]; cell=z["cell"]
cells,ci=np.unique(cell,return_inverse=True); C=len(cells)
models=["persistence","ridge","mlp_ensemble","svgp","hre"]
sets=["year_2022","year_2023","year_2024","year_2025","later_warm","later_wet","later_dry","later_cool","later_moderate"]
B=2000; rng=np.random.default_rng(0)
W=rng.multinomial(C,np.ones(C)/C,size=B).astype(float)  # cell weights, shared across all sets and models
W=np.vstack([np.ones(C),W])  # row 0 = point estimate
res={}
def agg(v,m):
    return np.stack([np.bincount(ci[m],weights=v[m,j],minlength=C) for j in range(v.shape[1])],1)  # C x k
for s in sets:
    m=z["mask_"+s]; n=np.bincount(ci[m],minlength=C).astype(float); N=W@n
    for mod in models:
        e=Y-z["mu_"+mod]
        sse=agg(e**2,m)  # C x 6
        nr=np.sqrt((W@sse)/N[:,None])/(z["scale_svgp"] if mod=="svgp" else sc)  # (B+1) x 6
        res[(mod,s,"nrmse")]=nr
        if "var_"+mod in z.files:
            v=z["var_"+mod]
            nll=0.5*(np.log(2*np.pi*v)+e**2/v); cov=(np.abs(e)<=1.959964*np.sqrt(v)).astype(float)
            res[(mod,s,"nll")]=(W@agg(nll,m))/N[:,None]
            res[(mod,s,"cov")]=(W@agg(cov,m))/N[:,None]
def ci(x):
    lo,hi=np.percentile(x[1:],[2.5,97.5]); return x[0],lo,hi,(hi-lo)/2
out=[]
for mod in models:
    yrs=[res[(mod,f"year_{y}","nrmse")] for y in (2023,2024,2025)]
    for s in sets:
        out.append((mod,s,"macro_nrmse",*ci(res[(mod,s,"nrmse")].mean(1))))
        for j,t in enumerate(["ndvi","ndwi","vv_asc","vh_asc","vv_desc","vh_desc"]):
            out.append((mod,s,t+"_nrmse",*ci(res[(mod,s,"nrmse")][:,j])))
    out.append((mod,"mean_2023_25","macro_nrmse",*ci(np.mean([y.mean(1) for y in yrs],0))))
    for j,t in enumerate(["ndvi","ndwi","vv_asc","vh_asc","vv_desc","vh_desc"]):
        out.append((mod,"mean_2023_25",t+"_nrmse",*ci(np.mean([y[:,j] for y in yrs],0))))
    out.append((mod,"mean_2023_25","asc_nrmse",*ci(np.mean([y[:,2:4].mean(1) for y in yrs],0))))
    out.append((mod,"mean_2023_25","desc_nrmse",*ci(np.mean([y[:,4:6].mean(1) for y in yrs],0))))
    if (mod,"year_2023","nll") in res:
        out.append((mod,"year_2023","macro_nll",*ci(res[(mod,"year_2023","nll")].mean(1))))
        out.append((mod,"year_2023","macro_cov",*ci(res[(mod,"year_2023","cov")].mean(1))))
for other,tag in (("mlp_ensemble","hre-mlp"),("svgp","hre-svgp")):
    for s in sets:
        d=res[("hre",s,"nrmse")].mean(1)-res[(other,s,"nrmse")].mean(1); out.append((tag,s,"macro_nrmse",*ci(d)))
        for j,t in enumerate(["ndvi","ndwi","vv_asc","vh_asc","vv_desc","vh_desc"]):
            out.append((tag,s,t+"_nrmse",*ci(res[("hre",s,"nrmse")][:,j]-res[(other,s,"nrmse")][:,j])))
    yrs=(2023,2024,2025)
    d=np.mean([res[("hre",f"year_{y}","nrmse")].mean(1)-res[(other,f"year_{y}","nrmse")].mean(1) for y in yrs],0)
    out.append((tag,"mean_2023_25","macro_nrmse",*ci(d)))
    for j,t in enumerate(["ndvi","ndwi"]):
        d=np.mean([res[("hre",f"year_{y}","nrmse")][:,j]-res[(other,f"year_{y}","nrmse")][:,j] for y in yrs],0)
        out.append((tag,"mean_2023_25",t+"_nrmse",*ci(d)))
    d=np.mean([res[("hre",f"year_{y}","nrmse")][:,4:6].mean(1)-res[(other,f"year_{y}","nrmse")][:,4:6].mean(1) for y in yrs],0)
    out.append((tag,"mean_2023_25","desc_nrmse",*ci(d)))
df=pd.DataFrame(out,columns=["model","set","metric","est","lo","hi","half"])
df.to_csv(sys.argv[2],index=False)
pd.set_option("display.width",200); pd.set_option("display.max_rows",500)
print(df[df.metric.isin(["macro_nrmse","ndvi_nrmse","ndwi_nrmse","asc_nrmse","desc_nrmse","macro_nll","macro_cov"])].round(4).to_string())
