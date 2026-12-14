"""Rebuild the four figures from the frozen 24-item pilot. Python >=3.10."""
from pathlib import Path
import csv
import json
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]).resolve() if len(sys.argv)>1 else HERE.parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
MODES = ("strict", "normalized")
POLICIES = ("P", "D", "PD", "DP", "route")
LABEL = dict(P="P",D="D",PD="PD",DP="DP",route="ROUTE")
audit = json.loads((ROOT / "runs/02_baselines/thinking-k1-t8192/notation_audit24.json").read_text(encoding="utf-8"))
def csv_read(name):
    with (ROOT/name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

rows = csv_read("results/02_baselines/thinking_items_24.csv")
keys = json.loads((ROOT/"data/dataset.json").read_text(encoding="utf-8"))
assert len(keys) == len(rows) == 24
for i,(r,k) in enumerate(zip(rows,keys),1):
    assert int(r["id"]) == k["id"] == i
    assert all(r[f]==k[f] for f in ("rule","reference","split"))
true = np.array([k["reference"]=="P" for k in keys])
pairs = np.array([k["pair_id"] for k in keys])
assert all(sum(pairs==i)==2 and sum(true[pairs==i])==1 for i in range(1,13))

def write(name,data):
    with (HERE/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(data)

def replay(r, policy, mode):
    # output = solve indicator, calls, tokens for P, D, and routing
    out = np.zeros(5,dtype=int)
    actions=policy
    if policy=="route":
        out[1]=1
        out[4]=int(r["route_tokens"])
        actions=r["route"] if r["route"] in ("P","D") else ""
    for a in actions:
        out[1]+=1
        out[2 if a=="P" else 3]+=int(r[a.lower()+"_tokens"])
        if r[a.lower()+"_strict"]=="valid" or (
            a=="P" and mode=="normalized" and r["normalized_recovery"]=="True"):
            out[0]=1
            break
    return out

rep={(m,p):np.array([replay(r,p,m) for r in rows]) for m in MODES for p in POLICIES}
summaries=csv_read("results/02_baselines/thinking_policy_replay_24.csv")
for s in summaries:
    ix=np.array(audit["groups"][s["group"]])-1
    key=s["score"],s["policy"]
    n,c,*tok=rep[key][ix].sum(axis=0)
    ref=audit["results"]["Thinking"][s["group"]][key[0]]["replay"][key[1]]
    for field,num in zip(("solved","calls","output_tokens"),(n,c,sum(tok))):
        assert ref[field]==int(s[field])==num
assert len(summaries)==30

def cost(m,p):
    return rep[m,p][:,2:].sum(axis=1)
def gap(m):
    diff = cost(m,"PD")-cost(m,"DP")
    return diff[~true].mean(),diff[true].mean()
def mix(m,p):
    f,t=gap(m)
    return (1-p)*f+p*t

# Resample the 12 matched template pairs, retaining both items and the policy pairing.
rng=np.random.default_rng(1847)
idx=rng.integers(0,12,size=(50000,12))
stats=[]
for m in MODES:
    assert np.array_equal(rep[m,"DP"][:,0],rep[m,"PD"][:,0])
    f,t=gap(m)
    print(m, "PD-DP (30/50/70%)", [round(mix(m,p),2) for p in (.3,.5,.7)],"crossing",f/(f-t))
    for other in ("route","PD"):
        for metric,arr in (("DP minus comparator, percentage points",100*(rep[m,"DP"][:,0]-rep[m,other][:,0])),
                           ("comparator minus DP, output tokens per item",cost(m,other)-cost(m,"DP"))):
            means=np.array([arr[pairs==i].mean() for i in range(1,13)])
            q=np.percentile(means[idx].mean(axis=1),[2.5,97.5])
            stats.append(dict(scoring=m,comparator=other,metric=metric,estimate=round(arr.mean(),3),
                              lower=round(q[0],3),upper=round(q[1],3)))
write("paired_intervals.csv",stats)
mixes=[]
for m in MODES:
    for p in (.3,.5,.7):
        v=dict(scoring=m,share_true=p)
        for pol in ("PD","DP","route"):
            x=cost(m,pol)
            v[pol+"_tokens_per_item"]=round((1-p)*x[~true].mean()+p*x[true].mean(),2)
        v["PD_minus_DP"]=round(mix(m,p),2)
        mixes.append(v)
write("prevalence.csv",mixes)
print(stats[:2])

ink="#162F46"; blue="#325F91"; green="#00766D"; gold="#CB641D"; muted="#485E70"
grid="#D8E1E7"; pale="#EAF3F3"
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":8.2,"text.color":ink,
    "axes.labelcolor":ink,"xtick.color":muted,"ytick.color":ink,"axes.edgecolor":grid,
    "pdf.fonttype":42,"ps.fonttype":42,"axes.spines.right":False,"axes.spines.top":False,
    "xtick.major.size":0,"ytick.major.size":0,"hatch.linewidth":0.65})
def save(f,name):
    f.savefig(FIG/(name+".pdf"),metadata={"CreationDate":None,"ModDate":None})
    f.savefig(FIG/(name+".png"),dpi=360,facecolor="white")
    plt.close(f)

# Fig. 1: strict replay; length encodes cost, with exact counts in aligned columns.
f=plt.figure(figsize=(6.55,2.36))
ax=f.add_axes([.135,.216,.536,.625])
ax.set_xlim(0,200)
ax.set_ylim(-.57,4.57)
ax.set_xticks([0,50,100,150,200])
ax.set_axisbelow(True)
ax.grid(axis="x",color=grid,lw=.6)
ax.set_xlabel("Total output tokens (thousands)",labelpad=3)
ax.set_yticks([])
ax.axhspan(.51,1.49,xmin=0,xmax=1,facecolor=pale,zorder=-1)
cols=[(1.15,"Tokens"),(1.355,"Calls"),(1.52,"Solved")]
for x,lab in cols:
    ax.text(x,1.075,lab,ha="center",va="center",fontweight="bold",transform=ax.transAxes)
for i,pol in enumerate(POLICIES):
    n,c,*tokens=rep["strict",pol].sum(axis=0)
    y=4-i
    left=0
    for k,(v,color,hatch) in enumerate(zip(tokens,(blue,green,gold),("","////","..."))):
        if v:
            ax.barh(y,v/1000,left=left,height=.60,color=color,hatch=hatch,
                    edgecolor="white",linewidth=.45)
        left+=v/1000
    style=dict(va="center",transform=ax.get_yaxis_transform(),
        fontweight="bold" if pol=="DP" else "normal",color=green if pol=="DP" else ink)
    ax.text(-.029,y,LABEL[pol],ha="right",**style)
    for (x,_),val in zip(cols,(f"{sum(tokens):,}",str(c),f"{n}/24")):
        ax.text(x,y,val,ha="center",**style)
ax.legend(handles=[Patch(facecolor=b,edgecolor="white",hatch=h,label=t) for b,h,t in
           [(blue,"","Proof"),(green,"////","Disproof"),(gold,"...","Routing")]],
          frameon=False,ncol=3,loc="center left",bbox_to_anchor=(-.025,1.087),
          handletextpad=.4,columnspacing=1.05,handlelength=1.4,borderaxespad=0)
save(f,"01_policy_cost")

# Fig. 2: mutually exclusive outcomes in 24 items.
f=plt.figure(figsize=(3.23,2.13))
ax=f.add_axes([.244,.24,.69,.57])
ax.set_xlim(0,24)
ax.set_ylim(-.50,2.50)
ax.set_xticks([0,6,12,18,24])
ax.set_axisbelow(True)
ax.grid(axis="x",color=grid,lw=.6)
ax.set_xlabel("Verified problems out of 24",labelpad=3)
ax.set_yticks([2,1,0],["Direct","Explain","Thinking"])
for i,key in enumerate(("Direct","Explain","Thinking")):
    ss=audit["results"][key]["all24"]
    a,b=ss["strict"],ss["normalized"]
    val=len(a["Either"]); norm=len(b["Either"])
    assert set(a["Either"]).issubset(b["Either"]) and set(a["D"])==set(b["D"])
    y=2-i
    ax.barh(y,val,color=blue,height=.5)
    ax.barh(y,norm-val,left=val,color="#B9E3D9",edgecolor=green,hatch="////",height=.5,lw=.65)
    ax.text(norm+.60,y,f"{val} → {norm}",va="center",ha="left",fontsize=8,
            color=ink,fontweight="bold") if norm<16 else ax.text(
            val-.6,y,f"{val} → {norm}",va="center",ha="right",color="white",fontweight="bold")
f.legend(handles=[Patch(color=blue,label="Strict"),Patch(fc="#B9E3D9",ec=green,hatch="////",label="Added by normalization")],
         ncol=2,loc="upper center",bbox_to_anchor=(.5,1.01),frameon=False,
         handletextpad=.45,columnspacing=1.15,handlelength=1.3,fontsize=7.6)
save(f,"02_scoring")

# Fig. 3: expected cost difference at fixed class-conditional means.
f=plt.figure(figsize=(3.23,2.35))
ax=f.add_axes([.21,.226,.75,.586])
ax.set_xlim(.285,.715)
ax.set_ylim(-1.45,3.45)
ax.set_xticks([.3,.4,.5,.6,.7],["30%","40%","50%","60%","70%"])
ax.set_yticks([-1,0,1,2,3])
ax.grid(axis="y",lw=.5,color=grid)
ax.axhline(0,color=ink,lw=.85)
ax.set_ylabel("PD − DP (k tokens / item)",labelpad=4,fontsize=7.7)
ax.set_xlabel("Share of true identities",labelpad=3)
for m,col,ls,mk in (("strict",blue,"-","o"),("normalized",gold,"--","s")):
    xx=np.array([.3,.5,.7])
    ax.plot(xx,mix(m,xx)/1000,color=col,linestyle=ls,marker=mk,ms=4,lw=1.5,
            label=m.capitalize(),clip_on=False)
ax.text(.699,2.83,"DP cheaper",ha="right",color=green,fontsize=7.6)
ax.text(.304,-1.14,"PD cheaper",ha="left",color=muted,fontsize=7.6)
ax.legend(frameon=False,ncol=2,loc="lower center",bbox_to_anchor=(.43,1.0),
          fontsize=7.65,handletextpad=.5,columnspacing=1.2)
save(f,"03_prevalence")

# Fig. 4: the two members of each template occupy the same column.
f=plt.figure(figsize=(6.55,2.47))
ax=f.add_axes([.012,.19,.98,.79])
ax.set_xlim(-3.2,12.1); ax.set_ylim(-.57,5.84); ax.axis("off")
colors={"OK":green,"NO":gold,"CAP":"#694981","FIX":blue,"FMT":"#88334D"}
for x0,x1,law in [(0,4,"Commutativity"),(4,8,"Associativity"),(8,10,"Idempotence"),(10,12,"Both")]:
    ax.text((x0+x1)/2,5.32,law,ha="center",fontsize=8.0,fontweight="bold")
    ax.plot([x0+.08,x1-.08],[5.05,5.05],lw=1.2,color=muted)
for y,label in enumerate(["D result","Route for D","False item","P result","Route for P","True item"]):
    ax.text(-.17,y*.91,label,ha="right",va="center",fontsize=8.2,
            fontweight="bold" if y in (2,5) else "normal")
for k,r in zip(keys,rows):
    x=k["pair_id"]-.5
    is_p=r["reference"]=="P"
    y=(3 if is_p else 0)*.91
    ax.text(x,y+1.82,str(k["id"]),ha="center",va="center",fontweight="bold")
    route="CAP" if r["route"]=="truncated" else "OK" if r["route"]==r["reference"] else "NO"
    a=r["reference"].lower()
    res=("CAP" if r[a+"_finish"]=="length" else "OK" if r[a+"_strict"]=="valid"
         else "FIX" if r["normalized_recovery"]=="True" else "FMT")
    for yy,c in [(y+.91,route),(y,res)]:
        ax.add_patch(Rectangle((x-.461,yy-.38),.922,.76,facecolor=colors[c]))
        ax.text(x,yy,c,ha="center",va="center",fontsize=7.6,color="white",fontweight="bold")
for x,s in [(.02,"OK  correct"),(.181,"NO  wrong route"),(.403,"CAP  truncated"),
            (.61,"FIX  normalized"),(.83,"FMT  invalid")]:
    f.text(x,.057,s,fontsize=7.7,color=ink)
save(f,"04_paired_audit")
