"""Generate Q25-100 independently of model outputs, or recheck the locked split."""
import argparse
import csv
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import pilot
from export_dataset import counterexample

FILE = HERE / "extension76.json"
# Each entry specifies exact proof distances for pairs in this rule family.
PLAN = {"C":[1,2,3,4,5,6], "A":[1,2,3,4,5,6], "I":[1,2,3,4,5],
        "AI":[2,3,4,5,6], "AC":[1,2,3,4,5,6], "CI":[2,3,4,5,6],
        "ACI":[2,3,4,5,6]}


def show(t):
    return t if isinstance(t,str) else f"({show(t[0])}*{show(t[1])})"


def shape(t):
    return "_" if isinstance(t,str) else (shape(t[0]), shape(t[1]))


def variables(t):
    return t if isinstance(t,str) else variables(t[0])+variables(t[1])


def key(a,b):
    # Ignore variable names, left/right reversal and a global mirror.
    def mirror(t):
        return t if isinstance(t,str) else (mirror(t[1]),mirror(t[0]))
    def rename(s):
        names={}
        return "".join(names.setdefault(x,str(len(names))) if x.isalpha() else x for x in s)
    return min(rename(show(x)+"="+show(y)) for l,r in [(a,b),(mirror(a),mirror(b))]
               for x,y in [(l,r),(r,l)])


def ball(t,rules,depth):
    dist={t:0}
    frontier=[t]
    for d in range(1,depth+1):
        nxt=[]
        for x in frontier:
            for y in pilot.rewrites(x,rules):
                if y not in dist:
                    dist[y]=d
                    nxt.append(y)
        frontier=nxt
    return dist


def shorter(a,b,rules,n):
    # Any shorter undirected rewrite path must meet these two BFS balls.
    l=(n-1)//2
    x=ball(a,rules,l)
    y=ball(b,rules,n-1-l)
    return not x.keys().isdisjoint(y)


def tree(rng,leaves):
    if len(leaves)==1:
        return leaves
    cut=rng.randrange(1,len(leaves))
    return tree(rng,leaves[:cut]),tree(rng,leaves[cut:])


def mutate(t,chars):
    return next(chars) if isinstance(t,str) else (mutate(t[0],chars),mutate(t[1],chars))


def negatives(rng,b):
    s=variables(b)
    # Try a permutation first, then change support or multiplicity if needed.
    variants=[]
    for _ in range(8):
        k=list(s)
        rng.shuffle(k)
        variants.append("".join(k))
    variants += [s[:j]+x+s[j+1:] for j in range(len(s)) for x in "xyzw" if x!=s[j]]
    tail=variants[8:]
    rng.shuffle(tail)
    variants[8:]=tail
    for v in dict.fromkeys(variants):
        if v!=s and len(set(v))>=2:
            yield mutate(b,iter(v))


def make_pair(rng,rules,d,seen,shapes):
    for _ in range(3000):
        leaves="".join(rng.choices("xyzw",k=rng.randint(6,8)))
        if len(set(leaves))<3:
            continue
        a=tree(rng,leaves)
        if shape(a) in shapes:
            continue
        path=[a]
        for step in range(d):
            candidates=list(dict.fromkeys(t for t in pilot.rewrites(path[-1],rules)
                            if t not in path and len(variables(t))<=11))
            if not candidates:
                break
            path.append(rng.choice(candidates))
        b=path[-1]
        if len(path)!=d+1 or key(a,b) in seen or shorter(a,b,rules,d):
            continue
        for c in negatives(rng,b):
            if key(a,c) in seen:
                continue
            try:
                table,witness=counterexample((rules,show(a),show(c)))
            except ValueError:
                continue
            seen.update((key(a,b),key(a,c)))
            shapes.add(shape(a))
            return [(show(a),show(b),list(map(show,path)),None,None),
                    (show(a),show(c),None,table,witness)]
    raise RuntimeError(f"Could not build {rules} distance {d}")


def blocked():
    old=[(pilot.parse(q[1]),pilot.parse(q[2])) for q in pilot.ITEMS[:24]]
    return {key(a,b) for a,b in old},{shape(a) for a,b in old}


def build():
    rng=random.Random(18472026)
    seen,shapes=blocked()
    pairs=[(r,d) for r in PLAN for d in PLAN[r]]
    rng.shuffle(pairs)
    rows=[]
    for pair,(r,d) in enumerate(pairs,13):
        for a,b,steps,table,witness in make_pair(rng,r,d,seen,shapes):
            rows.append(dict(split="extension76",pair_id=pair,rule=r,
                             laws=[pilot.RULES[x] for x in r],lhs=a,rhs=b,
                             reference="P" if steps else "D",steps=steps,table=table,
                             witness=witness,proof_distance=d if steps else None))
    rng.shuffle(rows)
    return [dict(id=i,**row) for i,row in enumerate(rows,25)]


def validate(rows):
    seen,shapes=blocked()
    if [r["id"] for r in rows]!=list(range(25,101)):
        raise ValueError("Extension IDs must be 25..100")
    distances={r:[] for r in PLAN}
    for pair in range(13,51):
        p,d=sorted([k for k in rows if k["pair_id"]==pair],key=lambda k:k["reference"],reverse=True)
        a,b,c=map(pilot.parse,[p["lhs"],p["rhs"],d["rhs"]])
        r=p["rule"]
        if (p["reference"]!="P" or d["reference"]!="D" or
            p["lhs"]!=d["lhs"] or d["rule"]!=r or shape(b)!=shape(c) or shape(a) in shapes):
            raise ValueError(f"Pair structure {pair}")
        shapes.add(shape(a))
        for row,t in [(p,b),(d,c)]:
            if key(a,t) in seen or row["laws"]!=[pilot.RULES[x] for x in r]:
                raise ValueError(f"Duplicate or bad premises {row['id']}")
            seen.add(key(a,t))
            if not pilot.check((r,row["lhs"],row["rhs"]),row["reference"],row)[0]:
                raise ValueError(f"Invalid certificate {row['id']}")
        if pilot.evaluate(a,d["witness"],d["table"])==pilot.evaluate(c,d["witness"],d["table"]):
            raise ValueError("Invalid witness")
        n=len(p["steps"])-1
        if p["proof_distance"]!=n or shorter(a,b,r,n):
            raise ValueError("Nonminimal proof")
        distances[r].append(n)
    if any(sorted(v)!=PLAN[k] for k,v in distances.items()):
        raise ValueError("Unexpected distribution")
    print("Verified Q25-100: 38 matched pairs, 38 shortest proofs, 38 finite witnesses.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build",action="store_true")
    args=parser.parse_args()
    data=build() if args.build else json.loads(FILE.read_text(encoding="utf-8"))
    validate(data)
    if args.build:
        FILE.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8",newline="\n")
        with FILE.with_suffix(".csv").open("w",encoding="utf-8",newline="") as out:
            writer=csv.DictWriter(out,fieldnames=list(data[0]),lineterminator="\n")
            writer.writeheader()
            for row in data:
                writer.writerow({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in row.items()})
