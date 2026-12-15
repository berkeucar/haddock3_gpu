"""Dev-pair diagnostic (not a gate): per-term distributions of a GPU rigidbody
run vs the original CPU run, all 10,000 models each, from io.json.
Written by an AI agent; not yet reviewed by a human.
    python compare_terms.py CPU_io.json GPU_io.json"""
import json, sys
import pandas as pd
from scipy.stats import ks_2samp


def load(p):
    d = json.load(open(p))
    rows = []
    for o in d["output"]:
        if isinstance(o, dict) and "file_name" in o:
            r = dict(o["unw_energies"]); r["score"] = o["score"]
            r["model"] = int(o["file_name"].split("_")[1].split(".")[0]); rows.append(r)
    return pd.DataFrame(rows)


cpu, gpu = load(sys.argv[1]), load(sys.argv[2])
cols = ["score", "vdw", "elec", "air", "desolv", "bsa"]
sets = {"cpu A": cpu[cpu.model <= 5000], "cpu B": cpu[cpu.model > 5000],
        "gpu A": gpu[gpu.model <= 5000], "gpu B": gpu[gpu.model > 5000]}
print("median / q05 per term")
print(pd.DataFrame({k: {f"{c} med": v[c].median() for c in cols} | {f"{c} q05": v[c].quantile(.05) for c in cols}
                    for k, v in sets.items()}).round(3).to_string())
print("KS p-values: cpu vs gpu (all 10,000)  |  cpu A vs cpu B  |  gpu A vs gpu B")
for c in cols:
    print(f"  {c:7s} {ks_2samp(cpu[c], gpu[c]).pvalue:9.2g}   {ks_2samp(sets['cpu A'][c], sets['cpu B'][c]).pvalue:9.2g}"
          f"   {ks_2samp(sets['gpu A'][c], sets['gpu B'][c]).pvalue:9.2g}")
