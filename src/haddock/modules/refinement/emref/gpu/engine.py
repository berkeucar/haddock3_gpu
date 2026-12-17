"""Glue between the HADDOCK3 emref module and the batched GPU EM protocol.

WRITTEN BY AN AI AGENT AND NOT YET REVIEWED BY A HUMAN. Docking-refinement
protocol, energy terms and restraint reports (AI-POLICY.md): every formula
must be checked by a scientist; see runs/emref/eval/REPORT.md ("For human
review") for what was compared with CNS and how.

``run_emref_gpu(module, models, ambig_fnames)`` energy-minimises every input
model with protocol.BatchEmref (the three Powell/ZXCGR minimisations of
emref.cns with the harmonic-restraint schedule) and writes ``emref_<idx>.pdb``
(idx = 1.., CNS numbering, each model keeping its input seed) with the REMARK
block of print_coorheader.cns, coordinates re-oriented as emref.cns does
(``coor sele=(not name H*) orient``, after the REMARKs, so the energies/BSA
refer to the pre-orient frame). It returns the PDBFile objects the CNS path
creates; scoring (HaddockModel) and io.json stay in the module, unchanged.

Scoring/parity terms (per model, on the final coordinates), from energy.py +
the rigidbody surface, identical to flexref EXCEPT:
  * electrostatics are cdie_shift (emref ``dielec = cdie``);
  * AIR uses the emref main-noe parameters (scale = ambig_scale, soft-square
    rswitch/mrswitch 0.5, asymptote 0.1, masymptote -0.1), not flexref cool3;
  * there is no CDIH term (ssdihed = none, dihedrals_on = false in the
    campaign).
Verified against emref REMARKs on the PeNi4 dev pair (vdw/elec/air/dihe/desolv/
score within parity tolerance; runs/emref/dev/probe/terms_probe.py). The
REMARK "total" uses the HADDOCK component-sum convention (vdw+elec+air+cdih);
it differs from CNS $etot by a few kcal and is not used by scoring, any gated
metric, or parity (which tests the component terms).

Only the campaign configuration is supported (two molecules, segids A/B,
ambiguous restraints, automatic semi-flexible segments, ssdihed none, cdie,
no SHA/water); anything else raises NotImplementedError before work starts.
"""
import math
import os
import time
from pathlib import Path

import numpy as np

from haddock.modules.refinement.flexref.gpu.engine import (
    air_report, bonded_rmsdev, fmt, header_lines, intra_energy, orient_heavy,
    read_template, write_pdb)

# parameters the emref GPU path implements (any value)
# fle_* (fully-flexible segments) and nfle are implemented by flexible_segments()
# + protocol.store5; nseg1/nseg2 (= -1, automatic interface flexibility) by
# store5's flexauto path. All are honoured here; the nseg>0 (manual segment)
# case is rejected in check_supported because its seg_sta_*/seg_end_* handling
# is not implemented.
_HONOURED_PREFIX = ("ambig_", "unambig_", "hbond_", "w_", "gpu", "int_", "fle_")
_HONOURED = {"ambig_fname", "previous_ambig", "randremoval", "npart", "nemsteps",
             "epsilon", "dielec", "iniseed", "ssdihed", "dihedrals_on", "dihedrals_scale",
             "nseg1", "nseg2", "nfle", "sampling_factor", "max_nmodels", "tolerance",
             "log_level", "elecflag", "contactairs", "error_dih"}


def _same(v, dv):
    def empty(x):
        return x is None or (isinstance(x, float) and math.isnan(x)) or str(x) in ("", ".")
    if empty(v) and empty(dv):
        return True
    try:
        return v == dv or str(v) == str(dv) or float(v) == float(dv)
    except (TypeError, ValueError):
        return False


def check_supported(params, defaults):
    """Raise NotImplementedError for any configuration the GPU path does not
    implement. defaults: {param: default} of emref/defaults.yaml."""
    bad = []
    for k, dv in defaults.items():
        if k in _HONOURED or k.startswith(_HONOURED_PREFIX):
            continue
        if k in params and not _same(params[k], dv):
            bad.append(f"{k}={params[k]!r} (default {dv!r})")
    for k in ("unambig_fname", "hbond_fname", "dihe_fname"):
        if not _same(params.get(k), ""):
            bad.append(f"{k} (only ambiguous restraints are implemented)")
    # ssdihed (alphabeta/alpha/...) reads secondary-structure dihedral
    # restraints, but emref.cns only *applies* them when dihedrals_on is true
    # (flags.cdih = dihedrals_on). The campaign configs set ssdihed="alphabeta"
    # with dihedrals_on=false, so the CDIH energy is identically 0 (verified: the
    # energy-only parity REMARK cdih field = 0) and the restraints never enter
    # the minimisation. Reject only the active case (dihedrals_on=true); ssdihed
    # with dihedrals_on=false is a no-op the GPU path safely ignores.
    if params.get("dielec", "cdie") != "cdie":
        bad.append(f"dielec={params.get('dielec')!r} (emref gpu is cdie only)")
    if bool(params.get("dihedrals_on", False)):
        bad.append("dihedrals_on=true (CDIH dihedral restraints not implemented)")
    for n in (1, 2):
        ns = int(params.get(f"nseg{n}", -1))
        if ns > 0:
            bad.append(f"nseg{n}={ns} (manual semi-flexible segments not "
                       "implemented; only automatic nseg=-1 or rigid nseg=0)")
    if bool(params.get("contactairs", False)):
        bad.append("contactairs=true")
    if int(params.get("sampling_factor", 1)) != 1:
        bad.append("sampling_factor != 1")
    if bad:
        raise NotImplementedError("emref gpu=true does not support: " + "; ".join(bad))


def flexible_segments(params):
    """[(start, end, segid)] from fle_sta_k / fle_end_k / fle_seg_k."""
    out = []
    k = 1
    while f"fle_sta_{k}" in params:
        s, e, g = params.get(f"fle_sta_{k}"), params.get(f"fle_end_{k}"), params.get(f"fle_seg_{k}")
        if s not in (None, "", -99999) and e not in (None, "", -99999) and g:
            out.append((int(s), int(e), str(g)))
        k += 1
    return out


def emref_terms(gt, x, seed, fast_surface=True):
    """Gate-1 / scoring terms of one emref model: bonded (full system),
    intermolecular vdw/elec (cdie_shift via gt.fft), AIR at the emref main-noe
    parameters, BSA + desolvation from the rigidbody surface. Returns a dict
    with bonds, angles, improper, dihe, vdw, elec, air, bsa, desolv, score."""
    import torch

    p = gt.p
    X = torch.as_tensor(x[None], device=gt.dev, dtype=gt.dt)
    b = gt.fft.bonded(X)
    pairs = gt.fft.pair_list(X[0])
    i, j, _ = pairs
    inter = torch.as_tensor(gt.seg[i.cpu().numpy()] != gt.seg[j.cpu().numpy()],
                            device=gt.dev).to(gt.dt)
    vdw, elec = gt.fft.nonbonded(X, pairs, inter, inter)
    act = torch.as_tensor(gt.active(seed)[None], device=gt.dev)
    air = gt.air.energy(X, act, float(p["ambig_scale"]), rsw=0.5, asym=0.1,
                        mrsw=0.5, masym=-0.1, ceiling=1000.0)
    if fast_surface:
        from haddock.modules.refinement.flexref.gpu.surface import bsa_desolv
        bsa, desolv = bsa_desolv(gt.surf, X[0], gt.chains)
    else:
        bsa, desolv = gt.surf.bsa_desolv(X[0], gt.chains)
    g = dict(bonds=b["bond"], angles=b["angle"], improper=b["impr"], dihe=b["dihe"],
             vdw=vdw, elec=elec, air=air, bsa=bsa, desolv=desolv)
    g = {k: float(v.reshape(-1)[0]) for k, v in g.items()}
    g["score"] = sum(gt.w[k] * g[k] for k in gt.w)
    return g


def run_emref_gpu(module, models, ambig_fnames):
    import torch
    import yaml

    from haddock.libs.libcns import prepare_expected_pdb
    from haddock.modules.refinement.emref.gpu.protocol import BatchEmref
    from haddock.modules.refinement.flexref.gpu import parity as PAR
    from haddock.modules.sampling.rigidbody.gpu import cnsio
    from haddock.modules.sampling.rigidbody.gpu.engine import _plain

    params = module.params
    log = module.log
    defaults = {k: v.get("default") for k, v in yaml.safe_load(
        open(Path(__file__).resolve().parents[1] / "defaults.yaml")).items()
        if isinstance(v, dict) and "default" in v}
    check_supported(params, defaults)
    if ambig_fnames and len(set(map(str, ambig_fnames))) > 1:
        raise NotImplementedError("emref gpu=true needs a single ambig_fname")
    tbl = ambig_fnames[0] if ambig_fnames else params["ambig_fname"]
    dev = params.get("gpu_device", "cuda")
    bmax = int(params.get("gpu_batch", 200))
    if torch.device(dev).type == "cuda" and torch.cuda.is_available():
        di = torch.device(dev).index
        di = torch.cuda.current_device() if di is None else di
        total = torch.cuda.get_device_properties(di).total_memory
        cap = float(params.get("gpu_mem_gib", 20.5)) * 2 ** 30
        torch.cuda.set_per_process_memory_fraction(min(1.0, cap / total), di)
    pdt = torch.float32 if params.get("gpu_pair_precision", "float32") == "float32" \
        else torch.float64
    tmp = Path("gpu_inputs")      # cwd = the step folder
    tmp.mkdir(exist_ok=True)
    topo = models[0].topology
    topo = topo if isinstance(topo, (list, tuple)) else [topo]
    psfs = [_plain(t.rel_path if getattr(t, "rel_path", None) else
                   Path(t.path, t.file_name), tmp) for t in topo]
    for m in models:
        tm = m.topology if isinstance(m.topology, (list, tuple)) else [m.topology]
        if [Path(t.file_name).name for t in tm] != [Path(t.file_name).name for t in topo]:
            raise NotImplementedError("all input models must share one topology")
    t0 = time.time()
    # GPUTerms honours params["dielec"] (cdie -> cdie_shift electrostatics)
    gt = PAR.GPUTerms(psfs, _plain(tbl, tmp), params, device=dev, fp64=True,
                      toppar=getattr(module, "toppar_path", None))
    if gt.fft.nb.elec_mode != "cdie_shift":
        raise NotImplementedError("emref gpu expects dielec=cdie (cdie_shift)")
    fle = flexible_segments(params)
    log(f"[gpu] emref: {len(models)} models, {len(gt.seg)} atoms, {gt.air.K} restraints, "
        f"flexible segments {fle}; setup {time.time() - t0:.1f}s")
    w = gt.w
    atoms = gt.ff.top.atoms
    heavy = np.array([not str(n).strip().upper().startswith("H") for n in atoms.name])
    paths = [_plain(m.rel_path if getattr(m, "rel_path", None) else
                    Path(m.path, m.file_name), tmp) for m in models]
    tmpl = read_template(paths[0], atoms)
    out_models = []
    npart = int(params.get("npart", 2))
    for b0 in range(0, len(models), bmax):
        chunk = models[b0:b0 + bmax]
        idxs = list(range(b0 + 1, b0 + 1 + len(chunk)))
        X0 = np.stack([cnsio.read_pdb_coords(p, atoms) for p in paths[b0:b0 + bmax]])
        if not np.isfinite(X0).all():
            raise RuntimeError("an input model lacks coordinates for some topology atom")
        seeds = [int(m.seed) for m in chunk]
        t1 = time.time()
        bf = BatchEmref(gt, params, X0, seeds, fle, device=dev, dtype=torch.float64,
                        pair_dtype=pdt, log=log)
        Xf = bf.run()
        log(f"[gpu] models {idxs[0]}-{idxs[-1]}: EM {time.time() - t1:.0f}s")
        rep = _finish_batch(bf, gt, Xf, seeds, params)
        Xn = Xf.detach().cpu().numpy()
        for k, (m, idx, r) in enumerate(zip(chunk, idxs, rep)):
            name = f"{module.name}_{idx}.pdb"
            rel = getattr(m, "rel_path", None)
            inp = (os.path.join("..", Path(str(rel)).parent.name, Path(m.file_name).name)
                   if rel else m.file_name)
            hdr, _ = header_lines(name, [inp], w, r["g"], r["rms4"], r["air"], npart,
                                  (0.0, 0.0, 0), r["eint"], r["total"])
            pdb = prepare_expected_pdb(m, idx, ".", module.name)
            pdb.restr_fname = tbl
            try:
                pdb.ori_name = m.file_name
            except AttributeError:
                pdb.ori_name = None
            out_models.append(pdb)
            Xo = orient_heavy(Xn[k], heavy)
            if not np.isfinite(Xo).all() or np.abs(Xo).max() > 9999.0:
                log(f"[gpu] {name}: coordinates non-finite or out of PDB range, not written")
                continue
            write_pdb(name, hdr, Xo, tmpl)
        del bf
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out_models


def _finish_batch(bf, gt, Xfin, seeds, params):
    """REMARK quantities for a finished emref batch (one dict per model)."""
    import torch

    pot = bf.pot
    B = Xfin.shape[0]
    X = Xfin.detach().to(torch.float64)
    Xn = X.cpu().numpy()
    terms = [emref_terms(gt, Xn[b], int(seeds[b]), fast_surface=True) for b in range(B)]
    rms4 = bonded_rmsdev(gt.fft, X.to(gt.dev))
    act = np.stack([gt.active(int(s)) for s in seeds])
    airrep = air_report(gt.air, X.to(gt.dev), act)
    # cosmetic internal energies: complex (kinter 0, intra only) and the free
    # molecules after a short intra-only minimisation (calc_free-ene.cns);
    # not used by scoring or any gate.
    ecplx = intra_energy(pot, X)
    keep = bf.X
    bf.X = X.clone()
    bf.em_stage(None, 100, sc=_free_scales(params))
    efree = intra_energy(pot, bf.X)
    bf.X = keep
    out = []
    for b in range(B):
        g = terms[b]
        out.append(dict(g=g, rms4=rms4[b], air=airrep[b],
                        eint=(float(efree[b]), float(ecplx[b])),
                        total=g["vdw"] + g["elec"] + g["air"]))
    return out


def _free_scales(params):
    from haddock.modules.refinement.flexref.gpu import em as EM
    return EM.EMScales(kinter=0.0, air_scale=0.0, air_ceiling=1000.0, cdih_scale=0.0)
