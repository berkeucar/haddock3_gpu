"""Glue between the HADDOCK3 flexref module and the batched GPU protocol.

WRITTEN BY AN AI AGENT AND NOT YET REVIEWED BY A HUMAN. Docking-refinement
protocol, energy terms and restraint reports (AI-POLICY.md): every formula
below must be checked by a scientist; see runs/flexref/eval/REPORT.md
("For human review") for what was compared with CNS and how.

``run_flexref_gpu(module, models, sampling_factor, ambig_fnames)`` refines
every input model with batch_md.BatchFlexref (the flexref.cns protocol:
initial EM, hightemp/cool1/cool2/cool3 torsion-angle dynamics, final EM) and
writes ``flexref_<idx>.pdb`` (idx = 1.., CNS numbering, each model keeping
its input seed) with the REMARK block of print_coorheader.cns, coordinates
re-oriented as flexref.cns does (``coor sele=(not name H*) orient``, after
the REMARKs, so energies/BSA refer to the pre-orient frame). It returns the
PDBFile objects the CNS path creates; scoring (HaddockModel) and io.json stay
in the module, unchanged.

REMARK values (all computed on the GPU path, per model, on the final
coordinates):
  energies   total = vdw + elec + air + cdih(final scale) (CNS: $ener - $noe
             + $eair with cdih active; its 'cdih' column stays 0, as in CNS);
             bonds/angles/improper/dihe of the whole system; vdw/elec
             intermolecular; air = working-set AIR at cool3-end parameters
  rms-dev    bonds (A), angles, impropers, dihe (deg): rms over all terms of
             (r - b0), (theta - theta0), and for torsions wrap(phi - delta)
             (harmonic) or wrap(n phi + delta - pi) / n (periodic: distance
             to the nearest minimum); air = rms of working-set violations;
             cdih = rms of max(|wrap(phi - phi0)| - err, 0) (deg)
  violations AIR working set > 0.3 A; cdih > 5 deg
  AIRs cross-validation: npart, test-set violations > 0.3, test-set rms
  Internal energy complex = bonded + intra-molecular vdw + elec (kinter 0);
  Internal energy free molecules = the same after 100 powell (ZXCGR) steps
  with intra-molecular interactions only, flex_segment_back fix selection,
  no restraints (calc_free-ene.cns); Binding energy = desolv + Eint(complex)
  - Eint(free) + elec + vdw (print_coorheader.cns)
  desolvation, buried surface area: rigidbody GPU surface code (Gate 1).

Velocities are drawn from the torch generator of each batch (not CNS's RNG):
trajectories cannot match CNS model by model; the AIR random-removal partition
does (CNS RNG seeded with the model's seed).

Only the configuration used by the campaign is supported (two molecules,
segids A/B, ambiguous restraints, optional fully flexible segments, ssdihed
none|alphabeta, automatic semi-flexible segments, rdie). Any other parameter
that differs from its default raises NotImplementedError before work starts.
"""
import math
import os
import time
from pathlib import Path

import numpy as np

# parameters the GPU path implements (any value), see schedule.py/batch_md.py
_HONOURED_PREFIX = ("ambig_", "unambig_", "hbond_", "rswi_", "mrswi_", "asy_", "masy_",
                    "dihedrals_", "mdsteps_", "temp_", "sinter_", "fle_", "w_", "gpu")
_HONOURED = {"ambig_fname", "previous_ambig", "randremoval", "npart", "ssdihed", "error_dih",
             "epsilon", "nemsteps", "timestep", "tadfactor", "iniseed", "nfle",
             "sampling_factor", "max_nmodels", "tolerance", "log_level", "dihedrals_on"}


def _same(v, dv):
    """Parameter value equal to its default (NaN == NaN, empty == empty)."""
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
    implement. defaults: {param: default} of flexref/defaults.yaml."""
    bad = []
    for k, dv in defaults.items():
        if k in _HONOURED or k.startswith(_HONOURED_PREFIX):
            continue
        if k in params and not _same(params[k], dv):
            bad.append(f"{k}={params[k]!r} (default {dv!r})")
    for k in ("unambig_fname", "hbond_fname", "dihe_fname"):
        if not _same(params.get(k), ""):
            bad.append(f"{k} (only ambiguous restraints + ssdihed are implemented)")
    if str(params.get("ssdihed", "none")) not in ("none", "alphabeta", "", "None"):
        bad.append(f"ssdihed={params['ssdihed']!r} (none|alphabeta only)")
    if int(params.get("sampling_factor", 1)) != 1:
        bad.append("sampling_factor != 1")
    if params.get("dielec", "rdie") != "rdie":
        bad.append("dielec != rdie")
    if bad:
        raise NotImplementedError("flexref gpu=true does not support: " + "; ".join(bad))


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


def fmt(v):
    """CNS-like free-format number for REMARK lines (6 significant digits)."""
    from haddock.modules.sampling.rigidbody.gpu.engine import fmt as _f
    return _f(float(v))


# ---------------------------------------------------------------------------
# per-model reports
# ---------------------------------------------------------------------------
def _torsion_dev(phi, n, d):
    """Deviation (rad) used by CNS rms-dev: harmonic wrap(phi - d); periodic
    distance to the nearest minimum of k (1 + cos(n phi + d))."""
    import torch

    from .energy import wrap
    nf = n.to(phi.dtype)
    per = n > 0
    return torch.where(per, wrap(nf * phi + d - math.pi) / nf.clamp(min=1.0), wrap(phi - d))


def bonded_rmsdev(fft, X):
    """(B, 4) numpy: rms deviations of bonds (A), angles, impropers, dihedrals (deg)."""
    import torch

    from .energy import dihedral_angle
    D = 180.0 / math.pi
    q = fft.bonds
    r = (X[:, q[:, 0]] - X[:, q[:, 1]]).norm(dim=-1)
    rb = ((r - fft.bb) ** 2).mean(-1).sqrt()
    q = fft.angles
    u = X[:, q[:, 0]] - X[:, q[:, 1]]
    v = X[:, q[:, 2]] - X[:, q[:, 1]]
    c = ((u * v).sum(-1) / (u.norm(dim=-1) * v.norm(dim=-1))).clamp(-1.0, 1.0)
    ra = ((torch.acos(c) - fft.at) ** 2).mean(-1).sqrt() * D
    out = [rb, ra]
    for q, n, d in ((fft.imprs, fft.inn, fft.idd), (fft.diheds, fft.dn, fft.dd)):
        phi = dihedral_angle(X[:, q[:, 0]], X[:, q[:, 1]], X[:, q[:, 2]], X[:, q[:, 3]])
        out.append((_torsion_dev(phi, n, d) ** 2).mean(-1).sqrt() * D)
    return torch.stack(out, -1).cpu().numpy()


def cdih_report(cdih, X, scale):
    """Per model: (energy at `scale`, rms violation (deg), n violations > 5 deg)."""
    import torch

    from .energy import dihedral_angle, wrap
    B = X.shape[0]
    E = cdih.energy(X, scale).cpu().numpy()
    if len(cdih.q) == 0:
        return E, np.zeros(B), np.zeros(B, int)
    q, b = cdih.q, cdih.mb
    phi = dihedral_angle(X[b, q[:, 0]], X[b, q[:, 1]], X[b, q[:, 2]], X[b, q[:, 3]])
    v = torch.clamp(wrap(phi - cdih.phi0).abs() - cdih.err, min=0.0) * (180.0 / math.pi)
    z = torch.zeros(B, dtype=v.dtype, device=v.device)
    s2 = z.index_add(0, b, v * v)
    cnt = z.index_add(0, b, torch.ones_like(v))
    nv = z.index_add(0, b, (v > 5.0).to(v.dtype))
    rms = (s2 / cnt.clamp(min=1.0)).sqrt()
    return E, rms.cpu().numpy(), nv.cpu().numpy().astype(int)


def air_report(air, X, active, chunk=16):
    """CNS ``print threshold=0.3 noe`` for working and test sets:
    (rms, nviol, test_rms, test_nviol) per model."""
    R = np.concatenate([air.distances(X[a:a + chunk]).cpu().numpy()
                        for a in range(0, X.shape[0], chunk)])
    up, lo = air.up.cpu().numpy(), air.lo.cpu().numpy()
    viol = np.where(R > up, R - up, np.where(R < lo, lo - R, 0.0))
    out = []
    for v, a in zip(viol, np.asarray(active, bool)):
        w, te = v[a], v[~a]
        out.append((float(np.sqrt((w ** 2).mean())) if w.size else 0.0, int((w > 0.3).sum()),
                    float(np.sqrt((te ** 2).mean())) if te.size else 0.0, int((te > 0.3).sum())))
    return out


def intra_energy(pot, X, chunk=25):
    """bonded + intra-molecular vdw + elec (kinter 0) per model, all pairs."""
    import torch

    out = []
    for a in range(0, X.shape[0], chunk):
        Xc = X[a:a + chunk]
        free = torch.ones(Xc.shape[0], Xc.shape[1], dtype=torch.bool, device=Xc.device)
        pr = pot.build_pairs(Xc, "em", free=free)
        Enb, _ = pot.nonbonded(Xc, pr, 0.0, forces=False)
        Eb, _ = pot.bonded_forces(Xc)
        out.append((Enb + Eb).cpu().numpy())
        del pr
    return np.concatenate(out)


def orient_heavy(X, heavy):
    """flexref.cns ``coor sele=(not name H* ...) orient``: centre the selected
    atoms on the origin and rotate everything onto their principal axes
    (unweighted), the transformation of rigidbody's orient_frame."""
    from haddock.modules.sampling.rigidbody.gpu.protocol_ref import orient_frame

    c, v = orient_frame(X[heavy])
    return (X - c) @ v


def header_lines(name, inputs, w, g, rms4, airrep, npart, cd, eint, total):
    """print_coorheader.cns REMARK block (flexref)."""
    rms, nv, trms, tnv = airrep
    cdE, cdrms, cdnv = cd
    efree, ecplx = eint
    bsa = g["bsa"] if g["bsa"] >= 0 else -999999.0
    score = (w["vdw"] * g["vdw"] + w["elec"] * g["elec"] + w["air"] * g["air"]
             + w["bsa"] * bsa + w["desolv"] * g["desolv"])
    binding = g["desolv"] + ecplx - efree + g["elec"] + g["vdw"]
    sep = "REMARK ==============================================================="
    L = [f'REMARK FILENAME="{name}"', sep, f"REMARK HADDOCK stats for {name}", sep,
         f"REMARK HADDOCK score: {fmt(score)}", sep]
    for k, p in enumerate(inputs, start=1):
        L.append(f"REMARK initial structure {k} - {p}")
    L += [sep,
          "REMARK            total,bonds,angles,improper,dihe,vdw,elec,air,cdih,coup,rdcs,vean,dani,xpcs,rg",
          "REMARK energies: " + ", ".join(fmt(v) for v in (
              total, g["bonds"], g["angles"], g["improper"], g["dihe"], g["vdw"], g["elec"],
              g["air"], 0, 0, 0, 0, 0, 0, 0)),
          sep,
          "REMARK            bonds,angles,impropers,dihe,air,cdih,coup,rdcs,vean,dani,xpcs",
          "REMARK rms-dev.: " + ",".join(fmt(v) for v in (*rms4, rms, cdrms, 0)) + ", 0, 0, 0, 0",
          sep,
          "REMARK               air,cdih,coup,rdcs,vean,dani,xpcs",
          "REMARK               >0.3,>5,>1,>0,>5,>0.2,>0.2",
          f"REMARK violations.: {nv}, {cdnv}, 0, 0, 0, 0, 0", sep,
          "REMARK                        CVpartition#,violations,rms",
          f"REMARK AIRs cross-validation: {npart}, {tnv}, {fmt(trms)}", sep,
          "REMARK NCS energy: 0", sep, "REMARK Symmetry energy: 0", sep,
          "REMARK Membrane restraining energy: 0", sep,
          "REMARK Local cross-correlation:  0.0000", sep,
          f"REMARK Desolvation energy: {fmt(g['desolv'])}",
          f"REMARK Internal energy free molecules: {fmt(efree)}",
          f"REMARK Internal energy complex: {fmt(ecplx)}",
          f"REMARK Binding energy: {fmt(binding)}", sep,
          f"REMARK buried surface area: {fmt(bsa)}", sep,
          "REMARK water - chain_1: 0 0 0", "REMARK water - chain_2: 0 0 0", sep,
          "REMARK water - water: 0 0 0", sep,
          time.strftime("REMARK DATE:%d-%b-%Y  %H:%M:%S       created by user: unknown"),
          "REMARK VERSION:1.3U (HADDOCK3 flexref gpu=true; AI-written, unreviewed)"]
    return L, score


def read_template(pdb, top):
    """Per-atom (line[11:30], line[54:]) of a CNS-written input PDB, in
    topology order (matched on segid, resid, name)."""
    import gzip
    key_index = {top.key(i): i for i in range(len(top))}
    tmpl = [None] * len(top)
    op = gzip.open if str(pdb).endswith(".gz") else open
    with op(pdb, "rt") as fh:
        for line in fh:
            if line.startswith(("ATOM", "HETATM")):
                k = (line[72:76].strip() or line[21].strip(), line[22:27].strip(),
                     line[12:16].strip())
                if k in key_index:
                    tmpl[key_index[k]] = (line[11:30], line[54:].rstrip("\n"))
    if any(t is None for t in tmpl):
        raise RuntimeError(f"could not match every topology atom to a line of {pdb}")
    return tmpl


def write_pdb(path, header, X, tmpl):
    lines = list(header)
    for n, (t, (x, y, z)) in enumerate(zip(tmpl, X), start=1):
        lines.append(f"ATOM  {n:5d}{t[0]}{x:8.3f}{y:8.3f}{z:8.3f}{t[1]}")
    lines.append("END")
    Path(path).write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# post-processing of one finished batch
# ---------------------------------------------------------------------------
def finish_batch(bf, gt, Xfin, seeds, params, log=print):
    """All REMARK quantities for a finished batch. Returns a list of dicts."""
    import torch

    from . import batch_md as BM
    from . import em as EM

    pot = bf.pot
    B = Xfin.shape[0]
    X = Xfin.detach().to(torch.float64)
    fin = BM.final_em_scales(bf.sched)
    # Gate-1 terms (vdw/elec intermolecular, bonded, air at cool3-end, bsa, desolv)
    Xn = X.cpu().numpy()
    terms = [gt.terms(Xn[b], int(seeds[b]), fast_surface=True) for b in range(B)]
    rms4 = bonded_rmsdev(gt.fft, X.to(gt.dev))
    cdE, cdrms, cdnv = cdih_report(pot.cdih, X, fin.cdih_scale)
    act = np.stack([gt.active(int(s)) for s in seeds])
    airrep = air_report(gt.air, X.to(gt.dev), act)
    # internal energies: complex, then the free molecules after 100 EM steps
    ecplx = intra_energy(pot, X)
    keep = bf.X
    bf.X = X.clone()
    bf.em(EM.EMScales(kinter=0.0, air_scale=0.0, cdih_scale=0.0), 100)
    efree = intra_energy(pot, bf.X)
    bf.X = keep
    out = []
    for b in range(B):
        g = terms[b]
        out.append(dict(g=g, rms4=rms4[b], cd=(cdE[b], cdrms[b], int(cdnv[b])), air=airrep[b],
                        eint=(float(efree[b]), float(ecplx[b])),
                        total=g["vdw"] + g["elec"] + g["air"] + float(cdE[b])))
    return out


def run_flexref_gpu(module, models, sampling_factor, ambig_fnames):
    import torch
    import yaml

    from haddock.libs.libcns import prepare_expected_pdb
    from haddock.modules.sampling.rigidbody.gpu import cnsio
    from haddock.modules.sampling.rigidbody.gpu.engine import _plain

    from . import batch_md as BM
    from . import parity as PAR

    params = module.params
    log = module.log
    defaults = {k: v.get("default") for k, v in yaml.safe_load(
        open(Path(__file__).resolve().parents[1] / "defaults.yaml")).items()
        if isinstance(v, dict) and "default" in v}
    check_supported(params, defaults)
    if ambig_fnames and len(set(map(str, ambig_fnames))) > 1:
        raise NotImplementedError("flexref gpu=true needs a single ambig_fname")
    tbl = ambig_fnames[0] if ambig_fnames else params["ambig_fname"]
    dev = params.get("gpu_device", "cuda")
    bmax = int(params.get("gpu_batch", 200))
    if torch.device(dev).type == "cuda" and torch.cuda.is_available():
        # cap the caching allocator (Gate 2: peak <= 23,000 MiB as seen by
        # nvidia-smi, which also counts the CUDA context/library workspaces)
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
    gt = PAR.GPUTerms(psfs, _plain(tbl, tmp), params, device=dev, fp64=True,
                      toppar=getattr(module, "toppar_path", None))
    fle = flexible_segments(params)
    log(f"[gpu] flexref: {len(models)} models, {len(gt.seg)} atoms, {gt.air.K} restraints, flexible segments {fle}; setup {time.time() - t0:.1f}s")
    w = {k: float(params[f"w_{k}"]) for k in ("vdw", "elec", "air", "bsa", "desolv")}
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
        bf = BM.BatchFlexref(gt.ff, gt, params, X0, seeds, fle, device=dev, pair_dtype=pdt,
                             seed_rng=seeds[0] * 7919 + len(chunk), log=log)
        Xf, info = bf.run()
        t2 = time.time()
        log(f"[gpu] models {idxs[0]}-{idxs[-1]}: protocol {t2 - t1:.0f}s; stats {info['stats']}")
        log(f"[gpu] models {idxs[0]}-{idxs[-1]}: timing {BM.timing_summary(info['timing'])}")
        rep = finish_batch(bf, gt, Xf, seeds, params, log=log)
        Xn = Xf.detach().cpu().numpy()
        for k, (m, idx, r) in enumerate(zip(chunk, idxs, rep)):
            name = f"{module.name}_{idx}.pdb"
            rel = getattr(m, "rel_path", None)
            inp = (os.path.join("..", Path(str(rel)).parent.name, Path(m.file_name).name)
                   if rel else m.file_name)
            hdr, _ = header_lines(name, [inp], w, r["g"], r["rms4"], r["air"], npart, r["cd"],
                                  r["eint"], r["total"])
            # the expected PDBFile exists whether or not the model is written
            # (as in the CNS path; export_io_models applies the tolerance)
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
        log(f"[gpu] models {idxs[0]}-{idxs[-1]}: reports + writing {time.time() - t2:.0f}s")
        del bf
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out_models
