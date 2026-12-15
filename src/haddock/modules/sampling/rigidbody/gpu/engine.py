"""Glue between the HADDOCK3 rigidbody module and the batched GPU protocol.

WRITTEN BY AN AI AGENT AND NOT YET REVIEWED BY A HUMAN.

``run_rigidbody_gpu(module, models_to_dock, sampling_factor, ambig_fnames)``
writes ``rigidbody_<idx>.pdb`` for idx = 1..sampling (seed iniseed + idx,
CNS numbering) with the REMARK header of ``print_coorheader.cns`` and the
coordinates re-oriented as ``coor sele=(segid A) orient`` does, and returns the
PDBFile objects the CNS path would have created. Scoring (HaddockModel) and
io.json are left to the module, unchanged.

Terms that are constant for rigid molecules (bonds, angles, impropers,
dihedrals and their rms deviations, internal energies) are taken from one CNS
run of the unmodified rigidbody recipe for model 1 (in ``gpu_cns_ref/``),
so they come from CNS itself. All per-model terms (vdw, elec, air, AIR
violations, bsa, desolvation, score) come from the GPU.

Only the configuration used by the campaign is supported (two molecules,
ambiguous restraints with random removal, ntrials 1, rotate180, separate,
randrot, rigidtrans, no symmetry/cm/surface/random AIRs, no fixed origin,
no shape, no waters, all-atom, rdie). Anything else raises
NotImplementedError before any work is done.
"""
import gzip
import math
import os
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SUPPORTED = dict(ntrials=1, rotate180=True, separate=True, randrot=True, rigidtrans=True,
                 crossdock=None, randremoval=None, sym_on=False, cmrest=False, surfrest=False,
                 ranair=False, keepwater=False, elecflag=True, dielec="rdie",
                 mol_fix_origin_1=False, mol_fix_origin_2=False, mol_shape_1=False,
                 mol_shape_2=False, unambig_fname="", hbond_fname="")
REMARK_CONST = ("bonds", "angles", "improper", "dihe")


def check_supported(params, ncomb_mols):
    bad = []
    for k, v in SUPPORTED.items():
        if v is None or k not in params:
            continue
        pv = params[k]
        if isinstance(v, str):
            if (pv or "") != v:
                bad.append(f"{k}={pv!r}")
        elif bool(pv) != v:
            bad.append(f"{k}={pv!r}")
    if ncomb_mols != 2:
        bad.append(f"{ncomb_mols} molecules (need 2)")
    if bad:
        raise NotImplementedError("rigidbody gpu=true does not support: " + ", ".join(bad))


def _plain(path, tmpdir):
    """Path of an uncompressed copy of ``path`` (or path.gz)."""
    p = Path(path)
    if p.exists() and p.suffix != ".gz":
        return p
    gz = p if p.suffix == ".gz" else Path(str(p) + ".gz")
    out = Path(tmpdir, gz.name[:-3])
    if not out.exists():
        with gzip.open(gz, "rb") as i, open(out, "wb") as o:
            shutil.copyfileobj(i, o)
    return out


def fmt(v):
    """CNS-like free-format number for REMARK lines (6 significant digits)."""
    if v == 0:
        return "0"
    a = abs(v)
    if 1e-3 <= a < 1e6:
        return f"{v:.6g}"
    return f"{v:.6E}"


_TMPL = None


def _init_writer(tmpl):
    global _TMPL
    _TMPL = tmpl


def _write_one(job):
    """Worker: write one PDB, then score it from its REMARKs with HaddockModel
    exactly as the module's CNS path does. job = (path, header, coords, weights).
    Returns (path, score, energies)."""
    from haddock.gear.haddockmodel import HaddockModel

    path, header, X, weights = job
    lines = list(header)
    for n, (t, (x, y, z)) in enumerate(zip(_TMPL, X), start=1):
        lines.append(f"ATOM  {n:5d}{t[0]}{x:8.3f}{y:8.3f}{z:8.3f}{t[1]}")
    lines.append("END")
    Path(path).write_text("\n".join(lines) + "\n")
    hm = HaddockModel(path)
    return path, hm.calc_haddock_score(**weights), hm.energies


class CNSConstants:
    """REMARK terms that do not depend on the rigid-body pose, from one CNS run."""

    def __init__(self, module, combination, ambig_fname, workdir):
        """Runs in the module's step folder (the CNS inputs use paths relative
        to it), then moves the files into ``workdir``."""
        from haddock.libs.libcns import prepare_cns_input
        from haddock.libs.libsubprocess import CNSJob

        workdir.mkdir(exist_ok=True)
        inp = prepare_cns_input(1, combination, module.path, module.recipe_str, module.params,
                                "gpuconst", ambig_fname=ambig_fname,
                                default_params_path=module.toppar_path, native_segid=True,
                                debug=True, seed=module.params["iniseed"] + 1)
        job = CNSJob(Path(inp), Path("gpuconst_1.out"), Path("gpuconst_1.cnserr"),
                     envvars=module.envvars)
        job.run(compress_out=False)
        for f in Path(".").glob("gpuconst_1.*"):
            shutil.move(str(f), str(Path(workdir, f.name)))
        pdb = Path(workdir, "gpuconst_1.pdb")
        if not pdb.exists():
            raise RuntimeError(f"CNS reference run for the constant terms failed, see {workdir}")
        self.energies = {}
        self.rms = {}
        for line in pdb.read_text().splitlines():
            if line.startswith("REMARK energies:"):
                v = [float(x) for x in line.split(":", 1)[1].split(",")]
                self.energies = dict(zip(("total", "bonds", "angles", "improper", "dihe"), v[:5]))
            elif line.startswith("REMARK rms-dev.:"):
                v = [float(x) for x in line.split(":", 1)[1].split(",")]
                self.rms = dict(zip(("bonds", "angles", "impropers", "dihe"), v[:4]))
            elif line.startswith("REMARK Internal energy free molecules:"):
                self.eintfree = float(line.split(":")[1])
            elif line.startswith("REMARK Internal energy complex:"):
                self.eintcplx = float(line.split(":")[1])


def header_lines(name, inputs, w, e, airrep, npart, c, bsa, desolv):
    """print_coorheader.cns REMARK block. e: dict vdw, elec, air."""
    rms, nv, trms, tnv = airrep
    bsa_out = bsa if bsa >= 0 else -999999.0
    score = (w["vdw"] * e["vdw"] + w["elec"] * e["elec"] + w["air"] * e["air"]
             + w["bsa"] * bsa_out + w["desolv"] * desolv)
    total = e["vdw"] + e["elec"] + e["air"]
    binding = desolv + c.eintcplx - c.eintfree + e["elec"] + e["vdw"]
    sep = "REMARK ==============================================================="
    L = [f'REMARK FILENAME="{name}"', sep, f"REMARK HADDOCK stats for {name}", sep,
         f"REMARK HADDOCK score: {fmt(score)}", sep]
    for k, p in enumerate(inputs, start=1):
        L.append(f"REMARK initial structure {k} - {p}")
    L += [sep,
          "REMARK            total,bonds,angles,improper,dihe,vdw,elec,air,cdih,coup,rdcs,vean,dani,xpcs,rg",
          "REMARK energies: " + ", ".join(fmt(v) for v in (
              total, c.energies["bonds"], c.energies["angles"], c.energies["improper"],
              c.energies["dihe"], e["vdw"], e["elec"], e["air"], 0, 0, 0, 0, 0, 0, 0)),
          sep,
          "REMARK            bonds,angles,impropers,dihe,air,cdih,coup,rdcs,vean,dani,xpcs",
          "REMARK rms-dev.: " + ",".join(fmt(v) for v in (
              c.rms["bonds"], c.rms["angles"], c.rms["impropers"], c.rms["dihe"], rms, 0, 0))
          + ", 0, 0, 0, 0",
          sep,
          "REMARK               air,cdih,coup,rdcs,vean,dani,xpcs",
          "REMARK               >0.3,>5,>1,>0,>5,>0.2,>0.2",
          f"REMARK violations.: {nv}, 0, 0, 0, 0, 0, 0", sep,
          "REMARK                        CVpartition#,violations,rms",
          f"REMARK AIRs cross-validation: {npart}, {tnv}, {fmt(trms)}", sep,
          "REMARK NCS energy: 0", sep, "REMARK Symmetry energy: 0", sep,
          "REMARK Membrane restraining energy: 0", sep,
          "REMARK Local cross-correlation:  0.0000", sep,
          f"REMARK Desolvation energy: {fmt(desolv)}",
          f"REMARK Internal energy free molecules: {fmt(c.eintfree)}",
          f"REMARK Internal energy complex: {fmt(c.eintcplx)}",
          f"REMARK Binding energy: {fmt(binding)}", sep,
          f"REMARK buried surface area: {fmt(bsa_out)}", sep,
          "REMARK water - chain_1: 0 0 0", "REMARK water - chain_2: 0 0 0", sep,
          "REMARK water - water: 0 0 0", sep,
          time.strftime("REMARK DATE:%d-%b-%Y  %H:%M:%S       created by user: unknown"),
          "REMARK VERSION:1.3U (HADDOCK3 rigidbody gpu=true; AI-written, unreviewed)"]
    return L


def orient_segA(X, Na):
    """CNS ``coor sele=(segid A) orient``: centre segid A on the origin and
    rotate everything onto segid A's principal axes (unweighted)."""
    from .protocol_ref import orient_frame

    c, v = orient_frame(X[:Na])
    return (X - c) @ v


def load_inputs(combination, tbl, toppar, tmpdir):
    """Topology, coordinates, LJ tables, restraints, radii and ASP."""
    from . import cnsio
    from . import solvation_ref as sr

    # rel_path is relative to the step folder (the working directory of the
    # module), exactly as in the CNS inputs
    psfs = [_plain(m.topology.rel_path, tmpdir) for m in combination]
    pdbs = [_plain(m.rel_path, tmpdir) for m in combination]
    top = cnsio.read_mtf(psfs[0])
    for p in psfs[1:]:
        top.extend(cnsio.read_mtf(p))
    nb, fix = cnsio.read_oplsx(Path(toppar, "protein-allhdg5-4.param"))
    ut, A, B = cnsio.lj_tables(top.type, nb, fix)
    ti = np.array([ut.index(t.upper()) for t in top.type])
    seg = np.array(top.segid)
    ia, ib = np.nonzero(seg == "A")[0], np.nonzero(seg == "B")[0]
    if len(ia) + len(ib) != len(top):
        raise NotImplementedError("only segids A and B are supported")
    xin = np.zeros((len(top), 3))
    tmpl = [None] * len(top)
    key_index = {top.key(i): i for i in range(len(top))}
    for p in pdbs:
        for line in Path(p).read_text().splitlines():
            if line.startswith(("ATOM", "HETATM")):
                k = (line[72:76].strip(), line[22:26].strip(), line[12:16].strip())
                if k in key_index:
                    i = key_index[k]
                    xin[i] = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
                    tmpl[i] = (line[11:30], line[54:].rstrip("\n"))
    if any(t is None for t in tmpl):
        raise RuntimeError("could not match every topology atom to an input PDB line")
    rest = cnsio.read_tbl(tbl, top)
    rad = sr.surface_radii(ti, A, B)
    asp = sr.asp_cns(top)
    return dict(top=top, xin=xin, ia=ia, ib=ib, ti=ti, q=np.array(top.charge), A=A, B=B,
                rest=rest, rad=rad, asp=asp, tmpl=tmpl, pdbs=pdbs)


def run_rigidbody_gpu(module, models_to_dock, sampling_factor, ambig_fnames):
    import torch

    from haddock.libs.libcns import prepare_expected_pdb

    from .protocol_gpu import DockPool, DockSystem, choose_best

    params = module.params
    log = module.log
    if ambig_fnames and len(set(ambig_fnames)) > 1:
        raise NotImplementedError("rigidbody gpu=true needs a single ambig_fname")
    tbl = ambig_fnames[0] if ambig_fnames else params["ambig_fname"]
    for comb in models_to_dock:
        check_supported(params, len(comb))
    dev = params.get("gpu_device", "cuda")
    nslots = int(params.get("gpu_slots", 2048))
    tmp = Path("gpu_inputs")      # cwd = the step folder
    tmp.mkdir(exist_ok=True)
    out_models = []
    idx = 1
    for comb in models_to_dock:
        t0 = time.time()
        d = load_inputs(comb, tbl, module.toppar_path, tmp)
        S = DockSystem(d["xin"], d["ia"], d["ib"], d["ti"], d["q"], d["A"], d["B"], d["rest"],
                       d["rad"], d["asp"], params, device=dev)
        log(f"[gpu] system: {len(d['ia'])}+{len(d['ib'])} atoms, {S.K} restraints, "
            f"{S.npair_air} AIR pairs, {S.TA}x{S.TB} tiles; setup {time.time() - t0:.1f}s")
        # the pose-independent REMARK terms come from one CNS run, in a thread
        # while the GPU docks (it is only needed when writing the first models)
        from concurrent.futures import ThreadPoolExecutor
        tpool = ThreadPoolExecutor(1)
        t_const = time.time()
        const_fut = tpool.submit(CNSConstants, module, comb, tbl, Path("gpu_cns_ref"))
        const = None
        models = list(range(idx, idx + sampling_factor))
        seeds = [int(params["iniseed"]) + m for m in models]
        inputs = [os.path.join("..", Path(str(m.rel_path)).parent.name, Path(m.file_name).name)
                  if getattr(m, "rel_path", None) else m.file_name for m in comb]
        for m in models:
            pdb = prepare_expected_pdb(comb, m, ".", module.name)
            pdb.restr_fname = str(tbl)
            pdb.seed = int(params["iniseed"]) + m
            out_models.append(pdb)
        docker = DockPool(S, nslots=nslots, npools=2 if S.dev.type == "cuda" else 1)
        weights = {k: params[k] for k in ("w_vdw", "w_elec", "w_desolv", "w_air", "w_bsa")}
        by_name = {m.file_name: m for m in out_models}
        Na = S.Na
        tmpl = d["tmpl"]
        pool = ProcessPoolExecutor(max(1, int(params.get("gpu_writers", 4))),
                                   initializer=_init_writer, initargs=(tmpl,))
        futs = []
        done = 0
        buf = []
        t_surf = 0.0
        t_run = time.time()
        flush_at = int(params.get("gpu_surface_batch", 256))

        def flush(buf):
            nonlocal t_surf, const
            if const is None:
                const = const_fut.result()
                log(f"[gpu] CNS constant terms from one CNS run: {time.time() - t_const:.1f}s "
                    "(overlapped)")
            ts = time.time()
            # bestener: choose on vdw/elec/air (see protocol_gpu.choose_best),
            # then surfaces and the AIR report for the chosen pose only
            chosen = [(r, r["best"][choose_best(S, r["best"])]) for r in buf]
            X = np.stack([S.coords(c["R"][0], c["p"][0], c["R"][1], c["p"][1]) for _, c in chosen])
            Xd = torch.as_tensor(X, device=S.dev, dtype=S.dt)
            bsa = np.zeros(len(chosen))
            des = np.zeros(len(chosen))
            step = 64
            for a in range(0, len(chosen), step):
                bsa[a:a + step], des[a:a + step] = S.surf.bsa_desolv(Xd[a:a + step])
            Ms = np.array([c["R"][0].T @ c["R"][1] for _, c in chosen])
            ts_ = np.array([c["R"][0].T @ (c["p"][1] - c["p"][0]) for _, c in chosen])
            rep = S.air_report(torch.as_tensor(Ms, device=S.dev, dtype=torch.float64),
                               torch.as_tensor(ts_, device=S.dev, dtype=torch.float64),
                               np.array([r["active"] for r, _ in chosen]))
            t_surf += time.time() - ts
            for (r, c), b, de, Xc, ar in zip(chosen, bsa, des, X, rep):
                name = f"{module.name}_{r['model']}.pdb"
                e = dict(vdw=float(c["vdw"]), elec=float(c["elec"]), air=float(c["air"]))
                hdr = header_lines(name, inputs, S.w, e, ar, S.npart, const, float(b), float(de))
                futs.append(pool.submit(_write_one, (name, hdr, orient_segA(Xc, Na), weights)))

        trace_lines = []
        for res in docker.run(models, seeds):
            trace_lines.append(f"{res['model']}\t" + ",".join(f"{a}:{b}:{c}" for a, b, c in res["trace"]))
            buf.append(res)
            done += 1
            if len(buf) >= flush_at:
                flush(buf)
                buf = []
            if done % 1000 == 0:
                st = docker.stats
                log(f"[gpu] {done}/{len(models)} models, {time.time() - t_run:.0f}s "
                    f"(rounds {st['rounds']}, evals {st['evals']}, eval {st['t_eval']:.0f}s, "
                    f"host {st['t_host']:.0f}s, surface {t_surf:.0f}s)")
        if buf:
            flush(buf)
        for f in futs:
            path, score, energies = f.result()
            m = by_name[Path(path).name]
            m.score = score
            m.unw_energies = energies
        pool.shutdown()
        tpool.shutdown()
        # minimiser diagnostics: model, then phase:ier:ncalls per minimisation
        Path("gpu_trace.tsv").write_text("\n".join(trace_lines) + "\n")
        st = docker.stats
        log(f"[gpu] {len(models)} models in {time.time() - t_run:.0f}s (rounds {st['rounds']}, "
            f"evals {st['evals']}, eval {st['t_eval']:.0f}s, host {st['t_host']:.0f}s, "
            f"surface+choice {t_surf:.0f}s)")
        idx += sampling_factor
    return out_models
