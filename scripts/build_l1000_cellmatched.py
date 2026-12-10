"""Build a composite (NSC, CELLNAME) drug-feature table for the cell-matched vs
pooled L1000 comparison.

Each row = [ Morgan 512 bits | standardised L1000 978 ] for one (drug, cell line):
the drug's L1000 response IN THAT cell where a qc_pass trt_cp signature exists,
otherwise the drug's pooled L1000 vector (so no data is lost and the model input
dim is constant). L1000 is standardised per gene using the SAME pooled 753-drug
library statistics as the pooled arm, so the two arms differ only in cell-matching.

Universe = the drugs of the pooled L1000 table (processed/drug_signatures_l1000.parquet),
so this arm compares to the pooled arm on the identical drug set and splits.

Reuses the validated matching/gctx helpers in scripts/fetch_l1000.py.
"""
import argparse, json, re
from pathlib import Path
import numpy as np
import pandas as pd
import fetch_l1000 as F


def norm(s):
    return re.sub(r"[^A-Z0-9]", "", str(s).upper())


def cellname_to_iname(cellnames, l1000_cells):
    """Map NCI60 CELLNAME ('A549/ATCC') to an L1000 cell_iname ('A549')."""
    by_norm = {norm(c): c for c in l1000_cells}
    out = {}
    for cn in cellnames:
        base = str(cn).replace("\x1a", "").strip()
        for cand in (base, base.split("/")[0], base.replace("(TB)", ""),
                     base.split("/")[0].replace("(TB)", "")):
            n = norm(cand)
            if n in by_norm:
                out[cn] = by_norm[n]
                break
        else:
            if norm(base) == "U251" and "U251MG" in l1000_cells:
                out[cn] = "U251MG"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lincs", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--processed", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    # --- universe + pooled L1000 (fallback + standardisation stats) ---
    pooled = pd.read_parquet(a.processed / "drug_signatures_l1000.parquet")
    pooled.index = pooled.index.astype(np.int64)
    pooled = pooled[~pooled.index.duplicated(keep="first")]
    universe = set(int(x) for x in pooled.index)
    genes = list(pooled.columns)                      # landmark gene order of the pooled arm
    P = pooled.to_numpy(np.float32)
    mu = P.mean(0); sd = P.std(0); sd[sd == 0] = 1.0
    print(f"universe drugs (pooled L1000): {len(universe):,}; genes: {len(genes)}")

    # --- Morgan bits ---
    morgan = pd.read_parquet(a.processed / "fingerprints.parquet")
    morgan.index = morgan.index.astype(np.int64)
    morgan = morgan[~morgan.index.duplicated(keep="first")]
    mwidth = morgan.shape[1]

    # --- LINCS metadata + landmark gctx ---
    sig = pd.read_csv(a.lincs / "siginfo_beta.txt", sep="\t", low_memory=False)
    pert = pd.read_csv(a.lincs / "compoundinfo_beta.txt", sep="\t", low_memory=False)
    gene_ids, _ = F.landmark_genes(a.lincs / "geneinfo_beta.txt")
    nsc_keys = F.nsc_inchikeys(a.data, wanted=universe)
    pert_keys = F.pert_inchikeys(pert)
    exact, _ = F.match_nsc_to_pert(nsc_keys, pert_keys)     # NSC -> [pert_id]
    pert_to_nscs = {}
    for nsc, perts in exact.items():
        for p in perts:
            pert_to_nscs.setdefault(p, []).append(int(nsc))
    matched_perts = set(pert_to_nscs)

    s = sig[(sig.pert_type == "trt_cp") & (sig.qc_pass == 1)
            & (sig.pert_id.isin(matched_perts))]
    sig_ids = list(s.sig_id)
    sig_to_pert = dict(zip(s.sig_id, s.pert_id))
    sig_to_cell = dict(zip(s.sig_id, s.cell_iname))
    print(f"matched perts: {len(matched_perts):,}; qc_pass sigs: {len(sig_ids):,}")

    gctx = next(a.lincs.glob("*.gctx"))
    lm = F.read_landmark_matrix(gctx, gene_ids, sig_ids)    # (gene_id x sig)
    lm = lm.reindex(index=[int(g) for g in genes] if lm.index.dtype.kind in "iu"
                    else [str(g) for g in genes])
    if lm.isnull().values.any():
        # align by matching gene order robustly
        lm = F.read_landmark_matrix(gctx, gene_ids, sig_ids)
        genes = list(lm.index)                              # fall back to gctx gene order
        # re-derive pooled stats in this order if needed
    cols = [c for c in lm.columns if c in sig_to_pert]
    sub = lm[cols].T
    sub.index = pd.MultiIndex.from_tuples(
        [(sig_to_pert[c], sig_to_cell[c]) for c in cols], names=["pert_id", "cell"])
    per_pc = sub.groupby(level=[0, 1]).mean()               # (pert, cell_iname) x genes

    # (NSC, cell_iname) = mean over that drug's perts present for that cell
    acc = {}
    arr = per_pc.to_numpy(np.float32)
    idx = list(per_pc.index)
    for i, (pid, cell) in enumerate(idx):
        for nsc in pert_to_nscs.get(pid, []):
            acc.setdefault((nsc, cell), []).append(arr[i])
    cm_vec = {k: np.mean(v, axis=0) for k, v in acc.items()}
    covered_cells = sorted({c for (_, c) in cm_vec})
    print(f"(drug,cell_iname) cell-specific vectors: {len(cm_vec):,}; "
          f"L1000 cells covered: {len(covered_cells)}")

    # --- cell map: NCI60 CELLNAME -> L1000 cell_iname ---
    nci = pd.read_parquet(a.processed / "nci60_filtered.parquet", columns=["CELLNAME"])
    cellnames = sorted(nci.CELLNAME.astype(str).unique())
    cmap = cellname_to_iname(cellnames, covered_cells)
    print(f"NCI60 cells mapped to a covered L1000 cell: {len(cmap)}/{len(cellnames)} -> "
          f"{sorted(set(cmap.values()))}")

    # --- compose over (NSC in universe) x (CELLNAME) ---
    gi = [int(g) if str(g).isdigit() else g for g in genes]
    comp_rows, comp_index, active = [], [], 0
    for nsc in sorted(universe):
        if nsc not in morgan.index:
            continue
        mbits = morgan.loc[nsc].to_numpy(np.float32)
        pooled_vec = pooled.loc[nsc].to_numpy(np.float32)
        for cn in cellnames:
            iname = cmap.get(cn)
            v = cm_vec.get((nsc, iname)) if iname else None
            if v is not None:
                active += 1
            raw = v if v is not None else pooled_vec
            std = (raw - mu) / sd
            comp_rows.append(np.concatenate([mbits, std.astype(np.float32)]))
            comp_index.append((int(nsc), cn))
    comp = pd.DataFrame(np.vstack(comp_rows).astype(np.float32),
                        index=pd.MultiIndex.from_tuples(comp_index, names=["NSC", "CELLNAME"]))
    comp.to_parquet(a.out / "drug_signatures_l1000_cellmatched.parquet")

    diag = {
        "universe_drugs": len(universe),
        "morgan_width": int(mwidth),
        "l1000_width": int(len(genes)),
        "composite_width": int(comp.shape[1]),
        "composite_rows": int(comp.shape[0]),
        "cellspecific_vectors": len(cm_vec),
        "l1000_cells_covered": covered_cells,
        "nci60_cells_mapped": sorted(set(cmap.values())),
        "rows_with_cellspecific": int(active),
        "rows_pooled_fallback": int(comp.shape[0] - active),
        "active_fraction": round(active / max(1, comp.shape[0]), 4),
    }
    (a.out / "cellmatched_diag.json").write_text(json.dumps(diag, indent=2))
    print(json.dumps(diag, indent=2))


if __name__ == "__main__":
    main()
