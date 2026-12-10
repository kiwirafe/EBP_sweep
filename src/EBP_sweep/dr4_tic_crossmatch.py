"""
dr4_tic_crossmatch.py
=====================
Cross-match Gaia DR4 eclipsing binaries (your .parquet) to TESS Input Catalog
(TIC) IDs, with validation, so the result can feed EBP_sweep.

No magnitude cutoffs are applied anywhere: a star is never selected, rejected or
matched because of its brightness. (Tmag - g_median is still reported in the
`dmag` column, for information only.)

Two independent methods, combined
---------------------------------
A. ID CHAIN (primary).  The TIC only stores Gaia DR2 IDs, and Gaia IDs are not
   stable between releases, so the safe route is the archive's own cross-match
   tables:
        DR4 source_id --gaiadr4.dr3_neighbourhood--> DR3 source_id
                      --gaiadr3.dr2_neighbourhood--> DR2 source_id
                      --TIC "GAIA" column----------> TIC ID
B. POSITION (validation and fallback).  Take the DR4 position, move it to J2000
   with the proper motion, cone-search the TIC, and pick the candidate by Gaia ID
   agreement, then by separation.

Every row gets a `status`. A chain match is only trusted ("ok_chain") if the
chain's TIC star also sits at the DR4 position.

Choosing the stars
------------------
  selection="all"    every star in the parquet (or exactly source_ids=[...]);
                     use n / mode to take a sample
  selection="paper"  Thornton et al.-style cuts without any magnitude limit:
                     P > 3 d and a non-ellipsoidal model (from the parquet), then
                     optionally parallax > 1 mas and a 2-year QLP baseline

Notebook use
------------
    from dr4_tic_crossmatch import crossmatch
    # quick test on a random sample
    matches, TIC_LIST = crossmatch(PARQUET, n=200)
    # paper-style search (n=None = every star that passes)
    matches, TIC_LIST = crossmatch(PARQUET, selection="paper", n=None, min_parallax=1.0,
                                   check_tess=True, min_baseline_days=730)

Command line
------------
    python dr4_tic_crossmatch.py --parquet file.parquet -n 200
"""
from __future__ import annotations

import argparse
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
GAIA_TABLES = ["gaiadr4.gaia_source", "gaiadr4.all_source_astrometry"]
DR3_NEIGHBOURHOOD = "gaiadr4.dr3_neighbourhood"   # DR4 <-> DR3
DR2_NEIGHBOURHOOD = "gaiadr3.dr2_neighbourhood"   # DR3 <-> DR2
WANTED_COLS = ["source_id", "ra", "dec", "pmra", "pmdec", "parallax", "ref_epoch"]
TIC_EPOCH = 2000.0           # TIC positions are J2000
DEFAULT_GAIA_EPOCH = 2017.5  # DR4 reference epoch, used if ref_epoch is absent
BAD_DISPOSITIONS = {"DUPLICATE", "ARTIFACT"}
GOOD_STATUSES = {"ok_chain", "ok_id_match", "ok", "chain_unverified"}

CHAIN_COLS = ["dr3_source_id", "dr3_dist_mas", "dr3_dmag", "n_dr3_candidates",
              "dr2_source_id", "n_dr2_candidates", "tic_chain", "tmag_chain"]


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def _retry(fn, tries=5, wait=10, label=""):
    """Call fn(); on failure wait and retry (the Gaia archive is busy after DR4)."""
    for k in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if k == tries - 1:
                raise
            delay = wait * (k + 1)
            print(f"  [{label}] attempt {k + 1} failed ({type(e).__name__}); retrying in {delay}s")
            time.sleep(delay)


def _sql_path(path):
    return path.replace("'", "''")


def _id_list(ids):
    return ",".join(str(int(i)) for i in ids)


def _col_float(table, name):
    """Masked-safe float column from an astropy Table (NaN where missing)."""
    if name not in table.colnames:
        return np.full(len(table), np.nan)
    return np.ma.filled(np.ma.asarray(table[name]).astype(float), np.nan)


def _col_str(table, name):
    if name not in table.colnames:
        return [""] * len(table)
    return ["" if np.ma.is_masked(x) else str(x).strip() for x in table[name]]


def _gaia_df(query, label):
    """Run an async Gaia ADQL query with retries; lower-case column names."""
    from astroquery.gaia import Gaia

    Gaia.ROW_LIMIT = -1
    df = _retry(lambda: Gaia.launch_job_async(query).get_results().to_pandas(), label=label)
    df.columns = [c.lower() for c in df.columns]
    _require_int_ids(df, ("source_id", "dr3_source_id", "dr2_source_id"), label)
    return df


def _require_int_ids(df, cols, label):
    """19-digit Gaia IDs cannot survive a float64: fail loudly instead of matching the wrong star."""
    for c in cols:
        if c in df.columns and len(df) and df[c].dtype.kind not in "iu":
            raise TypeError(f"[{label}] column '{c}' came back as {df[c].dtype}; "
                            "Gaia IDs lose precision as floats")


def _truthy(v):
    return str(v).strip().lower() in ("true", "1", "t", "yes")


# --------------------------------------------------------------------------
# 1. Select stars from the parquet
# --------------------------------------------------------------------------
RESERVED_OUTPUT_COLS = {"tic_id", "status", "method", "sep_arcsec", "tmag", "dmag", "n_in_radius", "n_blend",
                        "id_agrees", "tic_position", "tic_chain", "teff", "logg", "rad", "dup_tic", "parallax",
                        "ra_j2000", "dec_j2000", "gaia_table", "period_dr4_d", "phase_offset_from_half",
                        "n_qlp_products", "tess_baseline_days"}


def _parquet_columns(con, src):
    cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {src}").fetchall()]
    if "source_id" not in cols:
        raise KeyError(f"'source_id' not found in parquet. Columns include: {cols[:15]} ...")
    return cols


def _base_select(cols, extra_cols):
    """source_id, g_median (if present, informational), the DR4 period (1/frequency), model_type, extras."""
    parts = ['"source_id"']
    if "g_median" in cols:
        parts.append('"g_median"')
    if "frequency" in cols:
        parts.append('1.0 / "frequency" AS period_dr4_d')   # this parquet has no period column
    if "model_type" in cols:
        parts.append('"model_type"')
    for c in (extra_cols or []):
        if c not in cols:
            print(f"  warning: extra column '{c}' not in parquet, skipping")
        elif c in RESERVED_OUTPUT_COLS:
            print(f"  warning: extra column '{c}' clashes with an output column of this script, skipping")
        elif c not in ("source_id", "g_median", "model_type"):
            parts.append(f'"{c}"')
    return ", ".join(parts)


def _finish_selection(con, q, n, mode, seed):
    if mode == "random":
        # hash of id + seed: reproducible even when DuckDB executes on several threads
        q += f" ORDER BY hash(CAST(source_id AS VARCHAR) || '-{int(seed)}')"
    elif mode == "first":
        q += " ORDER BY source_id"
    else:
        raise ValueError("mode must be 'random' or 'first' (no brightness ordering is offered)")
    if n:
        q += f" LIMIT {int(n)}"
    df = con.execute(q).df()
    df["source_id"] = df["source_id"].astype("int64")
    return df


def select_from_parquet(path, n=200, mode="random", seed=42, source_ids=None, extra_cols=None):
    """
    No cuts at all: every star in the parquet (or exactly `source_ids`).
    Returns source_id, period_dr4_d (=1/frequency), model_type, g_median if present
    (+ any extra_cols).

    n: size of the sample to take (None = everything).
    mode: "random" (reproducible with seed) or "first" (lowest source_id first).
    """
    import duckdb

    con = duckdb.connect()
    src = f"read_parquet('{_sql_path(path)}')"
    cols = _parquet_columns(con, src)
    select = _base_select(cols, extra_cols)

    if source_ids is not None:
        df = con.execute(f"SELECT {select} FROM {src} WHERE source_id IN ({_id_list(source_ids)})").df()
        df["source_id"] = df["source_id"].astype("int64")
    else:
        total = con.execute(f"SELECT COUNT(*) FROM {src}").fetchone()[0]
        if n:
            print(f"{total:,} stars in the parquet; taking n={n} ({mode}); pass n=None to process all of them")
        else:
            print(f"Processing all {total:,} stars in the parquet (no cuts)")
        df = _finish_selection(con, f"SELECT {select} FROM {src}", n, mode, seed)
    print(f"Selected {len(df)} stars from the parquet")
    return df


# Ways to turn the paper's "non-ellipsoidal" cut into this table's model_type values.
# (The paper does not say how it mapped that cut to Gaia columns: this is an interpretation.)
MODEL_FILTERS = {
    "twogaussians": "model_type = 'TWOGAUSSIANS'",            # no ellipsoidal term AND a secondary eclipse
    "strict": "model_type NOT LIKE '%ELLIPSOIDAL%'",          # no ellipsoidal term anywhere (adds ONEGAUSSIAN)
    "loose": "model_type <> 'ELLIPSOIDAL'",                   # drop only pure-ellipsoidal fits
}


def select_paper_style(path, p_min=3.0, model_types="twogaussians",
                       min_phase_offset=None, n=None, mode="random", seed=42, extra_cols=None):
    """
    Thornton et al.-style selection from the parquet, WITHOUT any magnitude limit:
        period > p_min days (paper: 3), non-ellipsoidal model.
    The paper's other cuts need data this parquet lacks (parallax > 1 mas, main sequence,
    TESS coverage >= 2 years); crossmatch() can apply those afterwards.

    min_phase_offset (optional, NOT in the paper): keep only systems where the secondary
    eclipse is displaced from phase 0.5 by at least this much (0.0 = circular-looking).
    Apsidal precession cannot show up in a circular orbit, so this is a way to prioritise.
    """
    import duckdb

    if model_types not in MODEL_FILTERS:
        raise ValueError(f"model_types must be one of {list(MODEL_FILTERS)}")
    con = duckdb.connect()
    src = f"read_parquet('{_sql_path(path)}')"
    cols = _parquet_columns(con, src)
    for needed in ("frequency", "model_type"):
        if needed not in cols:
            raise KeyError(f"paper-style selection needs '{needed}' in the parquet")

    select = _base_select(cols, extra_cols)
    offset = ("ABS((derived_secondary_ecl_phase - derived_primary_ecl_phase)"
              " - FLOOR(derived_secondary_ecl_phase - derived_primary_ecl_phase) - 0.5)")
    have_phases = {"derived_primary_ecl_phase", "derived_secondary_ecl_phase"} <= set(cols)
    if have_phases:
        select += f", {offset} AS phase_offset_from_half"

    where = f"frequency < {1.0 / float(p_min)!r} AND {MODEL_FILTERS[model_types]}"
    if min_phase_offset is not None:
        if not have_phases:
            raise KeyError("min_phase_offset needs derived_primary/secondary_ecl_phase columns")
        where += f" AND {offset} >= {float(min_phase_offset)}"

    total = con.execute(f"SELECT COUNT(*) FROM {src} WHERE {where}").fetchone()[0]
    print(f"{total:,} stars pass the paper-style cuts "
          f"(P>{p_min} d, model_types='{model_types}')")
    if n:
        print(f"  limiting to n={n} ({mode}); pass n=None to process all {total:,}")
    df = _finish_selection(con, f"SELECT {select} FROM {src} WHERE {where}", n, mode, seed)
    print(f"Selected {len(df)} stars from the parquet")
    return df


# --------------------------------------------------------------------------
# 2A. The ID chain: DR4 -> DR3 -> DR2 -> TIC
# --------------------------------------------------------------------------
def fetch_dr3_counterparts(dr4_ids, chunk=500, require_probable=True):
    """DR4 -> DR3 via gaiadr4.dr3_neighbourhood. One best counterpart per DR4 star."""
    ids = sorted({int(i) for i in dr4_ids})
    frames = []
    for i in range(0, len(ids), chunk):
        part = ids[i:i + chunk]
        q = ("SELECT source_id, dr3_source_id, angular_distance, magnitude_difference, probable_match "
             f"FROM {DR3_NEIGHBOURHOOD} WHERE source_id IN ({_id_list(part)})")
        frames.append(_gaia_df(q, f"dr3_neighbourhood {i}"))
    cols = ["source_id", "dr3_source_id", "dr3_dist_mas", "dr3_dmag", "n_dr3_candidates"]
    if not frames or all(f.empty for f in frames):
        return pd.DataFrame({c: pd.Series(dtype="Int64" if "source_id" in c else float) for c in cols})

    df = pd.concat(frames, ignore_index=True)
    df["source_id"] = df["source_id"].astype("int64")
    df["dr3_source_id"] = df["dr3_source_id"].astype("int64")
    if require_probable:
        df = df[df["probable_match"].map(_truthy)]
    df = df.sort_values(["source_id", "angular_distance"])
    df["n_dr3_candidates"] = df.groupby("source_id")["source_id"].transform("size")
    df = df.drop_duplicates("source_id", keep="first")
    df = df.rename(columns={"angular_distance": "dr3_dist_mas", "magnitude_difference": "dr3_dmag"})
    df["dr3_source_id"] = df["dr3_source_id"].astype("Int64")
    return df[cols].reset_index(drop=True)


def fetch_dr2_counterparts(dr3_ids, chunk=500):
    """DR3 -> DR2 via gaiadr3.dr2_neighbourhood. One best counterpart per DR3 star."""
    ids = sorted({int(i) for i in dr3_ids})
    frames = []
    for i in range(0, len(ids), chunk):
        part = ids[i:i + chunk]
        q = ("SELECT dr2_source_id, dr3_source_id, angular_distance "
             f"FROM {DR2_NEIGHBOURHOOD} WHERE dr3_source_id IN ({_id_list(part)})")
        frames.append(_gaia_df(q, f"dr2_neighbourhood {i}"))
    cols = ["dr3_source_id", "dr2_source_id", "n_dr2_candidates"]
    if not frames or all(f.empty for f in frames):
        return pd.DataFrame({c: pd.Series(dtype="Int64") for c in cols})

    df = pd.concat(frames, ignore_index=True)
    df["dr2_source_id"] = df["dr2_source_id"].astype("int64")
    df["dr3_source_id"] = df["dr3_source_id"].astype("int64")
    df = df.sort_values(["dr3_source_id", "angular_distance"])
    df["n_dr2_candidates"] = df.groupby("dr3_source_id")["dr3_source_id"].transform("size")
    df = df.drop_duplicates("dr3_source_id", keep="first")
    for c in ("dr3_source_id", "dr2_source_id"):
        df[c] = df[c].astype("Int64")
    return df[cols].reset_index(drop=True)


def tic_from_dr2_ids(dr2_ids, chunk=100):
    """DR2 -> TIC through the TIC's stored Gaia DR2 ID (the 'GAIA' column)."""
    from astroquery.mast import Catalogs

    ids = sorted({int(i) for i in dr2_ids})
    rows = []

    def parse(res):
        if res is None or len(res) == 0:
            return
        tid, g2 = _col_str(res, "ID"), _col_str(res, "GAIA")
        disp, tm = _col_str(res, "disposition"), _col_float(res, "Tmag")
        for k in range(len(res)):
            if disp[k].upper() in BAD_DISPOSITIONS:
                continue
            try:
                rows.append(dict(dr2_source_id=int(g2[k]), tic_chain=f"TIC {tid[k]}",
                                 tmag_chain=float(tm[k])))
            except ValueError:
                continue

    for i in range(0, len(ids), chunk):
        part = ids[i:i + chunk]
        try:
            parse(_retry(lambda part=part: Catalogs.query_criteria(
                catalog="Tic", GAIA=[str(x) for x in part]), label=f"TIC by GAIA id {i}"))
        except Exception as e:  # noqa: BLE001
            print(f"  batched TIC lookup failed ({type(e).__name__}); trying one star at a time")
            for x in part:
                try:
                    parse(Catalogs.query_criteria(catalog="Tic", GAIA=str(x)))
                except Exception:  # noqa: BLE001
                    pass

    df = pd.DataFrame(rows, columns=["dr2_source_id", "tic_chain", "tmag_chain"])
    # one DR2 ID can sit on several (non-DUPLICATE/ARTIFACT) TIC rows: keep the lowest TIC id,
    # a deterministic tie-break that does not look at brightness
    df["_tic_num"] = df["tic_chain"].str.split().str[-1].astype("int64") if len(df) else pd.Series(dtype="int64")
    df = df.sort_values(["dr2_source_id", "_tic_num"]).drop_duplicates("dr2_source_id").drop(columns="_tic_num")
    df["dr2_source_id"] = df["dr2_source_id"].astype("Int64")
    return df.reset_index(drop=True)


def chain_match(dr4_ids, require_probable=True):
    """Run the whole DR4 -> DR3 -> DR2 -> TIC chain. One row per DR4 source_id."""
    ids = sorted({int(i) for i in dr4_ids})
    out = pd.DataFrame({"source_id": np.array(ids, dtype="int64")})

    print(f"ID chain: DR4 -> DR3 ({len(ids)} stars) ...")
    a = fetch_dr3_counterparts(ids, require_probable=require_probable)
    print(f"ID chain: DR3 -> DR2 ({len(a)} stars with a DR3 counterpart) ...")
    b = fetch_dr2_counterparts(a["dr3_source_id"].dropna().tolist())
    print(f"ID chain: DR2 -> TIC ({len(b)} stars with a DR2 counterpart) ...")
    c = tic_from_dr2_ids(b["dr2_source_id"].dropna().tolist())

    out = out.merge(a, on="source_id", how="left")
    out = out.merge(b, on="dr3_source_id", how="left")
    out = out.merge(c, on="dr2_source_id", how="left")

    out["chain_failed_stage"] = np.select(
        [out["dr3_source_id"].isna(), out["dr2_source_id"].isna(), out["tic_chain"].isna()],
        ["no_dr3_counterpart", "no_dr2_counterpart", "no_tic_for_dr2_id"], default="")
    print("ID chain result:", out["chain_failed_stage"].replace("", "complete").value_counts().to_dict())
    return out


# --------------------------------------------------------------------------
# 2B. DR4 astrometry (for the position check) and epoch propagation
# --------------------------------------------------------------------------
def _table_columns(Gaia, table):
    try:
        return [c.name.lower() for c in Gaia.load_table(table).columns]
    except Exception:  # noqa: BLE001
        return None


def fetch_gaia_astrometry(source_ids, chunk=500):
    """Positions/proper motions for DR4 source_ids, trying each table in GAIA_TABLES."""
    from astroquery.gaia import Gaia

    Gaia.ROW_LIMIT = -1
    remaining = {int(i) for i in source_ids}
    frames = []

    for table in GAIA_TABLES:
        if not remaining:
            break
        have = _table_columns(Gaia, table)
        use = [c for c in WANTED_COLS if have is None or c in have]
        if not {"source_id", "ra", "dec"} <= set(use):
            print(f"  skipping {table}: no source_id/ra/dec columns found")
            continue
        missing_cols = [c for c in WANTED_COLS if c not in use]
        if missing_cols:
            print(f"  {table}: columns not available, will be NaN: {missing_cols}")

        todo = sorted(remaining)
        print(f"Querying {table} for {len(todo)} stars ...")
        for i in range(0, len(todo), chunk):
            part = todo[i:i + chunk]
            q = f"SELECT {', '.join(use)} FROM {table} WHERE source_id IN ({_id_list(part)})"
            df = _gaia_df(q, f"{table} {i}-{i + len(part)}")
            df["gaia_table"] = table
            frames.append(df)
        remaining -= {int(s) for f in frames for s in f["source_id"]}

    if frames:
        out = pd.concat(frames, ignore_index=True)
        out["source_id"] = out["source_id"].astype("int64")
        out = out.drop_duplicates("source_id", keep="first")
    else:
        out = pd.DataFrame({"source_id": np.array([], dtype="int64"), "gaia_table": []})
    for c in WANTED_COLS:
        if c not in out.columns:
            out[c] = np.nan
    if remaining:
        print(f"  {len(remaining)} source_ids were not found in any DR4 astrometry table")
    return out


def propagate_to_tic_epoch(df):
    """Move Gaia (ra, dec) from ref_epoch back to J2000 using proper motion."""
    ra = df["ra"].to_numpy(float)
    dec = df["dec"].to_numpy(float)
    pmra = np.nan_to_num(df["pmra"].to_numpy(float))    # mas/yr, already includes cos(dec)
    pmdec = np.nan_to_num(df["pmdec"].to_numpy(float))  # mas/yr
    epoch = df["ref_epoch"].to_numpy(float)
    epoch = np.where(np.isfinite(epoch), epoch, DEFAULT_GAIA_EPOCH)
    dt = TIC_EPOCH - epoch                               # negative: going back in time
    cosd = np.maximum(np.cos(np.radians(dec)), 1e-6)
    df = df.copy()
    df["ra_j2000"] = (ra + (pmra * dt / 3.6e6) / cosd) % 360.0          # wrap across RA = 0/360
    df["dec_j2000"] = np.clip(dec + (pmdec * dt / 3.6e6), -90.0, 90.0)  # near the poles dec can overshoot
    return df


# --------------------------------------------------------------------------
# 3. TIC candidates around a position, and the decision logic
# --------------------------------------------------------------------------
def query_tic_candidates(ra, dec, radius_arcsec):
    """All usable TIC entries within radius_arcsec of (ra, dec), as a list of dicts."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astroquery.mast import Catalogs

    centre = SkyCoord(ra * u.deg, dec * u.deg)
    res = _retry(lambda: Catalogs.query_region(centre, radius=radius_arcsec * u.arcsec,
                                               catalog="Tic"), label="TIC cone")
    if res is None or len(res) == 0:
        return []

    tra, tdec = _col_float(res, "ra"), _col_float(res, "dec")
    ok = np.isfinite(tra) & np.isfinite(tdec)
    seps = np.full(len(res), np.nan)
    seps[ok] = centre.separation(SkyCoord(tra[ok] * u.deg, tdec[ok] * u.deg)).arcsec

    ids, gaia2 = _col_str(res, "ID"), _col_str(res, "GAIA")
    disp, tmag = _col_str(res, "disposition"), _col_float(res, "Tmag")
    teff, logg, rad = _col_float(res, "Teff"), _col_float(res, "logg"), _col_float(res, "rad")

    cands = []
    for k in range(len(res)):
        if not ok[k] or disp[k].upper() in BAD_DISPOSITIONS:
            continue
        cands.append(dict(tic=ids[k], sep=float(seps[k]), tmag=float(tmag[k]),
                          gaia_dr2=gaia2[k], disposition=disp[k],
                          teff=float(teff[k]), logg=float(logg[k]), rad=float(rad[k])))
    return cands


def _blend_count(cands, tic, tmag, blend_radius=21.0, blend_dmag=2.5):
    """Other TIC stars within ~one TESS pixel bright enough to dilute the target."""
    if cands is None or not np.isfinite(tmag):
        return 0
    return sum(1 for c in cands
               if c["tic"] != tic and c["sep"] <= blend_radius
               and np.isfinite(c["tmag"]) and c["tmag"] <= tmag + blend_dmag)


_EMPTY = dict(tic_id=None, status="no_tic_within_radius", sep_arcsec=np.nan, tmag=np.nan,
              dmag=np.nan, n_in_radius=0, n_blend=0, id_agrees=False)

# Without a brightness test, "ambiguous" means: another TIC entry sits nearly as close as the
# best one. A rival counts if its separation is below AMBIGUITY_RATIO * best_sep + AMBIGUITY_MARGIN.
AMBIGUITY_RATIO = 3.0
AMBIGUITY_MARGIN_ARCSEC = 1.0


def choose_match(cands, source_id, g_mag=None, match_radius=5.0):
    """
    Position-based decision (no brightness cut). Returns a dict with a `status`:
      ok_id_match           TIC's stored Gaia DR2 ID equals the DR4 source_id and position agrees
      ok                    the closest TIC entry has no near rival
      ambiguous             another TIC entry is almost as close; closest picked, check manually
      no_tic_within_radius  nothing in the TIC near the position
    g_mag (the parquet's g_median) is only used to report dmag = Tmag - G.
    """
    near = sorted((c for c in cands if c["sep"] <= match_radius), key=lambda c: c["sep"])
    if not near:
        return dict(_EMPTY)

    sid = str(int(source_id))
    have_g = g_mag is not None and np.isfinite(g_mag)
    id_hit = [c for c in near if c["gaia_dr2"] == sid]

    if id_hit:
        best, status = id_hit[0], "ok_id_match"
    else:
        best = near[0]
        rivals = [c for c in near[1:]
                  if c["sep"] < AMBIGUITY_RATIO * best["sep"] + AMBIGUITY_MARGIN_ARCSEC]
        status = "ambiguous" if rivals else "ok"

    return dict(tic_id=f"TIC {best['tic']}", status=status, sep_arcsec=round(best["sep"], 3),
                tmag=best["tmag"], dmag=(best["tmag"] - g_mag) if have_g else np.nan,
                n_in_radius=len(near), n_blend=_blend_count(cands, best["tic"], best["tmag"]),
                id_agrees=bool(id_hit))


def reconcile(pos, chain_tic, chain_tmag, cands, g_mag, chain_radius=10.0):
    """
    Combine the ID-chain TIC with the position evidence. `cands` is the TIC cone
    around the DR4 position (None if no cone search was run for this star).

      ok_chain                chain TIC is within chain_radius of the DR4 position
      chain_unverified        chain TIC, but no position check was run
      chain_position_conflict chain TIC is not at the DR4 position: one of the two methods is wrong
    """
    num = chain_tic.split()[-1]
    have_g = g_mag is not None and np.isfinite(g_mag)
    hit = next((c for c in (cands or []) if c["tic"] == num), None)

    sep = hit["sep"] if hit else np.nan
    tmag = hit["tmag"] if hit else (float(chain_tmag) if chain_tmag is not None else np.nan)
    dmag = (tmag - g_mag) if (have_g and np.isfinite(tmag)) else np.nan

    if cands is None:
        status = "chain_unverified"
    elif hit is None or sep > chain_radius:
        status = "chain_position_conflict"
    else:
        status = "ok_chain"

    return dict(tic_id=chain_tic, status=status,
                sep_arcsec=round(sep, 3) if np.isfinite(sep) else np.nan,
                tmag=tmag, dmag=dmag,
                n_in_radius=pos["n_in_radius"] if pos else np.nan,
                n_blend=_blend_count(cands, num, tmag) if cands is not None else np.nan,
                id_agrees=bool(pos and pos["id_agrees"] and pos["tic_id"] == chain_tic))


CACHE_VERSION = 2


def _cache_key(r, radius):
    """A cone search is only reusable for the same star, position AND radius."""
    return (int(r.source_id), round(float(r.ra_j2000), 6), round(float(r.dec_j2000), 6), round(float(radius), 3))


def _save_cache(path, cache):
    with open(path, "wb") as f:
        pickle.dump({"version": CACHE_VERSION, "data": cache}, f)


def match_all(gdf, chain=None, position_for_all=True, match_radius=5.0, chain_radius=10.0,
              workers=4, cache_path="tic_candidates_cache.pkl"):
    """
    Decide a TIC for every row of gdf. `chain` is the output of chain_match (or None).
    The position cone search runs for every star with a DR4 position (or only for
    stars without a chain TIC when position_for_all is False). Threaded and resumable.
    A star whose cone search was requested but failed is reported as
    chain_position_check_failed / tic_query_failed, never as "unverified".
    """
    chain_map = {}
    if chain is not None:
        for sid, tic, tm in zip(chain["source_id"], chain["tic_chain"], chain["tmag_chain"]):
            if isinstance(tic, str):
                chain_map[int(sid)] = (tic, tm)

    has_pos = lambda r: np.isfinite(r.ra_j2000) and np.isfinite(r.dec_j2000)  # noqa: E731
    cache = {}
    if cache_path and os.path.exists(cache_path):
        try:
            with open(cache_path, "rb") as f:
                blob = pickle.load(f)
            if isinstance(blob, dict) and blob.get("version") == CACHE_VERSION:
                cache = blob["data"]
                print(f"Loaded {len(cache)} cached TIC cone searches from {cache_path}")
            else:
                print(f"Ignoring {cache_path}: written by an older version of this script")
        except Exception as e:  # noqa: BLE001
            print(f"Could not read {cache_path} ({type(e).__name__}); starting with an empty cache")

    query_radius = max(21.0, match_radius, chain_radius)  # wide enough to count blends
    wanted = [r for r in gdf.itertuples(index=False)
              if has_pos(r) and (position_for_all or int(r.source_id) not in chain_map)]
    rows = [r for r in wanted if _cache_key(r, query_radius) not in cache]
    print(f"Cone-searching the TIC for {len(rows)} stars ({workers} threads) ...")

    def work(r):
        return _cache_key(r, query_radius), query_tic_candidates(r.ra_j2000, r.dec_j2000, query_radius)

    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = lambda x, **k: x  # noqa: E731

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(work, r): int(r.source_id) for r in rows}
        for fut in tqdm(as_completed(futs), total=len(futs)):
            try:
                key, cands = fut.result()
                cache[key] = cands
            except Exception as e:  # noqa: BLE001
                print(f"  TIC cone search for {futs[fut]} failed permanently: {type(e).__name__}: {e}")
            done += 1
            if cache_path and done % 25 == 0:
                _save_cache(cache_path, cache)
    if cache_path and rows:
        _save_cache(cache_path, cache)

    out = []
    for r in gdf.itertuples(index=False):
        sid = int(r.source_id)
        g = getattr(r, "g_median", np.nan)
        searched = has_pos(r) and (position_for_all or sid not in chain_map)
        cands = cache.get(_cache_key(r, query_radius)) if has_pos(r) else None
        pos = choose_match(cands, sid, g, match_radius) if cands is not None else None

        if sid in chain_map:
            tic, tm = chain_map[sid]
            if searched and cands is None:
                have_g = g is not None and np.isfinite(g) and np.isfinite(tm)
                res = dict(_EMPTY, tic_id=tic, status="chain_position_check_failed", method="id_chain",
                           tmag=tm, dmag=(tm - g) if have_g else np.nan, n_in_radius=np.nan, n_blend=np.nan)
            else:
                res = reconcile(pos, tic, tm, cands, g, chain_radius)
                res["method"] = "id_chain"
        elif pos is not None:
            res = dict(pos)
            res["method"] = "position"
        elif not has_pos(r):
            res = dict(_EMPTY, status="no_gaia_position", method="none")
        else:
            res = dict(_EMPTY, status="tic_query_failed", method="none", n_in_radius=np.nan, n_blend=np.nan)

        chosen = next((c for c in (cands or []) if res["tic_id"] and c["tic"] == res["tic_id"].split()[-1]), None)
        for key in ("teff", "logg", "rad"):
            res[key] = chosen.get(key, np.nan) if chosen else np.nan
        res["tic_position"] = pos["tic_id"] if pos else None
        res["tic_chain"] = chain_map[sid][0] if sid in chain_map else None
        res["source_id"] = sid
        out.append(res)
    return pd.DataFrame(out)


# --------------------------------------------------------------------------
# 4. Optional: do QLP light curves exist, and over how long?
# --------------------------------------------------------------------------
def count_qlp_products(tic_ids, workers=4):
    """{TIC: (n_qlp_products, baseline_days)}; (-1, nan) if the search failed."""
    import lightkurve as lk

    def one(tic):
        try:
            tb = lk.search_lightcurve(tic, mission="TESS", author="QLP").table
            if len(tb) == 0:
                return tic, (0, np.nan)
            t0 = np.nanmin(_col_float(tb, "t_min"))
            t1 = np.nanmax(_col_float(tb, "t_max"))
            return tic, (len(tb), float(t1 - t0))
        except Exception:  # noqa: BLE001
            return tic, (-1, np.nan)  # search failed, not "zero data"

    out = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for tic, v in ex.map(one, tic_ids):
            out[tic] = v
    return out


# --------------------------------------------------------------------------
# 5. Orchestration
# --------------------------------------------------------------------------
def crossmatch(parquet_path, n=200, mode="random", seed=42,
               source_ids=None, extra_cols=None,
               selection="all", p_min=3.0,
               model_types="twogaussians", min_phase_offset=None,
               min_parallax=None, min_baseline_days=None,
               use_id_chain=True, position_for_all=True,
               match_radius=5.0, chain_radius=10.0, workers=4,
               check_tess=False, include_ambiguous=False,
               out_csv="DR4_TIC_matches.csv", cache_path="tic_candidates_cache.pkl"):
    """
    Run the whole cross-match. Returns (matches_df, TIC_LIST).

    No magnitude cutoffs exist anywhere in this function.

    selection="all":   every star in the parquet, or exactly source_ids=[...]. n / mode take a
                       sample (mode="random" reproducible with seed, or "first" by source_id).
    selection="paper": Thornton et al.-style cuts (p_min, model_types, optional min_phase_offset).
                       n=None processes every star that passes; n limits it to a sample.
    min_parallax:          drop stars with DR4 parallax below this (paper: 1.0 mas).
    min_baseline_days:     with check_tess=True, require this much QLP time coverage (paper: 730).
    """
    if selection == "paper":
        if source_ids is not None:
            raise ValueError("source_ids is only used with selection='all'")
        stars = select_paper_style(parquet_path, p_min, model_types,
                                   min_phase_offset, n, mode, seed, extra_cols)
    elif selection == "all":
        stars = select_from_parquet(parquet_path, n, mode, seed, source_ids, extra_cols)
    else:
        raise ValueError("selection must be 'all' or 'paper'")

    astro = propagate_to_tic_epoch(fetch_gaia_astrometry(stars["source_id"]))
    if min_parallax is not None:
        keep = astro["parallax"] > min_parallax          # NaN parallax fails the cut
        print(f"Parallax > {min_parallax} mas: {int(keep.sum())} of {len(stars)} stars kept")
        astro = astro[keep]
        stars = stars[stars["source_id"].isin(astro["source_id"])].reset_index(drop=True)

    chain = chain_match(stars["source_id"]) if use_id_chain else None
    gdf = stars.merge(astro, on="source_id", how="left")

    matched = match_all(gdf, chain, position_for_all, match_radius, chain_radius,
                        workers, cache_path)
    res = stars.merge(matched, on="source_id", how="left")
    res = res.merge(astro[["source_id", "ra_j2000", "dec_j2000", "parallax", "gaia_table"]],
                    on="source_id", how="left")
    if chain is not None:
        diag = ["source_id", "dr3_source_id", "dr3_dist_mas", "dr3_dmag", "n_dr3_candidates",
                "dr2_source_id", "n_dr2_candidates", "chain_failed_stage"]
        res = res.merge(chain[diag], on="source_id", how="left")

    # Two DR4 stars landing on one TIC entry (unresolved pair in the TIC)? Flag it.
    res["dup_tic"] = False
    has_tic = res["tic_id"].notna()
    res.loc[has_tic, "dup_tic"] = res[has_tic].duplicated("tic_id", keep=False)

    good = res["status"].isin(GOOD_STATUSES | ({"ambiguous"} if include_ambiguous else set()))
    if check_tess:
        print("Checking QLP availability and baseline ...")
        info = count_qlp_products(res.loc[good, "tic_id"].dropna().unique().tolist(), workers)
        res["n_qlp_products"] = res["tic_id"].map(lambda t: info.get(t, (np.nan, np.nan))[0])
        res["tess_baseline_days"] = res["tic_id"].map(lambda t: info.get(t, (np.nan, np.nan))[1])
        good &= res["n_qlp_products"].fillna(0) > 0
        if min_baseline_days is not None:
            good &= res["tess_baseline_days"].fillna(0) >= min_baseline_days
    elif min_baseline_days is not None:
        print("  note: min_baseline_days is ignored unless check_tess=True")

    res.to_csv(out_csv, index=False)

    print("\nStatus summary:")
    print(res["status"].value_counts().to_string())
    if res["dup_tic"].any():
        print(f"{int(res['dup_tic'].sum())} rows share a TIC ID with another DR4 star (dup_tic)")
    conflicts = (res["status"] == "chain_position_conflict").sum()
    if conflicts:
        print(f"{conflicts} rows where the ID chain and the position check disagree: "
              "inspect tic_chain vs tic_position")

    tic_list = res.loc[good, "tic_id"].drop_duplicates().tolist()
    print(f"\n{len(tic_list)} TIC IDs ready for the pipeline. Full table saved to {out_csv}")
    return res, tic_list


ID_COLUMNS = ["source_id", "dr3_source_id", "dr2_source_id"]


def load_matches(csv_path="DR4_TIC_matches.csv"):
    """Read the output CSV WITHOUT rounding 19-digit Gaia IDs (plain pd.read_csv turns columns with blanks into floats)."""
    df = pd.read_csv(csv_path, dtype={c: "string" for c in ID_COLUMNS})
    for c in ID_COLUMNS:
        if c in df.columns:
            df[c] = df[c].astype("Int64")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--selection", choices=["all", "paper"], default="all")
    ap.add_argument("-n", type=int, default=200, help="0 = no limit")
    ap.add_argument("--mode", choices=["random", "first"], default="random")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--p-min", type=float, default=3.0, help="minimum DR4 period in days")
    ap.add_argument("--model-types", choices=list(MODEL_FILTERS), default="twogaussians")
    ap.add_argument("--min-phase-offset", type=float, default=None)
    ap.add_argument("--min-parallax", type=float, default=None, help="mas (paper: 1.0)")
    ap.add_argument("--min-baseline-days", type=float, default=None, help="needs --check-tess (paper: 730)")
    ap.add_argument("--extra-cols", default="", help="comma-separated parquet columns to carry along")
    ap.add_argument("--no-chain", action="store_true", help="skip the ID chain, use position only")
    ap.add_argument("--skip-position-check", action="store_true",
                    help="only cone-search stars the ID chain could not match (much faster, less validation)")
    ap.add_argument("--radius", type=float, default=5.0, help="position match radius (arcsec)")
    ap.add_argument("--chain-radius", type=float, default=10.0,
                    help="max separation (arcsec) between a chain TIC and the DR4 position")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--check-tess", action="store_true")
    ap.add_argument("--include-ambiguous", action="store_true")
    ap.add_argument("--out", default="DR4_TIC_matches.csv")
    a = ap.parse_args()
    crossmatch(a.parquet, n=a.n or None, mode=a.mode, seed=a.seed,
               extra_cols=[c for c in a.extra_cols.split(",") if c],
               selection=a.selection, p_min=a.p_min,
               model_types=a.model_types, min_phase_offset=a.min_phase_offset,
               min_parallax=a.min_parallax, min_baseline_days=a.min_baseline_days,
               use_id_chain=not a.no_chain, position_for_all=not a.skip_position_check,
               match_radius=a.radius, chain_radius=a.chain_radius,
               workers=a.workers, check_tess=a.check_tess,
               include_ambiguous=a.include_ambiguous, out_csv=a.out)
