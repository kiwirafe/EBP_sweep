"""Instrumented Gaia DR4 -> TIC -> EBP_sweep diagnostic runner.

Place beside dr4_tic_crossmatch.py (or make both importable). No modification of
EBP_sweep algorithms. Run diagnose_dr4(...) in the existing EBP_sweep kernel.
See function docstring and README. Stage-level exceptions are isolated per TIC;
full-method baseline is preserved, isolated retries are diagnostic only.
"""
from __future__ import annotations

import contextlib
import datetime as dt
import importlib.metadata as md
import inspect
import hashlib
import json
import math
import platform
import re
import shutil
import sys
import time
import traceback
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

METHODS = ("hd", "fold", "cc", "gress", "batman")
DAY_S = 86400.0
DIAGNOSTIC_VERSION = "2.0-unbounded"

# Suggestions are hypotheses/actions, never automatic modifications.
SUGGEST = {
    "CROSSMATCH_EXCEPTION": "Check Gaia TAP/MAST service, parquet schema, dependencies and full traceback; retry transient archive errors separately.",
    "CROSSMATCH_REJECTED": "Review crossmatch status, positions, brightness and ID-chain columns; do not force an ambiguous counterpart.",
    "CROSSMATCH_UNVERIFIED": "Verify the DR4-to-TIC position and brightness independently before scientific use.",
    "DUPLICATE_TIC": "Inspect the multiple Gaia counterparts and crowding; one TIC can blend multiple Gaia sources.",
    "ARCHIVE_QUERY_FAILED": "Retry the MAST query and check connectivity; a query failure is not evidence of missing data.",
    "NO_ARCHIVED_QLP_SPOC": "Check actual TESS image coverage and other products; evaluate eleanor or TGLC only if needed.",
    "ELEANOR_FALLBACK": "Record actual flux product and sector coverage; compare raw/corrected eleanor photometry with EBP_sweep cleaning.",
    "ELEANOR_SECTOR_FAILED": "Check eleanor sector support, metadata and download logs; compare missing sectors with archive coverage.",
    "DOWNLOAD_FAILED": "Inspect archive, network, sector metadata, product and quality-filter tracebacks; distinguish download errors from empty photometry.",
    "NO_LIGHT_CURVE": "Check TIC identity, sector bounds, product availability, downloads and quality mask.",
    "PHOTOMETRY_NONFINITE": "Locate affected sectors and inspect raw extraction, masks, and normalisation; do not silently impute flux.",
    "PHOTOMETRY_EXTREME": "Inspect per-sector flux, background, contamination and normalisation. Compare raw/corrected input and detrending trend before altering filters.",
    "TIME_GRID": "Inspect duplicate/nonmonotonic timestamps and cadence gaps; check sector stitching and time units.",
    "SPARSE_COVERAGE": "Check eclipse coverage and time baseline; assess cycle-count ambiguity and incomplete events.",
    "PERIOD_NOT_FOUND": "Inspect raw eclipse count, BLS thresholds, period bounds, harmonics and DR4 period as an independent candidate.",
    "PERIOD_BOUNDARY": "Inspect a wider controlled period search; boundary peaks may be truncated, not necessarily wrong.",
    "PERIOD_COMPETING_PEAKS": "Compare phase folds and plausible cycle counts at other local maxima; fit candidate-specific epochs, avoid automatically choosing the first successful solution.",
    "GAIA_PERIOD_DISAGREEMENT": "Compare the Gaia and TESS folds, harmonic alternatives, epoch and time baseline; neither catalogue is automatically correct.",
    "MASK_EXCEEDS_PERIOD": "Inspect sector BLS durations and multiplier units. Require a physically meaningful mask; test phase-based masking without changing the baseline run.",
    "FLATTEN_FAILED": "Inspect BLS mask construction, window length, per-sector cadence and baseline trend; compare pre/post flattening.",
    "FLATTEN_AMPLIFIES_FLUX": "Inspect trend values close to zero and over-masking; compare sector normalisation and detrending before any correction.",
    "PRIMARY_MASK_REMOVES_ALL": "Inspect primary mask centre/width and phase wrap. Test a bounded, circular mask and recompute after changing epoch.",
    "SECONDARY_MASK_REMOVES_ALL": "Inspect secondary width, phase centre and multiplier; ensure the primary is retained.",
    "SECONDARY_WINDOW_INSUFFICIENT": "Inspect secondary phase near the wrap boundary, ingress/egress sample counts, window length and refolding consistency.",
    "ECLIPSE_SEPARATION_FAILED": "Inspect inner function return diagnostics, period aliases, secondary depth, half-depth crossings and mask coverage.",
    "SHALLOW_ECLIPSE": "Compare sector-wise phase folds and binned eclipse depth against photometric scatter; check blending, correction and masking before changing detection thresholds.",
    "TIMING_METHOD_MISSING": "Check why a requested timing method was not returned; inspect method logs and validate the comparison sample.",
    "ECLIPSE_MASK_WIDE": "Inspect eclipse mask bounds and finite retained fraction; verify it does not remove the other eclipse.",
    "TIMING_FAILED": "Inspect the failed method and individual eclipse fits, coverage, flux quality and template assumptions.",
    "TIMING_TOO_FEW": "Check sufficient finite eclipse times with positive uncertainties and distinct cycles; inspect incomplete epochs.",
    "TIMING_INVALID_ERRORS": "Trace nonpositive/nonfinite uncertainties to their estimator; exclude only under an explicit validated policy.",
    "TIMING_EXTREME_WEIGHTS": "Investigate the eclipse uncertainty estimator and high-leverage observation; examine weighted design conditioning. Do not set an arbitrary error floor.",
    "REGRESSION_SINGULAR": "Inspect failed method, eclipse family, distinct cycles and weights. Use stable weighted linear regression and isolate invalid method fits after validation.",
    "OC_FAILED": "Inspect timing arrays, fit validity, method selection and covariance; compare independent method diagnostics.",
    "OC_INVALID": "Validate fitted periods, uncertainties, selected method indices and timing consistency before physical interpretation.",
    "PLOT_FAILED": "Check array dimensions, plotting backend, output paths and plotting dependencies; distinguish reporting from numerical failure.",
    "REPORT_FAILED": "Check FPDF/API version, writable paths and report inputs; preserve numerical results even if PDF creation fails.",
    "STAGE_EXCEPTION": "Inspect full traceback and stage log; reproduce the smallest failing call with identical inputs.",
    "PACKAGE_WARNING": "Review the exact warning and preceding stage output; it is not automatically a fatal error.",
    "INTERNAL_DIAGNOSTIC_FAILED": "Check local package API and diagnostic traceback; distinguish instrumentation from pipeline failure.",
}


SUGGEST.update({
    'ELEANOR_METADATA_MISSING': 'Inspect the exact local metadata path and installed eleanor version/sector support. Repair or regenerate only the affected metadata using the installed version’s documented tools; do not delete the full cache blindly.',
    'ELEANOR_SECTOR_UNSUPPORTED': 'Distinguish unavailable sector support from absent sky coverage. Check installed metadata and available FFI products.',
    'ELEANOR_CBV_FALLBACK': 'CBVs were unavailable or replaced with zeros; inspect raw versus corrected flux and sector systematics. The warning alone does not establish extraction failure.',
    'ELEANOR_CADENCE_MISMATCH': 'Compare postcard time/cadence IDs against sector quality metadata, camera and CCD. Do not truncate arrays just to force equal lengths.',
    'ELEANOR_FILE_HANDLE': 'Resource warning: investigate FITS handle cleanup and memory/file-descriptor use across many targets; not automatically a photometric failure.',
    'ELEANOR_COVERAGE_UNCERTAIN': 'Check independent TESS FFI coverage and requested sector range; the eleanor error alone cannot distinguish no observations from stale metadata.',
    'ELEANOR_NETWORK': 'Check MAST/TESSCut service, internet, permissions and retry a single sector. Do not classify a failed request as no sky coverage.',
    'ELEANOR_CUTOUT_FAILED': 'Inspect the exact cutout/postcard file and download traceback; verify FITS integrity and permissions before redownloading.',
    'ELEANOR_EXTRACTION_FAILED': 'Inspect individual sector messages and full traceback; isolate the first real extraction failure.',
    'ELEANOR_QUALITY_EMPTY': 'Compare raw cadence count, quality flags and pipeline bitmask. Do not automatically loosen the quality cut.',
    'ELEANOR_NORMALIZATION': 'Check background-subtracted flux median and scatter before dividing by the median; do not automatically shift or rescale flux.',
    'ELEANOR_NONFINITE_INPUT': 'Locate NaN/Inf values in extraction or background/quality arrays; assess whether clipping discarded eclipse samples.',
    'ELEANOR_APERTURE_BACKGROUND': 'Inspect aperture, source position, background and contamination; faint-source extraction may be dominated by background or neighbours.',
    'ELEANOR_ARRAY_SHAPE': 'Compare time, flux, quality and cadence identifiers before cleaning. Do not silently align by truncation.',
    'ELEANOR_DEPENDENCY': 'Inspect package versions and exact missing attribute/import/signature; test compatibility in a separate environment.',
    'ELEANOR_RAW_FLUX_QUALITY': 'Inspect raw and corrected flux statistics, quality==0 subset and background; negative raw flux is a warning, not a rejection.',
    'ELEANOR_PARTIAL_COVERAGE': 'Compare identified versus loaded sectors, requested bounds, explicit failures and quality cuts; assess lost baseline.',
    'PHOTOMETRY_NOISY': 'Inspect robust point-to-point scatter, eclipse depth, cadence and extraction quality; not a magnitude cut.',
    'PHOTOMETRY_INVALID_ERRORS': 'Inspect zero/nonfinite/negative flux uncertainties and the source product. Do not replace without validation.',
    'FLATTEN_SECTOR_LOST': 'Inspect per-sector flattening/cleaning logs and masks; assess loss of time baseline.',
    'PHOTOMETRY_SECTOR_EMPTY': 'No finite time/flux pairs in sector. Inspect raw extraction and quality masks.',
    'PERIOD_SHORT_EXCLUDED': 'Existing pipeline explicitly excludes a corrected period below 0.5 days; treat separately from numerical errors.',
    'PERIOD_BOUNDS_INVALID': 'Inspect detected eclipse spacings, observing baseline and independent Gaia period.',
    'PERIOD_GRID_EMPTY': 'Inspect TLS period bounds, time span and oversampling; do not automatically change the period.',
    'TIMING_SPLINE_INSUFFICIENT': 'Check ingress/egress sample counts and spline knot bounds; skip invalid epoch fits only under a validated policy.',
    'TIMING_UNINITIALIZED_VARIABLE': 'Inspect the branch that uses an uninitialised local variable; initialize or explicitly handle failed fits.',
    'TIMING_RETURN_TYPE': 'Inspect the function that returns an integer rather than a mapping; preserve the caller’s expected return contract.',
    'PLOT_SINGLE_SECTOR': 'Inspect normalization of sector numbers when max and min sector are equal.',
    'DIAGNOSTIC_WRITE_FAILED': 'Inspect disk space, permissions, and file paths. The numerical results were not modified.',
    'CROSSMATCH_LEGACY_CSV': 'Saved matches may have historical magnitude/QLP restrictions. Use a fresh unbounded parquet crossmatch for an unrestricted sample.',
    'OC_UNCERTAINTY_EXTREME': 'Selected fit contains extreme timing weights; computational success is not evidence of reliable uncertainty.',
})


def _jsonable(x):
    if x is None or x is pd.NA: return None
    if isinstance(x, (str, bool, int)): return x
    if isinstance(x, (float, np.floating)): return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer): return int(x)
    if isinstance(x, np.bool_): return bool(x)
    if isinstance(x, dict): return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (tuple, list, set, np.ndarray)): return [_jsonable(v) for v in x]
    if isinstance(x, Path): return str(x)
    return str(x)


def _arr(x):
    return np.asarray(np.ma.filled(np.ma.asarray(getattr(x, "value", x), dtype=float), np.nan))


def _num(x):
    try: return float(getattr(x, "value", x))
    except (ValueError, TypeError, OverflowError): return None


def _stats(x):
    a = _arr(x).ravel(); b = a[np.isfinite(a)]
    out = dict(n=int(a.size), finite=int(b.size), nonfinite=int(a.size-b.size))
    if b.size:
        out.update(min=float(b.min()), p01=float(np.percentile(b, 1)), median=float(np.median(b)),
                   p99=float(np.percentile(b, 99)), max=float(b.max()), negative=int((b < 0).sum()),
                   zero=int((b == 0).sum()), mad=float(np.median(np.abs(b-np.median(b)))))
    return out


def _valid_period(p):
    v = _num(p)
    return v is not None and np.isfinite(v) and v > 0


class StageFailure(RuntimeError):
    def __init__(self, code, msg):
        super().__init__(msg); self.code = code


class Tee:
    def __init__(self, screen, file, echo): self.screen, self.file, self.echo = screen, file, echo
    def write(self, s):
        self.file.write(s)
        if self.echo: self.screen.write(s)
        return len(s)
    def flush(self):
        self.file.flush()
        if self.echo: self.screen.flush()
    def isatty(self): return False
    @property
    def encoding(self): return getattr(self.screen, 'encoding', 'utf-8')


def _location(frame):
    return dict(file=frame.f_code.co_filename, function=frame.f_code.co_name, line=frame.f_lineno)


def _snapshot(frame):
    """Small, read-only snapshot; never retain arrays or frames in report."""
    loc = frame.f_locals; out = _location(frame)
    for k in ('sector', 'P', 'P_best', 'P_correct', 'P_secondary', 'P_primary', 'T0', 'mf',
              'minP', 'maxP', 'n_ecl', 'eclipse_width', 'eclipse_min', 'eclipse_max',
              'mid_eclipse_phase', 'mid_secondary_eclipse_phase', 'secondary_eclipse_width',
              'secondary_eclipse_min', 'secondary_eclipse_max', 'small_window_size', 'window_size',
              'phase_ingress_secondary', 'phase_egress_secondary', 'degree', 'n_knots', 'n_points', 'i'):
        if k in loc: out[k] = _num(loc[k])
    for k in ('pre_eclipse_indices', 'post_eclipse_indices', 'outside_eclipse', 'eclipse_times', 'ingress_unphased', 'egress_unphased'):
        if k in loc: out[k+'_n'] = len(loc[k])
    for k in ('lc_nonprimary','lc_nonsecondary'):
        if k in loc: out[k+'_flux'] = _stats(loc[k].flux)
    if 'bls' in loc:
        out['bls_duration'] = _num(getattr(loc['bls'], 'duration_at_max_power', None))
        if out['bls_duration'] is not None: out['primary_requested_mask_days'] = 4.5*out['bls_duration']
    if 'bls_sec' in loc:
        out['bls_secondary_duration'] = _num(getattr(loc['bls_sec'], 'duration_at_max_power', None))
        if out['bls_secondary_duration'] is not None: out['secondary_requested_mask_days'] = 5.5*out['bls_secondary_duration']
    for k in ('prim_eclipse_mask','sec_eclipse_mask','eclipse_mask'):
        if k in loc and len(loc[k]): out[k+'_fraction'] = float(np.mean(loc[k]))
    if 'errs_arr' in loc:
        errs = _arr(loc['errs_arr']); out['fit_errors_days'] = _stats(errs)
        p = errs[np.isfinite(errs)&(errs>0)]
        if p.size: out['fit_error_ratio'] = float(p.max()/p.min())
    if 'cyc' in loc:
        cyc = _arr(loc['cyc']); out['fit_cycles'] = _stats(cyc)
        out['fit_unique_cycles'] = int(np.unique(cyc[np.isfinite(cyc)]).size)
    # Resolve method in caller if available. Eclipse family is identified from
    # caller's actual source line, not guessed from order of execution.
    f = frame
    while f is not None:
        l = f.f_locals
        if 'methods' in l and 'i' in l:
            try:
                out['method'] = str(l['methods'][int(l['i'])])
                import linecache
                line = linecache.getline(f.f_code.co_filename, f.f_lineno).strip()
                out['caller_line'] = line
                if 'obs_sec' in line or 'err_sec' in line: out['family'] = 'secondary'
                elif 'obs_pri' in line or 'err_pri' in line: out['family'] = 'primary'
                break
            except (IndexError, TypeError, ValueError, KeyError): pass
        f = f.f_back
    return out


TRACE_NAMES = {'find_orbital_period', 'flatten_tess_by_sector', 'prepare_flat_lc',
               'get_secondary_period', 'get_primary_period', 'separate_eclipses',
               '_weighted_rms_and_coeffs', 'compute_oc_and_best_period_new',
               'compute_oc_and_best_period_old', 'load_and_clean_lc',
               '_load_eleanor_lcs', 'select_from_parquet', 'select_paper_style', 'fetch_gaia_astrometry',
               'chain_match', 'fetch_dr3_counterparts', 'fetch_dr2_counterparts',
               'tic_from_dr2_ids', 'match_all', 'count_qlp_products'}


@contextlib.contextmanager
def _trace_calls(enabled, records):
    # Do not replace an active VS Code debugger/other tracing session.
    previous = sys.gettrace()
    if not enabled or previous is not None:
        yield; return
    def trace(frame, event, arg):
        if event == 'call':
            mod = frame.f_globals.get('__name__', '')
            if mod.startswith('eleanor.') and frame.f_code.co_name == '__init__' and type(frame.f_locals.get('self')).__name__ == 'TargetData':
                frame.f_trace_lines = False
                return local
            if (mod.startswith('EBP_sweep') or mod == 'dr4_tic_crossmatch') and frame.f_code.co_name in TRACE_NAMES:
                frame.f_trace_lines = frame.f_code.co_name == 'flatten_tess_by_sector'
                return local
        return None
    def local(frame, event, arg):
        try:
            if frame.f_globals.get('__name__','').startswith('eleanor.'):
                if event == 'return':
                    snap = _eleanor_trace_snapshot(frame)
                    if snap is not None: records.append(snap)
                return local
            if event == 'line' and frame.f_code.co_name == 'flatten_tess_by_sector':
                import linecache
                if 'flat_lc.append(flat_sector_lc)' in linecache.getline(frame.f_code.co_filename,frame.f_lineno):
                    snap=_snapshot(frame)
                    trend=frame.f_locals.get('trend')
                    if trend is not None: snap['trend_flux']=_stats(trend.flux)
                    records.append(dict(event='sector_flatten_completed',**snap))
            elif event == 'exception' and not issubclass(arg[0], (StopIteration, GeneratorExit)):
                records.append(dict(event='internal_exception', **_snapshot(frame), exception=arg[0].__name__, message=str(arg[1])))
            elif event == 'return':
                # Only record failed fits and all important internal period/mask returns.
                name = frame.f_code.co_name
                failed = arg is None or (isinstance(arg, tuple) and len(arg) and isinstance(arg[0], (int,float,np.number)) and arg[0] == 0)
                if name != '_weighted_rms_and_coeffs' or failed:
                    records.append(dict(event='internal_return', **_snapshot(frame), returned_none=arg is None, zero_sentinel=bool(isinstance(arg,tuple) and len(arg) and isinstance(arg[0],(int,float,np.number)) and arg[0]==0)))
        except Exception:
            # Instrumentation must not change the scientific call's behaviour.
            pass
        return local
    sys.settrace(trace)
    try: yield
    finally: sys.settrace(previous)


class Audit:
    def __init__(self, root, echo=True, trace_internal=True):
        self.root = root; self.echo = echo; self.trace_internal = trace_internal
        self.events = []; self.targets = []; self.sectors = []; self.methods = []; self.peaks = []
        self.archive = []; self.crossmatch_rows = []
        self.eleanor_issues = []; self.eleanor_sectors = []; self.eleanor_extractions = []; self.isolated_metrics = []
        self.selected_count = None; self.run_state = 'RUNNING'
        self.log_dir = root / 'logs'; self.log_dir.mkdir(parents=True)
        self.last_trace = []; self.last_log = ''; self.last_failure = None

    def emit(self, tic, stage, status, code='', message='', attempt='baseline', **extra):
        e = dict(timestamp=dt.datetime.now(dt.timezone.utc).isoformat(), tic=tic, attempt=attempt,
                 stage=stage, status=status, code=code, message=str(message),
                 suggestion=SUGGEST.get(code, ''), **extra)
        e = _jsonable(e); self.events.append(e)
        with (self.root/'events.jsonl').open('a', encoding='utf-8') as f: f.write(json.dumps(e, ensure_ascii=False, allow_nan=False)+'\n')
        if status in ('FAIL','WARN','PASS','START','SKIP'):
            print(f'[{tic} | {attempt} | {stage}] {status}' + (f' {code}: {message}' if code or message else ''), flush=True)
        return e

    def run(self, tic, stage, fn, attempt='baseline', default_code='STAGE_EXCEPTION'):
        self.last_failure = None; records = []; self.last_trace = records
        name = re.sub(r'[^a-zA-Z0-9_-]', '_', f'{tic}_{attempt}_{stage}')
        logfile = self.log_dir / (name+'.log'); self.last_log = str(logfile.relative_to(self.root))
        self.emit(tic, stage, 'START', attempt=attempt, log=self.last_log)
        start = time.perf_counter(); caught = []; result = None; error = None; tb = ''; locs = []
        with logfile.open('w', encoding='utf-8') as f:
            with contextlib.redirect_stdout(Tee(sys.stdout,f,self.echo)), contextlib.redirect_stderr(Tee(sys.stderr,f,self.echo)):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('default')
                    try:
                        with _trace_calls(self.trace_internal, records): result = fn()
                    except Exception as exc:
                        error = exc; tb = traceback.format_exc(); print(tb, file=sys.stderr)
                        t = exc.__traceback__
                        while t:
                            try: locs.append(_snapshot(t.tb_frame) | {'line': t.tb_lineno})
                            except Exception: locs.append(_location(t.tb_frame) | {'line': t.tb_lineno})
                            t = t.tb_next
                for w in caught:
                    print(warnings.formatwarning(w.message,w.category,w.filename,w.lineno), end='', file=sys.stderr)
        for wkey, count in Counter((w.category.__name__,str(w.message),w.filename,w.lineno) for w in caught).items():
            cat,msg,file,line=wkey
            self.emit(tic,stage,'INFO','PACKAGE_WARNING',msg,attempt,warning_type=cat,file=file,line=line,count=count,log=self.last_log)
        for r in records:
            self.emit(tic,stage,'INFO','INTERNAL_TRACE',r['event'],attempt,details=r,log=self.last_log)
        elapsed=round(time.perf_counter()-start,3)
        if error is not None:
            code, why = classify(error, records, locs, default_code)
            origin=why if isinstance(why,dict) and 'file' in why else next((v for v in reversed(locs) if 'EBP_sweep' in v.get('file','') or 'dr4_tic_crossmatch' in v.get('file','')),locs[-1] if locs else {})
            self.last_failure=self.emit(tic,stage,'FAIL',code,str(error),attempt,exception_type=type(error).__name__,
                    file=origin.get('file'),function=origin.get('function'),line=origin.get('line'),method=origin.get('method'),family=origin.get('family'),evidence=why,traceback=tb,frames=locs,internal_trace=records,seconds=elapsed,log=self.last_log)
            return False, None
        self.emit(tic,stage,'PASS',attempt=attempt,seconds=elapsed,log=self.last_log)
        return True,result

    def flush(self):
        # Rewrite compact reports after every completed target; JSONL persists each event immediately.
        def save(name,rows,headers):
            df=pd.DataFrame([_jsonable(r) for r in rows]) if rows else pd.DataFrame(columns=headers)
            for col in df.columns:
                if df[col].map(lambda x:isinstance(x,(dict,list))).any():
                    df[col]=df[col].map(lambda x:json.dumps(x,ensure_ascii=False) if isinstance(x,(dict,list)) else x)
            tmp=self.root/(name+'.tmp'); df.to_csv(tmp,index=False); tmp.replace(self.root/name)
        save('targets.csv',self.targets,['tic','status','failure_stage','error_type'])
        save('issues.csv',[e for e in self.events if e['status'] in ('FAIL','WARN') or (e['status']=='SKIP' and e['code'])],['tic','stage','status','code','message','suggestion'])
        save('stages.csv',[e for e in self.events if e['status'] in ('PASS','FAIL','SKIP')],['tic','stage','attempt','status'])
        save('sector_metrics.csv',self.sectors,['tic','stage','sector'])
        save('method_metrics.csv',self.methods,['tic','attempt','method','family'])
        save('period_peaks.csv',self.peaks,['tic','stage','period_days','power'])
        save('archive_products.csv',self.archive,['tic','author','mission'])
        save('eleanor_issues.csv',self.eleanor_issues,['tic','sector','code','message'])
        save('eleanor_sectors.csv',self.eleanor_sectors,['tic','sector','status','issue_codes'])
        save('eleanor_extractions.csv',self.eleanor_extractions,['tic','sector','event'])
        save('isolated_metrics.csv',self.isolated_metrics,['tic','attempt','primary_method','secondary_method'])
        save('crossmatch_audit.csv',self.crossmatch_rows,['source_id','tic_id','status','selected'])
        self.summary()

    def summary(self):
        lines=['DR4 / EBP_sweep diagnostic report','='*50,
               'Computational success does NOT validate apsidal precession or a companion.',
               'Baseline failures are retained even when isolated diagnostic attempts succeed.',
               'All thresholds are screening flags, not rejection criteria or automatic fixes.', '',
               f'Run status: {self.run_state}', f'Targets selected: {self.selected_count}',
               f'Targets completed: {len(self.targets)}', 'Target outcomes: '+str(dict(Counter(r['status'] for r in self.targets))),
               'Baseline first failure stages: '+str(dict(Counter(r.get('failure_stage') for r in self.targets if r.get('failure_stage')))),
               'Issue counts (all attempts; repeated issues are possible):']
        for (stage,code),n in Counter((e['stage'],e['code']) for e in self.events if e['status'] in ('FAIL','WARN')).most_common():
            lines += [f'  {n:4}  {stage} / {code}', '        '+SUGGEST.get(code,'Inspect logs.')]
        n=len(self.targets); successes=sum(r['status'] in ('PASS','NUMERICAL_PASS_REPORT_FAILED') for r in self.targets)
        recovered=sum(r['status']=='FAILED' and bool(r.get('isolated_oc_passed')) for r in self.targets)
        lines += ['', f'Baseline numerical success: {successes}/{n}', f'Additional isolated recoveries: {recovered}/{n}',
                  f'Potential computational recovery: {successes+recovered}/{n}',
                  f'Explicit short-period exclusions: {sum(r.get("error_type")=="PERIOD_SHORT_EXCLUDED" for r in self.targets)}',
                  f'eleanor attempts: {sum(bool(r.get("eleanor_attempted")) for r in self.targets)}',
                  'eleanor issue counts (not unique targets): '+str(dict(Counter(e['code'] for e in self.eleanor_issues))), '', 'Target-by-target:']
        for r in self.targets:
            lines.append(f"{r['tic']}: {r['status']} | source={r.get('source','unknown')} | {r.get('failure_stage','')} | {r.get('error_type','')} | isolated O-C passed={r.get('isolated_oc_passed', '')}")
        (self.root/'summary.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def classify(exc, trace, frames, fallback):
    if isinstance(exc, StageFailure):
        if exc.code=='ECLIPSE_SEPARATION_FAILED':
            for r in reversed(trace):
                if not r.get('zero_sentinel'): continue
                if r['function']=='get_secondary_period' and r.get('lc_nonprimary_flux',{}).get('finite')==0:
                    return 'PRIMARY_MASK_REMOVES_ALL',r
                if r['function']=='get_primary_period':
                    if r.get('lc_nonsecondary_flux',{}).get('finite')==0: return 'SECONDARY_MASK_REMOVES_ALL',r
                    n=r.get('small_window_size'); a=r.get('pre_eclipse_indices_n'); b=r.get('post_eclipse_indices_n')
                    if n is not None and a is not None and b is not None and min(a,b)<n: return 'SECONDARY_WINDOW_INSUFFICIENT',r
        if exc.code=='PERIOD_NOT_FOUND':
            for r in reversed(trace):
                if r.get('function')=='find_orbital_period' and r.get('event')=='internal_return':
                    p=r.get('P_correct'); lo=r.get('minP'); hi=r.get('maxP')
                    if p is not None and p < .5: return 'PERIOD_SHORT_EXCLUDED',r
                    if lo is not None and hi is not None and lo>=hi: return 'PERIOD_BOUNDS_INVALID',r
                    return exc.code,r
        if exc.code=='ECLIPSE_SEPARATION_FAILED':
            for r in reversed(trace):
                if r.get('zero_sentinel') and r.get('function') in ('get_primary_period','get_secondary_period'): return exc.code,r
        return exc.code, 'Explicit return-value validation; inspect internal trace for cause.'
    msg=str(exc).lower()
    origin=next((r for r in reversed(frames) if 'EBP_sweep' in r.get('file','')),frames[-1] if frames else {})
    if 'empty period grid' in msg: return 'PERIOD_GRID_EMPTY',origin
    if fallback=='TIMING_FAILED':
        if isinstance(exc,IndexError) and ('ingress_unphased_n' in origin or 'egress_unphased_n' in origin): return 'TIMING_SPLINE_INSUFFICIENT',origin
        if isinstance(exc,UnboundLocalError): return 'TIMING_UNINITIALIZED_VARIABLE',origin
        if isinstance(exc,TypeError) and 'int' in msg and 'iterable' in msg: return 'TIMING_RETURN_TYPE',origin
    if fallback=='PLOT_FAILED' and 'alpha' in msg and 'nan' in msg: return 'PLOT_SINGLE_SECTOR',origin
    if isinstance(exc,np.linalg.LinAlgError) and ('singular' in msg or 'svd' in msg):
        return 'REGRESSION_SINGULAR', next((r for r in reversed(frames) if r.get('function')=='_weighted_rms_and_coeffs'),frames[-1] if frames else {})
    if 'duration' in msg and 'period' in msg:
        for r in reversed(frames):
            p=r.get('P'); d=max(r.get('primary_requested_mask_days') or 0,r.get('secondary_requested_mask_days') or 0)
            if p and d>=p: return 'MASK_EXCEEDS_PERIOD',r
    return fallback, origin


def inspect_lc(audit,tic,stage,lc):
    if lc is None or len(lc)==0: raise StageFailure('NO_LIGHT_CURVE','No light curve or empty light curve')
    flux=_arr(lc.flux).ravel(); t=_arr(lc.time).ravel(); sec=np.asarray(lc.sector)
    if sec.ndim==0: sec=np.repeat(sec,len(flux))
    sec=sec.ravel()
    if not len(t)==len(flux)==len(sec): raise StageFailure('NO_LIGHT_CURVE','Time, flux and sector arrays have different lengths')
    try: err=_arr(lc.flux_err).ravel()
    except (AttributeError,TypeError,ValueError): err=None
    if err is not None and len(err)!=len(flux): err=None
    overall=_stats(flux); metrics=[]
    # Missing sector labels are retained in a separate group, not silently discarded.
    labels=np.array([str(_sector_number(v)) if _sector_number(v) is not None else 'unknown' for v in sec])
    for label in sorted(set(labels),key=lambda x:(x=='unknown',int(x) if x!='unknown' else 0)):
        ix=labels==label; f=flux[ix]; tt=t[ix]; z=_stats(f); valid=np.isfinite(f)&np.isfinite(tt); q=tt[np.isfinite(tt)]; dif=np.diff(q)
        finite_f=f[valid]; finite_t=tt[valid]; order=np.argsort(finite_t); sf=finite_f[order]; st=finite_t[order]
        sd=np.diff(sf); td=np.diff(st); positive=td>0
        cadence=float(np.median(td[positive])) if positive.any() else None
        adjacent=positive & (td<=3*cadence) if cadence is not None else positive
        jumps=sd[adjacent]; scatter=float(1.4826*np.median(np.abs(jumps-np.median(jumps)))/np.sqrt(2)) if jumps.size else None
        row=dict(tic=tic,stage=stage,sector=label,**z,finite_time_flux_pairs=int(valid.sum()),nonfinite_times=int((~np.isfinite(tt)).sum()),
                 baseline_days=float(np.ptp(q)) if q.size else None,duplicate_times=int(q.size-np.unique(q).size),nonincreasing_steps=int((dif<=0).sum()),
                 cadence_median_minutes=float(cadence*1440) if cadence is not None else None,point_to_point_scatter=scatter,
                 relative_robust_scatter=scatter/abs(z['median']) if scatter is not None and z.get('median') not in (None,0) else None)
        if err is not None:
            ee=err[ix]; row['flux_error_stats']=_stats(ee); row['invalid_flux_errors']=int((valid&(~np.isfinite(ee)|(ee<=0))).sum())
        metrics.append(row); audit.sectors.append(row)
        if not valid.any(): audit.emit(tic,stage,'WARN','PHOTOMETRY_SECTOR_EMPTY',f'Sector {label}: no finite time/flux pairs',details=row)
        if z['nonfinite'] or row['nonfinite_times']: audit.emit(tic,stage,'WARN','PHOTOMETRY_NONFINITE',f'Sector {label}: nonfinite photometry/time values',details=row)
        if z.get('negative',0) or z.get('max',1)>5 or z.get('min',1)<0 or abs(z.get('median',1)-1)>0.5:
            audit.emit(tic,stage,'WARN','PHOTOMETRY_EXTREME',f'Sector {label}: unusual normalised flux (screening flag)',details=row)
        if row['nonincreasing_steps']: audit.emit(tic,stage,'WARN','TIME_GRID',f'Sector {label}: duplicate or out-of-order times',details=row)
        if row.get('relative_robust_scatter') is not None and row['relative_robust_scatter']>.05:
            audit.emit(tic,stage,'WARN','PHOTOMETRY_NOISY',f'Sector {label}: point-to-point scatter >5% of median (heuristic)',details=row)
        if row.get('invalid_flux_errors'): audit.emit(tic,stage,'WARN','PHOTOMETRY_INVALID_ERRORS',f'Sector {label}: {row["invalid_flux_errors"]} invalid flux uncertainties',details=row)
    good=np.isfinite(flux)&np.isfinite(t)
    if not good.any(): raise StageFailure('NO_LIGHT_CURVE','No finite time/flux pairs')
    return dict(n=int(len(lc)),sectors=[x['sector'] for x in metrics],baseline_days=float(np.ptp(t[good])),flux=overall,sector_metrics=metrics)


def inspect_period(audit,tic,stage,p,res,gaia_period=None):
    if not _valid_period(p) or res is None: raise StageFailure('PERIOD_NOT_FOUND','Period search returned no positive finite period/result')
    data=dict(period_days=float(p),epoch=_num(getattr(res,'T0',None)),duration_days=_num(getattr(res,'duration',None)),sde=_num(getattr(res,'SDE',None)))
    try:
        x=_arr(res.periods).ravel(); y=_arr(res.power).ravel()
        if x.size!=y.size: raise ValueError('periodogram arrays differ in length')
        good=np.isfinite(x)&np.isfinite(y); x=x[good]; y=y[good]
    except (AttributeError,TypeError,ValueError) as exc:
        audit.emit(tic,stage,'WARN','INTERNAL_DIAGNOSTIC_FAILED',f'Periodogram metrics unavailable: {exc}')
        x=y=np.array([])
    if x.size>2:
        ix=np.argsort(x); x=x[ix]; y=y[ix]; span=float(x[-1]-x[0]); edge=min(abs(p-x[0]),abs(p-x[-1]))
        data.update(search_min_days=float(x[0]),search_max_days=float(x[-1]),edge_fraction=edge/span if span else None)
        if span and edge/span<=.02: audit.emit(tic,stage,'WARN','PERIOD_BOUNDARY','Selected period within outer 2% of search grid',details=data)
        peaks=np.flatnonzero((y[1:-1]>=y[:-2])&(y[1:-1]>=y[2:]))+1
        peaks=np.unique(np.r_[peaks,int(np.argmax(y))]); peaks=peaks[np.argsort(y[peaks])[::-1]][:10]
        top=float(y[peaks[0]])
        for rank,j in enumerate(peaks,1):
            audit.peaks.append(dict(tic=tic,stage=stage,rank=rank,period_days=float(x[j]),power=float(y[j]),power_ratio_to_max=float(y[j]/top) if top>0 else None,offset_days=float(x[j]-p)))
        if len(peaks)>1 and top>0 and y[peaks[1]]>=.85*top:
            audit.emit(tic,stage,'WARN','PERIOD_COMPETING_PEAKS','Second local maximum >=85% of strongest power; not proof of aliasing',details={'periods_days':x[peaks[:3]].tolist(),'power':y[peaks[:3]].tolist()})
    if _valid_period(gaia_period):
        frac=abs(float(p)-float(gaia_period))/float(gaia_period); data['gaia_relative_difference']=frac
        if frac>.01: audit.emit(tic,stage,'WARN','GAIA_PERIOD_DISAGREEMENT',f'TESS and DR4 periods differ by {frac:.2%}',details=data)
    audit.emit(tic,stage,'INFO','PERIOD_METRICS',details=data)
    return data


def inspect_times(audit,tic,attempt,arrays,methods,periods):
    obs_pri,obs_sec,err_pri,err_sec=arrays
    for i,m in enumerate(methods):
        for family,obs,errs,p in [('primary',obs_pri[i],err_pri[i],periods[0]),('secondary',obs_sec[i],err_sec[i],periods[1])]:
            t=_arr(obs).ravel(); e=_arr(errs).ravel()
            if len(t)!=len(e): raise StageFailure('TIMING_FAILED',f'{m} {family}: time/error arrays differ in length')
            valid=np.isfinite(t)&np.isfinite(e)&(e>0); v=e[valid]; tt=t[valid]
            r=dict(tic=tic,attempt=attempt,method=str(m),family=family,n=int(t.size),finite_times=int(np.isfinite(t).sum()),valid_pairs=int(valid.sum()),
                   invalid_errors_for_finite_time=int((np.isfinite(t)&(~np.isfinite(e)|(e<=0))).sum()),
                   zero_errors_for_finite_time=int((np.isfinite(t)&(e==0)).sum()),
                   negative_errors_for_finite_time=int((np.isfinite(t)&(e<0)).sum()),
                   unique_cycles_estimate=int(np.unique(np.rint((tt-tt.min())/p)).size) if tt.size else 0)
            if v.size:
                k=np.flatnonzero(valid)[np.argmin(v)]; ratio=float(v.max()/v.min()); median=float(np.median(v));
                r.update(min_error_s=float(v.min()*DAY_S),median_error_s=median*DAY_S,max_error_s=float(v.max()*DAY_S),
                         error_ratio=ratio,min_error_index=int(k),min_error_eclipse_btjd=float(t[k]),
                         median_to_min_ratio=float(median/v.min()))
                if ratio>=1e6 or median/v.min()>=1e4:
                    audit.emit(tic,'06_timing','WARN','TIMING_EXTREME_WEIGHTS',f'{m} {family}: uncertainty ratio {ratio:.3g}',attempt,details=r)
            if r['valid_pairs']<3 or r['unique_cycles_estimate']<3:
                audit.emit(tic,'06_timing','WARN','TIMING_TOO_FEW',f'{m} {family}: fewer than 3 usable distinct cycles',attempt,details=r)
            if r['invalid_errors_for_finite_time']:
                audit.emit(tic,'06_timing','WARN','TIMING_INVALID_ERRORS',f'{m} {family}: invalid timing uncertainties',attempt,details=r)
            audit.methods.append(r)


def validate_oc(oc,methods):
    if not isinstance(oc,dict): raise StageFailure('OC_FAILED','O-C returned no dictionary')
    try:
        i=int(oc['best_index_primary']); j=int(oc['best_index_secondary'])
        if not (0<=i<len(methods) and 0<=j<len(methods)): raise ValueError('Invalid selected method index')
        p=float(oc['P_primary_new']); q=float(oc['P_secondary_new']); a=float(oc['pri_uncerts'][i]); b=float(oc['sec_uncerts'][j])
        if not all(_valid_period(v) for v in (p,q,a,b)): raise ValueError('Nonfinite/nonpositive period or uncertainty')
    except (KeyError,TypeError,ValueError,IndexError) as e: raise StageFailure('OC_INVALID',str(e)) from e
    d=(p-q)*DAY_S; err=float(np.hypot(a,b)*DAY_S)
    if not np.isfinite(d) or not np.isfinite(err) or err<=0: raise StageFailure('OC_INVALID','Nonfinite derived period difference or uncertainty')
    return dict(primary_method=str(methods[i]),secondary_method=str(methods[j]),p_primary_days=p,p_secondary_days=q,
                p_primary_err_s=a*DAY_S,p_secondary_err_s=b*DAY_S,delta_p_s=d,delta_p_err_s_independent=err,
                delta_p_sigma_independent=abs(d)/err,bi_pri=i,bi_sec=j)


# Diagnostic-only classification. No new extraction or automatic repair.
ELEANOR_PATTERNS = [
    ('ELEANOR_METADATA_MISSING', r'cadences_s\d+\.txt.*(?:not found|no such file)|metadata[/\\].*(?:not found|no such file)|metadata.*(?:missing|not found)'),
    ('ELEANOR_SECTOR_UNSUPPORTED', r"sector (?:isn't|is not) available|sector.*not (?:yet )?supported|sector.*not available yet"),
    ('ELEANOR_CBV_FALLBACK', r'loading CBV|zeros for CBV|eleanorpath'),
    ('ELEANOR_CADENCE_MISMATCH', r'cadences mismatch|cadence.*mismatch|quality flags.*(?:mismatch|length)|ffiindex.*mismatch'),
    ('ELEANOR_FILE_HANDLE', r'unclosed file'),
    ('ELEANOR_COVERAGE_UNCERTAIN', r'target is not observed by TESS|eleanor\.Update\(\)|not on silicon|not observed in any sector'),
    ('ELEANOR_NETWORK', r'timed? ?out|timeout|connection (?:reset|refused|aborted)|HTTP(?:Error|\s+error|\s+status)|\b(?:403|429|502|503|504)\b.*(?:error|response)|MaxRetryError|SSL error'),
    ('ELEANOR_CUTOUT_FAILED', r'(?:tesscut|postcard|cutout|fits).*(?:failed|not found|corrupt|invalid|error|no such file)'),
    ('ELEANOR_EXTRACTION_FAILED', r'eleanor extraction failed'),
    ('ELEANOR_QUALITY_EMPTY', r'no (?:good|valid|usable) (?:cadences|points|data)|all .*quality.*(?:removed|masked|rejected)'),
    ('ELEANOR_NORMALIZATION', r'zero.centered|divide the light curve by a value close to zero|normaliz.*(?:zero|nonfinite|negative)'),
    ('ELEANOR_NONFINITE_INPUT', r'input data contains invalid values|all.nan slice|mean of empty slice'),
    ('ELEANOR_APERTURE_BACKGROUND', r'(?:aperture|background|centroid|psf).*(?:failed|invalid|not found|error|empty)'),
    ('ELEANOR_ARRAY_SHAPE', r'could not broadcast|shape mismatch|boolean index did not match|operands could not be broadcast'),
    ('ELEANOR_DEPENDENCY', r'ImportError|ModuleNotFoundError|unexpected keyword argument|has no attribute'),
]


def _sector_number(value):
    try:
        n = float(value)
        return int(n) if np.isfinite(n) and n.is_integer() and n > 0 else None
    except (TypeError, ValueError, OverflowError):
        return None


def _log_sector(line):
    # Only attach sector identifiers actually stated on this line, or in a path.
    match = re.search(r'\bsector\s+(\d+)\b|(?:metadata[/\\]s|cadences_s|target_s|tess-s)(\d{1,4})\b', line, re.I)
    return int(next(x for x in match.groups() if x is not None)) if match else None


def _eleanor_log_events(log):
    seen = set()
    for line in log.splitlines():
        line = line.strip()
        if not line or line.startswith(('warnings.warn(', 'raise ', 'File "')):
            continue
        sector = _log_sector(line)
        camera = re.search(r'\bcamera\s+(\d+)', line, re.I)
        ccd = re.search(r'\bCCD\s+(\d+)', line, re.I)
        codes = [code for code, pattern in ELEANOR_PATTERNS if re.search(pattern, line, re.I)]
        if re.search(r'eleanor sector\s+\d+\s+failed', line, re.I):
            codes.append('ELEANOR_SECTOR_FAILED')
        # Specific CBV fallback is not a separate generic dependency failure.
        if 'ELEANOR_CBV_FALLBACK' in codes and 'ELEANOR_DEPENDENCY' in codes:
            codes.remove('ELEANOR_DEPENDENCY')
        for code in codes:
            key = (code, sector, line)
            if key in seen:
                continue
            seen.add(key)
            detail = dict(code=code, sector=sector, camera=int(camera[1]) if camera else None,
                          ccd=int(ccd[1]) if ccd else None, message=line, evidence_source='download_log')
            counts = re.search(r'TPF\s*\((\d+)\).*?(?:ffiindex|flags)\s*\((\d+)\)', line, re.I)
            if counts:
                detail.update(postcard_cadences=int(counts[1]), metadata_cadences=int(counts[2]),
                              cadence_difference=int(counts[1])-int(counts[2]))
            yield detail


def _eleanor_trace_snapshot(frame):
    """Inspect already-created objects only; do not download or run extraction again."""
    obj = frame.f_locals.get('self')
    if obj is None:
        return None
    # __dict__ avoids invoking properties that may trigger I/O.
    d = getattr(obj, '__dict__', {})
    source = d.get('source', d.get('source_info', d.get('star')))
    sd = getattr(source, '__dict__', {})
    sector = _sector_number(d.get('sector', sd.get('sector', frame.f_locals.get('sector'))))
    out = dict(event='eleanor_extraction_snapshot', **_location(frame), sector=sector)
    for name in ('camera','ccd'):
        out[name] = _num(d.get(name, sd.get(name)))
    arrays = {}
    for name in ('time','raw_flux','corr_flux','pca_flux','psf_flux','flux_err','quality','flux_bkg','background','centroid_x','centroid_y'):
        val = d.get(name)
        if val is None:
            continue
        try:
            v = _arr(val).ravel()
            arrays[name] = v
            out[name] = _stats(v)
        except (TypeError, ValueError):
            continue
    if 'quality' in arrays:
        q = arrays['quality']; valid = np.isfinite(q)
        out['quality_zero_n'] = int((valid & (q == 0)).sum())
        out['quality_nonzero_n'] = int((valid & (q != 0)).sum())
        out['quality_zero_fraction'] = float(out['quality_zero_n']/q.size) if q.size else None
        for name in ('raw_flux','corr_flux','pca_flux','psf_flux'):
            if name in arrays and arrays[name].size == q.size:
                out[name+'_quality_zero'] = _stats(arrays[name][valid & (q == 0)])
    # Actual pipeline quality filtering may differ from quality == 0.
    return out


def inspect_eleanor(a,tic,row,log,lcm,records):
    stage='03_download_clean'
    source=_source_from_log(log)
    row['source']=source
    if source!='eleanor_attempted':
        return
    a.emit(tic,stage,'WARN','ELEANOR_FALLBACK','Pipeline attempted eleanor; successful extraction and cleaned coverage are recorded separately')
    identified=set()
    for hit in re.findall(r'Found star in Sector\(s\)\s+([\d \t,]+)',log,re.I):
        identified.update(int(x) for x in re.findall(r'\d+',hit))
    loaded={v for x in (lcm or {}).get('sectors',[]) if (v:=_sector_number(x)) is not None}
    findings=list(_eleanor_log_events(log))
    failed={e['sector'] for e in findings if e['code']=='ELEANOR_SECTOR_FAILED' and e['sector'] is not None}
    row.update(eleanor_identified_sectors=';'.join(map(str,sorted(identified))),
               eleanor_failed_sectors=';'.join(map(str,sorted(failed))),
               eleanor_cleaned_sectors=';'.join(map(str,sorted(loaded))),
               eleanor_missing_identified_sectors=';'.join(map(str,sorted(identified-loaded))),
               eleanor_cleaned_n_sectors=len(loaded),eleanor_attempted=True)
    snapshots=[r for r in records if r.get('event')=='eleanor_extraction_snapshot']
    for r in snapshots:
        a.eleanor_extractions.append(dict(tic=tic,**r))
        sec=r.get('sector')
        for name in ('raw_flux','corr_flux','pca_flux','psf_flux'):
            z=r.get(name)
            if not z: continue
            if z.get('nonfinite',0) or z.get('negative',0) or z.get('finite',0)==0:
                findings.append(dict(code='ELEANOR_RAW_FLUX_QUALITY',sector=sec,message=f'{name}: negative/nonfinite/empty extraction values',evidence_source='TargetData snapshot',details=z))
        if r.get('quality_zero_n')==0:
            findings.append(dict(code='ELEANOR_QUALITY_EMPTY',sector=sec,message='No quality==0 cadences in extraction (not necessarily the pipeline bitmask)',evidence_source='TargetData snapshot'))
        lengths={k:r[k]['n'] for k in ('time','raw_flux','corr_flux','quality') if isinstance(r.get(k),dict)}
        if len(set(lengths.values()))>1:
            findings.append(dict(code='ELEANOR_ARRAY_SHAPE',sector=sec,message='Extracted array lengths differ',evidence_source='TargetData snapshot',details=lengths))
    for e in findings:
        a.eleanor_issues.append(dict(tic=tic,**e))
        a.emit(tic,stage,'WARN',e['code'],e['message'],details=e,log=a.last_log)
    by_sector={_sector_number(z['sector']):z for z in (lcm or {}).get('sector_metrics',[])}
    for sec in sorted(identified|loaded|failed|{e['sector'] for e in findings if e.get('sector') is not None}):
        metric=by_sector.get(sec,{})
        status='LOADED' if sec in loaded else ('EXPLICIT_FAILURE' if sec in failed else 'NOT_IN_CLEANED_LC')
        codes=sorted({e['code'] for e in findings if e.get('sector')==sec})
        a.eleanor_sectors.append(dict(tic=tic,sector=sec,status=status,identified=sec in identified,
                                     explicit_failure=sec in failed,loaded=sec in loaded,issue_codes=';'.join(codes),
                                     n_clean=metric.get('n'),finite_time_flux_pairs=metric.get('finite_time_flux_pairs'),
                                     baseline_days=metric.get('baseline_days'),negative_flux=metric.get('negative'),
                                     relative_robust_scatter=metric.get('relative_robust_scatter'),clean_metrics=metric or None))
    if identified-loaded:
        a.emit(tic,stage,'WARN','ELEANOR_PARTIAL_COVERAGE',f'Identified sectors absent from cleaned curve: {sorted(identified-loaded)} (may include requested bounds, skipped/failed sectors or quality filtering)',details=dict(identified=sorted(identified),loaded=sorted(loaded),explicit_failures=sorted(failed)))
    row['eleanor_issue_codes']=';'.join(sorted({e['code'] for e in findings}))
    row['eleanor_extraction_snapshots']=len(snapshots)
    row['eleanor_outcome']='CLEANED_LC_RETURNED' if lcm else 'NO_USABLE_CLEANED_LC'


def _source_from_log(text):
    # Source evidence from pipeline messages, not inferred from availability.
    if re.search(r'trying eleanor|eleanor sector|eleanor extraction failed|Found star in Sector\(s\)',text,re.I): return 'eleanor_attempted'
    hit=re.findall(r'Downloading\s+(TESS-SPOC|SPOC|QLP)\s+light curve',text,re.I)
    return '+'.join(dict.fromkeys(h.upper() for h in hit)) if hit else 'unknown'


def diagnose_dr4(parquet_path=None, *, n=50, selection='all', g_min=None, g_max=None,
                 seed=42, crossmatch_kwargs=None, matches_csv=None, tic_list=None,
                 max_tics=None, output_dir='DR4_diagnostics', quality_bitmask='hardest',
                 sector_bounds=(None,None), methods=METHODS, epoch_width=.2,
                 archive_probe=True, isolate_methods=True, make_plots=True,
                 make_pdf=True, echo=True, trace_internal=True, get_single_best_method=None,
                 ffi_probe=False):
    """Run a fresh, sequential diagnostic batch. Returns dict of DataFrames + output path.

    Choose exactly one input: parquet_path (calls your crossmatch), matches_csv
    (reuses saved matches, respects crossmatch status but cannot reconstruct all
    original eligibility filters; pass crossmatch_kwargs to reapply QLP/baseline),
    or tic_list (known controls). n is the number of Gaia sources sampled BEFORE
    crossmatch; max_tics caps the number of eligible unique TICs tested AFTER it.
    Default selection is unbounded random sampling, seed 42. Magnitude metadata is
    retained for interpretation only. Legacy g_min/g_max must be None. 'paper'
    retains only non-magnitude paper-style criteria. No QLP availability cut.
    For eleanor-inclusive tests leave check_tess=False (crossmatch otherwise filters
    out targets without QLP). No automatic period/mask/uncertainty corrections.
    Full baseline methods run together first; on timing/O-C failure isolated
    attempts test each method independently; never replace the original outcome.
    get_single_best_method=None preserves installed function's default; set False
    to reproduce the tutorial's explicit choice, or True for a single shared method.
    """
    if selection not in ('all','magnitude','paper'): raise ValueError('selection must be all or paper')
    opts=dict(crossmatch_kwargs or {})
    if any(v is not None for v in (g_min,g_max,opts.get('g_min'),opts.get('g_max'),opts.get('paper_g_max'))):
        raise ValueError('Magnitude bounds are disabled; remove g_min/g_max/paper_g_max')
    if opts.get('mode','random')!='random' or opts.get('check_tess'):
        raise ValueError('Unbounded run requires random sampling and check_tess=False to include eleanor')
    if opts.get('min_baseline_days') is not None:
        raise ValueError('min_baseline_days uses QLP-only coverage; cannot apply it in an eleanor-inclusive run')
    if sum(v is not None for v in (parquet_path,matches_csv,tic_list))!=1:
        raise ValueError('Provide exactly one of parquet_path, matches_csv or tic_list')
    methods=list(methods)
    if tic_list is not None:
        if isinstance(tic_list,str): raise ValueError('tic_list must be a sequence of TIC identifiers, not one string')
        tic_list=list(tic_list)
    if not methods or len(set(methods))!=len(methods) or any(m not in METHODS for m in methods): raise ValueError('methods must be unique members of '+str(METHODS))
    if max_tics is not None and (not isinstance(max_tics,(int,np.integer)) or max_tics<1): raise ValueError('max_tics must be positive')
    if n is not None and (not isinstance(n,(int,np.integer)) or n<1): raise ValueError('n must be positive or None')
    if not np.isfinite(epoch_width) or epoch_width<=0: raise ValueError('epoch_width must be positive and finite')
    root=Path(output_dir).expanduser().resolve()/dt.datetime.now().strftime('run_%Y%m%d_%H%M%S_%f'); root.mkdir(parents=True)
    audit=Audit(root,echo,trace_internal)
    old_output=None; config=None
    params=dict(parquet_path=parquet_path,matches_csv=matches_csv,tic_list=tic_list,n=n,selection=selection,g_min=g_min,g_max=g_max,seed=seed,
                max_tics=max_tics,quality_bitmask=quality_bitmask,sector_bounds=sector_bounds,methods=list(methods),epoch_width=epoch_width,
                archive_probe=archive_probe,isolate_methods=isolate_methods,make_plots=make_plots,make_pdf=make_pdf,trace_internal=trace_internal,
                get_single_best_method=get_single_best_method,ffi_probe=ffi_probe,crossmatch_kwargs=crossmatch_kwargs or {})
    versions={}
    for pkg in ('EBP_sweep','numpy','pandas','lightkurve','astropy','astroquery','transitleastsquares','eleanor','fpdf2','duckdb'):
        try: versions[pkg]=md.version(pkg)
        except md.PackageNotFoundError: versions[pkg]='not found as distribution'
    manifest=dict(diagnostic_version=DIAGNOSTIC_VERSION,run_state='RUNNING',parameters=params,python=sys.executable,python_version=sys.version,platform=platform.platform(),versions=versions,
                  trace_available=sys.gettrace() is None,screening_thresholds={'period_edge_fraction':.02,'competing_peak_power_ratio':.85,'gaia_period_difference':.01,'timing_error_ratio':1e6,'median_to_min_error_ratio':1e4,'minimum_cycles_flag':3,'shallow_depth_proxy':.02,'relative_point_to_point_scatter':.05})
    def write_manifest(): (root/'manifest.json').write_text(json.dumps(_jsonable(manifest),indent=2,ensure_ascii=False,allow_nan=False))
    write_manifest(); print('Diagnostic output:',root,flush=True)
    try:
        def imports():
            import EBP_sweep
            from EBP_sweep import config,periods,timing,plotting,reporting
            from EBP_sweep.io import load_and_clean_lc
            return EBP_sweep,config,periods,timing,plotting,reporting,load_and_clean_lc
        ok,mods=audit.run('RUN','00_imports',imports)
        if not ok: audit.run_state='FAILED'; return _result(audit)
        package,config,periods,timing,plotting,reporting,loader=mods
        old_output=config.OUTPUT_DIR; config.OUTPUT_DIR=str(root/'pipeline_outputs')
        manifest['package_file']=getattr(package,'__file__',None)
        manifest['signatures']={f.__name__:str(inspect.signature(f)) for f in (loader,periods.find_orbital_period,periods.prepare_flat_lc,periods.separate_eclipses,timing.compute_eclipse_times,timing.compute_oc_and_best_period)}
        manifest['source_files']={m.__name__:getattr(m,'__file__',None) for m in (periods,timing,plotting,reporting)}
        try: manifest['source_files']['EBP_sweep.io']=inspect.getsourcefile(loader)
        except (TypeError,OSError): pass
        manifest['source_sha256']={}
        for name,path in manifest['source_files'].items():
            try: manifest['source_sha256'][name]=hashlib.sha256(Path(path).read_bytes()).hexdigest()
            except (OSError,TypeError): pass
        write_manifest()
        if trace_internal and sys.gettrace() is not None: audit.emit('RUN','00_imports','WARN','INTERNAL_DIAGNOSTIC_FAILED','Active debugger/tracer detected; internal tracing disabled, outer traceback still captured')
        matches=None
        if tic_list is None:
            opts=dict(crossmatch_kwargs or {})
            def get_matches():
                import dr4_tic_crossmatch as cm
                from dr4_tic_crossmatch import crossmatch,load_matches,GOOD_STATUSES
                if matches_csv is not None:
                    a_message='Saved CSV may contain historical magnitude/product cuts; cannot undo them.'
                    audit.emit('RUN','01_crossmatch','WARN','CROSSMATCH_LEGACY_CSV',a_message)
                    df=load_matches(matches_csv); good=df['status'].isin(GOOD_STATUSES|({'ambiguous'} if opts.get('include_ambiguous') else set()))
                    if opts.get('check_tess'):
                        good &= pd.to_numeric(df['n_qlp_products'],errors='coerce').fillna(0)>0
                        if opts.get('min_baseline_days') is not None: good &= pd.to_numeric(df['tess_baseline_days'],errors='coerce').fillna(0)>=opts['min_baseline_days']
                    if opts.get('min_parallax') is not None: good &= pd.to_numeric(df['parallax'],errors='coerce')>opts['min_parallax']
                    return df,df.loc[good,'tic_id'].dropna().unique().tolist()
                if getattr(cm,'UNBOUNDED_SELECTION_VERSION',0)<2:
                    raise RuntimeError('Install the companion unbounded dr4_tic_crossmatch.py and restart the kernel; old helper may reintroduce magnitude cuts.')
                args=dict(n=n,selection='all' if selection=='magnitude' else selection,g_min=None,g_max=None,paper_g_max=None,mode='random',seed=seed,check_tess=False,mag_tol=None)
                args.update(opts)
                # Recheck effective values after overrides.
                if any(args.get(k) is not None for k in ('g_min','g_max','paper_g_max')) or args.get('mode')!='random' or args.get('check_tess'):
                    raise ValueError('Crossmatch overrides must not restore magnitude or QLP cuts')
                args['out_csv']=str(root/'crossmatch_full.csv')
                args.setdefault('cache_path',str(root.parent/'tic_candidates_cache.pkl'))
                manifest['effective_crossmatch_kwargs']=args; write_manifest()
                return crossmatch(str(parquet_path),**args)
            ok,got=audit.run('RUN','01_crossmatch',get_matches,default_code='CROSSMATCH_EXCEPTION')
            if not ok: audit.run_state='FAILED'; return _result(audit)
            matches,tic_list=got
        # Exact TIC strings, no digit-length assumption; invalid entries explicitly logged.
        selected=[]
        for t in tic_list:
            if isinstance(t,(int,np.integer)) or (isinstance(t,str) and t.strip().isdigit()): t='TIC '+str(t).strip()
            if not isinstance(t,str) or not re.fullmatch(r'TIC\s+\d+',t.strip(),re.I):
                audit.emit(str(t),'01_crossmatch','SKIP','CROSSMATCH_REJECTED','Invalid TIC identifier format'); continue
            t='TIC '+t.split()[-1]
            if t not in selected: selected.append(t)
        eligible=set(selected)
        if max_tics is not None and len(selected)>max_tics:
            # Deterministic random subsample after crossmatching.
            selected=np.random.default_rng(seed).choice(selected,size=max_tics,replace=False).tolist()
        chosen=set(selected)
        if matches is not None:
            for row in matches.to_dict('records'):
                # pandas nullable Int64 -> Python ints, preserve Gaia identifiers as strings in report.
                for k in ('source_id','dr3_source_id','dr2_source_id'):
                    if k in row: row[k]=None if pd.isna(row[k]) else str(row[k])
                tic=row.get('tic_id'); row['eligible']=isinstance(tic,str) and tic in eligible; row['selected']=isinstance(tic,str) and tic in chosen
                audit.crossmatch_rows.append(row)
                if not row['eligible']:
                    audit.emit(str(tic),'01_crossmatch','SKIP','CROSSMATCH_REJECTED',f"Not eligible: {row.get('status')} (may be an intentional selection cut)",details={'source_id':row.get('source_id'),'chain_failed_stage':row.get('chain_failed_stage')})
                elif row['selected']:
                    if row.get('status') in ('chain_unverified','ambiguous'): audit.emit(tic,'01_crossmatch','WARN','CROSSMATCH_UNVERIFIED',str(row.get('status')))
                    if row.get('dup_tic') is True: audit.emit(tic,'01_crossmatch','WARN','DUPLICATE_TIC','Multiple DR4 sources share this TIC')
        manifest['eligible_unique_tics']=len(eligible); manifest['selected_tics']=selected; audit.selected_count=len(selected); write_manifest()
        audit.flush()
        if not selected: audit.emit('RUN','01_crossmatch','WARN','CROSSMATCH_REJECTED','No eligible TICs to test'); audit.run_state='NO_ELIGIBLE_TARGETS'; return _result(audit)
        print(f'Testing {len(selected)} of {len(eligible)} eligible unique TICs',flush=True)
        for index,tic in enumerate(selected,1):
            print(f'\n===== TARGET {index}/{len(selected)}: {tic} =====',flush=True)
            meta=[r for r in audit.crossmatch_rows if r.get('tic_id')==tic and r.get('selected')]
            config.OUTPUT_DIR=str(root/'pipeline_outputs'/tic.replace(' ','_'))
            Path(config.OUTPUT_DIR).mkdir(parents=True,exist_ok=True)
            try:
                _one(audit,tic,meta,periods,timing,plotting,reporting,loader,quality_bitmask,sector_bounds,list(methods),epoch_width,archive_probe,isolate_methods,make_plots,make_pdf,get_single_best_method,ffi_probe)
            except Exception as exc:
                audit.emit(tic,'diagnostic_runner','FAIL','INTERNAL_DIAGNOSTIC_FAILED',str(exc),exception_type=type(exc).__name__,traceback=traceback.format_exc())
                audit.targets.append(dict(tic=tic,status='DIAGNOSTIC_ERROR',failure_stage='diagnostic_runner',error_type=type(exc).__name__))
            finally: audit.flush()
        audit.run_state='COMPLETE'
        return _result(audit)
    except (KeyboardInterrupt,SystemExit):
        audit.run_state='INTERRUPTED'
        raise
    except Exception:
        audit.run_state='FAILED'
        raise
    finally:
        manifest['run_state']=audit.run_state
        manifest['completed_targets']=len(audit.targets)
        manifest['finished_utc']=dt.datetime.now(dt.timezone.utc).isoformat()
        if config is not None: config.OUTPUT_DIR=old_output
        write_manifest()
        audit.flush()
        print('Reports saved in:',root,flush=True)


def _result(audit):
    audit.flush()
    return dict(output_dir=audit.root,targets=pd.DataFrame(audit.targets),issues=pd.DataFrame([e for e in audit.events if e['status'] in ('FAIL','WARN') or (e['status']=='SKIP' and e['code'])]),
                stages=pd.DataFrame([e for e in audit.events if e['status'] in ('PASS','FAIL','SKIP')]),sector_metrics=pd.DataFrame(audit.sectors),method_metrics=pd.DataFrame(audit.methods),crossmatches=pd.DataFrame(audit.crossmatch_rows),eleanor_issues=pd.DataFrame(audit.eleanor_issues),eleanor_sectors=pd.DataFrame(audit.eleanor_sectors),eleanor_extractions=pd.DataFrame(audit.eleanor_extractions),isolated_metrics=pd.DataFrame(audit.isolated_metrics),run_state=audit.run_state)


def _one(a,tic,meta,periods,timing,plotting,reporting,loader,quality,bounds,methods,epoch_width,archive_probe,isolate,plots,pdf,single,ffi_probe=False):
    row=dict(tic=tic,status='INCOMPLETE',source='unknown',failure_stage='',error_type='',isolated_oc_passed='')
    if meta:
        row.update(gaia_source_ids=';'.join(str(r.get('source_id','')) for r in meta),
                   g_median=meta[0].get('g_median'),tmag=meta[0].get('tmag'),gaia_period_days=meta[0].get('period_dr4_d'),match_status=meta[0].get('status'))
    def fail():
        f=a.last_failure or {}; row.update(status='FAILED',failure_stage=f.get('stage','unknown'),error_type=f.get('code','unknown'),exception_type=f.get('exception_type',''),error_message=f.get('message',''),failure_file=f.get('file'),failure_function=f.get('function'),failure_line=f.get('line'),failed_method=f.get('method'),failed_family=f.get('family'),suggestion=f.get('suggestion'))
    def skip(stages):
        for stage in stages: a.emit(tic,stage,'SKIP',message='Upstream baseline failure')
    stages=['03_download_clean','04_period','05_flatten','05b_separate','05c_eclipse_plot','06_timing','07_oc','08_oc_plot','09_pdf']
    def stop():
        fail(); row['intentional_exclusion']=row['error_type']=='PERIOD_SHORT_EXCLUDED'; skip(stages[stages.index(row['failure_stage'])+1:] if row['failure_stage'] in stages else []); a.targets.append(row)
    if archive_probe:
        def probe():
            import lightkurve as lk
            s=lk.search_lightcurve(tic,mission='TESS'); tab=s.table
            if tab is None: raise RuntimeError('Archive returned no result table; availability unknown')
            for r in tab:
                a.archive.append(dict(tic=tic,**{c:_jsonable(r[c]) for c in ('author','mission','exptime','productFilename','t_min','t_max','target_name','distance') if c in tab.colnames}))
            return dict(n=len(tab),authors=sorted(set(map(str,tab['author']))) if len(tab) and 'author' in tab.colnames else [])
        ok,arch=a.run(tic,'02_archive_probe',probe,default_code='ARCHIVE_QUERY_FAILED')
        if ok:
            row['archive_products']=arch['n']; row['archive_authors']=';'.join(arch['authors'])
            if not {v.upper() for v in arch['authors']}&{'QLP','SPOC','TESS-SPOC'}: a.emit(tic,'02_archive_probe','WARN','NO_ARCHIVED_QLP_SPOC','Search returned no QLP/SPOC/TESS-SPOC products; not proof of absent image coverage',details=arch)
    else: a.emit(tic,'02_archive_probe','SKIP',message='Disabled')
    def download():
        lc=loader(tic,quality,sector_bounds=bounds)
        return lc,inspect_lc(a,tic,'03_download_clean',lc)
    ok,d=a.run(tic,'03_download_clean',download,default_code='DOWNLOAD_FAILED')
    log=(a.root/a.last_log).read_text(errors='replace')
    # An instrumentation error must never overwrite the baseline stage failure.
    try:
        inspect_eleanor(a,tic,row,log,d[1] if ok else None,a.last_trace)
    except Exception as exc:
        a.emit(tic,'03_download_clean','WARN','INTERNAL_DIAGNOSTIC_FAILED',f'eleanor diagnostic: {exc}',traceback=traceback.format_exc())
    if ffi_probe and row.get('eleanor_attempted'):
        saved=(a.last_failure,a.last_log,a.last_trace)
        def probe_ffi():
            import lightkurve as lk
            result=lk.search_tesscut(tic)
            return dict(n=len(result),missions=[str(v) for v in result.table['mission']] if len(result) and 'mission' in result.table.colnames else [])
        try:
            ffi_ok,ffi=a.run(tic,'03b_ffi_probe',probe_ffi,attempt='coverage_check',default_code='ARCHIVE_QUERY_FAILED')
            if ffi_ok:
                row['ffi_search_products']=ffi['n']; row['ffi_search_missions']=';'.join(ffi['missions'])
        finally:
            a.last_failure,a.last_log,a.last_trace=saved
    if not ok: stop(); return
    lc,lcm=d
    for z in lcm['sector_metrics']: z['source']=row['source']
    row.update(n_clean=lcm['n'],sectors=';'.join(lcm['sectors']),n_sectors=len(lcm['sectors']),baseline_days=lcm['baseline_days'])
    if len(lcm['sectors'])<3: a.emit(tic,'03_download_clean','WARN','SPARSE_COVERAGE','Fewer than three loaded sectors (screening flag, not a rejection)',details={'sectors':lcm['sectors'],'baseline_days':lcm['baseline_days']})
    def period():
        p,res=periods.find_orbital_period(tic,lc)
        return p,res,inspect_period(a,tic,'04_period',p,res,row.get('gaia_period_days'))
    ok,r=a.run(tic,'04_period',period,default_code='PERIOD_NOT_FOUND')
    if not ok: stop(); return
    p,res,pm=r; row.update(p_tls_days=float(p),tls_epoch=pm['epoch'],tls_duration_days=pm['duration_days'])
    def flatten():
        flat,t0,phased,of=periods.prepare_flat_lc(tic,lc,p,res)
        m=inspect_lc(a,tic,'05_flatten',flat)
        before={x['sector']:x for x in lcm['sector_metrics']}
        missing=set(before)-set(m['sectors'])
        if missing: a.emit(tic,'05_flatten','WARN','FLATTEN_SECTOR_LOST',f'Sectors absent after flattening: {sorted(missing)}')
        for z in m['sector_metrics']:
            z['source']=row['source']
            b=before.get(z['sector'],{}); v=max(abs(z.get('min',0)-1),abs(z.get('max',1)-1)); w=max(abs(b.get('min',1)-1),abs(b.get('max',1)-1),.001)
            if v>5 and v/w>10: a.emit(tic,'05_flatten','WARN','FLATTEN_AMPLIFIES_FLUX',f"Sector {z['sector']}: max absolute deviation from unity increased >10x",details={'before':b,'after':z})
        return flat,t0,phased,of,m
    ok,r=a.run(tic,'05_flatten',flatten,default_code='FLATTEN_FAILED')
    if not ok: stop(); return
    flat,t0,phased,of,fm=r; row.update(n_flat=fm['n'],flat_sectors=';'.join(fm['sectors']))
    def separate():
        e=periods.separate_eclipses(tic,flat,phased,p,t0,of)
        if not isinstance(e,dict): raise StageFailure('ECLIPSE_SEPARATION_FAILED','separate_eclipses returned None or non-dictionary')
        if not all(_valid_period(e[k]) for k in ('P_primary','P_secondary')): raise StageFailure('ECLIPSE_SEPARATION_FAILED','Nonpositive/nonfinite primary or secondary period')
        for name,key,curve in [('primary','primary_xlims','lc_nonprimary'),('secondary','secondary_xlims','lc_nonsecondary')]:
            lo,hi=map(_num,e[key]); v=_stats(e[curve].flux); masked=1-v['finite']/v['n'] if v['n'] else 1
            a.emit(tic,'05b_separate','INFO','MASK_METRICS',details=dict(family=name,minimum_phase=lo,maximum_phase=hi,masked_fraction=masked,remaining_flux=v['finite']))
            # Descriptive depth from phase bins, not a detection significance.
            curve_e=e['phased_'+name]; phase=_arr(curve_e.time); flux=_arr(curve_e.flux); good=np.isfinite(phase)&np.isfinite(flux)
            if good.sum()>=20:
                bins=np.linspace(-.5,.5,101); idx=np.clip(np.digitize(phase[good],bins)-1,0,99); f=flux[good]
                med=np.array([np.median(f[idx==k]) if np.sum(idx==k)>=3 else np.nan for k in range(100)])
                if np.isfinite(med).sum()>=5:
                    base=float(np.nanmedian(med)); depth=base-float(np.nanmin(med)); ratio=depth/abs(base) if base else None
                    a.emit(tic,'05b_separate','INFO','ECLIPSE_DEPTH_PROXY',details={'family':name,'binned_baseline':base,'depth_proxy':depth,'relative_depth_proxy':ratio,'phase_bins':100,'min_points_per_bin':3})
                    if ratio is not None and ratio<.02: a.emit(tic,'05b_separate','WARN','SHALLOW_ECLIPSE',f'{name}: binned depth proxy below 2% (heuristic only)',details={'family':name,'relative_depth_proxy':ratio})
            if masked>.8 or (lo is not None and hi is not None and hi-lo>.8): a.emit(tic,'05b_separate','WARN','ECLIPSE_MASK_WIDE',f'{name} mask removes >80% or spans >0.8 phase',details=dict(lo=lo,hi=hi,masked_fraction=masked))
        return e
    ok,e=a.run(tic,'05b_separate',separate,default_code='ECLIPSE_SEPARATION_FAILED')
    if not ok: stop(); return
    row.update(p_primary_initial_days=float(e['P_primary']),p_secondary_initial_days=float(e['P_secondary']))
    report_fail=[]
    if plots:
        ok,_=a.run(tic,'05c_eclipse_plot',lambda:plotting.plot_subfigures(tic,e['phased_primary'],e['phased_secondary'],e['phased_secondary_on_primary'],e['phased_primary_on_secondary'],e['primary_xlims'],e['secondary_xlims']),default_code='PLOT_FAILED')
        if not ok: report_fail.append('05c_eclipse_plot')
    else: a.emit(tic,'05c_eclipse_plot','SKIP',message='Disabled')
    def compute_times(ms,attempt):
        arrays,actual=timing.compute_eclipse_times(tic,e,epoch_width=epoch_width,methods=ms)
        actual=list(actual)
        if len(set(actual))!=len(actual) or not set(actual)<=set(ms): raise StageFailure('TIMING_FAILED','Unexpected or duplicate returned timing methods')
        if not actual or len(arrays)!=4 or any(len(v)!=len(actual) for v in arrays): raise StageFailure('TIMING_FAILED','Missing or inconsistent timing arrays/methods')
        missing=set(ms)-set(actual)
        if missing: a.emit(tic,'06_timing','WARN','TIMING_METHOD_MISSING',f'Requested methods not returned: {sorted(missing)}',attempt)
        inspect_times(a,tic,attempt,arrays,actual,(e['P_primary'],e['P_secondary']))
        save_dir=a.root/'timing_arrays'/tic.replace(' ','_')
        try:
            save_dir.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(save_dir/(attempt+'.npz'), methods=np.asarray(actual,dtype=str), **{f'{label}_{m}':_arr(v[i]) for label,v in zip(('obs_pri','obs_sec','err_pri','err_sec'),arrays) for i,m in enumerate(actual)})
        except (OSError,ValueError,TypeError) as exc:
            a.emit(tic,'06_timing','WARN','DIAGNOSTIC_WRITE_FAILED',str(exc),attempt)
        return arrays,actual
    def compute_oc(arrays,ms):
        kw={} if single is None else {'get_single_best_method':single}
        oc=timing.compute_oc_and_best_period(tic,*arrays,e['P_primary'],e['P_secondary'],ms,**kw)
        return oc,validate_oc(oc,ms)
    ok,r=a.run(tic,'06_timing',lambda:compute_times(methods,'baseline'),default_code='TIMING_FAILED')
    baseline_arrays=None; actual=None; numerical_ok=False
    if ok:
        baseline_arrays,actual=r
        ok2,out=a.run(tic,'07_oc',lambda:compute_oc(baseline_arrays,actual),default_code='OC_FAILED')
        if ok2:
            oc,metrics=out; row.update(metrics); numerical_ok=True
            for family,key in [('primary','primary_method'),('secondary','secondary_method')]:
                for mr in a.methods:
                    if mr['tic']==tic and mr['attempt']=='baseline' and mr['family']==family and mr['method']==metrics[key] and (mr.get('error_ratio',0)>=1e6 or mr.get('median_to_min_ratio',0)>=1e4 or mr.get('invalid_errors_for_finite_time',0)):
                        a.emit(tic,'07_oc','WARN','OC_UNCERTAINTY_EXTREME',f'{family}: selected {metrics[key]} has suspect timing uncertainties',details=mr)
                        row['selected_timing_uncertainty_warning']=True
        else: fail()
    else:
        fail(); a.emit(tic,'07_oc','SKIP',message='Timing failed')
    if not numerical_ok:
        if isolate and len(methods)>1:
            passed=[]
            # Preserve baseline output directory and avoid overwriting its diagnostics.
            from EBP_sweep import config
            original_dir=config.OUTPUT_DIR
            try:
                for method in methods:
                    attempt='isolated_'+method
                    config.OUTPUT_DIR=str(a.root/'isolated_methods'/tic.replace(' ','_')/method)
                    if baseline_arrays is not None and method in actual:
                        # O-C may read auxiliary products generated by timing. Copy
                        # only this target's baseline directory into the isolated run.
                        try:
                            shutil.copytree(original_dir,config.OUTPUT_DIR,dirs_exist_ok=True)
                        except OSError as exc:
                            a.emit(tic,'07_oc','WARN','DIAGNOSTIC_WRITE_FAILED',f'Unable to prepare isolated output: {exc}',attempt)
                            continue
                        idx=actual.index(method); arr=tuple([v[idx]] for v in baseline_arrays); ms=[method]
                        a.emit(tic,'06_timing','INFO','REUSE_BASELINE_TIMINGS','Reuse exact original timing arrays (no refit)',attempt)
                    else:
                        Path(config.OUTPUT_DIR).mkdir(parents=True,exist_ok=True)
                        ok_i,r_i=a.run(tic,'06_timing',lambda m=method:compute_times([m],'isolated_'+m),attempt,default_code='TIMING_FAILED')
                        if not ok_i: continue
                        arr,ms=r_i
                    if ms != [method]:
                        a.emit(tic,'06_timing','WARN','TIMING_METHOD_MISSING','Isolated run did not return the requested method',attempt)
                        continue
                    ok_i,out_i=a.run(tic,'07_oc',lambda arr=arr,ms=ms:compute_oc(arr,ms),attempt,default_code='OC_FAILED')
                    if ok_i:
                        passed.append(method); a.isolated_metrics.append(dict(tic=tic,attempt=attempt,**out_i[1])); a.emit(tic,'07_oc','INFO','ISOLATED_OC_METRICS',attempt=attempt,details=out_i[1])
            finally: config.OUTPUT_DIR=original_dir
            row['isolated_oc_passed']=';'.join(passed)
        skip(['08_oc_plot','09_pdf']); row['reporting_failures']=';'.join(report_fail); a.targets.append(row); return
    i=metrics['bi_pri']; j=metrics['bi_sec']; op,os,ep,es=baseline_arrays
    if plots:
        ok,_=a.run(tic,'08_oc_plot',lambda:plotting.plot_best_oc(tic,op[i],os[j],oc['OC_pri_corr'],oc['OC_sec_corr'],[v*1440 for v in ep[i]],[v*1440 for v in es[j]]),default_code='PLOT_FAILED')
        if not ok: report_fail.append('08_oc_plot')
    else: a.emit(tic,'08_oc_plot','SKIP',message='Disabled')
    if pdf:
        ok,_=a.run(tic,'09_pdf',lambda:reporting.create_DV_summary_pdf(tic,oc['P_primary_new'],oc['pri_uncerts'][i],oc['P_secondary_new'],oc['sec_uncerts'][j],flat,actual[i],actual[j],oc['pri_stds'][i],oc['sec_stds'][j]),default_code='REPORT_FAILED')
        if not ok: report_fail.append('09_pdf')
    else: a.emit(tic,'09_pdf','SKIP',message='Disabled')
    row['status']='NUMERICAL_PASS_REPORT_FAILED' if report_fail else 'PASS'; row['reporting_failures']=';'.join(report_fail); a.targets.append(row)
