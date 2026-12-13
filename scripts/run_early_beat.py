"""Rebuild the three-number searches and offline viewer from public ECGs."""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from run_cpsc_zeroshot import discover_cpsc_records, parse_cpsc_dx
from run_ptbxl_benchmark import PTBXL_DIR, ROOT, load_ptbxl_metadata
from scipy.spatial.distance import cdist
from sklearn.metrics import average_precision_score

from zerop_ecg.engine import UnsupervisedWhitener
from zerop_ecg.io import load_wfdb_ecg
from zerop_ecg.measurements import measure_ecg

CHAPMAN = ROOT / "data" / "chapman_shaoxing"


@dataclass(frozen=True)
class Finding:
    ptb: str
    cpsc: str
    chapman: str
    primary: str
    controls: tuple[str, ...]
    counts: tuple[int, int, int, int]  # Gallery, PTB test, CPSC, Chapman


FINDINGS = {
    "PAC": Finding(
        "PAC",
        "284470004",
        "284470004",
        "early",
        ("typical", "timing"),
        (318, 40, 616, 258),
    ),
    # CPSC ventricular ectopics are a proxy, not a Challenge-scored PVC code.
    "PVC": Finding(
        "PVC",
        "164884008",
        "17338001",
        "early",
        ("typical", "timing"),
        (915, 114, 700, 294),
    ),
    "AF": Finding(
        "AFIB",
        "164889003",
        "164889003",
        "rhythm",
        ("median_rr", "spread"),
        (1211, 152, 1221, 1780),
    ),
    "LBBB": Finding(
        "CLBBB", "164909002", "164909002", "qrs", ("width",), (428, 54, 236, 205)
    ),
    "RBBB": Finding(
        "CRBBB", "59118001", "59118001", "qrs", ("width",), (432, 54, 1857, 454)
    ),
}
COMMON = (
    "early",
    "rhythm",
    "qrs",
    "combined",
    "combined_z",
    "combined_white",
    "rr",
    "waveform",
)


@dataclass(frozen=True)
class Record:
    path: Path
    findings: set[str]
    cluster: int


def cohorts():
    records, _ = load_ptbxl_metadata()
    gallery, test = [], []
    for r in records:
        tags = {k for k, f in FINDINGS.items() if f.ptb in r["all"]}
        record = Record(PTBXL_DIR / r["filename_hr"], tags, r["patient_id"])
        if r["fold"] <= 8:
            gallery.append(record)
        elif r["fold"] == 10:
            test.append(record)
    if {r.cluster for r in gallery} & {r.cluster for r in test}:
        raise ValueError("PTB-XL patients overlap across gallery and test.")
    if len(gallery) != 17418 or len(test) != 2198:
        raise ValueError("Expected the full PTB-XL v1.0.3 gallery and test split.")

    queries = {"PTB-XL": [r for r in test if r.findings]}
    cpsc = [path for _, path in discover_cpsc_records()]
    chapman = sorted(path.with_suffix("") for path in CHAPMAN.glob("g*/*.hea"))
    for name, pool, size, field in [
        ("CPSC", cpsc, 6877, "cpsc"),
        ("Chapman-Shaoxing", chapman, 10247, "chapman"),
    ]:
        if len(pool) != size or len({p.name for p in pool}) != size:
            raise ValueError(
                f"Expected {size} unique records. See demo/README.md for setup."
            )
        queries[name] = []
        for i, path in enumerate(pool):
            codes = parse_cpsc_dx(path)
            tags = {k for k, f in FINDINGS.items() if getattr(f, field) in codes}
            if tags:
                queries[name].append(Record(path, tags, i))

    for k, finding in FINDINGS.items():
        counts = tuple(
            sum(k in r.findings for r in pool) for pool in [gallery, *queries.values()]
        )
        if counts != finding.counts:
            raise ValueError(f"Unexpected {k} counts {counts}")
    return gallery, queries


def extract(record):
    ecg, _ = load_wfdb_ecg(record.path, target_fs=250)
    return measure_ecg(ecg)


def representations(measurements, n):
    """Prepare each representation once for the entire gallery and all queries."""

    def vector(beat):
        return beat.vector() if beat else np.full(3, np.nan)

    early = np.stack([vector(m.early) for m in measurements])
    rhythm = np.stack([m.rhythm for m in measurements])
    qrs = np.stack([m.qrs for m in measurements])
    combined = np.column_stack((early, rhythm, qrs))
    valid_gallery = np.isfinite(combined[:n]).all(axis=1)
    valid_all = np.isfinite(combined).all(axis=1)
    mu = combined[:n][valid_gallery].mean(axis=0)
    sd = np.maximum(combined[:n][valid_gallery].std(axis=0), 1e-8)
    combined_z = (combined - mu) / sd
    combined_white = np.full_like(combined, np.nan)
    whitener_9 = UnsupervisedWhitener(reg=1.0).fit(combined[:n][valid_gallery])
    combined_white[valid_all] = whitener_9.transform(combined[valid_all])

    x = {
        "early": early,
        "rhythm": rhythm,
        "qrs": qrs,
        "combined": combined,
        "combined_z": combined_z,
        "combined_white": combined_white,
        "typical": np.stack([vector(m.typical) for m in measurements]),
        "timing": early[:, :2],
        "median_rr": np.array([[m.median_rr] for m in measurements]),
        "spread": rhythm[:, :1],
        # Use integer sample counts so equal differences tie exactly.
        "width": np.rint(qrs[:, :1] * 25),
    }
    waveform = np.stack([m.waveform for m in measurements])
    for name, features in [("rr", waveform[:, -16:]), ("waveform", waveform)]:
        transform = UnsupervisedWhitener(reg=1.0).fit(features[:n])
        x[name] = transform.transform(features)
    return x


def search(x, rows, labels, *, cosine=False):
    """Bound memory by scoring queries in batches. Only the large controls use cosine."""
    n = len(labels)
    ap = np.empty(len(rows))
    top = np.empty((len(rows), 10), dtype=int)
    missing = ~np.isfinite(x[rows]).all(axis=1)
    for start in range(0, len(rows), 256):
        batch = slice(start, start + 256)
        query = x[rows[batch]]
        d = -(query @ x[:n].T) if cosine else cdist(query, x[:n], "sqeuclidean")
        # An unavailable gallery vector ranks last. A missing query ties the
        # entire gallery at one score (AP = prevalence) and returns no results.
        d[np.isnan(d)] = np.finfo(d.dtype).max
        top[batch] = np.argsort(d, kind="stable", axis=1)[:, :10]
        ap[batch] = [average_precision_score(labels, -row) for row in d]
    return ap, top, missing


def summarize(results, labels, clusters, primary):
    """Bootstrap paired query differences, conditional on this fixed gallery."""
    _, groups = np.unique(clusters, return_inverse=True)
    n = groups.max() + 1
    rng = np.random.default_rng(42)
    samples = rng.integers(n, size=(2000, n))
    sizes = np.bincount(groups)[samples].sum(axis=1)
    out = {"queries": len(clusters), "clusters": int(n)}
    for name, (ap, top, missing) in results.items():
        hits = labels[top] & ~missing[:, None]
        summary = {
            "mAP": round(float(ap.mean()), 6),
            "precision_at_10": round(float(hits.mean()), 6),
            "no_hit_in_10": int((~hits.any(axis=1)).sum()),
            "missing_queries": int(missing.sum()),
        }
        if name != primary:
            diff = results[primary][0] - ap
            sums = np.bincount(groups, weights=diff)
            boot = sums[samples].sum(axis=1) / sizes
            summary["primary_minus_method"] = round(float(diff.mean()), 6)
            summary["ci95"] = np.quantile(boot, [0.025, 0.975]).round(6).tolist()
        out[name] = summary
    return out


def strip(path, beat):
    """Export a short lead II excerpt in microvolts without record identifiers."""
    ecg, _ = load_wfdb_ecg(path, target_fs=250)
    left, _, right = beat.peaks
    start = max(0, left - 55)
    end = right + 70
    lead = ecg[start:end, 1]
    return {
        "x": beat.vector().round(5).tolist(),
        "r": [int(p - start) for p in beat.peaks],
        "v": np.rint(1000 * (lead - np.median(lead))).astype(int).tolist(),
    }


def draw_example(path, typical, early):
    """Show the two beat choices on the same ten-second PTB-XL trace."""
    ecg, _ = load_wfdb_ecg(path, target_fs=250)
    lead = ecg[:, 1]
    x = np.linspace(25, 1025, len(lead))
    y = 181 - 111 * (lead - lead.min()) / np.ptp(lead)
    trace = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(x, y))
    parts = [
        (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1050 235" '
            'font-family="Helvetica, Arial, sans-serif" fill="#153450">'
        ),
        "<title>Two beat choices on one lead II recording from PTB-XL</title>",
        '<rect width="1050" height="235" rx="12" fill="#f6fafb"/>',
        '<path stroke="#d6e3e7" d="'
        + " ".join(f"M{i} 56v140" for i in range(25, 1026, 100))
        + '"/>',
    ]
    for beat, title, color in [
        (typical, "Typical beat", "#425f87"),
        (early, "Early beat", "#006959"),
    ]:
        a, b, c = beat.peaks
        parts.extend(
            [
                f'<rect x="{x[a]:.1f}" y="56" width="{x[c] - x[a]:.1f}" height="140" fill="{color}" opacity=".10"/>',
                f'<path stroke="{color}" stroke-width="2" fill="none" d="M{x[a]:.1f} 63V55H{x[c]:.1f}V63 M{x[b]:.1f} 47V65"/>',
                f'<text x="{x[b]:.1f}" y="34" text-anchor="middle" font-size="23" font-weight="600" fill="{color}">{title}</text>',
                f'<text x="{x[b]:.1f}" y="221" text-anchor="middle" font-size="18" fill="{color}">{4 * (b - a)} ms before, {4 * (c - b)} ms after</text>',
            ]
        )
    parts.append(
        f'<polyline fill="none" stroke="#153450" stroke-width="1.6" stroke-linejoin="round" points="{trace}"/>'
    )
    parts.append('<text x="25" y="221" font-size="16">Lead II / 10 s</text></svg>')
    (ROOT / "demo" / "beats.svg").write_text("\n".join(parts) + "\n")


def examples_for_cohort(name, rows, results, records, measurements, labels):
    ranking = np.argsort(results["early"][0])
    for percentile in [10, 50, 90]:
        row = ranking[len(rows) * percentile // 100]
        i = rows[row]
        path, m = records[i].path, measurements[i]
        if name == "PTB-XL" and percentile == 50:
            draw_example(path, m.typical, m.early)
        example = {
            "cohort": name,
            "percentile": percentile,
            "query": strip(path, m.early),
            "control": strip(path, m.typical),
        }
        for method in ("early", "typical", "waveform"):
            ap, top, _ = results[method]
            selected = "typical" if method == "typical" else "early"
            example[method] = {
                "ap": round(float(ap[row]), 5),
                "neighbors": [
                    {
                        **strip(records[j].path, getattr(measurements[j], selected)),
                        "pac": bool(labels[j]),
                    }
                    for j in top[row]
                ],
            }
        yield example


def main():
    gallery, queries = cohorts()
    records = gallery + [r for pool in queries.values() for r in pool]
    n = len(gallery)
    print(f"Measuring {len(records):,} complete ECGs", flush=True)
    with ProcessPoolExecutor(max_workers=min(10, os.cpu_count() or 1)) as pool:
        measurements = list(pool.map(extract, records, chunksize=32))
    x = representations(measurements, n)
    report = {
        "gallery": n,
        "unique_queries": len(records) - n,
        "missing_gallery": {
            k: int((~np.isfinite(v[:n]).all(axis=1)).sum()) for k, v in x.items()
        },
        "findings": {},
    }
    examples = []
    for k, f in FINDINGS.items():
        labels = np.array([k in r.findings for r in gallery])
        finding = {
            "gallery_matches": int(labels.sum()),
            "primary": f.primary,
            "cohorts": {},
        }
        report["findings"][k] = finding
        start = n
        for name, cohort in queries.items():
            rows = np.array([i for i, r in enumerate(cohort, start) if k in r.findings])
            start += len(cohort)
            results = {
                m: search(
                    x[m],
                    rows,
                    labels,
                    cosine=m in ("combined_white", "rr", "waveform"),
                )
                for m in COMMON + f.controls
            }
            clusters = [records[i].cluster for i in rows]
            summary = summarize(results, labels, clusters, f.primary)
            finding["cohorts"][name] = summary
            print(
                k, name, len(rows), {m: summary[m]["mAP"] for m in results}, flush=True
            )
            if k == "PAC":
                examples.extend(
                    examples_for_cohort(
                        name, rows, results, records, measurements, labels
                    )
                )

    summary = json.dumps(report, indent=2, allow_nan=False)
    (ROOT / "results" / "early_beat.json").write_text(summary + "\n")
    data = json.dumps(
        {"report": report, "examples": examples}, separators=(",", ":"), allow_nan=False
    )
    demo = ROOT / "demo.html"
    marker = '<script type="application/json" id="data">'
    head, body = demo.read_text().split(marker)
    _, tail = body.split("</script>", 1)
    demo.write_text(head + marker + "\n" + data + "\n</script>" + tail)


if __name__ == "__main__":
    main()
