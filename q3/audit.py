import argparse
import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


def normalize_audit_df(df: pd.DataFrame, default_locale: str) -> pd.DataFrame:
    out = df.copy()

    if "sentence" not in out.columns and "text" in out.columns:
        out["sentence"] = out["text"]
    if "path" not in out.columns and "audio_path" in out.columns:
        out["path"] = out["audio_path"]

    for col, default_val in [
        ("sentence", ""),
        ("gender", "unknown"),
        ("age", "unknown"),
        ("accent", "unknown"),
        ("locale", default_locale),
        ("duration", 0.0),
    ]:
        if col not in out.columns:
            out[col] = default_val

    out["sentence"] = out["sentence"].fillna("").astype(str)
    for col in ["gender", "age", "accent", "locale"]:
        out[col] = out[col].fillna("unknown").astype(str).str.lower()
    out["duration"] = pd.to_numeric(out["duration"], errors="coerce").fillna(0.0)
    return out


def _safe_imports():
    libs = {}
    try:
        import matplotlib.pyplot as plt  # type: ignore

        libs["plt"] = plt
    except Exception:
        libs["plt"] = None

    try:
        from datasets import load_dataset  # type: ignore

        libs["load_dataset"] = load_dataset
    except Exception:
        libs["load_dataset"] = None

    return libs


def _write_minimal_pdf(pdf_path: Path, title: str, lines: List[str]) -> None:
    text_lines = [title] + lines
    escaped = []
    for ln in text_lines:
        ln = ln.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        escaped.append(ln)

    y = 780
    stream_lines = ["BT", "/F1 12 Tf", "72 800 Td"]
    for i, ln in enumerate(escaped):
        if i == 0:
            stream_lines.append(f"({ln}) Tj")
        else:
            y -= 16
            stream_lines.append(f"72 {y} Td")
            stream_lines.append(f"({ln}) Tj")
    stream_lines.append("ET")
    stream = "\n".join(stream_lines)

    objects = []
    objects.append("1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n")
    objects.append("2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n")
    objects.append(
        "3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 842] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
    )
    objects.append(f"4 0 obj << /Length {len(stream)} >> stream\n{stream}\nendstream endobj\n")
    objects.append("5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n")

    header = "%PDF-1.4\n"
    body = ""
    offsets = []
    cursor = len(header)
    for obj in objects:
        offsets.append(cursor)
        body += obj
        cursor += len(obj)

    xref_pos = len(header) + len(body)
    xref = ["xref", f"0 {len(objects) + 1}", "0000000000 65535 f "]
    for off in offsets:
        xref.append(f"{off:010d} 00000 n ")

    trailer = (
        "\n".join(xref)
        + f"\ntrailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF"
    )

    pdf_path.write_bytes((header + body + trailer).encode("latin-1", errors="ignore"))


def load_common_voice_df(language: str, split: str, max_samples: int, seed: int) -> pd.DataFrame:
    libs = _safe_imports()
    load_dataset = libs["load_dataset"]
    if load_dataset is None:
        raise RuntimeError("datasets library unavailable. Install requirements first.")

    ds = load_dataset("mozilla-foundation/common_voice_17_0", language, split=split)
    if max_samples > 0 and len(ds) > max_samples:
        ds = ds.shuffle(seed=seed).select(range(max_samples))

    rows = []
    for row in ds:
        rows.append(
            {
                "path": row.get("path", ""),
                "sentence": row.get("sentence", ""),
                "gender": str(row.get("gender", "unknown") or "unknown").lower(),
                "age": str(row.get("age", "unknown") or "unknown").lower(),
                "accent": str(row.get("accent", "unknown") or "unknown").lower(),
                "locale": str(row.get("locale", language) or language).lower(),
                "duration": float(row.get("duration", 0.0) or 0.0),
                "up_votes": int(row.get("up_votes", 0) or 0),
                "down_votes": int(row.get("down_votes", 0) or 0),
            }
        )
    return pd.DataFrame(rows)


def _distribution_stats(series: pd.Series) -> Dict[str, float]:
    s = series.fillna("unknown").astype(str).str.lower()
    counts = s.value_counts(dropna=False)
    probs = counts.values / counts.values.sum()
    entropy = float(-(probs * np.log2(np.clip(probs, 1e-12, 1.0))).sum())
    max_entropy = math.log2(max(len(counts), 1))
    normalized_entropy = float(entropy / max(max_entropy, 1e-12))
    max_ratio = float(counts.max() / max(counts.sum(), 1))
    min_ratio = float(counts.min() / max(counts.sum(), 1))
    return {
        "n_groups": float(len(counts)),
        "normalized_entropy": normalized_entropy,
        "max_group_ratio": max_ratio,
        "min_group_ratio": min_ratio,
    }


def compute_documentation_debt(df: pd.DataFrame) -> Dict[str, float]:
    required_fields = ["sentence", "gender", "age", "accent", "locale"]
    debt = {}
    for field in required_fields:
        unknown_ratio = float(
            (df[field].fillna("unknown").astype(str).str.lower().isin(["", "unknown", "nan", "none"]).mean())
        )
        debt[f"missing_{field}_ratio"] = unknown_ratio

    debt["avg_missing_ratio"] = float(np.mean(list(debt.values())))
    debt["documentation_completeness"] = float(1.0 - debt["avg_missing_ratio"])
    return debt


def compute_representation_bias(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    out = {}
    for col in ["gender", "age", "accent", "locale"]:
        out[col] = _distribution_stats(df[col])
    return out


def _make_plots(df: pd.DataFrame, output_pdf: Path) -> None:
    libs = _safe_imports()
    plt = libs["plt"]
    if plt is None:
        raise RuntimeError(
            "matplotlib is not available. Install requirements and rerun audit.py to generate real plots."
        )

    cols = ["gender", "age", "accent", "locale"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for ax, col in zip(axes, cols):
        # Analyze distribution including documentation debt
        s = df[col].fillna("unknown").astype(str).str.lower()
        documented = s[~s.isin(["unknown", "nan", "none", ""])].value_counts()
        undocumented_count = s.isin(["unknown", "nan", "none", ""]).sum()
        
        # Create stacked or separate visualization
        all_values = s.value_counts().head(10)
        colors = ["#d62728" if idx == "unknown" else "#1f77b4" for idx in all_values.index]
        
        ax.bar(range(len(all_values)), all_values.values, color=colors, edgecolor='black', linewidth=1.5)
        ax.set_xticks(range(len(all_values)))
        ax.set_xticklabels(all_values.index, rotation=45, ha='right')
        
        # Add documentation debt info in title
        doc_debt_pct = (undocumented_count / len(s)) * 100
        doc_completeness = ((len(s) - undocumented_count) / len(s)) * 100
        ax.set_title(f"{col.upper()}\nDocumentation Debt: {doc_debt_pct:.1f}% | Completeness: {doc_completeness:.1f}%", 
                    fontweight='bold', fontsize=10)
        ax.set_ylabel("count", fontsize=9)
        ax.grid(axis='y', alpha=0.3)
        
        # Add legend for known/unknown
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor='#1f77b4', label='Known values'),
                          Patch(facecolor='#d62728', label='Unknown/Missing')]
        if undocumented_count > 0:
            ax.legend(handles=legend_elements, loc='upper right', fontsize=8)

    plt.suptitle("Dataset Audit: Documentation Debt & Representation Bias", 
                fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    fig.savefig(output_pdf, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sound Check audit for documentation debt and representation bias.")
    parser.add_argument("--dataset", type=str, default="auto", choices=["auto", "common_voice", "csv"])
    parser.add_argument("--language", type=str, default="en")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--max_samples", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--csv_path", type=str, default="")
    parser.add_argument("--local_csv", type=str, default="data/common_voice_en_sample/metadata.csv")
    parser.add_argument("--output_dir", type=str, default=".")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_mode = args.dataset
    local_csv_path = Path(args.local_csv)
    if dataset_mode == "auto":
        dataset_mode = "csv" if local_csv_path.exists() else "common_voice"

    if dataset_mode == "common_voice":
        df = load_common_voice_df(args.language, args.split, args.max_samples, args.seed)
    else:
        csv_path = Path(args.csv_path) if args.csv_path else local_csv_path
        if not csv_path.exists():
            raise ValueError(f"CSV dataset not found at: {csv_path}")
        df = pd.read_csv(csv_path)
        if args.max_samples > 0 and len(df) > args.max_samples:
            df = df.sample(n=args.max_samples, random_state=args.seed)

    df = normalize_audit_df(df, default_locale=args.language)

    doc_debt = compute_documentation_debt(df)
    rep_bias = compute_representation_bias(df)

    report = {
        "dataset": dataset_mode,
        "language": args.language,
        "split": args.split,
        "n_samples": int(len(df)),
        "documentation_debt": doc_debt,
        "representation_bias": rep_bias,
    }

    (output_dir / "audit_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    df.to_csv(output_dir / "audit_table.csv", index=False)

    _make_plots(df, output_dir / "audit_plots.pdf")

    print("Audit complete.")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
