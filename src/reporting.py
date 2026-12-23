"""Small helpers to write Markdown reports from DataFrames."""
import pandas as pd


def md(df, index=True, floatfmt=".4f", int_cols=()):
    """DataFrame -> Markdown table string. Integer columns (and int_cols) are printed without decimals."""
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_integer_dtype(df[c]) or c in int_cols:
            df[c] = df[c].map(lambda v: f"{int(v)}")
    return df.to_markdown(index=index, floatfmt=floatfmt, disable_numparse=False)


def write(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


PREVIEW_DIR = "preview"


def report_path(path):
    """Where a report may be written. With the offline stand-in encoder a report must never land in docs/:
    it is redirected to preview/ (git-ignored) so fake numbers cannot be submitted by accident."""
    from src import text as T
    import os
    if T.using_standin():
        os.makedirs(PREVIEW_DIR, exist_ok=True)
        return os.path.join(PREVIEW_DIR, os.path.basename(path))
    return path


def update_results(section, data, path="docs/results.json", always=False):
    """Merge numbers into docs/results.json (read by make_reports to fill the README table). Skipped for the stand-in encoder."""
    import json
    import os
    from src import text as T
    if T.using_standin() and not always:
        return
    cur = json.load(open(path)) if os.path.exists(path) else {}
    cur[section] = data
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(cur, f, indent=2, sort_keys=True)
