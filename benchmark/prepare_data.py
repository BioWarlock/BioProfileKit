import json
import random
import string
from datetime import datetime
from pathlib import Path

import click
import numpy as np
import pandas as pd

import config


@click.command()
@click.option("--dataset", "datasets", multiple=True, type=click.Choice(list(config.DATASETS)),
              help="Dataset(s) from config.DATASETS; default: all.")
def cli(datasets):
    for name in datasets or config.DATASETS:
        prepare_dataset(name)


def _now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _rng(seed, step):
    return random.Random(f"{seed}-{step}")


def _is_numeric(series):
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def _replace_char(rng, value, alphabet):
    pos = rng.randrange(len(value))
    char = rng.choice(alphabet)
    return value[:pos] + char + value[pos + 1:], char


def _touched_rows(log):
    rows = set()
    for step in log:
        rows.update(cell["row"] for cell in step.get("cells", []))
        rows.update(step.get("emptied_rows", []))
    return rows


def _touched_columns(log):
    return {cell["column"] for step in log for cell in step.get("cells", [])}


def _free_rows(df, log, column=None):
    touched = _touched_rows(log)
    index = df.index if column is None else df.index[df[column].notna()]
    return [i for i in index if i not in touched]


def injection_count(value, n_rows):
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        return max(config.MIN_INJECTED, round(value * n_rows))
    return int(value)


def injection_plan(cfg, n_rows):
    plan = {**config.INJECTION, **cfg.get("injection", {})}
    return {key: injection_count(value, n_rows) for key, value in plan.items()}


def subset_paths(name, fraction):
    pct = int(round(fraction * 100))
    folder = config.result_dirs(name)["data"]
    stem = f"{name}_subset_{pct}"
    return {"label": f"subset_{pct}", "folder": folder,
            "clean": folder / f"{stem}_clean.tsv",
            "manipulated": folder / f"{stem}_manipulated.tsv",
            "log": folder / f"{stem}_log.json"}

def inject_numeric_in_text(df, n, seed, log, cfg):
    rng = _rng(seed, "numeric_in_text")
    candidates = [c for c in df.columns if not _is_numeric(df[c]) and c not in config.sequence_columns(cfg)
                  and c != cfg["target"] and df[c].notna().any()
                  and not df[c].dropna().astype(str).str.contains(r"\d").any()]
    column = cfg["text_column"] or (rng.choice(candidates) if candidates else None)
    if column is None:
        print("[WARN] numeric_in_text skipped - no text column without digits")
        return df
    cells = []
    rows = _free_rows(df, log, column)
    for row in rng.sample(rows, min(n, len(rows))):
        original = str(df.at[row, column])
        injected, char = _replace_char(rng, original, string.digits)
        df.at[row, column] = injected
        cells.append({"row": row, "column": column, "original": original,
                      "injected": injected, "char": char})
    log.append({"timestamp": _now(), "action": "inject_numeric_in_text", "column": column,
                "n_affected": len(cells), "seed": seed, "cells": cells})
    return df


def inject_invalid_chars(df, n, seed, log, cfg):
    rng = _rng(seed, "invalid_chars")
    columns = [c for c in df.columns if c not in config.sequence_columns(cfg) and c != cfg["target"]
               and (config.INVALID_CHARS or _is_numeric(df[c]))]
    rows = _free_rows(df, log)
    chosen, cells, attempts = set(), [], 0
    while len(cells) < n and attempts < 100 * n and rows and columns:
        attempts += 1
        row, column = rng.choice(rows), rng.choice(columns)
        value = df.at[row, column]
        if (row, column) in chosen or pd.isna(value):
            continue
        chosen.add((row, column))
        if _is_numeric(df[column]):
            if not pd.api.types.is_float_dtype(df[column]):
                df[column] = df[column].astype("float64")
            injected, char, kind = rng.choice([np.inf, -np.inf]), None, "infinite"
        else:
            injected, char = _replace_char(rng, str(value), config.INVALID_CHARS)
            kind = "invalid_char"
        df.at[row, column] = injected
        cells.append({"row": row, "column": column, "type": kind, "original": value,
                      "injected": injected, "char": char})
    log.append({"timestamp": _now(), "action": "inject_invalid_chars", "n_affected": len(cells),
                "seed": seed, "cells": cells})
    return df


def inject_sequence_anomalies(df, n, seed, log, cfg):
    for column in config.sequence_columns(cfg):
        rng = _rng(seed, f"sequence_{column}")
        cells = []
        rows = _free_rows(df, log, column)
        for row in rng.sample(rows, min(n, len(rows))):
            original = str(df.at[row, column])
            injected, char = _replace_char(rng, original, config.SEQUENCE_INVALID_CHARS)
            df.at[row, column] = injected
            cells.append({"row": row, "column": column, "original": original,
                          "injected": injected, "char": char})
        log.append({"timestamp": _now(), "action": "inject_sequence_anomalies", "column": column,
                    "n_affected": len(cells), "seed": seed, "cells": cells})
    return df


def duplicate_column(df, seed, log):
    rng = _rng(seed, "duplicate_column")
    non_empty = [c for c in df.columns if df[c].notna().any()]
    used = _touched_columns(log)
    column = rng.choice([c for c in non_empty if c not in used] or non_empty)
    df[f"{column}_dup"] = df[column]
    log.append({"timestamp": _now(), "action": "duplicate_column", "original_column": column,
                "dup_name": f"{column}_dup", "seed": seed})
    return df


def empty_rows(df, n, seed, log):
    free = _free_rows(df, log)
    rows = _rng(seed, "empty_rows").sample(free, min(n, len(free)))
    df.loc[rows] = np.nan
    log.append({"timestamp": _now(), "action": "empty_rows", "n_rows_emptied": len(rows),
                "emptied_rows": rows, "seed": seed})
    return df


def empty_column(df, log, name="empty_col"):
    df[name] = np.nan
    log.append({"timestamp": _now(), "action": "empty_column", "empty_col": name})
    return df


def duplicate_rows(df, n, seed, log):
    free = _free_rows(df, log)
    sources = _rng(seed, "duplicate_rows").sample(free, min(n, len(free)))
    n = len(sources)
    if pd.api.types.is_integer_dtype(df.index):
        start = int(df.index.max()) + 1
        labels = list(range(start, start + n))
    else:
        labels = [f"{s}_dup{k}" for k, s in enumerate(sources)]
    copies = df.loc[sources].copy()
    copies.index = pd.Index(labels, name=df.index.name)
    log.append({"timestamp": _now(), "action": "duplicate_rows", "n_duplicated": n,
                "copies": dict(zip(labels, sources)), "seed": seed})
    return pd.concat([df, copies])


def manipulate(clean, seed, cfg, log):
    injection = injection_plan(cfg, len(clean))
    df = clean.copy()
    if injection.get("numeric_in_text"):
        df = inject_numeric_in_text(df, injection["numeric_in_text"], seed, log, cfg)
    if injection.get("invalid_chars"):
        df = inject_invalid_chars(df, injection["invalid_chars"], seed, log, cfg)
    if injection.get("sequence_anomalies") and config.sequence_columns(cfg):
        df = inject_sequence_anomalies(df, injection["sequence_anomalies"], seed, log, cfg)
    if injection.get("duplicate_column"):
        df = duplicate_column(df, seed, log)
    if injection.get("empty_rows"):
        df = empty_rows(df, injection["empty_rows"], seed, log)
    if injection.get("empty_column"):
        df = empty_column(df, log)
    if injection.get("duplicate_rows"):
        df = duplicate_rows(df, injection["duplicate_rows"], seed, log)
    return df


def prepare_dataset(name):
    cfg = config.DATASETS[name]
    df = pd.read_csv(cfg["path"], sep=cfg["sep"], index_col=cfg.get("index_col"), low_memory=False)
    df = df.reset_index(drop=True)
    print(f"{name}: {df.shape[0]} rows x {df.shape[1]} columns")

    for fraction in config.SUBSET_FRACTIONS:
        paths = subset_paths(name, fraction)
        paths["folder"].mkdir(parents=True, exist_ok=True)

        clean = df.sample(n=int(len(df) * fraction), random_state=config.SEED)
        log = [{"timestamp": _now(), "action": "create_subset", "source": str(cfg["path"]),
                "rows": len(df), "fraction": fraction, "kept_rows": len(clean), "seed": config.SEED}]
        manipulated = manipulate(clean, config.SEED, cfg, log)

        clean.to_csv(paths["clean"], sep="\t", index=False)
        manipulated.to_csv(paths["manipulated"], sep="\t", index=False)
        paths["log"].write_text(json.dumps(log, indent=1, default=str))

        print(f"\nsubset {fraction:.0%}: {len(clean)} clean -> {len(manipulated)} manipulated rows")
        for step in log[1:]:
            detail = step.get("column") or step.get("original_column") or step.get("empty_col") or ""
            n = step.get("n_affected", step.get("n_rows_emptied", step.get("n_duplicated", "")))
            print(f"  {step['action']:<28} {str(n):>5}  {detail}")
        print(f"  -> {paths['folder']}")

if __name__ == "__main__":
    cli()