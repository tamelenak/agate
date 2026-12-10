"""The bridge: which atlas genes encode each antibody's target.

A bridge table maps antibody names to gene symbols, several genes per antibody allowed (their mean
is used). Names on both sides are compared after `norm_name`.

The built-in table (``data/bridge.csv``) is made by ``scripts/build_bridge.py`` from three open
sources: the UniProt CD list, the Hao et al. 2021 CITE-seq antibody sheet and the HGNC "CD
molecules" gene group. Its header states versions, licences and the precedence rule. A short
hand-curated supplement (``data/bridge_imaging.csv``) adds antibodies that imaging panels name by
their protein (Ki-67, Vimentin, Collagen IV, pan-cytokeratin, ...); it is used only for names the
built table lacks.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from pathlib import Path

import pandas as pd

from .inputs import InputError

DEFAULT_TABLE = Path(__file__).parent / "data" / "bridge.csv"
SUPPLEMENT = Path(__file__).parent / "data" / "bridge_imaging.csv"
MIN_LINKED = 5  # fewer linked antibodies than this and the atlas cannot seed the labels


def norm_name(name):
    """Normalize an antibody name for matching: strip a clone suffix, upper-case, drop '-', '_', '.', ' '.

    The clone suffix ('.1', '.2', ...) goes FIRST. Removing the dot first would turn clone CD3.1 into
    CD31, which is PECAM1, a different antigen often in the same panel. Hyphens are not clone suffixes:
    Ki-67 -> KI67, PD-1 -> PD1.
    """
    s = re.sub(r"\.\d+$", "", str(name).strip()).upper()
    for ch in "-_. ":
        s = s.replace(ch, "")
    return s


def load_table(bridge=None):
    """``{normalized antibody name: [genes]}`` from None (built-in table), a dict, or a CSV path.

    A CSV needs columns ``antibody`` and ``gene``, one row per gene; lines starting with '#' are comments.
    A dict maps an antibody name to one gene symbol or a list of them.
    """
    if bridge is None or isinstance(bridge, str | Path):
        path = DEFAULT_TABLE if bridge is None else Path(bridge)
        df = pd.read_csv(path, comment="#", dtype=str)
        if bridge is None:  # the supplement fills only names the built table lacks
            extra = pd.read_csv(SUPPLEMENT, comment="#", dtype=str)
            known = set(df["antibody"].astype(str).map(norm_name))
            df = pd.concat([df, extra[~extra["antibody"].map(norm_name).isin(known)]], ignore_index=True)
        if not {"antibody", "gene"} <= set(df.columns):
            raise InputError(f"The bridge file {path} needs columns 'antibody' and 'gene'; it has {list(df.columns)}.")
        rows = list(zip(df["antibody"], df["gene"], strict=True))
    elif isinstance(bridge, Mapping):
        rows = []
        for a, gs in bridge.items():
            if isinstance(gs, str):
                rows.append((a, gs))
            elif isinstance(gs, Iterable) and not isinstance(gs, bytes | bytearray):
                rows.extend((a, g) for g in gs)
            else:
                raise InputError(f"Bridge entry for {a!r} must be a gene string or iterable of strings.")
    else:
        raise InputError("bridge must be None, a CSV path, or a dict mapping antibody names to gene symbols.")
    by_key = {}
    for a, g in rows:
        if isinstance(a, str) and isinstance(g, str) and a.strip() and g.strip():
            by_key.setdefault(norm_name(a), {}).setdefault(a.strip(), []).append(g.strip())
    table = {}
    for key, names in by_key.items():
        if len({frozenset(v) for v in names.values()}) > 1:
            listed = "; ".join(f"{n}: {', '.join(v)}" for n, v in names.items())
            raise InputError(
                f"These bridge entries are the same antibody after name normalization ('{key}') but list "
                f"different genes: {listed}. Keep one of them."
            )
        table[key] = list(dict.fromkeys(next(iter(names.values()))))
    return table


def link(markers, genes, table, report):
    """Link tissue antibodies to atlas gene columns. Returns ``[(antibody column, [gene columns])]``.

    Every link and every unlinked antibody is recorded in ``report``. Atlas gene names that occur more
    than once are linked by their first occurrence.
    """
    gpos = {}
    for i, g in enumerate(genes):
        gpos.setdefault(g, i)
    links, linked, unlinked, missing = [], {}, {}, {}
    for j, m in enumerate(markers):
        want = table.get(norm_name(m), [])
        have = [g for g in want if g in gpos]
        if want and len(have) < len(want):
            missing[m] = [g for g in want if g not in gpos]
        if have:
            links.append((j, [gpos[g] for g in have]))
            linked[m] = have
        else:
            unlinked[m] = f"genes {', '.join(want)} are not in the atlas" if want else "not in the bridge table"
    report.update(links=linked, unlinked=unlinked, link_genes_missing_from_atlas=missing)
    if len(links) < MIN_LINKED:
        raise InputError(
            f"Only {len(links)} of {len(markers)} tissue antibodies link to atlas genes; AGATE needs at least "
            f"{MIN_LINKED}. Linked: {linked or 'none'}. Unlinked: {unlinked}. Pass bridge= with a dict or a CSV "
            "(columns antibody, gene) that names the genes encoding your antibodies' targets."
        )
    return links
