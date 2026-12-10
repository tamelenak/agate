#!/usr/bin/env python
"""Build AGATE's default antibody -> gene table (src/agate_sc/data/bridge.csv) from open sources.

    python scripts/build_bridge.py            # downloads the four files, writes the table

Sources, in precedence order (the first source that names an antibody decides its genes):
  1. UniProt CD list (cdlist.txt; CC BY 4.0): CD name -> primary gene name.
  2. The same list, parent rule: a CD name that the list only has with letter suffixes gets all of
     them, e.g. CD3 = CD3d + CD3e + CD3g -> CD3D, CD3E, CD3G.
  3. Hao et al. 2021 CITE-seq antibody sheet (GEO GSE164378): antibody specificity -> Ensembl gene.
     Names come from the "Specificity" column (main name and each name in parentheses), never from
     the short "#protein" column, whose "_1"/"_2" suffixes are sometimes clone numbers (CD3_1) and
     sometimes part of the antigen (Notch_2 = Notch 3).
  4. HGNC "CD molecules" gene group 471 (CC0): CD-style approved, previous and alias symbols -> gene.
Gene symbols are current HGNC approved symbols (hgnc_complete_set.txt, CC0): a UniProt row takes the
symbol HGNC assigns to its accession (the list's own gene field carries old names and typos, e.g.
"C3DR; CR2" for CD21); a symbol that is the previous symbol of exactly one approved gene is renamed.
Nothing is added by hand.
"""

from __future__ import annotations

import datetime
import hashlib
import io
import re
import sys
import tempfile
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agate_sc.bridge import norm_name  # noqa: E402

URLS = {
    "uniprot": "https://ftp.uniprot.org/pub/databases/uniprot/knowledgebase/complete/docs/cdlist.txt",
    "hao": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE164nnn/GSE164378/suppl/GSE164378_Antibody_HTO_info.xlsx",
    "hgnc_group": "https://www.genenames.org/cgi-bin/genegroup/download?id=471&type=branch",
    "hgnc_full": "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt",
}
CD_NAME = re.compile(r"^CDW?\d+[A-Z]?\d*$")


def fetch(tmp):
    """Download each source into its own directory; return {name: bytes} and a provenance line each."""
    data, lines = {}, []
    for name, url in URLS.items():
        d = Path(tmp) / name
        d.mkdir()
        req = urllib.request.Request(url, headers={"User-Agent": "agate-build-bridge"})
        raw = urllib.request.urlopen(req, timeout=120).read()
        (d / "file").write_bytes(raw)
        data[name] = raw
        lines.append(f"#   {name}: {url}  sha256 {hashlib.sha256(raw).hexdigest()[:16]}")
    return data, lines


def hgnc_maps(full):
    """Approved symbols, previous-symbol renames (unique only), Ensembl ID -> symbol, UniProt accession -> symbol."""
    df = pd.read_csv(io.BytesIO(full), sep="\t", dtype=str)
    approved = set(df["symbol"])
    prev, acc = {}, {}
    for sym, ps, us in zip(df["symbol"], df["prev_symbol"].fillna(""), df["uniprot_ids"].fillna(""), strict=True):
        for p in filter(None, ps.split("|")):
            prev.setdefault(p, set()).add(sym)
        for u in filter(None, us.split("|")):
            acc.setdefault(u, set()).add(sym)
    rename = {p: next(iter(s)) for p, s in prev.items() if len(s) == 1 and p not in approved}
    ens = dict(zip(df["ensembl_gene_id"], df["symbol"], strict=True))
    acc = {u: next(iter(s)) for u, s in acc.items() if len(s) == 1}
    return approved, rename, ens, acc


def uniprot_entries(text, current, acc):
    """[(CD name, gene)] from cdlist.txt rows.

    The gene is the HGNC symbol of the row's UniProt accession; failing that, the first listed gene
    name that is (or uniquely renames to) an approved symbol.
    """
    out = []
    for line in text.splitlines():
        if re.match(r"^CD\w+\s", line) and len(line) > 55:
            names = [g.strip() for g in line[37:55].split(";") if g.strip() and g.strip() != "N.A."]
            if not names:
                continue
            gene = acc.get(line.split()[2]) or next((current(g) for g in names if current(g)), names[0])
            out.append((line[:8].strip(), gene))
    return out


def hao_entries(xlsx, ens):
    """[(name, [genes])] from the 3' panel sheet: main name and parenthesized names of each specificity."""
    df = pd.read_excel(io.BytesIO(xlsx), sheet_name=0)
    out = []
    for spec, ids in zip(df["Specificity"].astype(str), df["Ensembl Gene Id"].fillna(""), strict=True):
        try:  # the sheet stores Greek letters double-encoded (e.g. 'Œ≥' for 'γ')
            spec = spec.encode("mac_roman").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
        genes = [ens[i.strip()] for i in str(ids).split(",") if i.strip() in ens]
        m = re.match(r"^(.*?)\s*\((.*)\)\s*$", spec)
        names = [m.group(1), *m.group(2).split(",")] if m else [spec]
        out += [(n.strip(), genes) for n in names if genes and n.strip() and n.strip().isascii()]
    return out


def hgnc_group_entries(tsv):
    """[(CD-style name, gene)] from the HGNC CD group: approved, previous and alias symbols."""
    df = pd.read_csv(io.BytesIO(tsv), sep="\t", dtype=str).fillna("")
    out = []
    for _, r in df.iterrows():
        names = [r["Approved symbol"], *r["Previous symbols"].split(","), *r["Alias symbols"].split(",")]
        out += [(n.strip(), r["Approved symbol"]) for n in names if CD_NAME.match(n.strip().upper())]
    return out


def build(data):
    """The table as rows (antibody, gene, source), plus a log of where sources disagreed."""
    approved, rename, ens, acc = hgnc_maps(data["hgnc_full"])
    current = lambda g: g if g in approved else rename.get(g)
    table, log = {}, []

    def add(name, genes, source):
        key = norm_name(name)
        genes = list(dict.fromkeys(genes))
        if key in table:
            if set(table[key][1]) != set(genes) and table[key][2] != source:
                log.append(f"{name}: kept {table[key][2]} {table[key][1]}, {source} says {genes}")
            elif table[key][2] == source:  # same source, several rows: union
                table[key][1].extend(g for g in genes if g not in table[key][1])
            return
        table[key] = (name, genes, source)

    uni = uniprot_entries(data["uniprot"].decode("utf-8", "replace"), current, acc)
    for cd, gene in uni:
        add(cd, [gene], "UniProt")
    parents = {}
    for cd, gene in uni:
        m = re.match(r"^(CD\d+)[a-z]$", cd)
        if m:
            parents.setdefault(m.group(1), []).append(gene)
    for parent, genes in parents.items():
        add(parent, genes, "UniProt (parent of lettered CDs)")
    for name, genes in hao_entries(data["hao"], ens):
        add(name, genes, "Hao 2021")
    for name, gene in hgnc_group_entries(data["hgnc_group"]):
        add(name, [gene], "HGNC CD group")
    rows = [(name, g, src) for name, genes, src in table.values() for g in genes]
    return pd.DataFrame(rows, columns=["antibody", "gene", "source"]), log


HEADER = """\
# AGATE default antibody -> gene table. Built {date} by scripts/build_bridge.py; do not edit by hand.
# One row per (antibody, gene); several genes per antibody are averaged. Names match after
# agate_sc.norm_name (clone suffix '.N' stripped first, then case, '-', '_', '.', ' ' ignored).
# Precedence (the first source that names an antibody decides all its genes):
#   1 UniProt CD list, 2 its parent rule (CD3 = CD3d+CD3e+CD3g), 3 Hao 2021 antibody sheet, 4 HGNC CD group.
# Gene symbols are current HGNC approved symbols: UniProt rows via their accession, others renamed
# when a symbol is the previous symbol of exactly one approved gene.
# Sources (downloaded {date}):
{sources}
# Licences: UniProt cdlist.txt is CC BY 4.0, copyright the UniProt Consortium
#   (https://www.uniprot.org/help/license); HGNC data are CC0 (https://www.genenames.org/about/license/);
#   GEO places no restrictions on GSE164378 (Hao et al., Cell 2021, doi:10.1016/j.cell.2021.04.048).
#   This data file is therefore distributed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/);
#   AGATE's code is MIT. Changes from the sources: rows reshaped and merged as described above.
"""


def main():
    """Download, build, write the CSV, print what the sources disagreed on."""
    with tempfile.TemporaryDirectory() as tmp:
        data, sources = fetch(tmp)
    df, log = build(data)
    out = ROOT / "src" / "agate_sc" / "data" / "bridge.csv"
    date = datetime.date.today().isoformat()
    out.write_text(HEADER.format(date=date, sources="\n".join(sources)) + df.to_csv(index=False))
    print(f"wrote {out}: {df.antibody.nunique()} antibody names, {len(df)} rows")
    print(df.source.value_counts().to_string())
    print(f"{len(log)} names where a lower-precedence source disagreed (kept the first):")
    print("\n".join(log))


if __name__ == "__main__":
    main()
