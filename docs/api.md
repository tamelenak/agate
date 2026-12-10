# API

```{eval-rst}
.. module:: agate_sc

.. autosummary::
    :toctree: generated

    annotate
    expected_expression
    Result
    InputError
    norm_name
```

`Result.write(tissue)` stores `obs["agate_label"]` as a `pd.Categorical` preserving all atlas
categories (along with `obs["agate_confidence"]`, `obsm["agate_proba"]`, and `uns["agate_report"]`).
`expected_expression(result, atlas, genes)` accepts either a single gene name (`str`) or a
sequence of gene names in `atlas.var_names`.

## Command line

```
agate --version
agate annotate TISSUE.h5ad ATLAS.h5ad --labels cell_type --out OUT.h5ad
              [--bridge BRIDGE.csv] [--spatial-key spatial|none] [--seed 0]
              [--device auto|cpu|cuda] [--threads N]
```

`OUT.h5ad` is the tissue with `obs["agate_label"]` (`pd.Categorical`), `obs["agate_confidence"]`,
`obsm["agate_proba"]`, and `uns["agate_report"]` (the report as JSON) added. The report is also
printed; invalid inputs (`InputError`) or missing files print an `agate: <message>` error to
`stderr` and exit with status `2`.
