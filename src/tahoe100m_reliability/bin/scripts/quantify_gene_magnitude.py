"""
Quantify the magnitude of change in gene expression per gene.
"""
import argparse
import numpy as np
import pandas as pd

from pathlib import Path

from tahoe100m_reliability.lib.ingest.intermediate_loaders import (
    load_delta_p_results,
    load_gene_ids,
    load_reliable_conditions
)
from tahoe100m_reliability.lib.ingest.tahoe100m_dataset import (
    get_gene_metadata,
)



def quantify_gene_magnitude(
    reliability_dir: Path,
    ctrl_gene_expressions_dir: Path,
    n_top_genes: int = 3,
    exclude_genes: set[str] | None = None
) -> None:
    """Quantify the magnitude of change in gene expression per gene
    across reliable conditions
    """
    ds_name = "tahoe100m"

    # Load reliable conditions and delta_p results
    target_conds, all_conds = load_reliable_conditions(ds_name, reliability_dir, None)
    if not target_conds:
        raise ValueError("No reliable conditions found")

    delta_p_dir = reliability_dir / "delta_p"
    if not delta_p_dir.is_dir():
        delta_p_dir = reliability_dir / "systema"

    if not delta_p_dir.is_dir():
        raise FileNotFoundError(f"Cannot find delta_p directory under {reliability_dir}")

    delta_p_data = load_delta_p_results(ds_name, delta_p_dir, target_conds)

    if not delta_p_data:
        raise ValueError("No delta_p results found for reliable conditions")

    # Load gene ID to gene symbol mapping
    gene_metadata = get_gene_metadata(to_pandas=True)
    gene_symbol_by_id = (
        gene_metadata
        .drop_duplicates("token_id")
        .set_index("token_id")["gene_symbol"]
    )

    # Accumulate delta_p by gene across cell lines
    gene_total_abs_delta_p = {}
    gene_total_instances = {}

    for cell_line_id, data in delta_p_data.items():
        gene_ids = load_gene_ids(ctrl_gene_expressions_dir, cell_line_id)

        delta_p = np.asarray(data["delta_p"])

        if delta_p.shape[1] != len(gene_ids):
            raise ValueError(
                f"Gene dimension mismatch for {cell_line_id}: "
                f"{delta_p.shape[1]} delta_p columns vs "
                f"{len(gene_ids)} gene IDs"
            )

        # Normalize ID types for metadata lookup
        gene_ids = pd.Index(gene_ids)
        metadata_ids = gene_symbol_by_id.index

        if gene_ids.dtype != metadata_ids.dtype:
            gene_ids = gene_ids.astype(str)
            gene_symbol_by_id.index = metadata_ids.astype(str)

        gene_symbols = gene_symbol_by_id.reindex(gene_ids).to_numpy()

        # Sum over conditions
        valid = np.isfinite(delta_p)
        abs_delta_p_sum = np.nansum(np.abs(delta_p), axis=0)
        n_observations = valid.sum(axis=0)

        for gene_symbol, total, count in zip(
            gene_symbols,
            abs_delta_p_sum,
            n_observations,
        ):
            if count == 0:
                continue

            if pd.isna(gene_symbol):
                continue

            gene_symbol = str(gene_symbol)

            gene_total_abs_delta_p[gene_symbol] = (
                gene_total_abs_delta_p.get(gene_symbol, 0.0) + float(total)
            )
            gene_total_instances[gene_symbol] = (
                gene_total_instances.get(gene_symbol, 0) + int(count)
            )

    if not gene_total_abs_delta_p:
        raise ValueError("No finite delta_p observations with gene mappings found")

    # Calculate mean absolute delta_p
    results = pd.DataFrame([
        {
            "group_id": gene,
            "total_abs_delta_p": gene_total_abs_delta_p[gene],
            "num_instances": gene_total_instances[gene],
            "mean_abs_delta_p": (
                gene_total_abs_delta_p[gene] /
                gene_total_instances[gene]
            ),
        }
        for gene in gene_total_abs_delta_p
    ])

    # Exclude sgenes as needed
    if exclude_genes:
        results = results[
            ~results["group_id"].isin(exclude_genes)
        ].copy()

    results = results.sort_values(
        "mean_abs_delta_p",
        ascending=False,
    ).reset_index(drop=True)

    print("\nTop 100 genes by mean absolute delta_p:")
    print(results.head(100).to_string(index=False))

    # Compare top N against remaining genes
    top_genes = results.head(n_top_genes)
    others = results.iloc[n_top_genes:]

    if len(top_genes) == n_top_genes and len(others):
        top_genes_mean = top_genes["mean_abs_delta_p"].mean()
        others_mean = others["mean_abs_delta_p"].mean()
        next_highest = others["mean_abs_delta_p"].max()

        print(f"Top {n_top_genes} average: {top_genes_mean:.4f}")
        print(f"Remaining genes average: {others_mean:.4f}")
        print(f"Next-highest gene: {next_highest:.4f}")
        print(
            f"Top {n_top_genes} vs remaining average: "
            f"{top_genes_mean / others_mean:.2f}x"
            if others_mean > 0 else f"Top {n_top_genes} vs remaining average: undefined"
        )
        print(
            f"Top {n_top_genes} vs next-highest: "
            f"{top_genes_mean / next_highest:.2f}x"
            if next_highest > 0 else f"Top {n_top_genes} vs next-highest: undefined"
        )


def main():
    parser = argparse.ArgumentParser(
        prog='quantify-magnitude',
        description='Quantify the magnitude of change in gene expression per gene..'
    )

    parser.add_argument(
        '--reliability-dir', dest='reliability_dir',
        required=True, type=Path,
        help='Path to the directory containing reliability results and delta_p vectors.'
    )

    parser.add_argument(
        '--ctrl-gene-expressions-dir', dest='ctrl_gene_expressions_dir',
        required=True, type=Path,
        help='Path to the directory containing the control gene matrix for all 50 '
            + 'cell lines, each an individual parquet file.'
    )

    parser.add_argument(
        '--n-top-genes', dest='n_top_genes',
        type=int, default=3,
        help='Number of top genes to compare the rest to.'
    )

    parser.add_argument(
        '--exclude-genes', dest='exclude_genes',
        type=str, default=None,
        help='Comma-deliminated list of genes to exclude.'
    )

    args = parser.parse_args()

    if not args.ctrl_gene_expressions_dir.is_dir():
        raise FileNotFoundError("Specified control gene expressions directory does not exist")

    exclude_genes = args.exclude_genes
    if exclude_genes is not None:
        exclude_genes = set(x.strip() for x in exclude_genes.split(','))

    quantify_gene_magnitude(
        args.reliability_dir,
        args.ctrl_gene_expressions_dir,
        args.n_top_genes,
        exclude_genes,
    )


if __name__ == "__main__":
    main()
