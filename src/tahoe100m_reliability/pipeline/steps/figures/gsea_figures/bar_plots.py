"""
Plots GSEA specific residual results
"""
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from pathlib import Path

from .base import HALLMARK_GROUPINGS

CUSTOM_GROUP_LABELS = {
    "Cellular Component": "Cell.\nComp.",
    "Proliferation (Cell Cycle)": "Proliferation\n(Cell Cycle)",
}


class GSEABarPlots:

    def __init__(self, output_dir: Path) -> None:
        """Initializer."""
        self.__output_dir = output_dir
        self.__output_dir.mkdir(parents=True, exist_ok=True)

    def generate_bar_plot(self, df: pd.DataFrame, group: str, filename: str) -> None:
        """Generate bar plot, where each bar is split by:
            - positive (significant)
            - negative (significant)
        """
        # sample coolwarm color map
        cmap = plt.get_cmap("coolwarm")

        categories = {
            "Non-Sig. Negative": cmap(0.39),
            "Non-Sig. Positive": cmap(0.61),
            "Sig. Negative": cmap(0.17),
            "Sig. Positive": cmap(0.83),
        }

        df["category"] = np.select(
            [
                (df["nes"] < 0) & (df["significant"] == False & (df['mode'] == 'cp10k')),
                (df["nes"] > 0) & (df["significant"] == False & (df['mode'] == 'cp10k')),
                (df["nes"] < 0) & (df["significant"] == True & (df['mode'] == 'cp10k')),
                (df["nes"] > 0) & (df["significant"] == True & (df['mode'] == 'cp10k')),
            ],
            categories.keys(),
            default="Zero NES"
        )

        df["group"] = df["term"].map(HALLMARK_GROUPINGS)

        # Count perturbations per pathway and category, sort by # significant
        counts = (
            df.groupby(["group", "term", "category"])
              .size()
              .unstack(fill_value=0)
              .sort_index(level=["group", "term"])
        )

        counts = counts.reindex(columns=categories.keys(), fill_value=0)

        fig, ax = plt.subplots(figsize=(max(12, len(counts) * 0.35), 7))
        x = np.arange(len(counts))
        bottom = np.zeros(len(counts))

        for category, color in categories.items():
            values = counts[category].to_numpy()

            ax.bar(
                x,
                values,
                bottom=bottom,
                label=category,
                color=color,
                edgecolor="white",
                linewidth=0.3
            )

            bottom += values

        ax.set_xticks(x)
        ax.set_xticklabels(
            counts.index.get_level_values("term"),
            rotation=90,
            ha="center",
            fontsize=8
        )

        # Identify group boundaries and positions
        group_sizes = counts.groupby(level="group", sort=False).size()

        boundaries = group_sizes.cumsum().to_numpy()[:-1]

        for boundary in boundaries:
            ax.axvline(boundary - 0.5, color="black", linewidth=1, alpha=0.6)

        # Set fixed x limits so both axes align exactly
        ax.set_xlim(-0.5, len(counts) - 0.5)

        # Add horizontal group labels
        ax_top = ax.twiny()
        ax_top.set_xlim(ax.get_xlim())

        starts = group_sizes.cumsum().shift(fill_value=0)
        group_centers = starts + (group_sizes - 1) / 2

        ax_top.set_xticks(group_centers.to_numpy())
        ax_top.set_xticklabels(
            [CUSTOM_GROUP_LABELS.get(name, name) for name in group_sizes.index],
            rotation=0,
            ha="center",
            va="bottom",
            fontsize=9
        )

        ax_top.tick_params(axis="x", length=0, pad=5)

        ax_top.spines["bottom"].set_visible(False)
        ax_top.spines["left"].set_visible(False)
        ax_top.spines["right"].set_visible(False)

        ax.set_xlabel("Pathway", fontweight='bold')
        ax.set_ylabel(f"# of NES Scores by {group}", labelpad=15, fontweight='bold')
        ax.set_title(f"NES Scores by {group} per pathway (CP10K)", pad=15, fontweight='bold')
        ax.margins(x=0.01, y=0.01)

        handles, labels = ax.get_legend_handles_labels()

        ax.legend(
            handles[::-1],
            labels[::-1],
            title="Significance / NES",
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
        )

        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)

        fig.subplots_adjust(top=0.78, bottom=0.25)
        plt.savefig(self.__output_dir / filename, dpi=300, bbox_inches="tight")
        plt.close(fig)

    def generate_figures(self, gsea_dir: Path) -> None:
        """Generate figures."""
        df = pd.read_csv(gsea_dir / 'global_shared_axis_hallmark_gsea.csv')
        self.generate_bar_plot(
            df, group='cell line (shared)', filename='shared_per_cell_line.png',
        )

        df = pd.read_csv(gsea_dir / 'moa_shared_axis_hallmark_gsea.csv')
        self.generate_bar_plot(
            df, group='cell line x MOA (shared)', filename='shared_per_cell_line_moa.png',
        )

        df = pd.read_csv(gsea_dir / 'cp10k_global_specific_axis_hallmark_gsea.csv')
        self.generate_bar_plot(
            df, group='perturbations (specific)', filename='specific_per_perturbation.png',
        )
