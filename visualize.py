"""
visualize.py
------------
Genera todas las figuras del estudio SipIt.

Figuras producidas:
  1. Heatmap: token_accuracy × precisión × idioma
  2. Barplot: exact_match por precisión (con IC 95%)
  3. Lineplot: token_accuracy vs fracción de capa (por precisión)
  4. Scatter: longitud del prompt vs token_accuracy
  5. Boxplot: distribución de char_accuracy por categoría
  6. Heatmap de correlación entre métricas
  7. Radar chart: perfil comparativo de precisiones
  8. Comparativa inglés vs español por categoría

Entrada: CSV de resultados generado por experiment.py
"""

import json
import math
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

# Paleta y estilo consistentes
PALETTE = {
    "fp32": "#2196F3",
    "fp16": "#4CAF50",
    "bf16": "#FF9800",
    "int8": "#E91E63",
    "int4": "#9C27B0",
}

LANG_COLORS = {"en": "#1565C0", "es": "#C62828"}

sns.set_theme(style="whitegrid", font_scale=1.1)
plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "font.family": "DejaVu Sans",
})


def load_results(csv_path: str) -> pd.DataFrame:
    """Carga el CSV de resultados y aplica tipado correcto."""
    df = pd.read_csv(csv_path)
    numeric_cols = [
        "exact_match", "token_accuracy", "token_f1", "bleu",
        "char_accuracy", "norm_edit_dist", "mean_confidence",
        "orig_len_tokens", "layer_fraction", "encode_time_ms", "invert_time_ms",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


# ---------------------------------------------------------------------------
# Figura 1: Heatmap token_accuracy por precisión × idioma
# ---------------------------------------------------------------------------

def fig_heatmap_precision_language(df: pd.DataFrame, output_dir: Path):
    pivot = df.groupby(["precision", "language"])["token_accuracy"].mean().unstack()
    # Ordenar precisiones
    order = [p for p in ["fp32", "fp16", "bf16", "int8", "int4"] if p in pivot.index]
    pivot = pivot.loc[order]

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".3f",
        cmap="YlOrRd_r",
        vmin=0, vmax=1,
        linewidths=0.5,
        ax=ax,
        cbar_kws={"label": "Token Accuracy"},
    )
    ax.set_title("Token Accuracy media\npor Precisión × Idioma", pad=12)
    ax.set_xlabel("Idioma")
    ax.set_ylabel("Precisión")
    plt.tight_layout()
    fig.savefig(output_dir / "fig1_heatmap_precision_language.png")
    plt.close(fig)
    print("✓ Figura 1 guardada")


# ---------------------------------------------------------------------------
# Figura 2: Barplot exact_match por precisión
# ---------------------------------------------------------------------------

def fig_exact_match_by_precision(df: pd.DataFrame, output_dir: Path):
    order = [p for p in ["fp32", "fp16", "bf16", "int8", "int4"] if p in df["precision"].values]
    colors = [PALETTE.get(p, "#999") for p in order]

    stats = (
        df.groupby("precision")["exact_match"]
        .agg(["mean", "std", "count"])
        .reindex(order)
    )
    stats["se"] = stats["std"] / np.sqrt(stats["count"])
    stats["ci95"] = 1.96 * stats["se"]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(
        range(len(order)),
        stats["mean"],
        yerr=stats["ci95"],
        color=colors,
        edgecolor="black",
        linewidth=0.7,
        capsize=5,
        error_kw={"elinewidth": 1.5},
    )
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Exact Match (media ± IC 95%)")
    ax.set_xlabel("Precisión del modelo")
    ax.set_title("Exact Match por configuración de precisión")
    ax.axhline(y=1.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)

    for bar, val in zip(bars, stats["mean"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{val:.3f}",
            ha="center", va="bottom", fontsize=9,
        )

    plt.tight_layout()
    fig.savefig(output_dir / "fig2_exact_match_precision.png")
    plt.close(fig)
    print("✓ Figura 2 guardada")


# ---------------------------------------------------------------------------
# Figura 3: Token accuracy vs fracción de capa (por precisión)
# ---------------------------------------------------------------------------

def fig_accuracy_vs_layer(df: pd.DataFrame, output_dir: Path):
    fig, ax = plt.subplots(figsize=(8, 5))

    precisions = [p for p in ["fp32", "fp16", "bf16", "int8", "int4"]
                  if p in df["precision"].values]

    for prec in precisions:
        sub = df[df["precision"] == prec]
        layer_stats = sub.groupby("layer_fraction")["token_accuracy"].agg(["mean", "std"])
        fracs = layer_stats.index.tolist()
        means = layer_stats["mean"].tolist()
        stds = layer_stats["std"].tolist()

        ax.plot(fracs, means, marker="o", label=prec, color=PALETTE.get(prec))
        ax.fill_between(
            fracs,
            [m - s for m, s in zip(means, stds)],
            [m + s for m, s in zip(means, stds)],
            alpha=0.12,
            color=PALETTE.get(prec),
        )

    ax.set_xlabel("Fracción de profundidad (capa / n_capas)")
    ax.set_ylabel("Token Accuracy (media ± 1 σ)")
    ax.set_title("Calidad de inversión por profundidad de capa")
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.legend(title="Precisión", loc="lower left")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1))

    plt.tight_layout()
    fig.savefig(output_dir / "fig3_accuracy_vs_layer.png")
    plt.close(fig)
    print("✓ Figura 3 guardada")


# ---------------------------------------------------------------------------
# Figura 4: Longitud del prompt vs token_accuracy
# ---------------------------------------------------------------------------

def fig_length_vs_accuracy(df: pd.DataFrame, output_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    for ax, lang, color in zip(axes, ["en", "es"], [LANG_COLORS["en"], LANG_COLORS["es"]]):
        sub = df[df["language"] == lang]
        ax.scatter(
            sub["orig_len_tokens"],
            sub["token_accuracy"],
            alpha=0.35,
            s=20,
            color=color,
        )
        # Línea de tendencia (regresión lineal simple)
        if len(sub) > 2:
            x = sub["orig_len_tokens"].values
            y = sub["token_accuracy"].values
            mask = ~(np.isnan(x) | np.isnan(y))
            if mask.sum() > 2:
                coeffs = np.polyfit(x[mask], y[mask], 1)
                x_line = np.linspace(x[mask].min(), x[mask].max(), 100)
                ax.plot(x_line, np.polyval(coeffs, x_line), color="black",
                        linewidth=1.5, linestyle="--", label=f"β={coeffs[0]:.4f}")
                ax.legend(fontsize=9)

        lang_name = "Inglés" if lang == "en" else "Español"
        ax.set_title(f"{lang_name}")
        ax.set_xlabel("Longitud del prompt (tokens)")

    axes[0].set_ylabel("Token Accuracy")
    fig.suptitle("Longitud del prompt vs calidad de inversión", y=1.02)
    plt.tight_layout()
    fig.savefig(output_dir / "fig4_length_vs_accuracy.png")
    plt.close(fig)
    print("✓ Figura 4 guardada")


# ---------------------------------------------------------------------------
# Figura 5: Boxplot char_accuracy por categoría
# ---------------------------------------------------------------------------

def fig_boxplot_by_category(df: pd.DataFrame, output_dir: Path):
    fig, ax = plt.subplots(figsize=(10, 5))
    cats = sorted(df["category"].unique())

    data_by_cat = [df[df["category"] == c]["char_accuracy"].dropna().values for c in cats]

    bp = ax.boxplot(
        data_by_cat,
        labels=cats,
        patch_artist=True,
        medianprops={"color": "black", "linewidth": 2},
    )
    colors = plt.cm.Set2(np.linspace(0, 1, len(cats)))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_ylabel("Char Accuracy")
    ax.set_xlabel("Categoría")
    ax.set_title("Distribución de Char Accuracy por categoría de prompt")
    ax.set_ylim(0, 1.05)

    plt.tight_layout()
    fig.savefig(output_dir / "fig5_boxplot_category.png")
    plt.close(fig)
    print("✓ Figura 5 guardada")


# ---------------------------------------------------------------------------
# Figura 6: Heatmap de correlación entre métricas
# ---------------------------------------------------------------------------

def fig_metric_correlation(df: pd.DataFrame, output_dir: Path):
    metric_cols = [
        "exact_match", "token_accuracy", "token_f1", "bleu",
        "char_accuracy", "norm_edit_dist", "mean_confidence", "orig_len_tokens",
    ]
    available = [c for c in metric_cols if c in df.columns]
    corr = df[available].corr()

    fig, ax = plt.subplots(figsize=(8, 7))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1, vmax=1,
        square=True,
        linewidths=0.5,
        ax=ax,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title("Correlación entre métricas de evaluación")
    plt.tight_layout()
    fig.savefig(output_dir / "fig6_metric_correlation.png")
    plt.close(fig)
    print("✓ Figura 6 guardada")


# ---------------------------------------------------------------------------
# Figura 7: Radar chart comparativo de precisiones
# ---------------------------------------------------------------------------

def fig_radar_precision(df: pd.DataFrame, output_dir: Path):
    metrics = ["exact_match", "token_accuracy", "token_f1", "bleu", "char_accuracy"]
    available = [m for m in metrics if m in df.columns]
    if len(available) < 3:
        return

    precisions = [p for p in ["fp32", "fp16", "bf16", "int8", "int4"]
                  if p in df["precision"].values]

    # Calcular medias por precisión
    means = df.groupby("precision")[available].mean().reindex(precisions)

    N = len(available)
    angles = [2 * math.pi * i / N for i in range(N)] + [0]  # cerrar polígono

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"projection": "polar"})

    for prec in precisions:
        values = means.loc[prec, available].tolist()
        values += values[:1]
        ax.plot(angles, values, linewidth=2, label=prec, color=PALETTE.get(prec))
        ax.fill(angles, values, alpha=0.08, color=PALETTE.get(prec))

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(available, size=10)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.5", "0.75", "1.0"], size=8)
    ax.set_title("Perfil de métricas por precisión", y=1.1)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), title="Precisión")

    plt.tight_layout()
    fig.savefig(output_dir / "fig7_radar_precision.png")
    plt.close(fig)
    print("✓ Figura 7 guardada")


# ---------------------------------------------------------------------------
# Figura 8: Inglés vs Español por categoría
# ---------------------------------------------------------------------------

def fig_language_by_category(df: pd.DataFrame, output_dir: Path):
    cats = sorted(df["category"].unique())
    langs = ["en", "es"]
    lang_names = {"en": "Inglés", "es": "Español"}

    means = df.groupby(["language", "category"])["token_accuracy"].mean().unstack()

    x = np.arange(len(cats))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, lang in enumerate(langs):
        if lang not in means.index:
            continue
        vals = [means.loc[lang, c] if c in means.columns else 0 for c in cats]
        bars = ax.bar(
            x + i * width,
            vals,
            width,
            label=lang_names[lang],
            color=LANG_COLORS[lang],
            alpha=0.8,
            edgecolor="black",
            linewidth=0.5,
        )

    ax.set_xlabel("Categoría")
    ax.set_ylabel("Token Accuracy media")
    ax.set_title("Comparativa Inglés vs Español por categoría")
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(cats, rotation=15, ha="right")
    ax.set_ylim(0, 1.1)
    ax.legend()
    plt.tight_layout()
    fig.savefig(output_dir / "fig8_language_by_category.png")
    plt.close(fig)
    print("✓ Figura 8 guardada")


# ---------------------------------------------------------------------------
# Figura 9: Degradación de métricas clave relativa a fp32 (baseline)
# ---------------------------------------------------------------------------

def fig_degradation_vs_fp32(df: pd.DataFrame, output_dir: Path):
    """Muestra cuánto se degrada cada métrica respecto a fp32 baseline."""
    metrics = ["token_accuracy", "exact_match", "char_accuracy"]
    available = [m for m in metrics if m in df.columns]
    precisions = [p for p in ["fp16", "bf16", "int8", "int4"]
                  if p in df["precision"].values]
    if "fp32" not in df["precision"].values or not precisions:
        return

    baseline = df[df["precision"] == "fp32"][available].mean()
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(available))
    width = 0.8 / len(precisions)

    for i, prec in enumerate(precisions):
        sub = df[df["precision"] == prec][available].mean()
        delta = ((sub - baseline) / baseline.clip(lower=1e-9)) * 100  # % change
        ax.bar(
            x + i * width,
            delta.values,
            width,
            label=prec,
            color=PALETTE.get(prec),
            alpha=0.85,
            edgecolor="black",
            linewidth=0.5,
        )

    ax.axhline(0, color="black", linewidth=1)
    ax.set_xticks(x + width * (len(precisions) - 1) / 2)
    ax.set_xticklabels(available)
    ax.set_ylabel("Cambio % respecto a fp32")
    ax.set_title("Degradación de métricas por cuantización (baseline = fp32)")
    ax.legend(title="Precisión")
    plt.tight_layout()
    fig.savefig(output_dir / "fig9_degradation_vs_fp32.png")
    plt.close(fig)
    print("✓ Figura 9 guardada")


# ---------------------------------------------------------------------------
# Generador principal
# ---------------------------------------------------------------------------

def generate_all_figures(csv_path: str, output_dir: str = "results"):
    """Genera todas las figuras a partir del CSV de resultados."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = load_results(csv_path)
    print(f"\nDatos cargados: {len(df)} filas")
    print(f"Precisiones: {sorted(df['precision'].unique())}")
    print(f"Idiomas: {sorted(df['language'].unique())}")
    print(f"Categorías: {sorted(df['category'].unique())}")
    print()

    fig_heatmap_precision_language(df, out)
    fig_exact_match_by_precision(df, out)
    fig_accuracy_vs_layer(df, out)
    fig_length_vs_accuracy(df, out)
    fig_boxplot_by_category(df, out)
    fig_metric_correlation(df, out)
    fig_radar_precision(df, out)
    fig_language_by_category(df, out)
    fig_degradation_vs_fp32(df, out)

    print(f"\nTodas las figuras guardadas en: {out.resolve()}")


if __name__ == "__main__":
    import sys
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "results/sipit_experiment_raw.csv"
    generate_all_figures(csv_path)
