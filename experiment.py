"""
experiment.py
-------------
Orquestador principal del experimento de inversión SipIt.

Ejecuta el ciclo completo:
  1. Carga cada configuración de modelo (precisión × arquitectura)
  2. Para cada prompt del dataset (inglés + español):
     a. Codifica el prompt → obtiene hidden state en cada capa objetivo
     b. Invierte el hidden state → obtiene texto reconstruido
     c. Calcula métricas de calidad
  3. Guarda resultados en CSV y JSON
  4. Genera resumen estadístico

Variables del experimento:
  - Independientes: precisión del modelo (fp32, fp16, bf16, int8, int4)
  - Independientes: idioma del prompt (en, es)
  - Independientes: categoría del prompt (factual, instrucción, conversacional, técnico)
  - Independientes: longitud del prompt (short, medium, long)
  - Independientes: capa de extracción (25%, 50%, 75%, 100% de profundidad)
  - Dependientes: exact_match, token_accuracy, char_accuracy, BLEU, ...
"""

import json
import logging
import time
import csv
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional

import torch

from sipit import SipItInverter
from model_loader import ModelConfig, load_model
from datasets import Prompt, get_all_prompts, PARALLEL_PAIRS
from metrics import compute_all_metrics, summarize_metrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


@dataclass
class ExperimentResult:
    """Resultado de una inferencia + inversión individual."""
    # Identificación
    model_name: str
    model_label: str
    precision: str
    prompt_text: str
    language: str
    category: str
    length_class: str
    layer: int
    n_layers: int
    layer_fraction: float   # layer / n_layers

    # Reconstrucción
    reconstructed_text: str
    mean_confidence: float

    # Métricas
    exact_match: float
    token_accuracy: float
    token_f1: float
    bleu: float
    char_accuracy: float
    edit_distance: int
    norm_edit_dist: float
    orig_len_tokens: int
    rec_len_tokens: int
    orig_len_chars: int

    # Timing
    encode_time_ms: float
    invert_time_ms: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ExperimentConfig:
    """Configuración global del experimento."""
    model_configs: list[ModelConfig]
    prompts: list[Prompt]
    # Fracciones de profundidad a estudiar (0.25 = 1/4 del modelo, 1.0 = última capa)
    layer_fractions: list[float] = field(default_factory=lambda: [0.25, 0.5, 0.75, 1.0])
    output_dir: str = "results"
    top_k: int = 1
    run_name: str = "sipit_experiment"


def fraction_to_layer(fraction: float, n_layers: int) -> int:
    """Convierte una fracción de profundidad al índice de capa."""
    # Índice 0 = embedding, 1..n = capas transformer
    # fraction=1.0 → última capa transformer
    layer_idx = max(1, round(fraction * n_layers))
    return min(layer_idx, n_layers)


def run_single(
    inverter: SipItInverter,
    config: ModelConfig,
    prompt: Prompt,
    layer_fraction: float,
) -> Optional[ExperimentResult]:
    """
    Ejecuta un único ciclo encode→invert para un prompt y capa dados.
    """
    try:
        # 1. Encode
        t0 = time.perf_counter()
        encoded = inverter.encode(prompt.text)
        n_layers = encoded["n_layers"]
        target_layer = fraction_to_layer(layer_fraction, n_layers)
        # Re-encode en la capa objetivo
        encoded = inverter.encode(prompt.text, layer=target_layer)
        encode_ms = (time.perf_counter() - t0) * 1000

        # 2. Invert
        t1 = time.perf_counter()
        inverted = inverter.invert(
            encoded["hidden_state"],
            layer=encoded["layer"],
            top_k=1,
        )
        invert_ms = (time.perf_counter() - t1) * 1000

        # 3. Métricas
        original_ids = encoded["input_ids"].tolist()
        reconstructed_ids = [cands[0][0] for cands in inverted["token_candidates"]]
        metrics = compute_all_metrics(
            prompt.text,
            inverted["reconstructed_text"],
            original_ids,
            reconstructed_ids,
        )

        return ExperimentResult(
            model_name=config.name,
            model_label=config.label,
            precision=config.precision,
            prompt_text=prompt.text,
            language=prompt.language,
            category=prompt.category,
            length_class=prompt.length_class,
            layer=encoded["layer"],
            n_layers=n_layers,
            layer_fraction=layer_fraction,
            reconstructed_text=inverted["reconstructed_text"],
            mean_confidence=inverted["mean_confidence"],
            encode_time_ms=encode_ms,
            invert_time_ms=invert_ms,
            **metrics,
        )

    except Exception as e:
        logger.warning(f"Error en prompt '{prompt.text[:40]}...' | {e}")
        return None


def run_experiment(exp_config: ExperimentConfig) -> list[ExperimentResult]:
    """
    Ejecuta el experimento completo y retorna todos los resultados.
    """
    output_dir = Path(exp_config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results: list[ExperimentResult] = []
    csv_path = output_dir / f"{exp_config.run_name}_raw.csv"
    csv_written = False

    total_configs = len(exp_config.model_configs)

    for cfg_idx, model_config in enumerate(exp_config.model_configs):
        logger.info(
            f"\n{'='*60}\n"
            f"[{cfg_idx+1}/{total_configs}] Modelo: {model_config.label}\n"
            f"{'='*60}"
        )

        try:
            model, tokenizer = load_model(model_config)
            inverter = SipItInverter(model, tokenizer, device=model_config.device)
        except Exception as e:
            logger.error(f"No se pudo cargar {model_config.name}: {e}")
            continue

        n_prompts = len(exp_config.prompts)
        n_layers_total = len(exp_config.layer_fractions)

        for p_idx, prompt in enumerate(exp_config.prompts):
            for frac in exp_config.layer_fractions:
                result = run_single(inverter, model_config, prompt, frac)
                if result is not None:
                    all_results.append(result)

            if (p_idx + 1) % 10 == 0:
                logger.info(
                    f"  Progreso: {p_idx+1}/{n_prompts} prompts "
                    f"({(p_idx+1)/n_prompts*100:.0f}%)"
                )

        # Guardar resultados parciales tras cada modelo
        _save_csv(all_results, csv_path)
        logger.info(f"  Resultados parciales guardados en {csv_path}")

        # Liberar memoria
        del model, tokenizer, inverter
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Guardar JSON final
    json_path = output_dir / f"{exp_config.run_name}_raw.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump([r.to_dict() for r in all_results], f, ensure_ascii=False, indent=2)
    logger.info(f"\nResultados completos guardados en {json_path}")

    # Generar resumen
    _save_summary(all_results, output_dir, exp_config.run_name)

    return all_results


def _save_csv(results: list[ExperimentResult], path: Path):
    """Guarda resultados en CSV."""
    if not results:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].to_dict().keys())
        writer.writeheader()
        writer.writerows(r.to_dict() for r in results)


def _save_summary(
    results: list[ExperimentResult],
    output_dir: Path,
    run_name: str,
):
    """Genera y guarda un resumen estadístico por grupos de análisis."""
    if not results:
        return

    data = [r.to_dict() for r in results]

    def group_summarize(data: list[dict], group_key: str) -> dict:
        groups: dict[str, list[dict]] = {}
        for row in data:
            k = str(row.get(group_key, "unknown"))
            groups.setdefault(k, []).append(row)
        return {k: summarize_metrics(v) for k, v in groups.items()}

    summary = {
        "total_experiments": len(results),
        "by_precision":      group_summarize(data, "precision"),
        "by_language":       group_summarize(data, "language"),
        "by_category":       group_summarize(data, "category"),
        "by_length_class":   group_summarize(data, "length_class"),
        "by_layer_fraction": group_summarize(data, "layer_fraction"),
        "by_model":          group_summarize(data, "model_label"),
    }

    # Overall
    summary["overall"] = summarize_metrics(data)

    summary_path = output_dir / f"{run_name}_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    logger.info(f"Resumen guardado en {summary_path}")

    # Imprimir tabla resumen en consola
    print("\n" + "="*70)
    print("RESUMEN DEL EXPERIMENTO")
    print("="*70)

    print("\n--- Por precisión (token_accuracy, exact_match) ---")
    for prec, metrics in summary["by_precision"].items():
        ta = metrics.get("token_accuracy", {})
        em = metrics.get("exact_match", {})
        print(
            f"  {prec:8s} | token_acc: {ta.get('mean', 0):.3f} ± {ta.get('std', 0):.3f} "
            f"| exact_match: {em.get('mean', 0):.3f}"
        )

    print("\n--- Por idioma ---")
    for lang, metrics in summary["by_language"].items():
        ta = metrics.get("token_accuracy", {})
        ca = metrics.get("char_accuracy", {})
        print(
            f"  {lang:4s} | token_acc: {ta.get('mean', 0):.3f} ± {ta.get('std', 0):.3f} "
            f"| char_acc: {ca.get('mean', 0):.3f}"
        )

    print("\n--- Por fracción de capa ---")
    for frac, metrics in sorted(summary["by_layer_fraction"].items()):
        ta = metrics.get("token_accuracy", {})
        print(f"  layer={frac:4s} | token_acc: {ta.get('mean', 0):.3f}")

    print()
