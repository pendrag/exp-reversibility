"""
run_experiment.py
-----------------
Punto de entrada principal del experimento SipIt.

Uso:
    # Experimento completo en GPU
    python run_experiment.py --mode gpu

    # Experimento mínimo en CPU (para verificar que todo funciona)
    python run_experiment.py --mode cpu

    # Solo generar figuras desde CSV existente
    python run_experiment.py --only-figures results/sipit_experiment_raw.csv

    # Personalizado
    python run_experiment.py \\
        --models Qwen/Qwen2-0.5B TinyLlama/TinyLlama-1.1B-Chat-v1.0 \\
        --precisions fp32 fp16 int8 \\
        --device cuda \\
        --output-dir results/custom_run
"""

import argparse
import logging
import sys
from pathlib import Path

# Añadir src al path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from model_loader import ModelConfig, CPU_CONFIGS, GPU_CONFIGS, TEST_CONFIG
from datasets import get_all_prompts, get_balanced_sample
from experiment import ExperimentConfig, run_experiment
from visualize import generate_all_figures

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def build_configs(models: list[str], precisions: list[str], device: str) -> list[ModelConfig]:
    """Construye configuraciones de modelo a partir de argumentos CLI."""
    configs = []
    for model_name in models:
        for precision in precisions:
            # int8/int4 requieren CUDA
            if precision in ("int8", "int4") and device == "cpu":
                logger.warning(
                    f"Saltando {model_name} {precision}: "
                    f"int8/int4 requieren CUDA, no disponible en CPU."
                )
                continue
            configs.append(
                ModelConfig(
                    name=model_name,
                    precision=precision,
                    device=device,
                    label=f"{model_name.split('/')[-1]}_{precision}",
                )
            )
    return configs


def main():
    parser = argparse.ArgumentParser(
        description="Experimento SipIt: inversión de LLMs cuantizados en inglés y español"
    )
    parser.add_argument(
        "--mode",
        choices=["cpu", "gpu", "test"],
        default="test",
        help=(
            "Modo de ejecución: "
            "'test' = mínimo (1 modelo, muestra pequeña), "
            "'cpu' = modelos ligeros en CPU, "
            "'gpu' = suite completa en CUDA"
        ),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Modelos HuggingFace a evaluar (anula --mode)",
    )
    parser.add_argument(
        "--precisions",
        nargs="+",
        default=None,
        choices=["fp32", "fp16", "bf16", "int8", "int4"],
        help="Precisiones a evaluar (anula --mode)",
    )
    parser.add_argument(
        "--device",
        default=None,
        choices=["cpu", "cuda", "mps", "auto"],
        help="Dispositivo de cómputo (anula --mode)",
    )
    parser.add_argument(
        "--output-dir",
        default="results",
        help="Directorio para guardar resultados y figuras",
    )
    parser.add_argument(
        "--run-name",
        default="sipit_experiment",
        help="Nombre del run (prefijo de los archivos de resultados)",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Usar solo N prompts balanceados (útil para pruebas rápidas)",
    )
    parser.add_argument(
        "--layers",
        nargs="+",
        type=float,
        default=[0.25, 0.5, 0.75, 1.0],
        help="Fracciones de capa a estudiar (ej: 0.25 0.5 0.75 1.0)",
    )
    parser.add_argument(
        "--only-figures",
        metavar="CSV_PATH",
        default=None,
        help="Saltar experimento y generar solo figuras desde CSV existente",
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # Modo: solo figuras
    # -----------------------------------------------------------------------
    if args.only_figures:
        logger.info(f"Generando figuras desde {args.only_figures}...")
        generate_all_figures(args.only_figures, str(output_dir))
        return

    # -----------------------------------------------------------------------
    # Construir configuraciones de modelo
    # -----------------------------------------------------------------------
    if args.models and args.precisions:
        device = args.device or ("cuda" if _cuda_available() else "cpu")
        model_configs = build_configs(args.models, args.precisions, device)
    elif args.mode == "test":
        logger.info("Modo TEST: usando configuración mínima (1 modelo, fp32, CPU)")
        model_configs = TEST_CONFIG
    elif args.mode == "cpu":
        logger.info("Modo CPU: modelos ligeros en precisión reducida")
        model_configs = CPU_CONFIGS
    else:  # gpu
        if not _cuda_available():
            logger.error("Modo GPU seleccionado pero CUDA no disponible.")
            sys.exit(1)
        model_configs = GPU_CONFIGS

    logger.info(f"Configuraciones de modelo: {len(model_configs)}")
    for cfg in model_configs:
        logger.info(f"  {cfg.label} | device={cfg.device}")

    # -----------------------------------------------------------------------
    # Prompts
    # -----------------------------------------------------------------------
    if args.sample:
        prompts = get_balanced_sample(n=args.sample)
        logger.info(f"Muestra balanceada: {len(prompts)} prompts")
    else:
        prompts = get_all_prompts()
        logger.info(f"Dataset completo: {len(prompts)} prompts")

    # -----------------------------------------------------------------------
    # Ejecutar experimento
    # -----------------------------------------------------------------------
    exp_config = ExperimentConfig(
        model_configs=model_configs,
        prompts=prompts,
        layer_fractions=args.layers,
        output_dir=str(output_dir),
        run_name=args.run_name,
    )

    logger.info("\nIniciando experimento...")
    results = run_experiment(exp_config)

    if not results:
        logger.error("No se obtuvieron resultados. Verifica la configuración.")
        sys.exit(1)

    # -----------------------------------------------------------------------
    # Generar figuras
    # -----------------------------------------------------------------------
    csv_path = output_dir / f"{args.run_name}_raw.csv"
    if csv_path.exists():
        logger.info("\nGenerando figuras...")
        generate_all_figures(str(csv_path), str(output_dir))
    else:
        logger.warning("CSV de resultados no encontrado, saltando figuras.")

    logger.info(f"\nExperimento completado. Resultados en: {output_dir.resolve()}")


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


if __name__ == "__main__":
    main()
