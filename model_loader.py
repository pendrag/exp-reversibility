"""
model_loader.py
---------------
Carga modelos en distintas precisiones (configuraciones de cuantización)
para el estudio comparativo de SipIt.

Configuraciones soportadas:
  - float32 (fp32): precisión completa, baseline
  - float16 (fp16): media precisión, estándar en GPU modernas
  - bfloat16 (bf16): brain float, mejor rango numérico, preferido en Ampere+
  - int8: cuantización de 8 bits via bitsandbytes (LLM.int8)
  - int4: cuantización de 4 bits via bitsandbytes (QLoRA-style NF4)

Modelos recomendados para el estudio (pequeños, descargables en CPU):
  - "microsoft/phi-2"               ~2.7B params, inglés
  - "Helsinki-NLP/opus-mt-es-en"    modelo de traducción (más pequeño)
  - "hiiamsid/sentence_similarity_spanish_es"
  - "dccuchile/bert-base-spanish-wwm-cased"  BERT en español
  - "PlanTL-GOB-ES/roberta-base-bne"          RoBERTa español
  - "TinyLlama/TinyLlama-1.1B-Chat-v1.0"     ~1.1B, manejable en CPU
  - "Qwen/Qwen2-0.5B"               ~0.5B, muy ligero, multilingüe
  - "google/gemma-2-2b"             requiere acceso HF
"""

import torch
import logging
from dataclasses import dataclass
from typing import Optional
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Configuración de un modelo para el experimento."""
    name: str           # Nombre en HuggingFace Hub
    precision: str      # 'fp32', 'fp16', 'bf16', 'int8', 'int4'
    device: str         # 'cpu', 'cuda', 'auto'
    label: str = ""     # Etiqueta legible para gráficas
    language: str = ""  # 'en', 'es', 'multilingual'

    def __post_init__(self):
        if not self.label:
            self.label = f"{self.name.split('/')[-1]}_{self.precision}"


def get_quantization_config(precision: str) -> Optional[BitsAndBytesConfig]:
    """Construye la configuración de cuantización para bitsandbytes."""
    if precision == "int8":
        return BitsAndBytesConfig(load_in_8bit=True)
    elif precision == "int4":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
    return None


def get_torch_dtype(precision: str) -> Optional[torch.dtype]:
    """Mapea nombre de precisión a dtype de PyTorch."""
    mapping = {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "int8": torch.float16,  # El modelo se carga en fp16 y se cuantiza
        "int4": torch.float16,
    }
    return mapping.get(precision, torch.float32)


def load_model(config: ModelConfig):
    """
    Carga un modelo y su tokenizador según la configuración especificada.

    Retorna
    -------
    (model, tokenizer) : tupla con el modelo y tokenizador listos para inferencia.
    """
    logger.info(f"Cargando {config.name} en precisión {config.precision}...")

    tokenizer = AutoTokenizer.from_pretrained(
        config.name,
        trust_remote_code=True,
    )

    # Añadir token de padding si no existe (necesario para algunos modelos)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_config = get_quantization_config(config.precision)
    dtype = get_torch_dtype(config.precision)

    load_kwargs = {
        "trust_remote_code": True,
        "output_hidden_states": True,
    }

    if quant_config is not None:
        # Cuantización int8/int4: requiere bitsandbytes y preferiblemente CUDA
        load_kwargs["quantization_config"] = quant_config
        load_kwargs["device_map"] = config.device if config.device != "cpu" else "auto"
    else:
        load_kwargs["torch_dtype"] = dtype
        load_kwargs["device_map"] = config.device if config.device != "cpu" else None

    model = AutoModelForCausalLM.from_pretrained(config.name, **load_kwargs)

    if config.device == "cpu" and quant_config is None:
        model = model.to(config.device)

    model.eval()

    # Calcular tamaño efectivo del modelo en memoria
    param_bytes = sum(
        p.numel() * p.element_size() for p in model.parameters()
    )
    logger.info(
        f"  Modelo cargado. Parámetros: {sum(p.numel() for p in model.parameters()):,} "
        f"| Memoria: {param_bytes / 1e6:.1f} MB"
    )

    return model, tokenizer


# ---------------------------------------------------------------------------
# Configuraciones de experimento predefinidas
# ---------------------------------------------------------------------------

# Para CPU (sin GPU): usar modelos muy pequeños
CPU_CONFIGS = [
    ModelConfig("Qwen/Qwen2-0.5B",  "fp32", "cpu", "Qwen2-0.5B fp32",  "multilingual"),
    ModelConfig("Qwen/Qwen2-0.5B",  "fp16", "cpu", "Qwen2-0.5B fp16",  "multilingual"),
]

# Para GPU (CUDA): incluir cuantización int8/int4
GPU_CONFIGS = [
    ModelConfig("Qwen/Qwen2-0.5B",  "fp32", "cuda", "Qwen2-0.5B fp32",  "multilingual"),
    ModelConfig("Qwen/Qwen2-0.5B",  "fp16", "cuda", "Qwen2-0.5B fp16",  "multilingual"),
    ModelConfig("Qwen/Qwen2-0.5B",  "bf16", "cuda", "Qwen2-0.5B bf16",  "multilingual"),
    ModelConfig("Qwen/Qwen2-0.5B",  "int8", "cuda", "Qwen2-0.5B int8",  "multilingual"),
    ModelConfig("Qwen/Qwen2-0.5B",  "int4", "cuda", "Qwen2-0.5B int4",  "multilingual"),
    ModelConfig("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "fp32", "cuda", "TinyLlama fp32", "en"),
    ModelConfig("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "fp16", "cuda", "TinyLlama fp16", "en"),
    ModelConfig("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "int8", "cuda", "TinyLlama int8", "en"),
    ModelConfig("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "int4", "cuda", "TinyLlama int4", "en"),
]

# Configuración mínima para pruebas rápidas (desarrollo)
TEST_CONFIG = [
    ModelConfig("Qwen/Qwen2-0.5B", "fp32", "cpu", "Qwen2-0.5B fp32", "multilingual"),
]
