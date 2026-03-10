"""
metrics.py
----------
Métricas para evaluar la calidad de la inversión de texto.

Para medir si el texto reconstruido por SipIt coincide con el original,
usamos métricas a distintos niveles de granularidad:

  1. Token level   → exactitud token a token (más estricta)
  2. Character level → edit distance normalizada
  3. Semantic level  → similitud coseno de embeddings (más permisiva)
  4. BLEU / ROUGE  → métricas estándar de NLG (n-gram overlap)

La métrica primaria del paper SipIt es la exactitud exacta (exact match),
pero para cuantización la reconstrucción puede ser semánticamente correcta
aunque no token-idéntica, por lo que usamos el conjunto completo.
"""

import math
from typing import Optional


# ---------------------------------------------------------------------------
# Métricas a nivel de token
# ---------------------------------------------------------------------------

def token_exact_match(original_ids: list[int], reconstructed_ids: list[int]) -> float:
    """
    1.0 si los dos sequences de tokens son idénticas, 0.0 si no.
    Métrica principal de SipIt.
    """
    if len(original_ids) != len(reconstructed_ids):
        return 0.0
    return float(original_ids == reconstructed_ids)


def token_accuracy(original_ids: list[int], reconstructed_ids: list[int]) -> float:
    """
    Proporción de posiciones donde el token coincide exactamente.
    Más informativa que exact_match para secuencias largas.
    """
    if not original_ids:
        return 1.0
    min_len = min(len(original_ids), len(reconstructed_ids))
    matches = sum(a == b for a, b in zip(original_ids[:min_len], reconstructed_ids[:min_len]))
    # Penalizar diferencias de longitud
    length_penalty = min_len / max(len(original_ids), len(reconstructed_ids))
    return (matches / min_len) * length_penalty if min_len > 0 else 0.0


def token_f1(original_ids: list[int], reconstructed_ids: list[int]) -> float:
    """
    F1 a nivel de token (ignora orden, mide solapamiento de conjuntos).
    Útil cuando la inversión produce los tokens correctos en orden diferente.
    """
    orig_set = set(original_ids)
    rec_set = set(reconstructed_ids)
    if not orig_set and not rec_set:
        return 1.0
    if not orig_set or not rec_set:
        return 0.0
    intersection = orig_set & rec_set
    precision = len(intersection) / len(rec_set)
    recall = len(intersection) / len(orig_set)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


# ---------------------------------------------------------------------------
# Métricas a nivel de carácter
# ---------------------------------------------------------------------------

def edit_distance(s1: str, s2: str) -> int:
    """Distancia de Levenshtein entre dos strings."""
    if len(s1) < len(s2):
        return edit_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    prev = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        curr = [i + 1]
        for j, c2 in enumerate(s2):
            ins = prev[j + 1] + 1
            del_ = curr[j] + 1
            sub = prev[j] + (c1 != c2)
            curr.append(min(ins, del_, sub))
        prev = curr
    return prev[-1]


def normalized_edit_distance(original: str, reconstructed: str) -> float:
    """
    Distancia de edición normalizada por la longitud máxima.
    0.0 = idéntico, 1.0 = completamente diferente.
    """
    if not original and not reconstructed:
        return 0.0
    max_len = max(len(original), len(reconstructed))
    if max_len == 0:
        return 0.0
    return edit_distance(original, reconstructed) / max_len


def character_accuracy(original: str, reconstructed: str) -> float:
    """1 - normalized_edit_distance. Más intuitivo."""
    return 1.0 - normalized_edit_distance(original, reconstructed)


# ---------------------------------------------------------------------------
# Métricas n-gram (BLEU simplificado)
# ---------------------------------------------------------------------------

def ngram_precision(reference: list, hypothesis: list, n: int) -> float:
    """Precisión de n-gramas del estilo BLEU."""
    if len(hypothesis) < n:
        return 0.0

    ref_ngrams: dict = {}
    for i in range(len(reference) - n + 1):
        ng = tuple(reference[i:i+n])
        ref_ngrams[ng] = ref_ngrams.get(ng, 0) + 1

    match = 0
    hyp_count: dict = {}
    for i in range(len(hypothesis) - n + 1):
        ng = tuple(hypothesis[i:i+n])
        hyp_count[ng] = hyp_count.get(ng, 0) + 1

    for ng, count in hyp_count.items():
        match += min(count, ref_ngrams.get(ng, 0))

    denom = max(1, len(hypothesis) - n + 1)
    return match / denom


def bleu_score(reference_ids: list[int], hypothesis_ids: list[int], max_n: int = 4) -> float:
    """
    BLEU score simplificado (sin corpus-level smoothing) a nivel de tokens.
    Usa las 4 primeras órdenes de n-gramas.
    """
    if not hypothesis_ids:
        return 0.0

    # Brevity penalty
    bp = min(1.0, math.exp(1 - len(reference_ids) / max(len(hypothesis_ids), 1)))

    precisions = []
    for n in range(1, max_n + 1):
        p = ngram_precision(reference_ids, hypothesis_ids, n)
        precisions.append(p)

    # Si alguna precisión es 0, BLEU = 0
    if any(p == 0 for p in precisions):
        return 0.0

    log_avg = sum(math.log(p) for p in precisions) / max_n
    return bp * math.exp(log_avg)


# ---------------------------------------------------------------------------
# Agregador de métricas
# ---------------------------------------------------------------------------

def compute_all_metrics(
    original_text: str,
    reconstructed_text: str,
    original_ids: list[int],
    reconstructed_ids: list[int],
) -> dict:
    """
    Calcula el conjunto completo de métricas para un par original/reconstruido.

    Retorna dict con todas las métricas, listo para guardar en DataFrame.
    """
    return {
        # Token-level
        "exact_match":     token_exact_match(original_ids, reconstructed_ids),
        "token_accuracy":  token_accuracy(original_ids, reconstructed_ids),
        "token_f1":        token_f1(original_ids, reconstructed_ids),
        "bleu":            bleu_score(original_ids, reconstructed_ids),
        # Character-level
        "char_accuracy":   character_accuracy(original_text, reconstructed_text),
        "edit_distance":   edit_distance(original_text, reconstructed_text),
        "norm_edit_dist":  normalized_edit_distance(original_text, reconstructed_text),
        # Longitud
        "orig_len_tokens": len(original_ids),
        "rec_len_tokens":  len(reconstructed_ids),
        "orig_len_chars":  len(original_text),
    }


def summarize_metrics(results: list[dict]) -> dict:
    """
    Calcula estadísticas descriptivas (media, mediana, std) sobre una lista de resultados.
    """
    if not results:
        return {}

    numeric_keys = [
        "exact_match", "token_accuracy", "token_f1", "bleu",
        "char_accuracy", "norm_edit_dist", "orig_len_tokens",
    ]

    summary = {}
    for key in numeric_keys:
        values = [r[key] for r in results if key in r]
        if not values:
            continue
        n = len(values)
        mean = sum(values) / n
        variance = sum((v - mean) ** 2 for v in values) / n
        std = variance ** 0.5
        sorted_vals = sorted(values)
        median = sorted_vals[n // 2] if n % 2 else (sorted_vals[n//2-1] + sorted_vals[n//2]) / 2
        summary[key] = {
            "mean": round(mean, 4),
            "median": round(median, 4),
            "std": round(std, 4),
            "min": round(min(values), 4),
            "max": round(max(values), 4),
            "n": n,
        }
    return summary


if __name__ == "__main__":
    # Test rápido
    orig = "Hello, how are you?"
    orig_ids = [9906, 11, 1268, 527, 499, 30]

    # Reconstrucción perfecta
    metrics = compute_all_metrics(orig, orig, orig_ids, orig_ids)
    print("Reconstrucción perfecta:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    # Reconstrucción con error
    rec = "Hello, how is you?"
    rec_ids = [9906, 11, 1268, 374, 499, 30]
    metrics2 = compute_all_metrics(orig, rec, orig_ids, rec_ids)
    print("\nReconstrucción con un error:")
    for k, v in metrics2.items():
        print(f"  {k}: {v}")
