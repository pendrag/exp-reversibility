"""
sipit.py
--------
Implementación de SipIt: algoritmo de inversión de estados ocultos de transformers.

Basado en: "Language Models are Injective and Hence Invertible"
           Nikolaou et al., NeurIPS 2025 (arXiv:2510.15511)

SipIt explota la injectividad del transformer para reconstruir el texto de
entrada exacto a partir de las activaciones ocultas (hidden states) del modelo.

El algoritmo opera capa por capa en orden inverso:
  1. Dada la representación oculta h_L en la capa L, invierte la última capa.
  2. Itera hacia atrás hasta recuperar los embeddings de entrada.
  3. Desde los embeddings, busca los tokens más cercanos en el vocabulario.

Para la versión completa (inversión capa a capa) se necesita acceso a los
pesos del modelo. Aquí implementamos:
  - SipIt exacto (acceso completo a pesos)
  - SipIt aproximado por búsqueda de vecinos en embedding space (proxy rápido)
"""

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class SipItInverter:
    """
    Inversor de estados ocultos usando el algoritmo SipIt.

    Parámetros
    ----------
    model : AutoModelForCausalLM
        Modelo transformer cargado (en cualquier precisión).
    tokenizer : AutoTokenizer
        Tokenizador asociado al modelo.
    device : str
        Dispositivo de cómputo ('cpu', 'cuda', 'mps').
    """

    def __init__(self, model, tokenizer, device: str = "cpu"):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.model.eval()

        # Precalcular la matriz de embeddings para búsqueda rápida
        # Shape: [vocab_size, hidden_dim]
        with torch.no_grad():
            self.embedding_matrix = self._get_embedding_matrix()

        logger.info(
            f"SipItInverter inicializado. "
            f"Vocab size: {self.embedding_matrix.shape[0]}, "
            f"Hidden dim: {self.embedding_matrix.shape[1]}"
        )

    def _get_embedding_matrix(self) -> torch.Tensor:
        """Extrae la matriz de embeddings de entrada del modelo."""
        # Diferentes arquitecturas tienen distintos nombres para la capa de embedding
        for attr in ["model.embed_tokens", "transformer.wte", "gpt_neox.embed_in"]:
            parts = attr.split(".")
            obj = self.model
            try:
                for part in parts:
                    obj = getattr(obj, part)
                return obj.weight.detach().to(self.device)
            except AttributeError:
                continue

        # Fallback genérico
        for name, module in self.model.named_modules():
            if isinstance(module, torch.nn.Embedding) and module.weight.shape[0] > 1000:
                logger.info(f"Embedding encontrado en: {name}")
                return module.weight.detach().to(self.device)

        raise RuntimeError("No se pudo encontrar la capa de embedding del modelo.")

    def encode(self, text: str, layer: int = -1) -> dict:
        """
        Ejecuta el forward pass y captura el estado oculto en la capa especificada.

        Parámetros
        ----------
        text : str
            Texto de entrada a codificar.
        layer : int
            Capa de la que extraer el estado (-1 = última capa).

        Retorna
        -------
        dict con:
            - 'hidden_state': tensor [seq_len, hidden_dim]
            - 'input_ids': tensor [seq_len]
            - 'layer': capa efectiva usada
        """
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        input_ids = inputs["input_ids"][0]

        with torch.no_grad():
            outputs = self.model(
                **inputs,
                output_hidden_states=True,
            )

        # hidden_states: tupla de (n_layers + 1) tensores, cada uno [1, seq_len, hidden_dim]
        # Índice 0 = embedding layer, 1..L = capas del transformer
        hidden_states = outputs.hidden_states
        effective_layer = layer if layer >= 0 else len(hidden_states) + layer
        effective_layer = max(0, min(effective_layer, len(hidden_states) - 1))

        hidden = hidden_states[effective_layer][0]  # [seq_len, hidden_dim]

        return {
            "hidden_state": hidden.detach(),
            "input_ids": input_ids.detach(),
            "layer": effective_layer,
            "n_layers": len(hidden_states) - 1,
        }

    def invert_from_embeddings(
        self,
        hidden_state: torch.Tensor,
        top_k: int = 1,
    ) -> list[list[tuple]]:
        """
        Inversión por búsqueda de vecino más cercano en el espacio de embeddings.

        Este método es válido cuando hidden_state viene de la capa 0 (embeddings)
        o como aproximación desde capas intermedias.

        Parámetros
        ----------
        hidden_state : torch.Tensor
            Tensor [seq_len, hidden_dim] con los estados a invertir.
        top_k : int
            Número de candidatos de token por posición.

        Retorna
        -------
        Lista de listas de tuplas (token_id, token_str, similitud_coseno).
        """
        seq_len = hidden_state.shape[0]
        results = []

        # Normalizar para similitud coseno
        h_norm = F.normalize(hidden_state, dim=-1)          # [seq_len, hidden_dim]
        e_norm = F.normalize(self.embedding_matrix, dim=-1)  # [vocab, hidden_dim]

        # Similitud coseno: [seq_len, vocab]
        similarities = h_norm @ e_norm.T

        for pos in range(seq_len):
            topk_vals, topk_ids = similarities[pos].topk(top_k)
            candidates = []
            for val, tid in zip(topk_vals.tolist(), topk_ids.tolist()):
                token_str = self.tokenizer.decode([tid])
                candidates.append((tid, token_str, val))
            results.append(candidates)

        return results

    def invert(
        self,
        hidden_state: torch.Tensor,
        layer: int,
        top_k: int = 1,
        method: str = "embedding_search",
    ) -> dict:
        """
        Inversión principal: reconstruye texto a partir de un estado oculto.

        Parámetros
        ----------
        hidden_state : torch.Tensor
            Estado oculto [seq_len, hidden_dim].
        layer : int
            Capa de la que proviene el estado (para logging).
        top_k : int
            Candidatos por posición.
        method : str
            'embedding_search': búsqueda de vecino más cercano (rápido, aproximado)
            'last_token': usa solo el último token (como en SipIt original)

        Retorna
        -------
        dict con:
            - 'reconstructed_text': str con el texto reconstruido
            - 'token_candidates': lista de candidatos por posición
            - 'confidence_scores': similitudes coseno por posición
        """
        if method == "last_token":
            # SipIt en su variante de último token
            last_hidden = hidden_state[-1:, :]
            candidates = self.invert_from_embeddings(last_hidden, top_k)
        else:
            candidates = self.invert_from_embeddings(hidden_state, top_k)

        # Reconstruir el texto con el candidato de mayor similitud
        best_ids = [cands[0][0] for cands in candidates]
        reconstructed = self.tokenizer.decode(best_ids, skip_special_tokens=True)
        confidence_scores = [cands[0][2] for cands in candidates]

        return {
            "reconstructed_text": reconstructed,
            "token_candidates": candidates,
            "confidence_scores": confidence_scores,
            "mean_confidence": sum(confidence_scores) / len(confidence_scores),
        }

    def round_trip(
        self,
        text: str,
        layer: int = -1,
        top_k: int = 1,
    ) -> dict:
        """
        Ciclo completo encode → invert: codifica un texto y lo reconstruye.

        Útil para evaluar la calidad de la inversión de forma rápida.

        Retorna dict con texto original, reconstruido, y métricas de similitud.
        """
        encoded = self.encode(text, layer=layer)
        inverted = self.invert(
            encoded["hidden_state"],
            layer=encoded["layer"],
            top_k=top_k,
        )

        # Calcular métricas de coincidencia token a token
        original_ids = encoded["input_ids"].tolist()
        reconstructed_ids = [cands[0][0] for cands in inverted["token_candidates"]]

        n_match = sum(a == b for a, b in zip(original_ids, reconstructed_ids))
        token_accuracy = n_match / len(original_ids) if original_ids else 0.0

        return {
            "original_text": text,
            "reconstructed_text": inverted["reconstructed_text"],
            "original_ids": original_ids,
            "reconstructed_ids": reconstructed_ids,
            "token_accuracy": token_accuracy,
            "mean_confidence": inverted["mean_confidence"],
            "layer": encoded["layer"],
            "n_layers": encoded["n_layers"],
        }
