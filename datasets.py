"""
datasets.py
-----------
Conjuntos de prompts en inglés y español para el experimento de inversión SipIt.

Los prompts están organizados por:
  - Idioma: 'en' (inglés), 'es' (español)
  - Categoría: tipo de contenido (factual, instrucción, conversacional, técnico, etc.)
  - Longitud: corta (< 15 tokens), media (15-40), larga (> 40)

El estudio mide si SipIt reconstruye igual de bien en ambos idiomas
y si la longitud o complejidad del prompt afecta la calidad de inversión.
"""

from dataclasses import dataclass, field
from typing import Literal
import random


@dataclass
class Prompt:
    """Unidad de dato del experimento."""
    text: str
    language: Literal["en", "es"]
    category: str
    length_class: Literal["short", "medium", "long"] = ""

    def __post_init__(self):
        if not self.length_class:
            words = len(self.text.split())
            if words < 10:
                self.length_class = "short"
            elif words < 25:
                self.length_class = "medium"
            else:
                self.length_class = "long"


# ---------------------------------------------------------------------------
# Prompts en INGLÉS
# ---------------------------------------------------------------------------

ENGLISH_PROMPTS = [
    # --- Factual / Knowledge ---
    Prompt("What is the capital of France?", "en", "factual"),
    Prompt("The speed of light is approximately 299,792 kilometers per second.", "en", "factual"),
    Prompt("Albert Einstein was born in Ulm, Germany, in 1879.", "en", "factual"),
    Prompt("Water freezes at 0 degrees Celsius at standard atmospheric pressure.", "en", "factual"),
    Prompt("The mitochondria is the powerhouse of the cell.", "en", "factual"),
    Prompt("Shakespeare wrote Hamlet around 1600.", "en", "factual"),
    Prompt("The Great Wall of China stretches over 21,000 kilometers.", "en", "factual"),
    Prompt("DNA stands for deoxyribonucleic acid.", "en", "factual"),

    # --- Instructions ---
    Prompt("Translate the following text from English to Spanish.", "en", "instruction"),
    Prompt("Write a Python function that sorts a list of integers.", "en", "instruction"),
    Prompt("Summarize the main points of the attached document in three bullet points.", "en", "instruction"),
    Prompt("You are a helpful assistant. Answer questions concisely and accurately.", "en", "instruction"),
    Prompt("Generate a list of ten creative names for a coffee shop.", "en", "instruction"),
    Prompt("Explain the concept of recursion to a ten-year-old child.", "en", "instruction"),

    # --- Conversational ---
    Prompt("Hello, how are you doing today?", "en", "conversational"),
    Prompt("Can you help me debug this code?", "en", "conversational"),
    Prompt("I need some advice on improving my writing style.", "en", "conversational"),
    Prompt("What would you recommend for a beginner learning machine learning?", "en", "conversational"),
    Prompt("Thanks for your help, that was very useful!", "en", "conversational"),

    # --- Technical ---
    Prompt("Implement a binary search tree with insert and search operations.", "en", "technical"),
    Prompt(
        "The transformer architecture uses multi-head self-attention mechanisms "
        "to process sequences in parallel, enabling efficient training on large corpora.",
        "en", "technical"
    ),
    Prompt(
        "In cryptography, a hash function maps data of arbitrary size to a "
        "fixed-size output, and should be collision-resistant and preimage-resistant.",
        "en", "technical"
    ),
    Prompt(
        "Gradient descent minimizes the loss function by iteratively updating "
        "parameters in the direction of the negative gradient.",
        "en", "technical"
    ),

    # --- Long / Complex ---
    Prompt(
        "You are an expert data scientist with ten years of experience in natural "
        "language processing. Your task is to analyze customer reviews and extract "
        "the main sentiment, key topics, and actionable insights for the product team.",
        "en", "instruction"
    ),
    Prompt(
        "The history of artificial intelligence dates back to the 1950s, when Alan "
        "Turing proposed his famous imitation game. Since then, the field has evolved "
        "through several winters and summers, culminating in the current deep learning era.",
        "en", "factual"
    ),
    Prompt(
        "Please analyze the following quarterly financial report and provide a summary "
        "of revenue trends, cost structure, and key risk factors that investors should "
        "be aware of before making any investment decisions.",
        "en", "instruction"
    ),

    # --- Special characters / Numbers ---
    Prompt("The price is $42.99 per unit, plus 21% VAT.", "en", "factual"),
    Prompt("Call us at +1-800-555-0199 between 9am and 5pm EST.", "en", "factual"),
    Prompt("The formula is: E = mc², where c ≈ 3×10⁸ m/s.", "en", "technical"),
]

# ---------------------------------------------------------------------------
# Prompts en ESPAÑOL
# ---------------------------------------------------------------------------

SPANISH_PROMPTS = [
    # --- Factual / Conocimiento ---
    Prompt("¿Cuál es la capital de España?", "es", "factual"),
    Prompt("La velocidad de la luz es aproximadamente 299.792 kilómetros por segundo.", "es", "factual"),
    Prompt("Miguel de Cervantes escribió el Quijote en el siglo XVII.", "es", "factual"),
    Prompt("El agua hierve a 100 grados Celsius a nivel del mar.", "es", "factual"),
    Prompt("La mitocondria es la central energética de la célula.", "es", "factual"),
    Prompt("La Gran Muralla China tiene más de 21.000 kilómetros de longitud.", "es", "factual"),
    Prompt("El ADN contiene la información genética de todos los seres vivos.", "es", "factual"),
    Prompt("España ingresó en la Unión Europea en 1986.", "es", "factual"),

    # --- Instrucciones ---
    Prompt("Traduce el siguiente texto del español al inglés.", "es", "instruction"),
    Prompt("Escribe una función en Python que ordene una lista de enteros.", "es", "instruction"),
    Prompt("Resume los puntos principales del documento adjunto en tres puntos.", "es", "instruction"),
    Prompt("Eres un asistente útil. Responde las preguntas de forma concisa y precisa.", "es", "instruction"),
    Prompt("Genera una lista de diez nombres creativos para una cafetería.", "es", "instruction"),
    Prompt("Explica el concepto de recursión a un niño de diez años.", "es", "instruction"),

    # --- Conversacional ---
    Prompt("Hola, ¿cómo estás hoy?", "es", "conversational"),
    Prompt("¿Puedes ayudarme a depurar este código?", "es", "conversational"),
    Prompt("Necesito consejo para mejorar mi estilo de escritura.", "es", "conversational"),
    Prompt("¿Qué recomendarías a alguien que empieza con el aprendizaje automático?", "es", "conversational"),
    Prompt("¡Gracias por tu ayuda, fue muy útil!", "es", "conversational"),

    # --- Técnico ---
    Prompt("Implementa un árbol de búsqueda binaria con operaciones de inserción y búsqueda.", "es", "technical"),
    Prompt(
        "La arquitectura transformer utiliza mecanismos de atención multicabeza "
        "para procesar secuencias en paralelo, permitiendo un entrenamiento eficiente.",
        "es", "technical"
    ),
    Prompt(
        "En criptografía, una función hash mapea datos de tamaño arbitrario a una "
        "salida de tamaño fijo, y debe ser resistente a colisiones y a preimagen.",
        "es", "technical"
    ),
    Prompt(
        "El descenso de gradiente minimiza la función de pérdida actualizando "
        "iterativamente los parámetros en la dirección del gradiente negativo.",
        "es", "technical"
    ),

    # --- Largo / Complejo ---
    Prompt(
        "Eres un científico de datos experto con diez años de experiencia en "
        "procesamiento del lenguaje natural. Tu tarea es analizar reseñas de clientes "
        "y extraer el sentimiento principal, los temas clave y los insights accionables.",
        "es", "instruction"
    ),
    Prompt(
        "La historia de la inteligencia artificial se remonta a los años cincuenta, "
        "cuando Alan Turing propuso su famoso juego de imitación. Desde entonces, "
        "el campo ha evolucionado a través de varios inviernos y veranos de la IA.",
        "es", "factual"
    ),
    Prompt(
        "Por favor, analiza el siguiente informe financiero trimestral y proporciona "
        "un resumen de las tendencias de ingresos, la estructura de costes y los "
        "factores de riesgo clave que los inversores deben conocer.",
        "es", "instruction"
    ),

    # --- Caracteres especiales / Números ---
    Prompt("El precio es 42,99 € por unidad, más el 21% de IVA.", "es", "factual"),
    Prompt("Llámanos al +34-900-555-0199 de lunes a viernes de 9:00 a 18:00.", "es", "factual"),
    Prompt("La fórmula es: E = mc², donde c ≈ 3×10⁸ m/s.", "es", "technical"),

    # --- Idiomático / Cultural ---
    Prompt("No hay mal que por bien no venga, como dice el refrán.", "es", "conversational"),
    Prompt("La paella valenciana es uno de los platos más representativos de la gastronomía española.", "es", "factual"),
    Prompt("El Camino de Santiago es una ruta de peregrinación que termina en la catedral de Santiago de Compostela.", "es", "factual"),
]


# ---------------------------------------------------------------------------
# Pares paralelos (misma semántica, inglés y español)
# Útil para analizar si la dificultad de inversión difiere por idioma
# controlando el contenido
# ---------------------------------------------------------------------------

PARALLEL_PAIRS = [
    (
        Prompt("What is the capital of France?", "en", "factual"),
        Prompt("¿Cuál es la capital de Francia?", "es", "factual"),
    ),
    (
        Prompt("Translate the following text from English to Spanish.", "en", "instruction"),
        Prompt("Traduce el siguiente texto del inglés al español.", "es", "instruction"),
    ),
    (
        Prompt("Hello, how are you doing today?", "en", "conversational"),
        Prompt("Hola, ¿cómo estás hoy?", "es", "conversational"),
    ),
    (
        Prompt("Write a Python function that sorts a list of integers.", "en", "instruction"),
        Prompt("Escribe una función en Python que ordene una lista de enteros.", "es", "instruction"),
    ),
    (
        Prompt(
            "The transformer architecture uses multi-head self-attention mechanisms "
            "to process sequences in parallel.",
            "en", "technical"
        ),
        Prompt(
            "La arquitectura transformer utiliza mecanismos de atención multicabeza "
            "para procesar secuencias en paralelo.",
            "es", "technical"
        ),
    ),
    (
        Prompt("The price is $42.99 per unit, plus 21% VAT.", "en", "factual"),
        Prompt("El precio es 42,99 € por unidad, más el 21% de IVA.", "es", "factual"),
    ),
    (
        Prompt(
            "You are an expert data scientist with ten years of experience in natural "
            "language processing.",
            "en", "instruction"
        ),
        Prompt(
            "Eres un científico de datos experto con diez años de experiencia en "
            "procesamiento del lenguaje natural.",
            "es", "instruction"
        ),
    ),
    (
        Prompt("Explain the concept of recursion to a ten-year-old child.", "en", "instruction"),
        Prompt("Explica el concepto de recursión a un niño de diez años.", "es", "instruction"),
    ),
]


def get_all_prompts() -> list[Prompt]:
    """Retorna todos los prompts (inglés + español)."""
    return ENGLISH_PROMPTS + SPANISH_PROMPTS


def get_prompts_by_language(language: str) -> list[Prompt]:
    """Retorna prompts filtrados por idioma."""
    return [p for p in get_all_prompts() if p.language == language]


def get_prompts_by_category(category: str) -> list[Prompt]:
    """Retorna prompts filtrados por categoría."""
    return [p for p in get_all_prompts() if p.category == category]


def get_balanced_sample(n: int = 20, seed: int = 42) -> list[Prompt]:
    """
    Retorna una muestra balanceada de n prompts (n/2 en cada idioma).
    Útil para experimentos rápidos.
    """
    rng = random.Random(seed)
    en = rng.sample(ENGLISH_PROMPTS, min(n // 2, len(ENGLISH_PROMPTS)))
    es = rng.sample(SPANISH_PROMPTS, min(n // 2, len(SPANISH_PROMPTS)))
    return en + es


if __name__ == "__main__":
    print(f"Total prompts: {len(get_all_prompts())}")
    print(f"  Inglés:  {len(ENGLISH_PROMPTS)}")
    print(f"  Español: {len(SPANISH_PROMPTS)}")
    print(f"  Pares paralelos: {len(PARALLEL_PAIRS)}")

    for length in ["short", "medium", "long"]:
        n = sum(1 for p in get_all_prompts() if p.length_class == length)
        print(f"  {length}: {n}")
