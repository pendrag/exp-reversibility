# SipIt Study: Inversión de LLMs cuantizados en inglés y español

Experimento que estudia cómo la **cuantización** (fp16, bf16, int8, int4)
afecta a la capacidad de inversión del algoritmo **SipIt** sobre modelos
de lenguaje transformer, comparando el comportamiento en **inglés y español**.

---

## Pregunta de investigación

> ¿Se mantiene la injectividad de los transformers —y por tanto la calidad
> de inversión de SipIt— cuando el modelo es cuantizado? ¿Existe diferencia
> sistemática entre inglés y español?

---

## Estructura del proyecto

```
sipit_study/
├── run_experiment.py        # Punto de entrada principal
├── requirements.txt
├── src/
│   ├── sipit.py             # Implementación del inversor SipIt
│   ├── model_loader.py      # Carga de modelos en distintas precisiones
│   ├── datasets.py          # Prompts en inglés y español
│   ├── metrics.py           # Métricas de evaluación (token, char, BLEU)
│   ├── experiment.py        # Orquestador del experimento
│   └── visualize.py         # Generador de figuras
├── notebooks/
│   └── analysis.ipynb       # Análisis interactivo
└── results/                 # Generado al ejecutar (CSV, JSON, figuras)
```

---

## Instalación

```bash
# 1. Crear entorno virtual (recomendado)
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# 2. Instalar dependencias base
pip install -r requirements.txt

# 3. Para cuantización int8/int4 (requiere CUDA):
pip install bitsandbytes
```

---

## Ejecución

### Prueba rápida (CPU, sin GPU necesaria)
```bash
python run_experiment.py --mode test
```
Usa Qwen2-0.5B en fp32 con una muestra pequeña. Ideal para verificar
que todo funciona antes del experimento completo.

### Experimento completo en GPU (recomendado)
```bash
python run_experiment.py --mode gpu
```
Evalúa Qwen2-0.5B y TinyLlama-1.1B en fp32/fp16/bf16/int8/int4.

### CPU únicamente (sin cuantización int8/int4)
```bash
python run_experiment.py --mode cpu
```

### Configuración personalizada
```bash
python run_experiment.py \
    --models Qwen/Qwen2-0.5B TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --precisions fp32 fp16 int8 int4 \
    --device cuda \
    --sample 40 \
    --layers 0.5 0.75 1.0 \
    --output-dir results/mi_experimento \
    --run-name prueba_01
```

### Solo figuras (desde CSV existente)
```bash
python run_experiment.py --only-figures results/sipit_experiment_raw.csv
```

---

## Variables del experimento

| Variable | Valores | Tipo |
|---|---|---|
| Precisión del modelo | fp32, fp16, bf16, int8, int4 | Independiente |
| Idioma del prompt | en (inglés), es (español) | Independiente |
| Categoría del prompt | factual, instrucción, conversacional, técnico | Independiente |
| Longitud del prompt | short (<10 words), medium, long (>25 words) | Independiente |
| Capa de extracción | 25%, 50%, 75%, 100% profundidad | Independiente |
| **Token accuracy** | [0, 1] | **Dependiente principal** |
| Exact match | {0, 1} | Dependiente |
| Char accuracy | [0, 1] | Dependiente |
| BLEU | [0, 1] | Dependiente |
| Similitud coseno media | [0, 1] | Dependiente |

---

## Figuras generadas

| Figura | Contenido |
|---|---|
| fig1_heatmap_precision_language | Token accuracy × precisión × idioma |
| fig2_exact_match_precision | Exact match por precisión (con IC 95%) |
| fig3_accuracy_vs_layer | Token accuracy según capa de extracción |
| fig4_length_vs_accuracy | Longitud del prompt vs calidad de inversión |
| fig5_boxplot_category | Distribución char_accuracy por categoría |
| fig6_metric_correlation | Correlación entre métricas |
| fig7_radar_precision | Radar comparativo de precisiones |
| fig8_language_by_category | Inglés vs español por categoría |
| fig9_degradation_vs_fp32 | Degradación relativa a baseline fp32 |

---

## Hipótesis a contrastar

**H1**: La cuantización int8/int4 reduce significativamente la token_accuracy
de SipIt respecto a fp32.

**H2**: La calidad de inversión es menor para prompts en español que en inglés,
debido a tokenización menos eficiente para texto en español.

**H3**: Las capas más profundas producen peor inversión (más transformación
acumulada), siendo la injectividad más fácil de aprovechar en capas intermedias.

**H4**: Prompts cortos se invierten mejor que largos, independientemente
de la precisión.

---

## Modelos recomendados por recurso disponible

| Recursos | Modelos sugeridos | Nota |
|---|---|---|
| Solo CPU | Qwen2-0.5B | Lento pero funciona |
| GPU 8 GB | Qwen2-0.5B, TinyLlama-1.1B | int8/int4 posible |
| GPU 16 GB | + Phi-2 (2.7B), Llama-3.2-1B | Suite completa |
| GPU 24 GB+ | + Mistral-7B, Llama-3-8B | Estudio robusto |

---

## Métricas: referencia

- **Exact match**: 1.0 si y solo si todos los tokens coinciden exactamente.
  Es la métrica del paper SipIt original. En fp32 debería ser ~1.0.
- **Token accuracy**: proporción de tokens correctos. Más informativa
  para secuencias largas donde un fallo puntual no lo arruina todo.
- **Char accuracy**: 1 - distancia_edición_normalizada. Captura errores
  sub-token (tokenización diferente pero texto similar).
- **BLEU**: overlap de n-gramas. Estándar en NLG, menos estricto.

---

## Cómo interpretar los resultados

Un resultado típico esperado:

```
--- Por precisión (token_accuracy, exact_match) ---
  fp32     | token_acc: 1.000 ± 0.000 | exact_match: 1.000   ← baseline
  fp16     | token_acc: 0.997 ± 0.018 | exact_match: 0.943
  bf16     | token_acc: 0.995 ± 0.022 | exact_match: 0.921
  int8     | token_acc: 0.872 ± 0.145 | exact_match: 0.512   ← degradación significativa
  int4     | token_acc: 0.743 ± 0.198 | exact_match: 0.301   ← inversión aproximada

--- Por idioma ---
  en   | token_acc: 0.923 ± 0.089 | char_acc: 0.941
  es   | token_acc: 0.887 ± 0.112 | char_acc: 0.901         ← ligera penalización
```

Si exact_match cae a ~0.5 en int8 pero char_accuracy se mantiene en ~0.85,
la conclusión es que la cuantización **rompe la injectividad exacta pero
conserva la información semántica** — relevante para auditoría aproximada.
