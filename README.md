# No-Limit Texas Hold'em AI — Counterfactual EV Optimization & LightGBM

Agente autónomo para **Texas Hold'em No-Limit (3-Max y Heads-Up 1v1)** basado en **búsqueda contrafactual por Valor Esperado (EV)**, estimación estocástica de *equity* mediante simulación **Monte Carlo** y clasificación con **LightGBM** (*Gradient Boosted Decision Trees*). Incluye un entorno gráfico en **Pygame-CE** con telemetría HUD en tiempo real, perfilado estadístico de oponentes y aprendizaje continuo con validación de no-regresión.

<img width="1711" height="960" alt="Bot AI Pro vs Bot Fuerza - Telemetry HUD" src="https://github.com/user-attachments/assets/79f37af8-c94e-40f5-a7b5-a9e794af5b80" />

---

## Formulación del Problema y Metodología

El entrenamiento de agentes en póker presenta dos desafíos estructurales: **observabilidad parcial (información imperfecta)** y **alta varianza estocástica**:

* **Mitigación del sesgo por resultados (*Result-Oriented Bias*):** Entrenar un modelo directamente a partir de la ganancia o pérdida final de una mano induce políticas subóptimas, penalizando decisiones con expectativa matemática positiva tras un *bad beat* y reforzando jugadas negativas que ganaron por varianza en el *board*.
* **Etiquetado mediante *Rollouts* Contrafactuales (EV):** Durante la generación del conjunto de entrenamiento (`2,500` manos simuladas, `7,569` estados de decisión), el motor clona el estado exacto de la partida (`copy.deepcopy`) y ejecuta $K = 5$ simulaciones completas hasta el *showdown* para cada acción legal dentro del espacio discretizado $\mathcal{A} = \{0: \text{Fold},\ 1: \text{Check/Call},\ 2: \text{Raise } 65\%\text{ Pot},\ 3: \text{Overbet } 105\%\text{ Pot / All-In}\}$.
* **Penalización de varianza y ponderación por margen:** Se aplica una penalización de regularización de `0.12 BB` sobre acciones agresivas ($a \in \{2, 3\}$) para exigir una ventaja neta antes de inflar el bote, y se asigna a cada muestra un peso $w_i \in [1.0, 4.0]$ proporcional al diferencial de EV entre la acción óptima y la segunda mejor alternativa.

---

## Arquitectura del Sistema

```text
├── poker_engine.py        # Motor de reglas (PokerKit), evaluador combinatorio, Monte Carlo y 19 features
├── train_bot.py           # Generación de dataset por rollouts contrafactuales EV, entrenamiento y auditoría
├── ai_agents.py           # BotAIPro (LightGBM + aprendizaje continuo), BotFuerza (heurístico) y OpponentProfiler
├── play_gui.py            # Interfaz gráfica en Pygame-CE (mesa 3-Max, modo espectador 1v1, HUD y gráficas)
├── poker_ai_bot.joblib    # Artefacto serializado del modelo LightGBM preentrenado
├── training_report.json   # Registro estructurado de métricas de validación ML y auditoría de juego
└── requirements.txt       # Especificación de dependencias del entorno
```

### Representación de Estado (19 Features)

* **Contexto posicional y dinámica de mesa (3):** Calle actual (`street` $\in \{0..3\}$), posición relativa normalizada (`position_norm`) y jugadores activos (`active_players`).
* **Estructura económica y gestión de riesgo (5):** Tamaño del bote (`pot_bb`), costo de igualar (`to_call_bb`), pila efectiva (`stack_bb`), probabilidad implícita del bote (`pot_odds`) y relación pila-bote (`spr`, *Stack-to-Pot Ratio*).
* **Evaluación combinatoria y proyectos (9):** Rango de carta alta y baja (`high_rank`, `low_rank`), indicadores de pareja y mismo palo (`is_pair`, `is_suited`), conectividad (`gap`), fuerza inicial (`preflop_strength`), jerarquía formada (`hand_category` $\in \{0..8\}$) y detectores de proyectos vivos (`flush_draw`, `straight_draw`).
* **Inferencia estocástica y ventaja esperada (2):** Probabilidad empírica de victoria mediante simulación Monte Carlo (`mc_equity`) y margen neto sobre *pot odds* (`ev_edge` $= \text{mc\_equity} - \text{pot\_odds}$).

### Aprendizaje Continuo con Control de Regresión

En tiempo de ejecución, `BotAIPro` almacena en un búfer circular (`human_learned_experience.csv`, capacidad máxima de `3,000` transiciones) las decisiones asociadas a manos con retorno neto positivo. Cada `4` manos, `maybe_retrain()` entrena un clasificador candidato y lo somete a una evaluación comparativa de `150` manos en formato 1v1; el modelo activo solo se reemplaza si el candidato supera el *winrate* histórico registrado (`best_winrate`).

---

## Evaluación Experimental y Métricas

El clasificador **LightGBM** (`450` estimadores, tasa de aprendizaje `0.04`, `num_leaves=31`) obtuvo un **Validation Accuracy de `56.80%`** (frente al `25.00%` de línea base aleatoria para 4 clases), un **Macro F1-Score de `0.5506`** y un **Log-Loss de `0.9886`**.

La política resultante fue auditada en **600 manos por modalidad** (`SB/BB = 10/20`, pilas iniciales de `50 BB`) frente a un agente heurístico agresivo (`BotFuerza`):

| Modalidad | Winrate (`bb/100`) | IC 95% (`bb/100`) | VPIP | PFR | Aggression Factor (AF) | Showdown Win (`W$SD`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Duelo 1v1 (Heads-Up)** | **`+81.92 bb/100`** | `± 182.50` | `25.7%` | `21.7%` | `2.54` | `55.2%` |
| **Mesa 3-Max** | **`+279.79 bb/100`** | `± 173.06` | `23.3%` | `20.0%` | `2.63` | `66.7%` |

---

## Instalación y Ejecución

1. **Clonar el repositorio e instalar dependencias:**
   ```bash
   git clone [https://github.com/TU_USUARIO/texas-holdem-ai-lgbm.git](https://github.com/TU_USUARIO/texas-holdem-ai-lgbm.git)
   cd texas-holdem-ai-lgbm
   python -m venv .venv
   source .venv/Scripts/activate   # En Windows PowerShell: .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Iniciar el entorno gráfico interactivo:**
   ```bash
   python play_gui.py
   ```
   * **`S`**: Alternar entre participación en mesa **3-Max** y **Modo Espectador 1v1** (`BotAIPro` vs. `BotFuerza`).
   * **`V`**: Ciclar velocidad de simulación (`NORMAL`, `RÁPIDO`, `TURBO`).
   * **`O`**: Alternar visibilidad de cartas ocultas de los oponentes.
   * **`P`**: Pausar o reanudar la simulación en modo espectador.

3. **Reentrenar el modelo y regenerar reportes de auditoría (~30 s):**
   ```bash
   python train_bot.py
   ```
