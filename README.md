# ♠️ Texas Hold'em No-Limit AI — Counterfactual EV & LightGBM

Agente inteligente para **Texas Hold'em No-Limit (3-Max & Heads-Up 1v1)** entrenado mediante **búsqueda contrafactual por Valor Esperado (EV)**, simulación estocástica **Monte Carlo** y clasificación con **LightGBM**, acompañado de una interfaz gráfica interactiva en **Pygame-CE** con telemetría HUD en tiempo real y perfilado de oponentes.

![Demo Modo Espectador 1v1](assets/demo_1v1.jpg)

---

## 🎯 Problema y Enfoque Técnico

Entrenar una IA en póker presenta el reto de la **información imperfecta** y la **alta varianza (sesgo por resultados)**:
- Un modelo ingenuo que aprende solo de si ganó o perdió una mano castiga jugadas matemáticamente óptimas tras un *bad beat* (ej. perder con `AA`) y refuerza malas jugadas que ganaron por azar.
- **Solución implementada:** En cada estado de decisión durante el entrenamiento (`2,500` manos simuladas, `7,569` estados), el motor clona la partida y ejecuta **rollouts contrafactuales** para cada acción legal (*Fold*, *Check/Call*, *Raise 65% Pot*, *Overbet 105% Pot / All-In*), etiquetando la acción de mayor **EV empírico neto (en BB)** con penalización por varianza (`0.12 BB`) y ponderación por margen de ventaja (`sample_weight`).

---

## 🏗️ Arquitectura del Proyecto

```text
├── poker_engine.py        # Motor de reglas (PokerKit), evaluador de manos, equity Monte Carlo y 19 features
├── train_bot.py           # Generación de dataset por rollouts contrafactuales EV, entrenamiento LightGBM y auditoría
├── ai_agents.py           # BotAIPro (LightGBM + aprendizaje continuo), BotFuerza (heurístico) y OpponentProfiler
├── play_gui.py            # Interfaz gráfica en Pygame-CE (mesa 3-Max, modo espectador 1v1, gráfica en vivo y SFX)
├── poker_ai_bot.joblib    # Modelo LightGBM preentrenado listo para inferencia
├── training_report.json   # Métricas completas de validación ML y rendimiento en póker
└── requirements.txt       # Dependencias del proyecto
```

### Vector de Estado (19 Features)
- **Contexto de mesa:** Calle (`Preflop`–`River`), posición normalizada y jugadores activos.
- **Economía del bote:** `pot_bb`, `to_call_bb`, `stack_bb`, `pot_odds` y `spr` (*Stack-to-Pot Ratio*).
- **Fuerza y proyectos:** Fuerza preflop, categoría de mano (`0` a `8`), `flush_draw` y `straight_draw`.
- **Estocástica y ventaja:** `mc_equity` (simulación Monte Carlo en vivo) y `ev_edge` (`mc_equity - pot_odds`).

---

## 📊 Resultados de Evaluación

El modelo **LightGBM (`450` árboles)** alcanzó **`56.80%` de Validation Accuracy** (`0.5506` Macro-F1) frente al `25.0%` base de 4 clases, y fue auditado en **600 manos por formato** contra un oponente heurístico agresivo (**Bot Fuerza**):

| Modalidad | Winrate (`bb/100`) | VPIP | PFR | Aggression Factor (AF) | Showdown Win (`W$SD`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Duelo 1v1 (Heads-Up)** | **`+81.92 bb/100`** | `25.7%` | `21.7%` | `2.54` | `55.2%` |
| **Mesa 3-Max** | **`+279.79 bb/100`** | `23.3%` | `20.0%` | `2.63` | `66.7%` |

---

## 🚀 Instalación y Uso

1. **Clonar el repositorio e instalar dependencias:**
   ```bash
   git clone [https://github.com/TU_USUARIO/texas-holdem-ai-lgbm.git](https://github.com/TU_USUARIO/texas-holdem-ai-lgbm.git)
   cd texas-holdem-ai-lgbm
   python -m venv .venv
   source .venv/Scripts/activate   # En Windows PowerShell: .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Ejecutar la interfaz gráfica (jugar 3-Max o ver duelo 1v1):**
   ```bash
   python play_gui.py
   ```
   - **`S`**: Alternar entre jugar en mesa **3-Max** y **Modo Espectador 1v1** (`Bot AI Pro` vs `Bot Fuerza`).
   - **`V`**: Cambiar velocidad de simulación (`NORMAL`, `RÁPIDO`, `TURBO`).
   - **`O`**: Mostrar / ocultar cartas de los oponentes.
   - **`P`**: Pausar / reanudar simulación en modo espectador.

3. **Reentrenar y auditar el modelo desde cero (opcional, ~30s):**
   ```bash
   python train_bot.py
   ```