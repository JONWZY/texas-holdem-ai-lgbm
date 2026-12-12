import os
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from poker_engine import (
    FEATURE_COLUMNS,
    create_pokerkit_state,
    execute_action_class,
    extract_state_features,
)


class OpponentProfiler:
    """Rastrea tendencias del rival humano en tiempo real para el HUD."""

    def __init__(self):
        self.total_actions = 0
        self.calls = 0
        self.raises = 0
        self.faced_bet = 0
        self.folded_to_bet = 0

    def record(self, to_call, exec_cls):
        """Registra la acción humana (0=Fold, 1=Check/Call, 2=Raise, 3=Overbet/All-In)."""
        self.total_actions += 1
        if to_call > 0:
            self.faced_bet += 1
            if exec_cls == 0:
                self.folded_to_bet += 1

        if exec_cls in (2, 3):
            self.raises += 1
        elif exec_cls == 1 and to_call > 0:
            self.calls += 1

    def record_action(self, action_type, to_call=0):
        if isinstance(action_type, (int, np.integer)):
            self.record(to_call, int(action_type))
            return
        act = str(action_type).lower()
        if "fold" in act:
            cls_id = 0
        elif any(k in act for k in ("raise", "bet", "all", "overbet")):
            cls_id = 2
        else:
            cls_id = 1
        self.record(to_call, cls_id)

    update = record_action
    observe = record_action

    def get_profile(self):
        if self.total_actions < 6:
            return "BALANCED", "CALIBRANDO (POCAS MANOS)"

        call_rate = self.calls / max(self.total_actions, 1)
        raise_rate = self.raises / max(self.total_actions, 1)
        fold_to_bet_rate = self.folded_to_bet / max(self.faced_bet, 1)

        if call_rate >= 0.48 and fold_to_bet_rate < 0.35:
            return "CALLING_STATION", "CALLING STATION (PAGA DE MÁS)"
        if raise_rate >= 0.38:
            return "MANIAC", "MANIAC (MUY AGRESIVO)"
        if fold_to_bet_rate >= 0.62 and raise_rate < 0.18:
            return "TIGHT", "TIGHT / NIT (MUY CONSERVADOR)"
        return "BALANCED", "EQUILIBRADO (TAG)"


class BotAIPro:
    """Agente principal impulsado por LightGBM (EV contrafactual) + Monte Carlo."""

    def __init__(
        self,
        model_path="poker_ai_bot.joblib",
        exp_csv_path="human_learned_experience.csv",
    ):
        self.model_path = model_path
        self.exp_csv_path = exp_csv_path
        self.profiler = OpponentProfiler()
        self.feature_columns = list(FEATURE_COLUMNS)
        self.best_winrate = 0.0
        self.learned_buffer = []
        self.model = self._load_or_init_model()
        self._load_existing_buffer()

    def _load_or_init_model(self):
        if os.path.exists(self.model_path):
            bundle = joblib.load(self.model_path)
            if isinstance(bundle, dict) and "model" in bundle:
                self.feature_columns = bundle.get("feature_columns", list(FEATURE_COLUMNS))
                self.best_winrate = float(bundle.get("best_winrate", 0.0))
                return bundle["model"]

        rng = np.random.default_rng(42)
        X_dummy = pd.DataFrame(rng.uniform(0, 1, size=(40, len(self.feature_columns))), columns=self.feature_columns)
        y_dummy = np.array([i % 4 for i in range(40)])
        clf = LGBMClassifier(n_estimators=20, random_state=42, verbose=-1)
        clf.fit(X_dummy, y_dummy)
        return clf

    def _load_existing_buffer(self):
        if os.path.exists(self.exp_csv_path):
            try:
                df = pd.read_csv(self.exp_csv_path)
                req = self.feature_columns + ["action_class"]
                if all(c in df.columns for c in req):
                    self.learned_buffer = df[req].to_dict(orient="records")
            except Exception:
                self.learned_buffer = []

    def predict_best_action(self, feats, state):
        """Mapea model.classes_ a un vector fijo de 4 acciones (0..3) y elige argmax legal."""
        to_call = state.checking_or_calling_amount or 0
        raw_probs = self.model.predict_proba(pd.DataFrame([feats])[self.feature_columns])[0]

        probs = np.zeros(4, dtype=float)
        classes = getattr(self.model, "classes_", range(len(raw_probs)))
        for cls_id, p_val in zip(classes, raw_probs):
            c_idx = int(cls_id)
            if 0 <= c_idx < 4:
                probs[c_idx] = float(p_val)

        if not state.can_fold() or to_call == 0:
            probs[0] = 0.0
        if not state.can_check_or_call():
            probs[1] = 0.0
        if not state.can_complete_bet_or_raise_to():
            probs[2] = 0.0
            probs[3] = 0.0

        if probs.sum() <= 0:
            return (1 if state.can_check_or_call() else 0), 0.0

        best_act = int(np.argmax(probs))
        return best_act, float(probs[best_act])

    def act(self, engine):
        """Ejecuta el turno de Bot AI Pro en tiempo real."""
        state = engine.state
        actor = state.actor_index
        bb = engine.bb
        to_call = state.checking_or_calling_amount or 0

        feats = extract_state_features(state, actor, bb, n_sims=65)
        chosen, conf = self.predict_best_action(feats, state)

        shove = bool(
            (feats["hand_category"] >= 3 or feats["mc_equity"] >= 0.84)
            and feats["spr"] <= 1.3
            and state.street_index >= 1
        )
        _, exec_cls = execute_action_class(state, chosen, shove=shove)

        if hasattr(engine, "hand_log") and isinstance(engine.hand_log, list):
            engine.hand_log.append({
                "player": "Bot AI Pro",
                "seat": actor,
                "features": feats,
                "action_class": exec_cls,
            })

        action_labels = {
            0: "Fold",
            1: "Check" if to_call == 0 else f"Call ${to_call}",
            2: "Raise (65% Pot)",
            3: "All-In" if shove else "Overbet (105% Pot)",
        }
        eq_pct = feats["mc_equity"] * 100.0
        return f"[Bot AI Pro] {action_labels.get(exec_cls, 'Act')} | Eq: {eq_pct:.0f}% | Conf: {conf*100:.0f}%"

    def record_hand_experience(self, hand_log, payoffs, bb):
        """Guarda decisiones de manos ganadoras en el buffer continuo."""
        if not hand_log or payoffs is None:
            return

        added = False
        for rec in hand_log:
            if not isinstance(rec, dict) or "features" not in rec:
                continue

            p_name = rec.get("player")
            seat = rec.get("seat")
            act_cls = rec.get("action_class", rec.get("action"))
            if p_name != "Bot AI Pro" or act_cls not in (0, 1, 2, 3):
                continue

            if isinstance(payoffs, dict):
                net_chips = payoffs.get(p_name, 0)
            elif isinstance(payoffs, (list, tuple)) and seat is not None and 0 <= seat < len(payoffs):
                net_chips = payoffs[seat]
            else:
                continue

            if float(net_chips) > 0:
                row = dict(rec["features"])
                row["action_class"] = int(act_cls)
                self.learned_buffer.append(row)
                added = True

        if added:
            if len(self.learned_buffer) > 3000:
                self.learned_buffer = self.learned_buffer[-3000:]
            pd.DataFrame(self.learned_buffer).to_csv(self.exp_csv_path, index=False)

    def _quick_eval_1v1(self, candidate_model, n_hands=150, sb=10, bb=20):
        """Audita el modelo candidato en duelo 1v1 contra Bot Fuerza."""
        payoffs_bb = []
        base_roles = ["AI_PRO", "BENCH", "HEURISTIC"]
        heuristic_bot = BotFuerza()
        orig_model = self.model
        self.model = candidate_model

        try:
            for h in range(n_hands):
                shift = h % 3
                roles = base_roles[shift:] + base_roles[:shift]
                ai_seat = roles.index("AI_PRO")
                state = create_pokerkit_state(sb=sb, bb=bb)

                while state.status:
                    actor = state.actor_index
                    if actor is None:
                        if state.can_show_or_muck_hole_cards():
                            state.show_or_muck_hole_cards()
                        else:
                            break
                        continue

                    role = roles[actor]
                    if role == "AI_PRO":
                        feats = extract_state_features(state, actor, bb, n_sims=35)
                        chosen, _ = self.predict_best_action(feats, state)
                        execute_action_class(state, chosen)
                    elif role == "BENCH":
                        to_call = state.checking_or_calling_amount or 0
                        if state.can_fold() and to_call > 0:
                            state.fold()
                        elif state.can_check_or_call():
                            state.check_or_call()
                        elif state.can_fold():
                            state.fold()
                    else:
                        heuristic_bot._step_state(state, actor, bb)

                payoffs_bb.append(state.payoffs[ai_seat] / bb)
        finally:
            self.model = orig_model

        return float(np.mean(payoffs_bb) * 100.0)

    def maybe_retrain(self, sb=10, bb=20):
        """Refina el clasificador en vivo solo si supera el récord actual."""
        if len(self.learned_buffer) < 120:
            return None

        buf_df = pd.DataFrame(self.learned_buffer)
        if buf_df["action_class"].nunique() < 3:
            return None

        X_b = buf_df[self.feature_columns]
        y_b = buf_df["action_class"].astype(int)

        candidate = LGBMClassifier(
            n_estimators=250,
            learning_rate=0.04,
            num_leaves=31,
            min_child_samples=15,
            random_state=42,
            verbose=-1,
        )
        candidate.fit(X_b, y_b)

        new_wr = self._quick_eval_1v1(candidate, n_hands=150, sb=sb, bb=bb)
        if new_wr > self.best_winrate:
            self.model = candidate
            self.best_winrate = new_wr
            joblib.dump({
                "model": self.model,
                "feature_columns": self.feature_columns,
                "best_winrate": self.best_winrate,
            }, self.model_path)
            return True, new_wr

        return False, new_wr


class BotFuerza:
    """Agente heurístico agresivo (n_sims=1 porque sus reglas postflop son deterministas)."""

    def _step_state(self, state, actor, bb):
        feats = extract_state_features(state, actor, bb, n_sims=1)
        pot_odds = feats["pot_odds"]
        to_call = state.checking_or_calling_amount or 0
        has_draw = (feats["flush_draw"] == 1 or feats["straight_draw"] == 1)

        if state.street_index == 0:
            est_eq = feats["preflop_strength"]
        else:
            cat = max(feats["hand_category"], 0)
            est_eq = min(
                0.20 + (cat * 0.17) + (0.15 * feats["flush_draw"]) + (0.12 * feats["straight_draw"]),
                0.99,
            )

        shove = False
        if to_call == 0:
            if est_eq >= 0.68 and state.can_complete_bet_or_raise_to():
                chosen = 3
                shove = (feats["spr"] <= 1.4)
            elif (est_eq >= 0.45 or has_draw) and state.can_complete_bet_or_raise_to():
                chosen = 2
            else:
                chosen = 1
        else:
            if est_eq >= pot_odds + 0.12 and state.can_complete_bet_or_raise_to():
                chosen = 3 if est_eq >= 0.70 else 2
                shove = (est_eq >= 0.78 and feats["spr"] <= 1.5)
            elif (est_eq >= pot_odds - 0.03 or has_draw) and state.can_check_or_call():
                chosen = 1
            else:
                chosen = 0

        _, exec_cls = execute_action_class(state, chosen, shove=shove)
        return exec_cls, est_eq, shove, to_call

    def act(self, engine):
        state = engine.state
        actor = state.actor_index
        exec_cls, est_eq, shove, to_call = self._step_state(state, actor, engine.bb)

        labels = {
            0: "Fold",
            1: "Check" if to_call == 0 else f"Call ${to_call}",
            2: "Raise (65% Pot)",
            3: "All-In" if shove else "Overbet (105% Pot)",
        }
        return f"[Bot Fuerza] {labels.get(exec_cls, 'Act')} | Fuerza: {est_eq * 100:.0f}%"