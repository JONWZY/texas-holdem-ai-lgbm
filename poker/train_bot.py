import copy
import json
from collections import Counter, defaultdict
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import train_test_split
from poker_engine import (
    FEATURE_COLUMNS,
    STREET_NAMES,
    create_pokerkit_state,
    execute_action_class,
    extract_state_features,
    get_board_cards_list,
)

ACTION_NAMES = {0: "Fold", 1: "Check/Call", 2: "Raise (65%)", 3: "Overbet (105%)"}


def step_aggressive_heuristic(state, actor, bb):
    """Bot Fuerza Agresivo (usa solo features deterministas; n_sims=1 acelera 15x sin cambiar jugadas)."""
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
    execute_action_class(state, chosen, shove=shove)


def step_balanced_opponent(state, actor, bb):
    """Rival equilibrado para mesas 3-Max."""
    feats = extract_state_features(state, actor, bb, n_sims=15)
    eq = feats["mc_equity"]
    po = feats["pot_odds"]
    to_call = state.checking_or_calling_amount or 0
    has_draw = (feats["flush_draw"] == 1 or feats["straight_draw"] == 1)

    if to_call == 0:
        chosen = 2 if (eq >= 0.48 and state.can_complete_bet_or_raise_to()) else 1
    else:
        if eq >= 0.58 and state.can_complete_bet_or_raise_to():
            chosen = 3 if eq >= 0.70 else 2
        elif (eq >= max(0.36, po) or has_draw) and state.can_check_or_call():
            chosen = 1
        else:
            chosen = 0
    execute_action_class(state, chosen)


def step_bench_seat(state):
    """Retira el 3er asiento en simulación 1v1 para replicar el Modo Espectador."""
    to_call = state.checking_or_calling_amount or 0
    if state.can_fold() and to_call > 0:
        state.fold()
    elif state.can_check_or_call():
        state.check_or_call()
    elif state.can_fold():
        state.fold()


def step_rollout_continuation(state, actor, bb):
    """Política base de continuación para completar las calles restantes durante un rollout."""
    feats = extract_state_features(state, actor, bb, n_sims=15)
    eq = feats["mc_equity"]
    po = feats["pot_odds"]
    cat = feats["hand_category"]
    to_call = state.checking_or_calling_amount or 0
    has_draw = (feats["flush_draw"] == 1 or feats["straight_draw"] == 1)

    if state.street_index == 0:
        if eq >= 0.58 and state.can_complete_bet_or_raise_to():
            chosen = 3
        elif eq >= 0.43 and state.can_complete_bet_or_raise_to():
            chosen = 2
        elif (to_call == 0 or eq >= max(0.36, po + 0.05)) and state.can_check_or_call():
            chosen = 1
        else:
            chosen = 0 if (state.can_fold() and to_call > 0) else 1
    elif to_call == 0:
        if (cat >= 3 or eq >= 0.80) and state.can_complete_bet_or_raise_to():
            chosen = 3
        elif ((cat >= 1 and eq >= 0.52) or (has_draw and eq >= 0.38)) and state.can_complete_bet_or_raise_to():
            chosen = 2
        else:
            chosen = 1
    else:
        if (cat >= 3 or eq >= 0.82) and state.can_complete_bet_or_raise_to():
            chosen = 3
        elif (cat >= 2 and eq >= max(0.45, po + 0.05)) and state.can_check_or_call():
            chosen = 1
        elif (cat == 1 and eq >= max(0.48, po + 0.08)) and state.can_check_or_call():
            chosen = 1
        elif (has_draw and eq >= max(0.32, po + 0.02)) and state.can_check_or_call():
            chosen = 1
        else:
            chosen = 0 if (state.can_fold() and to_call > 0) else 1

    shove = bool((cat >= 3 or eq >= 0.84) and feats["spr"] <= 1.3 and state.street_index >= 1)
    execute_action_class(state, chosen, shove=shove)


def choose_best_action_by_rollout(state, actor, roles, bb, n_rollouts=5):
    """
    Evalúa cada acción legal clonando el estado actual y jugando hasta el showdown
    contra Bot Fuerza para encontrar la acción de mayor EV empírico (net_bb).
    """
    to_call = state.checking_or_calling_amount or 0
    legal_actions = []
    if state.can_fold() and to_call > 0:
        legal_actions.append(0)
    if state.can_check_or_call():
        legal_actions.append(1)
    if state.can_complete_bet_or_raise_to():
        legal_actions.extend([2, 3])

    if len(legal_actions) == 1:
        return legal_actions[0], 1.5

    action_evs = {}
    for act in legal_actions:
        k_runs = 1 if act == 0 else n_rollouts
        total_bb = 0.0

        for _ in range(k_runs):
            sim_state = copy.deepcopy(state)
            shove = bool(act == 3 and sim_state.street_index >= 1)
            execute_action_class(sim_state, act, shove=shove)

            while sim_state.status:
                cur_actor = sim_state.actor_index
                if cur_actor is None:
                    if sim_state.can_show_or_muck_hole_cards():
                        sim_state.show_or_muck_hole_cards()
                    else:
                        break
                    continue

                role = roles[cur_actor]
                if role == "AGENT_1":
                    step_rollout_continuation(sim_state, cur_actor, bb)
                elif role == "BENCH":
                    step_bench_seat(sim_state)
                elif role == "BALANCED_OPP":
                    step_balanced_opponent(sim_state, cur_actor, bb)
                else:
                    step_aggressive_heuristic(sim_state, cur_actor, bb)

            total_bb += sim_state.payoffs[actor] / bb

        action_evs[act] = total_bb / k_runs

    # Penalización leve (0.12 BB) a subir/overbetear si no supera claramente a Check/Call o Fold
    adjusted_evs = {}
    for act, ev in action_evs.items():
        penalty = 0.12 if act in (2, 3) else 0.0
        adjusted_evs[act] = ev - penalty

    sorted_acts = sorted(adjusted_evs.items(), key=lambda x: x[1], reverse=True)
    best_act, best_ev = sorted_acts[0]
    second_ev = sorted_acts[1][1]
    ev_margin = max(best_ev - second_ev, 0.0)
    weight = round(1.0 + min(ev_margin / 2.5, 3.0), 2)
    return best_act, weight


def evaluate_policy_detailed(model, n_hands=600, sb=10, bb=20, heads_up_only=False, save_trace_csv=None):
    hand_payoffs_bb = []
    street_actions = defaultdict(Counter)
    total_actions = Counter()
    vpip_hands = 0
    pfr_hands = 0
    voluntary_calls = 0
    aggressive_bets = 0
    showdowns_reached = 0
    showdowns_won = 0
    trace_rows = []

    base_roles = ["AI_PRO", "BENCH", "HEURISTIC"] if heads_up_only else ["AI_PRO", "BALANCED_OPP", "HEURISTIC"]

    for h in range(1, n_hands + 1):
        shift = (h - 1) % 3
        roles = base_roles[shift:] + base_roles[:shift]
        ai_seat = roles.index("AI_PRO")
        state = create_pokerkit_state(sb=sb, bb=bb)

        did_vpip = False
        did_pfr = False
        ai_folded = False
        hand_trace = []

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
                feats = extract_state_features(state, actor, bb, n_sims=65)
                probs = model.predict_proba(pd.DataFrame([feats])[FEATURE_COLUMNS])[0].copy()
                to_call = state.checking_or_calling_amount or 0

                if not state.can_fold() or to_call == 0:
                    probs[0] = 0.0
                if not state.can_check_or_call():
                    probs[1] = 0.0
                if not state.can_complete_bet_or_raise_to():
                    probs[2] = 0.0
                    probs[3] = 0.0

                chosen = int(np.argmax(probs)) if probs.sum() > 0 else (1 if state.can_check_or_call() else 0)
                shove = bool(
                    (feats["hand_category"] >= 3 or feats["mc_equity"] >= 0.84)
                    and feats["spr"] <= 1.3
                    and state.street_index >= 1
                )
                street_idx = state.street_index
                _, exec_cls = execute_action_class(state, chosen, shove=shove)

                total_actions[exec_cls] += 1
                street_actions[street_idx][exec_cls] += 1

                if exec_cls == 0:
                    ai_folded = True
                if street_idx == 0:
                    if exec_cls in (2, 3):
                        did_vpip = True
                        did_pfr = True
                    elif exec_cls == 1 and to_call > 0:
                        did_vpip = True

                if exec_cls == 1 and to_call > 0:
                    voluntary_calls += 1
                elif exec_cls in (2, 3):
                    aggressive_bets += 1

                hand_trace.append({
                    "hand_id": h,
                    "street": STREET_NAMES[street_idx],
                    "board": " ".join(get_board_cards_list(state)),
                    "pot_bb": feats["pot_bb"],
                    "to_call_bb": feats["to_call_bb"],
                    "pot_odds": feats["pot_odds"],
                    "mc_equity": feats["mc_equity"],
                    "chosen_action": ACTION_NAMES[exec_cls],
                })
            elif role == "BENCH":
                step_bench_seat(state)
            elif role == "BALANCED_OPP":
                step_balanced_opponent(state, actor, bb)
            else:
                step_aggressive_heuristic(state, actor, bb)

        net_bb = state.payoffs[ai_seat] / bb
        hand_payoffs_bb.append(net_bb)
        if did_vpip:
            vpip_hands += 1
        if did_pfr:
            pfr_hands += 1
        if not ai_folded and len(get_board_cards_list(state)) == 5:
            showdowns_reached += 1
            if net_bb > 0:
                showdowns_won += 1

        for row in hand_trace:
            row["hand_net_bb"] = round(net_bb, 2)
            trace_rows.append(row)

    if save_trace_csv and trace_rows:
        pd.DataFrame(trace_rows).to_csv(save_trace_csv, index=False)

    arr = np.array(hand_payoffs_bb)
    winrate_bb100 = float(np.mean(arr) * 100.0)
    ci_95_bb100 = float(1.96 * (np.std(arr, ddof=1) / np.sqrt(n_hands)) * 100.0)

    street_breakdown = {}
    for s_idx, s_name in STREET_NAMES.items():
        cnts = street_actions[s_idx]
        tot_s = max(sum(cnts.values()), 1)
        street_breakdown[s_name] = {
            "total_decisions": sum(cnts.values()),
            "Fold_%": round((cnts[0] / tot_s) * 100, 1),
            "Check_Call_%": round((cnts[1] / tot_s) * 100, 1),
            "Raise_%": round((cnts[2] / tot_s) * 100, 1),
            "Overbet_%": round((cnts[3] / tot_s) * 100, 1),
        }

    tot_acts = max(sum(total_actions.values()), 1)
    return {
        "eval_hands": n_hands,
        "winrate_bb100": round(winrate_bb100, 2),
        "ci_95_margin_bb100": round(ci_95_bb100, 2),
        "vpip_pct": round((vpip_hands / n_hands) * 100, 1),
        "pfr_pct": round((pfr_hands / n_hands) * 100, 1),
        "aggression_factor": round(aggressive_bets / max(voluntary_calls, 1), 2),
        "showdown_win_pct": round((showdowns_won / max(showdowns_reached, 1)) * 100, 1),
        "global_action_pct": {
            ACTION_NAMES[k]: round((total_actions[k] / tot_acts) * 100, 1) for k in range(4)
        },
        "street_breakdown": street_breakdown,
    }


def save_audit_documents(report_data, md_path="training_report.md", json_path="training_report.json"):
    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(report_data, jf, indent=2, ensure_ascii=False)

    ml = report_data["ml_metrics"]
    pk_hu = report_data["poker_metrics_1v1"]
    pk_3m = report_data["poker_metrics_3max"]

    lines = [
        "# Reporte de Entrenamiento EV Contrafactual - Bot AI Pro",
        f"- **Fecha:** {report_data['timestamp']}",
        f"- **Muestras con Rollout EV:** {report_data['simulated_samples']}",
        "",
        "## 1. Calidad del Modelo (LightGBM)",
        f"- **Validation Accuracy:** `{ml['val_accuracy_pct']}%`",
        f"- **Validation Macro F1-Score:** `{ml['val_macro_f1']}`",
        "",
        "## 2. Rendimiento en Duelo Directo 1v1 vs Bot Fuerza",
        f"- **Winrate 1v1:** `{pk_hu['winrate_bb100']:+.2f} ± {pk_hu['ci_95_margin_bb100']:.2f} bb/100`",
        f"- **VPIP / PFR:** `{pk_hu['vpip_pct']}% / {pk_hu['pfr_pct']}%` | **AF:** `{pk_hu['aggression_factor']}` | **W$SD:** `{pk_hu['showdown_win_pct']}%`",
        "",
        "## 3. Rendimiento en Mesa 3-Max",
        f"- **Winrate 3-Max:** `{pk_3m['winrate_bb100']:+.2f} ± {pk_3m['ci_95_margin_bb100']:.2f} bb/100`",
        f"- **VPIP / PFR:** `{pk_3m['vpip_pct']}% / {pk_3m['pfr_pct']}%` | **AF:** `{pk_3m['aggression_factor']}` | **W$SD:** `{pk_3m['showdown_win_pct']}%`",
    ]
    with open(md_path, "w", encoding="utf-8") as mf:
        mf.write("\n".join(lines))


def train_and_audit(
    n_train_hands=2500,
    n_eval_hands=600,
    output_path="poker_ai_bot.joblib",
):
    print(f"[1/4] Generando {n_train_hands} manos con búsqueda contrafactual EV (50% 1v1 + 50% 3-Max)...")
    verified_rows = []
    sb, bb = 10, 20

    for h in range(n_train_hands):
        is_hu = (h % 2 == 0)
        base_roles = ["AGENT_1", "BENCH", "HEURISTIC"] if is_hu else ["AGENT_1", "BALANCED_OPP", "HEURISTIC"]
        shift = h % 3
        roles = base_roles[shift:] + base_roles[:shift]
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
            if role == "AGENT_1":
                feats = extract_state_features(state, actor, bb, n_sims=65)
                best_act, sample_w = choose_best_action_by_rollout(
                    state, actor, roles, bb, n_rollouts=5
                )

                row = feats.copy()
                row["target_action"] = best_act
                row["sample_weight"] = sample_w
                verified_rows.append(row)

                to_call = state.checking_or_calling_amount or 0
                if np.random.rand() < 0.10:
                    legal = [a for a, ok in [
                        (0, state.can_fold() and to_call > 0),
                        (1, state.can_check_or_call()),
                        (2, state.can_complete_bet_or_raise_to()),
                        (3, state.can_complete_bet_or_raise_to()),
                    ] if ok]
                    exec_act = int(np.random.choice(legal))
                else:
                    exec_act = best_act

                shove = bool(exec_act == 3 and state.street_index >= 1 and feats["spr"] <= 1.3)
                execute_action_class(state, exec_act, shove=shove)
            elif role == "BENCH":
                step_bench_seat(state)
            elif role == "BALANCED_OPP":
                step_balanced_opponent(state, actor, bb)
            else:
                step_aggressive_heuristic(state, actor, bb)

        if (h + 1) % 500 == 0:
            print(f"      -> {h + 1}/{n_train_hands} manos procesadas ({len(verified_rows)} estados EV)...")

    train_df = pd.DataFrame(verified_rows)
    X = train_df[FEATURE_COLUMNS]
    y = train_df["target_action"].astype(int)
    w = train_df["sample_weight"].astype(float)

    print(f"[2/4] Entrenando LightGBM con {len(train_df)} decisiones óptimas por EV...")
    X_tr, X_val, y_tr, y_val, w_tr, w_val = train_test_split(
        X, y, w, test_size=0.20, random_state=42, stratify=y
    )

    params = dict(
        n_estimators=450,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=25,
        random_state=42,
        verbose=-1,
    )
    val_model = LGBMClassifier(**params)
    val_model.fit(X_tr, y_tr, sample_weight=w_tr)

    val_preds = val_model.predict(X_val)
    val_probs = val_model.predict_proba(X_val)
    val_acc = accuracy_score(y_val, val_preds) * 100.0
    val_f1 = f1_score(y_val, val_preds, average="macro")
    val_loss = log_loss(y_val, val_probs)

    final_model = LGBMClassifier(**params)
    final_model.fit(X, y, sample_weight=w)

    print(f"[3/4] Auditando Duelo Directo 1v1 ({n_eval_hands} manos) vs Bot Fuerza...")
    metrics_1v1 = evaluate_policy_detailed(final_model, n_hands=n_eval_hands, sb=sb, bb=bb, heads_up_only=True)

    print(f"[4/4] Auditando Mesa 3-Max ({n_eval_hands} manos)...")
    metrics_3max = evaluate_policy_detailed(
        final_model, n_hands=n_eval_hands, sb=sb, bb=bb, heads_up_only=False, save_trace_csv="eval_decisions_log.csv"
    )

    best_wr = max(metrics_1v1["winrate_bb100"], metrics_3max["winrate_bb100"])
    joblib.dump({
        "model": final_model,
        "feature_columns": FEATURE_COLUMNS,
        "best_winrate": best_wr,
    }, output_path)

    report_data = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "simulated_samples": len(train_df),
        "ml_metrics": {
            "val_accuracy_pct": round(val_acc, 2),
            "val_macro_f1": round(val_f1, 4),
            "val_log_loss": round(val_loss, 4),
        },
        "poker_metrics_1v1": metrics_1v1,
        "poker_metrics_3max": metrics_3max,
    }
    save_audit_documents(report_data)

    print("\n=====================================================================")
    print("  AUDITORÍA FINAL (EV CONTRAFACTUAL): BOT AI PRO VS BOT FUERZA")
    print("=====================================================================")
    print(f"  ML Validation -> Accuracy: {val_acc:.2f}% | Macro-F1: {val_f1:.4f}")
    print(f"  Duelo 1v1     -> {metrics_1v1['winrate_bb100']:+.2f} ± {metrics_1v1['ci_95_margin_bb100']:.2f} bb/100 | VPIP: {metrics_1v1['vpip_pct']}% | PFR: {metrics_1v1['pfr_pct']}% | AF: {metrics_1v1['aggression_factor']}")
    print(f"  Mesa 3-Max    -> {metrics_3max['winrate_bb100']:+.2f} ± {metrics_3max['ci_95_margin_bb100']:.2f} bb/100 | VPIP: {metrics_3max['vpip_pct']}% | PFR: {metrics_3max['pfr_pct']}% | AF: {metrics_3max['aggression_factor']}")
    print("=====================================================================")


if __name__ == "__main__":
    train_and_audit()