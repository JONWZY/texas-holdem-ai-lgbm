import joblib
from train_bot import evaluate_policy_detailed, FEATURE_COLUMNS

def run_post_audit(n_hands=300):
    artifact = joblib.load("poker_ai_bot.joblib")
    model = artifact["model"]

    raw_imp = model.feature_importances_.astype(float)
    norm_imp = (raw_imp / max(raw_imp.sum(), 1.0)) * 100.0
    top_feats = sorted(zip(FEATURE_COLUMNS, norm_imp), key=lambda x: x[1], reverse=True)[:6]

    metrics = evaluate_policy_detailed(model, n_hands=n_hands, save_trace_csv="post_session_audit.csv")

    print("\n================ AUDITORÍA DEL MODELO ACTUAL ================")
    print(f"Winrate registrado : {artifact.get('best_winrate', 0.0):+.2f} bb/100")
    print(f"Winrate actual     : {metrics['winrate_bb100']:+.2f} ± {metrics['ci_95_margin_bb100']:.2f} bb/100")
    print(f"VPIP / PFR / AF    : {metrics['vpip_pct']}% / {metrics['pfr_pct']}% / {metrics['aggression_factor']}")
    print("Variables clave    :", ", ".join([f"{k}: {v:.1f}%" for k, v in top_feats]))
    print("\nDesglose por calle:")
    for street, row in metrics["street_breakdown"].items():
        print(f"  {street:<8} -> Fold: {row['Fold_%']:>5}% | Call: {row['Check_Call_%']:>5}% | Raise: {row['Raise_%']:>5}% | Overbet: {row['Overbet_%']:>5}%")

if __name__ == "__main__":
    run_post_audit()
#source .venv/Scripts/activate
