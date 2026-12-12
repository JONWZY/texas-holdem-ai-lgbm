from ai_agents import BotAIPro, BotFuerza
from poker_engine import PokerTableEngine


def run_console_game():
    engine = PokerTableEngine(sb=10, bb=20, initial_stack=1000)
    bot_ai = BotAIPro()
    bot_fuerza = BotFuerza()

    while True:
        reloaded = engine.start_new_hand()
        for p in reloaded:
            print(f"[Mesa] {p} recarga a {engine.initial_stack} fichas.")

        snap = engine.get_ui_snapshot()
        print("\n======================================================================")
        print(f"  MANO #{snap['hand_num']} | Rotación de Mesa:")
        for s_info in snap["seats"]:
            print(f"    * {s_info['position']:<10}: {s_info['player']:<12} (Stack: {s_info['stack']})")
        print("======================================================================")

        last_street = None
        aborted = False

        while not engine.is_hand_over():
            actor_info = engine.get_current_actor_info()
            if not actor_info:
                break

            snap = engine.get_ui_snapshot()
            if snap["street"] != last_street:
                last_street = snap["street"]
                print(f"\n>>> {last_street} | Board: {snap['board']} | Bote: {snap['pot']}")

            player = actor_info["player"]
            if player == "Humano":
                opts = engine.get_human_options()
                print(f"\n--- TU TURNO [{actor_info['position']}] ({snap['street']}) ---")
                print(f"Tus cartas: {snap['human_cards']} | Mesa: {snap['board'] or '[]'}")
                print(f"Bote: {snap['pot']} | Para igualar: {opts['to_call']}")

                menu = []
                if opts["can_fold"]:
                    menu.append("f = Fold")
                if opts["can_call"]:
                    menu.append("c = Check" if opts["to_call"] == 0 else f"c = Call ({opts['to_call']})")
                if opts["can_raise"]:
                    menu.append(f"r <monto> = Raise ({opts['min_raise']} a {opts['max_raise']})")
                print("Opciones:", " | ".join(menu))

                while True:
                    cmd = input("Tu jugada (o 'salir'): ").strip().lower()
                    if cmd in ("salir", "exit", "q"):
                        aborted = True
                        break
                    if cmd == "f" and opts["can_fold"]:
                        print(engine.apply_human_action("fold", profiler=bot_ai.profiler))
                        break
                    if cmd in ("c", "cc") and opts["can_call"]:
                        print(engine.apply_human_action("call", profiler=bot_ai.profiler))
                        break
                    if cmd.startswith("r ") and opts["can_raise"]:
                        try:
                            amt = int(cmd.split()[1])
                            res = engine.apply_human_action("raise", amount=amt, profiler=bot_ai.profiler)
                            if res:
                                print(res)
                                break
                        except ValueError:
                            pass
                    print("Entrada no válida. Usa 'f', 'c' o 'r <cantidad>'.")

                if aborted:
                    break
            elif player == "Bot AI Pro":
                print(bot_ai.act(engine))
            elif player == "Bot Fuerza":
                print(bot_fuerza.act(engine))

        if aborted:
            break

        summary = engine.get_hand_summary()
        print("\n==================== REVELACIÓN COMPLETA DE LA MANO ====================")
        print("Board final:", summary["board"] or "[] (Terminó en Preflop)")
        for p in summary["players"]:
            st_txt = "Hizo FOLD" if p["folded"] else "Showdown"
            print(
                f"  [{p['position']:<10}] {p['player']:<12} | Cartas: {str(p['cards']):<12} | "
                f"{st_txt:<9} | {p['hand_desc']:<16} | Mano: {p['payoff']:+5d} | Stack: {p['stack']}"
            )
        print("\n  Marcador acumulado:", {k: f"{v:+d}" for k, v in summary["session_profit"].items()})

        bot_ai.record_hand_experience(engine.hand_log, summary["payoffs"], engine.bb)
        if engine.hand_num % 4 == 0:
            res_train = bot_ai.maybe_retrain(sb=engine.sb, bb=engine.bb)
            if res_train:
                updated, wr = res_train
                msg = "Modelo actualizado" if updated else "Experiencias guardadas"
                print(f"[Bot AI Aprendizaje] {msg} (Winrate prueba: {wr:+.2f} bb/100)")

        if input("\n¿Siguiente mano? (Enter = Sí / 'n' = Salir): ").strip().lower() == "n":
            break


if __name__ == "__main__":
    run_console_game()