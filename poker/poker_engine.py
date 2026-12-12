import random
from collections import Counter
from pokerkit import Automation, NoLimitTexasHoldem

RANK_MAP = {
    "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8,
    "9": 9, "T": 10, "J": 11, "Q": 12, "K": 13, "A": 14,
}
SUIT_MAP = {"c": 0, "d": 1, "h": 2, "s": 3}
ALL_CARDS = [(r, s) for r in range(2, 15) for s in range(4)]

POS_LABELS = {0: "SB", 1: "BB", 2: "BTN/UTG"}
STREET_NAMES = {0: "PREFLOP", 1: "FLOP", 2: "TURN", 3: "RIVER"}
HAND_NAMES = {
    0: "High Card",
    1: "One Pair",
    2: "Two Pair",
    3: "Three of a Kind",
    4: "Straight",
    5: "Flush",
    6: "Full House",
    7: "Four of a Kind",
    8: "Straight Flush",
}

FEATURE_COLUMNS = [
    "street", "position_norm", "active_players",
    "pot_bb", "to_call_bb", "stack_bb", "pot_odds", "spr",
    "high_rank", "low_rank", "is_pair", "is_suited", "gap",
    "preflop_strength", "hand_category", "flush_draw", "straight_draw",
    "mc_equity", "ev_edge",
]


def parse_card_tuple(card_str):
    return (RANK_MAP[card_str[:-1]], SUIT_MAP[card_str[-1]])


def evaluate_hand_tuple(cards):
    """Evalúa 5 a 7 cartas (rank, suit) y retorna (categoría_0_a_8, desempates)."""
    ranks = [c[0] for c in cards]
    suits = [c[1] for c in cards]

    suit_counts = Counter(suits)
    flush_suit = next((s for s, cnt in suit_counts.items() if cnt >= 5), None)
    if flush_suit is not None:
        f_ranks = sorted({c[0] for c in cards if c[1] == flush_suit}, reverse=True)
        f_check = f_ranks + ([1] if 14 in f_ranks else [])
        for i in range(len(f_check) - 4):
            if f_check[i] - f_check[i + 4] == 4:
                return (8, f_check[i])
        return (5, *f_ranks[:5])

    r_counts = Counter(ranks)
    groups = sorted(r_counts.items(), key=lambda x: (x[1], x[0]), reverse=True)
    quads = [r for r, c in groups if c == 4]
    trips = [r for r, c in groups if c == 3]
    pairs = [r for r, c in groups if c == 2]

    if quads:
        kicker = max([r for r in ranks if r != quads[0]], default=0)
        return (7, quads[0], kicker)

    if trips and (len(trips) >= 2 or pairs):
        second = trips[1] if len(trips) >= 2 else pairs[0]
        return (6, trips[0], second)

    u_ranks = sorted(set(ranks), reverse=True)
    u_check = u_ranks + ([1] if 14 in u_ranks else [])
    for i in range(len(u_check) - 4):
        if u_check[i] - u_check[i + 4] == 4:
            return (4, u_check[i])

    if trips:
        kickers = [r for r in u_ranks if r != trips[0]][:2]
        return (3, trips[0], *kickers)

    if len(pairs) >= 2:
        kicker = max([r for r in u_ranks if r not in pairs[:2]], default=0)
        return (2, pairs[0], pairs[1], kicker)

    if len(pairs) == 1:
        kickers = [r for r in u_ranks if r != pairs[0]][:3]
        return (1, pairs[0], *kickers)

    return (0, *u_ranks[:5])


def estimate_monte_carlo_equity(hole_tuples, board_tuples, num_opponents=1, n_sims=70):
    """Estima la probabilidad real de ganar [0.0, 1.0] mediante Monte Carlo."""
    known = set(hole_tuples) | set(board_tuples)
    deck = [c for c in ALL_CARDS if c not in known]
    cards_needed = 5 - len(board_tuples)
    n_opp = max(1, num_opponents)
    total_draw = cards_needed + (2 * n_opp)

    wins = 0.0
    for _ in range(n_sims):
        sampled = random.sample(deck, total_draw)
        sim_board = list(board_tuples) + sampled[:cards_needed]
        my_score = evaluate_hand_tuple(list(hole_tuples) + sim_board)
        best_opp = (-1,)
        idx = cards_needed
        for _ in range(n_opp):
            opp_score = evaluate_hand_tuple(sampled[idx:idx + 2] + sim_board)
            idx += 2
            if opp_score > best_opp:
                best_opp = opp_score
        if my_score > best_opp:
            wins += 1.0
        elif my_score == best_opp:
            wins += 0.5
    return round(wins / n_sims, 4)


def compute_preflop_strength(high_r, low_r, is_pair, is_suited, gap):
    score = high_r / 14.0
    if is_pair:
        score = max(score * 1.65, 0.56)
    if is_suited:
        score += 0.08
    score -= min(gap, 4) * 0.03
    return round(min(max(score, 0.05), 1.0), 4)


def detect_draws(hole_tuples, board_tuples):
    """Detecta Proyecto de Color y Proyecto de Escalera vivos en Flop/Turn con al menos 1 carta propia."""
    if len(board_tuples) not in (3, 4):
        return 0, 0

    all_cards = list(hole_tuples) + list(board_tuples)
    hole_suits = {c[1] for c in hole_tuples}
    suit_counts = Counter(c[1] for c in all_cards)

    flush_draw = 1 if any(cnt == 4 and s in hole_suits for s, cnt in suit_counts.items()) else 0

    hole_ranks = {c[0] for c in hole_tuples}
    if 14 in hole_ranks:
        hole_ranks.add(1)

    ranks = sorted(set(c[0] for c in all_cards))
    if 14 in ranks:
        ranks = [1] + ranks

    straight_draw = 0
    for i in range(len(ranks) - 3):
        window = ranks[i:i + 4]
        if window[-1] - window[0] <= 4 and any(r in hole_ranks for r in window):
            straight_draw = 1
            break

    return flush_draw, straight_draw


def get_board_cards_list(state):
    return [
        repr(c)
        for item in state.board_cards
        for c in (item if isinstance(item, (list, tuple)) else [item])
    ]


def extract_state_features(state, actor, bb, n_sims=70):
    hole_str = [repr(c) for c in state.hole_cards[actor]]
    board_str = get_board_cards_list(state)
    hole_t = [parse_card_tuple(c) for c in hole_str]
    board_t = [parse_card_tuple(c) for c in board_str]

    r1, r2 = hole_t[0][0], hole_t[1][0]
    s1, s2 = hole_t[0][1], hole_t[1][1]
    high_r, low_r = max(r1, r2), min(r1, r2)
    is_pair = 1 if high_r == low_r else 0
    is_suited = 1 if s1 == s2 else 0
    gap = 0 if is_pair else (high_r - low_r - 1)
    preflop_strength = compute_preflop_strength(high_r, low_r, is_pair, is_suited, gap)

    active_players = sum(state.statuses)
    num_opponents = max(active_players - 1, 1)

    if state.street_index >= 1 and len(board_t) >= 3:
        hand_category = evaluate_hand_tuple(hole_t + board_t)[0]
        flush_draw, straight_draw = detect_draws(hole_t, board_t)
        mc_equity = estimate_monte_carlo_equity(hole_t, board_t, num_opponents=num_opponents, n_sims=n_sims)
    else:
        hand_category = -1
        flush_draw, straight_draw = 0, 0
        mc_equity = estimate_monte_carlo_equity(hole_t, [], num_opponents=num_opponents, n_sims=max(40, n_sims // 2))

    pot = float(state.total_pot_amount)
    to_call = float(state.checking_or_calling_amount or 0)
    my_stack = float(state.stacks[actor])
    num_players = len(state.stacks)
    pot_odds = to_call / (pot + to_call) if (pot + to_call) > 0 else 0.0

    return {
        "street": state.street_index,
        "position_norm": round(actor / max(num_players - 1, 1), 3),
        "active_players": active_players,
        "pot_bb": round(pot / bb, 2),
        "to_call_bb": round(to_call / bb, 2),
        "stack_bb": round(my_stack / bb, 2),
        "pot_odds": round(pot_odds, 4),
        "spr": round(my_stack / pot, 2) if pot > 0 else 0.0,
        "high_rank": high_r,
        "low_rank": low_r,
        "is_pair": is_pair,
        "is_suited": is_suited,
        "gap": gap,
        "preflop_strength": preflop_strength,
        "hand_category": hand_category,
        "flush_draw": flush_draw,
        "straight_draw": straight_draw,
        "mc_equity": mc_equity,
        "ev_edge": round(mc_equity - pot_odds, 4),
    }


def execute_action_class(state, action_class, shove=False):
    to_call = state.checking_or_calling_amount or 0
    if action_class == 0 and state.can_fold() and to_call > 0:
        state.fold()
        return "Fold", 0
    if action_class in (2, 3) and state.can_complete_bet_or_raise_to():
        min_r = state.min_completion_betting_or_raising_to_amount
        max_r = state.max_completion_betting_or_raising_to_amount
        if shove:
            state.complete_bet_or_raise_to(max_r)
            return f"ALL-IN ({max_r})", 3
        pot = state.total_pot_amount
        target = int(pot * 0.65) if action_class == 2 else int(pot * 1.05)
        raise_to = max(min_r, min(target, max_r))
        state.complete_bet_or_raise_to(raise_to)
        return f"Raise a {raise_to}", action_class
    if state.can_check_or_call():
        state.check_or_call()
        return ("Check" if to_call == 0 else f"Call {to_call}"), 1
    state.fold()
    return "Fold", 0


def create_pokerkit_state(sb=10, bb=20, stacks=(1000, 1000, 1000)):
    return NoLimitTexasHoldem.create_state(
        automations=(
            Automation.ANTE_POSTING,
            Automation.BET_COLLECTION,
            Automation.BLIND_OR_STRADDLE_POSTING,
            Automation.CARD_BURNING,
            Automation.HOLE_DEALING,
            Automation.BOARD_DEALING,
            Automation.RUNOUT_COUNT_SELECTION,
            Automation.HOLE_CARDS_SHOWING_OR_MUCKING,
            Automation.HAND_KILLING,
            Automation.CHIPS_PUSHING,
            Automation.CHIPS_PULLING,
        ),
        ante_trimming_status=True,
        raw_antes=0,
        raw_blinds_or_straddles=(sb, bb),
        min_bet=bb,
        raw_starting_stacks=stacks,
        player_count=3,
    )


class PokerTableEngine:
    """Gestiona la partida 3-Max, rotación de botones, recargas y estado para la GUI."""

    def __init__(self, sb=10, bb=20, initial_stack=1000):
        self.sb = sb
        self.bb = bb
        self.initial_stack = initial_stack
        self.base_players = ["Humano", "Bot AI Pro", "Bot Fuerza"]
        self.stacks = {p: initial_stack for p in self.base_players}
        self.session_profit = {p: 0 for p in self.base_players}
        self.hand_num = 0
        self.seat_players = list(self.base_players)
        self.state = None
        self.folded_seats = set()
        self.dealt_cards = {}
        self.hand_log = []
        self._hand_settled = False

    def start_new_hand(self):
        self.hand_num += 1
        reloaded = []
        for p in self.base_players:
            if self.stacks[p] < self.bb * 5:
                self.stacks[p] = self.initial_stack
                reloaded.append(p)

        shift = (self.hand_num - 1) % 3
        self.seat_players = self.base_players[shift:] + self.base_players[:shift]
        start_stacks = tuple(self.stacks[p] for p in self.seat_players)

        self.state = create_pokerkit_state(sb=self.sb, bb=self.bb, stacks=start_stacks)
        self.folded_seats = set()
        self.hand_log = []
        self._hand_settled = False
        self.dealt_cards = {
            seat: [repr(c) for c in self.state.hole_cards[seat]]
            for seat in range(3)
        }
        return reloaded

    def is_hand_over(self):
        if not self.state:
            return True
        while self.state.status and self.state.actor_index is None:
            if self.state.can_show_or_muck_hole_cards():
                self.state.show_or_muck_hole_cards()
            else:
                break
        if not self.state.status and not self._hand_settled:
            self._settle_hand()
        return not self.state.status

    def _settle_hand(self):
        self._hand_settled = True
        for seat, p_name in enumerate(self.seat_players):
            payoff = int(self.state.payoffs[seat])
            self.stacks[p_name] = int(self.state.stacks[seat])
            self.session_profit[p_name] += payoff

    def get_current_actor_info(self):
        if self.is_hand_over():
            return None
        actor = self.state.actor_index
        if actor is None:
            return None
        return {
            "seat": actor,
            "player": self.seat_players[actor],
            "street": STREET_NAMES.get(self.state.street_index, "SHOWDOWN"),
        }

    def get_human_options(self):
        st = self.state
        to_call = int(st.checking_or_calling_amount or 0)
        can_raise = bool(st.can_complete_bet_or_raise_to())
        return {
            "can_fold": bool(st.can_fold() and to_call > 0),
            "can_call": bool(st.can_check_or_call()),
            "to_call": to_call,
            "can_raise": can_raise,
            "min_raise": int(st.min_completion_betting_or_raising_to_amount) if can_raise else 0,
            "max_raise": int(st.max_completion_betting_or_raising_to_amount) if can_raise else 0,
        }

    def apply_human_action(self, action_type, amount=None, profiler=None):
        info = self.get_current_actor_info()
        if not info or info["player"] != "Humano":
            return None

        seat = info["seat"]
        pos_tag = POS_LABELS[seat]
        st = self.state
        to_call = int(st.checking_or_calling_amount or 0)
        feats = extract_state_features(st, seat, self.bb, n_sims=45)

        if action_type == "fold" and st.can_fold() and to_call > 0:
            st.fold()
            self.folded_seats.add(seat)
            exec_cls = 0
            desc = "Fold"
        elif action_type == "raise" and st.can_complete_bet_or_raise_to():
            min_r = int(st.min_completion_betting_or_raising_to_amount)
            max_r = int(st.max_completion_betting_or_raising_to_amount)
            target = max(min_r, min(int(amount or min_r), max_r))
            st.complete_bet_or_raise_to(target)
            pot_now = max(int(st.total_pot_amount), 1)
            exec_cls = 3 if target >= int(pot_now * 0.85) else 2
            desc = f"ALL-IN ({target})" if target == max_r else f"Raise a {target}"
        elif st.can_check_or_call():
            st.check_or_call()
            exec_cls = 1
            desc = "Check" if to_call == 0 else f"Call {to_call}"
        else:
            return None

        if profiler:
            profiler.record(to_call, exec_cls)

        self.hand_log.append({
            "seat": seat,
            "player": "Humano",
            "features": feats,
            "action_class": exec_cls,
        })
        return f"[{pos_tag} - Humano] {desc}"

    def get_ui_snapshot(self):
        st = self.state
        street_idx = st.street_index if st.street_index is not None else 3
        seats_data = []
        for seat, p_name in enumerate(self.seat_players):
            seats_data.append({
                "seat": seat,
                "player": p_name,
                "position": POS_LABELS[seat],
                "stack": int(st.stacks[seat]),
                "bet": int(st.bets[seat]),
                "folded": seat in self.folded_seats,
                "cards": self.dealt_cards.get(seat, ["??", "??"]),
            })
        return {
            "hand_num": self.hand_num,
            "street": STREET_NAMES.get(street_idx, "SHOWDOWN"),
            "pot": int(st.total_pot_amount),
            "board": get_board_cards_list(st),
            "seats": seats_data,
        }

    def get_hand_summary(self):
        board_str = get_board_cards_list(self.state)
        board_t = [parse_card_tuple(c) for c in board_str]
        payoffs = [int(self.state.payoffs[s]) for s in range(3)]
        players_info = []

        for seat, p_name in enumerate(self.seat_players):
            cards = self.dealt_cards.get(seat, ["??", "??"])
            if seat in self.folded_seats:
                hand_desc = "Fold"
            elif len(board_t) >= 3 and "??" not in cards:
                hole_t = [parse_card_tuple(c) for c in cards]
                cat = evaluate_hand_tuple(hole_t + board_t)[0]
                hand_desc = HAND_NAMES.get(cat, "High Card")
            else:
                hand_desc = "Preflop Win"

            players_info.append({
                "seat": seat,
                "player": p_name,
                "stack": int(self.state.stacks[seat]),
                "payoff": payoffs[seat],
                "hand_desc": hand_desc,
                "cards": cards,
            })

        return {"payoffs": payoffs, "players": players_info}