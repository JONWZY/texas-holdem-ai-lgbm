import sys
import numpy as np
import pygame
from ai_agents import BotAIPro, BotFuerza
from poker_engine import PokerTableEngine

# Configuración de ventana y tiempos
WIDTH, HEIGHT = 1380, 760
FPS = 60

SPEED_MODES = [
    {"name": "NORMAL", "ai_ms": 650, "end_ms": 1400, "anim_ms": 260, "sfx": True},
    {"name": "RÁPIDO", "ai_ms": 170, "end_ms": 420, "anim_ms": 110, "sfx": True},
    {"name": "TURBO", "ai_ms": 12, "end_ms": 55, "anim_ms": 0, "sfx": False},
]

# Paleta de colores (Casino Dark & Felt)
BG_DARK = (16, 21, 28)
PANEL_BG = (24, 32, 43)
CARD_PANEL_BG = (19, 25, 34)
PANEL_BORDER = (52, 68, 88)
FELT_GREEN = (22, 104, 64)
FELT_INNER = (28, 122, 76)
WOOD_RIM = (98, 62, 32)
GOLD = (226, 184, 72)
WHITE = (245, 247, 250)
LIGHT_GRAY = (180, 190, 204)
MUTED_GRAY = (115, 128, 145)
CARD_WHITE = (250, 250, 252)
CARD_BACK = (28, 56, 108)
RED_SUIT = (214, 48, 49)
BLACK_SUIT = (26, 32, 40)
ACCENT_GREEN = (46, 204, 113)
ACCENT_BLUE = (52, 152, 219)
ACCENT_ORANGE = (230, 126, 34)

BTN_RED = (192, 57, 43)
BTN_RED_HOVER = (220, 72, 56)
BTN_BLUE = (36, 113, 163)
BTN_BLUE_HOVER = (48, 138, 196)
BTN_GREEN = (34, 153, 84)
BTN_GREEN_HOVER = (44, 182, 102)
BTN_DISABLED = (58, 66, 78)


class SoundFX:
    """Sintetizador procedural de efectos de sonido (sin archivos .wav externos)."""

    def __init__(self, sample_rate=44100):
        self.enabled = True
        self.available = False
        self.sr = sample_rate
        self.sounds = {}

        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=sample_rate, size=-16, channels=2, buffer=512)
            self.available = True
            self._build_bank()
        except pygame.error:
            self.available = False

    def _to_sound(self, mono_wave):
        peak = np.max(np.abs(mono_wave))
        if peak > 0:
            mono_wave = mono_wave / peak
        pcm = (mono_wave * 32767 * 0.45).astype(np.int16)
        stereo = np.ascontiguousarray(np.column_stack((pcm, pcm)))
        return pygame.sndarray.make_sound(stereo)

    def _build_bank(self):
        rng = np.random.default_rng(42)

        t_card = np.linspace(0, 0.075, int(self.sr * 0.075), endpoint=False)
        noise = rng.normal(0, 1, len(t_card))
        smooth_noise = np.convolve(noise, np.ones(6) / 6.0, mode="same")
        env_card = np.sin(np.pi * (t_card / 0.075)) ** 0.7 * np.exp(-t_card * 28.0)
        self.sounds["card"] = self._to_sound(smooth_noise * env_card)

        t_chip = np.linspace(0, 0.11, int(self.sr * 0.11), endpoint=False)
        ping1 = (np.sin(2 * np.pi * 2450 * t_chip) + 0.6 * np.sin(2 * np.pi * 3920 * t_chip)) * np.exp(-t_chip * 65.0)
        t_shift = np.maximum(0.0, t_chip - 0.032)
        ping2 = (
            (np.sin(2 * np.pi * 2680 * t_shift) + 0.5 * np.sin(2 * np.pi * 4180 * t_shift))
            * np.exp(-t_shift * 70.0)
            * (t_chip >= 0.032)
        )
        self.sounds["chip"] = self._to_sound(ping1 + 0.85 * ping2)

        t_fold = np.linspace(0, 0.12, int(self.sr * 0.12), endpoint=False)
        freq_sweep = np.linspace(380, 130, len(t_fold))
        phase = 2 * np.pi * np.cumsum(freq_sweep) / self.sr
        env_fold = np.exp(-t_fold * 24.0)
        self.sounds["fold"] = self._to_sound(np.sin(phase) * env_fold * 0.7)

        notes = [523.25, 659.25, 783.99, 1046.50]
        total_len = int(self.sr * 0.36)
        win_wave = np.zeros(total_len)
        for idx, freq in enumerate(notes):
            start = int(idx * 0.055 * self.sr)
            dur = total_len - start
            t_n = np.linspace(0, dur / self.sr, dur, endpoint=False)
            win_wave[start:] += np.sin(2 * np.pi * freq * t_n) * np.exp(-t_n * 11.0) * 0.5
        self.sounds["win"] = self._to_sound(win_wave)

    def play(self, name):
        if self.available and self.enabled and name in self.sounds:
            self.sounds[name].play()

    def toggle(self):
        self.enabled = not self.enabled
        return self.enabled


class CardDealAnim:
    """Interpolación suave (cubic ease-out) desde el mazo hasta la posición destino."""

    def __init__(self, start_pos, end_pos, start_ms, duration_ms=260):
        self.sx, self.sy = start_pos
        self.ex, self.ey = end_pos
        self.start_ms = start_ms
        self.duration_ms = duration_ms
        self.sound_played = False

    def current_pos(self, now_ms):
        if self.duration_ms <= 0 or now_ms <= self.start_ms:
            if self.duration_ms <= 0:
                return (self.ex, self.ey), True
            return (self.sx, self.sy), False
        elapsed = now_ms - self.start_ms
        if elapsed >= self.duration_ms:
            return (self.ex, self.ey), True
        t = elapsed / self.duration_ms
        ease = 1.0 - (1.0 - t) ** 3
        cx = int(self.sx + (self.ex - self.sx) * ease)
        cy = int(self.sy + (self.ey - self.sy) * ease)
        return (cx, cy), False


class LiveTableStats:
    """Rastrea estadísticas HUD en vivo (VPIP, PFR, AF, Fold-to-Bet) de los jugadores."""

    def __init__(self, players):
        self.players = players
        self.stats = {
            p: {
                "hands": 0,
                "vpip": 0,
                "pfr": 0,
                "calls": 0,
                "raises": 0,
                "faced_bet": 0,
                "folded_to_bet": 0,
            }
            for p in players
        }
        self._hand_flags = {}

    def start_hand(self, spectator_mode=False):
        for p in self.players:
            if spectator_mode and p == "Humano":
                continue
            self.stats[p]["hands"] += 1
            self._hand_flags[p] = {"vpip": False, "pfr": False}

    def record_action(self, player, street, to_call, action_str):
        if player not in self.stats:
            return
        st = self.stats[player]
        flags = self._hand_flags.get(player, {"vpip": False, "pfr": False})
        act_up = action_str.upper()

        is_fold = "FOLD" in act_up
        is_raise = ("RAISE" in act_up) or ("ALL-IN" in act_up) or ("OVERBET" in act_up)
        is_call = ("CALL" in act_up) and not is_raise

        if to_call > 0:
            st["faced_bet"] += 1
            if is_fold:
                st["folded_to_bet"] += 1

        if is_raise:
            st["raises"] += 1
            if street == "PREFLOP":
                if not flags["vpip"]:
                    st["vpip"] += 1
                    flags["vpip"] = True
                if not flags["pfr"]:
                    st["pfr"] += 1
                    flags["pfr"] = True
        elif is_call:
            st["calls"] += 1
            if street == "PREFLOP" and not flags["vpip"]:
                st["vpip"] += 1
                flags["vpip"] = True

    def get_summary(self, player):
        st = self.stats[player]
        h = max(st["hands"], 1)
        return {
            "hands": st["hands"],
            "vpip": (st["vpip"] / h) * 100.0,
            "pfr": (st["pfr"] / h) * 100.0,
            "af": st["raises"] / max(st["calls"], 1),
            "ftb": (st["folded_to_bet"] / max(st["faced_bet"], 1)) * 100.0,
        }


def draw_suit_icon(surface, suit, cx, cy, size, color):
    r = size // 2
    if suit == "d":
        pts = [(cx, cy - r), (cx + int(r * 0.78), cy), (cx, cy + r), (cx - int(r * 0.78), cy)]
        pygame.draw.polygon(surface, color, pts)
    elif suit == "h":
        rad = max(2, int(r * 0.48))
        pygame.draw.circle(surface, color, (cx - rad + 1, cy - int(r * 0.25)), rad)
        pygame.draw.circle(surface, color, (cx + rad - 1, cy - int(r * 0.25)), rad)
        pts = [(cx - int(r * 0.92), cy - int(r * 0.1)), (cx + int(r * 0.92), cy - int(r * 0.1)), (cx, cy + r)]
        pygame.draw.polygon(surface, color, pts)
    elif suit == "s":
        rad = max(2, int(r * 0.45))
        pygame.draw.circle(surface, color, (cx - rad + 1, cy + int(r * 0.18)), rad)
        pygame.draw.circle(surface, color, (cx + rad - 1, cy + int(r * 0.18)), rad)
        pts = [(cx - int(r * 0.90), cy + int(r * 0.08)), (cx + int(r * 0.90), cy + int(r * 0.08)), (cx, cy - r)]
        pygame.draw.polygon(surface, color, pts)
        stem = [(cx, cy + int(r * 0.2)), (cx - int(r * 0.35), cy + r), (cx + int(r * 0.35), cy + r)]
        pygame.draw.polygon(surface, color, stem)
    elif suit == "c":
        rad = max(2, int(r * 0.42))
        pygame.draw.circle(surface, color, (cx, cy - int(r * 0.38)), rad)
        pygame.draw.circle(surface, color, (cx - int(r * 0.44), cy + int(r * 0.18)), rad)
        pygame.draw.circle(surface, color, (cx + int(r * 0.44), cy + int(r * 0.18)), rad)
        pygame.draw.circle(surface, color, (cx, cy + int(r * 0.05)), max(2, rad // 2))
        stem = [(cx, cy + int(r * 0.2)), (cx - int(r * 0.35), cy + r), (cx + int(r * 0.35), cy + r)]
        pygame.draw.polygon(surface, color, stem)


def draw_card(surface, rect, card_str, fonts, face_down=False, dimmed=False):
    x, y, w, h = rect
    shadow_rect = pygame.Rect(x + 3, y + 4, w, h)
    pygame.draw.rect(surface, (10, 14, 18), shadow_rect, border_radius=8)

    if face_down or not card_str or card_str == "??":
        bg = (36, 44, 58) if dimmed else CARD_BACK
        pygame.draw.rect(surface, bg, rect, border_radius=8)
        pygame.draw.rect(surface, LIGHT_GRAY if not dimmed else MUTED_GRAY, rect, width=2, border_radius=8)
        inner = pygame.Rect(x + 6, y + 6, w - 12, h - 12)
        pygame.draw.rect(surface, GOLD if not dimmed else MUTED_GRAY, inner, width=1, border_radius=5)
        return

    pygame.draw.rect(surface, CARD_WHITE, rect, border_radius=8)
    pygame.draw.rect(surface, (190, 196, 206), rect, width=2, border_radius=8)

    raw_rank = card_str[:-1]
    suit = card_str[-1]
    rank_text = "10" if raw_rank == "T" else raw_rank
    suit_color = RED_SUIT if suit in ("h", "d") else BLACK_SUIT

    rank_surf = fonts["card_rank"].render(rank_text, True, suit_color)
    surface.blit(rank_surf, (x + 7, y + 5))
    draw_suit_icon(surface, suit, x + 15, y + 33, 13, suit_color)
    draw_suit_icon(surface, suit, x + w // 2, y + int(h * 0.58), 26, suit_color)


def draw_progress_bar(surface, rect, ratio, fill_color):
    pygame.draw.rect(surface, (34, 42, 56), rect, border_radius=4)
    clamped = max(0.0, min(1.0, ratio))
    if clamped > 0:
        fill_w = max(4, int(rect.width * clamped))
        pygame.draw.rect(surface, fill_color, (rect.x, rect.y, fill_w, rect.height), border_radius=4)


class Button:
    def __init__(self, rect, label, color, hover_color, text_color=WHITE):
        self.rect = pygame.Rect(rect)
        self.label = label
        self.color = color
        self.hover_color = hover_color
        self.text_color = text_color
        self.enabled = True

    def draw(self, surface, font, mouse_pos):
        if not self.enabled:
            bg = BTN_DISABLED
            fg = MUTED_GRAY
        else:
            bg = self.hover_color if self.rect.collidepoint(mouse_pos) else self.color
            fg = self.text_color

        pygame.draw.rect(surface, bg, self.rect, border_radius=8)
        pygame.draw.rect(surface, (255, 255, 255, 40) if self.enabled else PANEL_BORDER, self.rect, width=1, border_radius=8)
        txt = font.render(self.label, True, fg)
        surface.blit(txt, txt.get_rect(center=self.rect.center))

    def is_clicked(self, event):
        return (
            self.enabled
            and event.type == pygame.MOUSEBUTTONDOWN
            and event.button == 1
            and self.rect.collidepoint(event.pos)
        )


class BetSlider:
    def __init__(self, rect):
        self.rect = pygame.Rect(rect)
        self.min_val = 40
        self.max_val = 1000
        self.val = 40
        self.dragging = False

    def configure(self, min_val, max_val, default_val=None):
        self.min_val = max(0, int(min_val))
        self.max_val = max(self.min_val, int(max_val))
        if default_val is None:
            self.val = self.min_val
        else:
            self.val = max(self.min_val, min(int(default_val), self.max_val))

    def set_value(self, new_val):
        self.val = max(self.min_val, min(int(new_val), self.max_val))

    def _ratio(self):
        span = self.max_val - self.min_val
        return 1.0 if span <= 0 else (self.val - self.min_val) / span

    def _update_from_x(self, mx):
        ratio = max(0.0, min(1.0, (mx - self.rect.x) / max(self.rect.width, 1)))
        self.val = int(round(self.min_val + ratio * (self.max_val - self.min_val)))

    def handle_event(self, event, enabled=True):
        if not enabled:
            self.dragging = False
            return
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            hit = self.rect.inflate(16, 20)
            if hit.collidepoint(event.pos):
                self.dragging = True
                self._update_from_x(event.pos[0])
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.dragging = False
        elif event.type == pygame.MOUSEMOTION and self.dragging:
            self._update_from_x(event.pos[0])

    def draw(self, surface, enabled=True):
        track_y = self.rect.centery
        pygame.draw.line(surface, (45, 55, 70), (self.rect.x, track_y), (self.rect.right, track_y), 6)
        knob_x = int(self.rect.x + self._ratio() * self.rect.width)
        fill_color = GOLD if enabled else MUTED_GRAY
        pygame.draw.line(surface, fill_color, (self.rect.x, track_y), (knob_x, track_y), 6)
        pygame.draw.circle(surface, WHITE if enabled else MUTED_GRAY, (knob_x, track_y), 11)
        pygame.draw.circle(surface, BG_DARK, (knob_x, track_y), 5)


class PokerGUIApp:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Texas Hold'em AI - Bot AI Pro (LightGBM EV) vs Bot Fuerza")
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()
        self.sfx = SoundFX()

        self.fonts = {
            "title": pygame.font.SysFont("segoeui", 20, bold=True),
            "subtitle": pygame.font.SysFont("segoeui", 15, bold=True),
            "body": pygame.font.SysFont("segoeui", 14),
            "small": pygame.font.SysFont("segoeui", 12),
            "tiny": pygame.font.SysFont("segoeui", 11),
            "card_rank": pygame.font.SysFont("arial", 19, bold=True),
            "pot": pygame.font.SysFont("segoeui", 22, bold=True),
        }

        self.engine = PokerTableEngine(sb=10, bb=20, initial_stack=1000)
        self.bot_ai = BotAIPro()
        self.bot_fuerza = BotFuerza()
        self.live_stats = LiveTableStats(self.engine.base_players)

        # Estado de Modo Espectador (1v1 Bot AI Pro vs Bot Fuerza), Cartas Visibles, Velocidad y Gráfica
        self.spectator_mode = False
        self.reveal_cards = False
        self.spectator_paused = False
        self.speed_idx = 0
        self.next_hand_tick = 0
        self.profit_history = {p: [0] for p in self.engine.base_players}

        # Geometría principal de mesa (izquierda) y HUD lateral (derecha)
        self.table_cx = 495
        self.deck_origin = (self.table_cx - 31, 142)
        self.player_anchors = {
            "Bot AI Pro": {"box": (25, 68), "cards": (250, 74), "bet": (305, 200)},
            "Bot Fuerza": {"box": (750, 68), "cards": (614, 74), "bet": (685, 200)},
            "Humano": {"box": (265, 492), "cards": (505, 468), "bet": (545, 422)},
        }

        # Controles de barra superior
        self.btn_spectator = Button((795, 10, 158, 28), "ESPECTADOR: OFF", PANEL_BORDER, (75, 95, 120))
        self.btn_reveal = Button((961, 10, 142, 28), "CARTAS: OCULTAS", PANEL_BORDER, (75, 95, 120))
        self.btn_speed = Button((1111, 10, 138, 28), "VEL: NORMAL", PANEL_BORDER, (75, 95, 120))
        self.btn_mute = Button((1257, 10, 108, 28), "SONIDO: ON", PANEL_BORDER, (75, 95, 120))

        # Controles de acción humana
        self.btn_fold = Button((705, 682, 150, 48), "FOLD", BTN_RED, BTN_RED_HOVER)
        self.btn_call = Button((870, 682, 200, 48), "CHECK", BTN_BLUE, BTN_BLUE_HOVER)
        self.btn_raise = Button((1085, 682, 265, 48), "RAISE", BTN_GREEN, BTN_GREEN_HOVER)
        self.btn_next_hand = Button((920, 676, 320, 52), "SIGUIENTE MANO (Enter)", BTN_GREEN, BTN_GREEN_HOVER)

        # Controles rápidos en modo espectador
        self.btn_spec_pause = Button((730, 682, 290, 48), "PAUSAR SIMULACIÓN (P)", BTN_BLUE, BTN_BLUE_HOVER)
        self.btn_spec_exit = Button((1040, 682, 290, 48), "VOLVER A JUGAR EN MESA (S)", BTN_GREEN, BTN_GREEN_HOVER)

        # Slider y atajos rápidos
        self.slider = BetSlider((705, 642, 340, 20))
        self.btn_bet_min = Button((1060, 632, 62, 28), "MIN", PANEL_BORDER, (75, 95, 120))
        self.btn_bet_half = Button((1128, 632, 72, 28), "1/2 POT", PANEL_BORDER, (75, 95, 120))
        self.btn_bet_pot = Button((1206, 632, 62, 28), "POT", PANEL_BORDER, (75, 95, 120))
        self.btn_bet_allin = Button((1274, 632, 76, 28), "ALL-IN", BTN_RED, BTN_RED_HOVER)

        self.action_logs = []
        self.learning_banner = f"Base: {self.bot_ai.best_winrate:+.1f} bb/100"
        self.hand_over = False
        self.summary = None
        self.last_street = None
        self.next_ai_tick = 0

        self.card_anims = {}
        self.seen_cards = set()

        self.start_hand()

    def _cur_speed(self):
        return SPEED_MODES[self.speed_idx]

    def toggle_spectator_mode(self):
        self.spectator_mode = not self.spectator_mode
        self.spectator_paused = False
        if self.spectator_mode:
            self.reveal_cards = True
            self.btn_spectator.label = "ESPECTADOR: ON"
            self.btn_spectator.color = BTN_GREEN
            self.btn_spectator.hover_color = BTN_GREEN_HOVER
            self.btn_reveal.label = "CARTAS: VISIBLES"
            self.push_log("[Espectador 1v1] Duelo directo: Bot AI Pro (LGBM EV) vs Bot Fuerza.")
            if self.hand_over:
                self.next_hand_tick = pygame.time.get_ticks() + self._cur_speed()["end_ms"]
            else:
                self.next_ai_tick = pygame.time.get_ticks() + self._cur_speed()["ai_ms"]
        else:
            self.btn_spectator.label = "ESPECTADOR: OFF"
            self.btn_spectator.color = PANEL_BORDER
            self.btn_spectator.hover_color = (75, 95, 120)
            self.push_log("[Espectador 1v1] Desactivado: vuelves a la mesa 3-Max.")
            self._sync_turn_state()

    def toggle_reveal_cards(self):
        self.reveal_cards = not self.reveal_cards
        self.btn_reveal.label = "CARTAS: VISIBLES" if self.reveal_cards else "CARTAS: OCULTAS"

    def cycle_speed(self):
        self.speed_idx = (self.speed_idx + 1) % len(SPEED_MODES)
        sp = self._cur_speed()
        self.btn_speed.label = f"VEL: {sp['name']}"
        if self.speed_idx == 2:
            self.btn_speed.color = ACCENT_ORANGE
            self.btn_speed.hover_color = (243, 156, 18)
        else:
            self.btn_speed.color = PANEL_BORDER
            self.btn_speed.hover_color = (75, 95, 120)
        self.next_ai_tick = min(self.next_ai_tick, pygame.time.get_ticks() + sp["ai_ms"])
        if self.hand_over and self.spectator_mode:
            self.next_hand_tick = min(self.next_hand_tick, pygame.time.get_ticks() + sp["end_ms"])

    def push_log(self, text):
        self.action_logs.append(text)
        if len(self.action_logs) > 7:
            self.action_logs.pop(0)

    def _trigger_action_sfx(self, action_str):
        if not self._cur_speed()["sfx"]:
            return
        up = action_str.upper()
        if "FOLD" in up:
            self.sfx.play("fold")
        elif any(k in up for k in ("CALL", "RAISE", "ALL-IN", "OVERBET")):
            self.sfx.play("chip")

    def _queue_deal_animations(self, snap):
        now = pygame.time.get_ticks()
        anim_ms = self._cur_speed()["anim_ms"]
        stagger = 0

        for s_info in snap["seats"]:
            p_name = s_info["player"]
            cx, cy = self.player_anchors[p_name]["cards"]
            for idx in range(2):
                key = ("hole", p_name, idx)
                if key not in self.seen_cards:
                    self.seen_cards.add(key)
                    if anim_ms > 0:
                        target = (cx + idx * 66, cy)
                        self.card_anims[key] = CardDealAnim(self.deck_origin, target, now + stagger, duration_ms=anim_ms)
                        stagger += max(20, anim_ms // 4)

        card_w, gap = 70, 10
        start_x = self.table_cx - (5 * card_w + 4 * gap) // 2
        board_y = 276
        for i in range(len(snap["board"])):
            key = ("board", i)
            if key not in self.seen_cards:
                self.seen_cards.add(key)
                if anim_ms > 0:
                    target = (start_x + i * (card_w + gap), board_y)
                    self.card_anims[key] = CardDealAnim(self.deck_origin, target, now + stagger, duration_ms=anim_ms)
                    stagger += max(25, anim_ms // 3)

    def _resolve_card_pos(self, key, default_pos, now_ms):
        anim = self.card_anims.get(key)
        if not anim:
            return default_pos
        if now_ms >= anim.start_ms and not anim.sound_played:
            anim.sound_played = True
            if self._cur_speed()["sfx"]:
                self.sfx.play("card")
        pos, done = anim.current_pos(now_ms)
        if done:
            del self.card_anims[key]
        return pos

    def start_hand(self):
        reloaded = self.engine.start_new_hand()
        self.live_stats.start_hand(spectator_mode=self.spectator_mode)
        self.hand_over = False
        self.summary = None
        self.last_street = None
        self.action_logs.clear()
        self.card_anims.clear()
        self.seen_cards.clear()

        for p in reloaded:
            if not (self.spectator_mode and p == "Humano"):
                self.push_log(f"[Mesa] {p} recarga a {self.engine.initial_stack} fichas.")
        self.push_log(f"--- Mano #{self.engine.hand_num} iniciada ---")

        snap = self.engine.get_ui_snapshot()
        self._queue_deal_animations(snap)
        self._sync_turn_state()

    def _sync_turn_state(self):
        snap = self.engine.get_ui_snapshot()
        self._queue_deal_animations(snap)

        if self.engine.is_hand_over():
            if not self.hand_over:
                self.hand_over = True
                self.summary = self.engine.get_hand_summary()
                self.push_log("Mano finalizada. Cartas reveladas.")

                for p_name in self.engine.base_players:
                    self.profit_history[p_name].append(self.engine.session_profit[p_name])

                human_res = next((p for p in self.summary["players"] if p["player"] == "Humano"), None)
                if not self.spectator_mode and human_res and human_res["payoff"] > 0 and self._cur_speed()["sfx"]:
                    self.sfx.play("win")

                self.bot_ai.record_hand_experience(self.engine.hand_log, self.summary["payoffs"], self.engine.bb)
                if self.engine.hand_num % 4 == 0:
                    res = self.bot_ai.maybe_retrain(sb=self.engine.sb, bb=self.engine.bb)
                    if res:
                        updated, wr = res
                        tag = "Actualizado" if updated else "Guardado"
                        self.learning_banner = f"{tag}: {wr:+.1f} bb/100"
                        self.push_log(f"[IA] {self.learning_banner}")

                if self.spectator_mode:
                    self.next_hand_tick = pygame.time.get_ticks() + self._cur_speed()["end_ms"]
            return

        if snap["street"] != self.last_street:
            self.last_street = snap["street"]
            self.push_log(f">>> Calle: {self.last_street} | Bote: {snap['pot']}")

        actor_info = self.engine.get_current_actor_info()
        if actor_info and actor_info["player"] == "Humano" and not self.spectator_mode:
            opts = self.engine.get_human_options()
            self.btn_fold.enabled = opts["can_fold"]
            self.btn_call.enabled = opts["can_call"]
            self.btn_call.label = "CHECK" if opts["to_call"] == 0 else f"CALL ${opts['to_call']}"

            self.btn_raise.enabled = opts["can_raise"]
            if opts["can_raise"]:
                default_r = min(opts["max_raise"], max(opts["min_raise"], snap["pot"]))
                self.slider.configure(opts["min_raise"], opts["max_raise"], default_r)
        elif actor_info and actor_info["player"] == "Humano" and self.spectator_mode:
            self.next_ai_tick = pygame.time.get_ticks()
        else:
            self.next_ai_tick = pygame.time.get_ticks() + self._cur_speed()["ai_ms"]

    def execute_human_choice(self, action_type, amount=None):
        snap_before = self.engine.get_ui_snapshot()
        to_call_before = self.engine.state.checking_or_calling_amount or 0
        prof = None if self.spectator_mode else self.bot_ai.profiler
        res = self.engine.apply_human_action(action_type, amount=amount, profiler=prof)
        if res:
            if not self.spectator_mode:
                self.live_stats.record_action("Humano", snap_before["street"], to_call_before, res)
                self._trigger_action_sfx(res)
                self.push_log(res)
            self._sync_turn_state()

    def _act_spectator_seat(self):
        """Retira al 3er asiento al instante para que el duelo sea estrictamente Bot AI Pro vs Bot Fuerza."""
        opts = self.engine.get_human_options()
        if not opts:
            return
        if opts["can_fold"] and opts["to_call"] > 0:
            self.execute_human_choice("fold")
        elif opts["can_call"]:
            self.execute_human_choice("call")
        elif opts["can_fold"]:
            self.execute_human_choice("fold")

    def update(self):
        now = pygame.time.get_ticks()

        if self.spectator_mode and self.spectator_paused:
            return

        if self.hand_over:
            if self.spectator_mode and now >= self.next_hand_tick:
                self.start_hand()
            return

        actor_info = self.engine.get_current_actor_info()
        if not actor_info:
            return

        if actor_info["player"] == "Humano" and not self.spectator_mode:
            return

        if now >= self.next_ai_tick:
            player = actor_info["player"]
            if player == "Humano":
                self._act_spectator_seat()
                return

            street_before = actor_info["street"]
            to_call_before = self.engine.state.checking_or_calling_amount or 0

            if player == "Bot AI Pro":
                msg = self.bot_ai.act(self.engine)
            else:
                msg = self.bot_fuerza.act(self.engine)

            self.live_stats.record_action(player, street_before, to_call_before, msg)
            self._trigger_action_sfx(msg)
            self.push_log(msg)
            self._sync_turn_state()

    def handle_events(self):
        actor_info = None if self.hand_over else self.engine.get_current_actor_info()
        is_human_turn = bool(actor_info and actor_info["player"] == "Humano" and not self.spectator_mode)
        opts = self.engine.get_human_options() if is_human_turn else None

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

            if self.btn_spectator.is_clicked(event) or (event.type == pygame.KEYDOWN and event.key == pygame.K_s):
                self.toggle_spectator_mode()
                continue

            if self.btn_reveal.is_clicked(event) or (event.type == pygame.KEYDOWN and event.key == pygame.K_o):
                self.toggle_reveal_cards()
                continue

            if self.btn_speed.is_clicked(event) or (event.type == pygame.KEYDOWN and event.key == pygame.K_v):
                self.cycle_speed()
                continue

            if self.btn_mute.is_clicked(event) or (event.type == pygame.KEYDOWN and event.key == pygame.K_m):
                is_on = self.sfx.toggle()
                self.btn_mute.label = "SONIDO: ON" if is_on else "SONIDO: OFF"
                continue

            if self.spectator_mode:
                if self.btn_spec_pause.is_clicked(event) or (event.type == pygame.KEYDOWN and event.key == pygame.K_p):
                    self.spectator_paused = not self.spectator_paused
                    self.btn_spec_pause.label = "REANUDAR SIMULACIÓN (P)" if self.spectator_paused else "PAUSAR SIMULACIÓN (P)"
                    continue
                if self.btn_spec_exit.is_clicked(event):
                    self.toggle_spectator_mode()
                    continue

            if self.hand_over:
                if self.btn_next_hand.is_clicked(event) or (
                    event.type == pygame.KEYDOWN and event.key in (pygame.K_RETURN, pygame.K_SPACE)
                ):
                    self.start_hand()
                continue

            if is_human_turn and opts:
                self.slider.handle_event(event, enabled=opts["can_raise"])

                if self.btn_fold.is_clicked(event) or (event.type == pygame.KEYDOWN and event.key == pygame.K_f):
                    self.execute_human_choice("fold")
                elif self.btn_call.is_clicked(event) or (event.type == pygame.KEYDOWN and event.key == pygame.K_c):
                    self.execute_human_choice("call")
                elif self.btn_raise.is_clicked(event) or (event.type == pygame.KEYDOWN and event.key == pygame.K_r):
                    if opts["can_raise"]:
                        self.execute_human_choice("raise", amount=self.slider.val)

                if opts["can_raise"]:
                    snap = self.engine.get_ui_snapshot()
                    if self.btn_bet_min.is_clicked(event):
                        self.slider.set_value(opts["min_raise"])
                    elif self.btn_bet_half.is_clicked(event):
                        self.slider.set_value(max(opts["min_raise"], snap["pot"] // 2))
                    elif self.btn_bet_pot.is_clicked(event):
                        self.slider.set_value(max(opts["min_raise"], snap["pot"]))
                    elif self.btn_bet_allin.is_clicked(event):
                        self.slider.set_value(opts["max_raise"])

    def draw_table(self, snap, now_ms):
        outer_rect = pygame.Rect(65, 118, 860, 435)
        inner_rect = outer_rect.inflate(-30, -30)
        pygame.draw.ellipse(self.screen, (10, 14, 18), outer_rect.move(0, 6))
        pygame.draw.ellipse(self.screen, WOOD_RIM, outer_rect)
        pygame.draw.ellipse(self.screen, GOLD, outer_rect, width=3)
        pygame.draw.ellipse(self.screen, FELT_GREEN, inner_rect)
        pygame.draw.ellipse(self.screen, FELT_INNER, inner_rect.inflate(-50, -40), width=2)

        deck_rect = pygame.Rect(self.deck_origin[0], self.deck_origin[1], 44, 62)
        draw_card(self.screen, deck_rect, "??", self.fonts, face_down=True)

        pot_badge = pygame.Rect(self.table_cx - 105, 216, 210, 38)
        pygame.draw.rect(self.screen, (15, 58, 36), pot_badge, border_radius=19)
        pygame.draw.rect(self.screen, GOLD, pot_badge, width=2, border_radius=19)
        pot_txt = self.fonts["pot"].render(f"BOTE: ${snap['pot']}", True, GOLD)
        self.screen.blit(pot_txt, pot_txt.get_rect(center=pot_badge.center))

        card_w, card_h, gap = 70, 98, 10
        start_x = self.table_cx - (5 * card_w + 4 * gap) // 2
        board_y = 276
        board_cards = snap["board"]

        for i in range(5):
            target_x = start_x + i * (card_w + gap)
            slot_rect = pygame.Rect(target_x, board_y, card_w, card_h)
            pygame.draw.rect(self.screen, (18, 86, 52), slot_rect, border_radius=8)
            pygame.draw.rect(self.screen, (42, 145, 94), slot_rect, width=1, border_radius=8)

            if i < len(board_cards):
                draw_x, draw_y = self._resolve_card_pos(("board", i), (target_x, board_y), now_ms)
                draw_card(self.screen, (draw_x, draw_y, card_w, card_h), board_cards[i], self.fonts)

    def draw_players(self, snap, active_player, now_ms):
        summary_map = {p["player"]: p for p in self.summary["players"]} if self.summary else {}

        for s_info in snap["seats"]:
            p_name = s_info["player"]
            is_bench_seat = self.spectator_mode and (p_name == "Humano")
            pos_tag = s_info["position"]
            anc = self.player_anchors[p_name]
            bx, by = anc["box"]
            box_w = 225 if p_name == "Humano" else 215
            box_rect = pygame.Rect(bx, by, box_w, 86)

            is_turn = (not self.hand_over) and (active_player == p_name) and (not is_bench_seat)
            p_sum = summary_map.get(p_name)
            is_winner = self.hand_over and p_sum and p_sum["payoff"] > 0 and (not is_bench_seat)

            border_col = GOLD if (is_turn or is_winner) else PANEL_BORDER
            border_w = 3 if (is_turn or is_winner) else 1

            pygame.draw.rect(self.screen, PANEL_BG, box_rect, border_radius=10)
            pygame.draw.rect(self.screen, border_col, box_rect, width=border_w, border_radius=10)

            display_name = "Asiento Libre (1v1)" if is_bench_seat else p_name
            name_surf = self.fonts["subtitle"].render(display_name, True, MUTED_GRAY if is_bench_seat else WHITE)
            self.screen.blit(name_surf, (bx + 12, by + 10))

            badge_col = MUTED_GRAY if is_bench_seat else (GOLD if "BTN" in pos_tag else (ACCENT_BLUE if pos_tag == "SB" else ACCENT_ORANGE))
            short_pos = "BTN" if "BTN" in pos_tag else pos_tag
            badge_rect = pygame.Rect(bx + box_w - 58, by + 9, 46, 21)
            pygame.draw.rect(self.screen, badge_col, badge_rect, border_radius=10)
            pos_surf = self.fonts["small"].render(short_pos, True, BG_DARK)
            self.screen.blit(pos_surf, pos_surf.get_rect(center=badge_rect.center))

            stack_val = p_sum["stack"] if p_sum else s_info["stack"]
            stack_surf = self.fonts["body"].render(f"Fichas: ${stack_val}", True, MUTED_GRAY if is_bench_seat else GOLD)
            self.screen.blit(stack_surf, (bx + 12, by + 35))

            if is_bench_seat:
                st_surf = self.fonts["small"].render("Fuera de mano (Duelo 1v1)", True, MUTED_GRAY)
                self.screen.blit(st_surf, (bx + 12, by + 59))
            elif self.hand_over and p_sum:
                pay = p_sum["payoff"]
                res_col = ACCENT_GREEN if pay > 0 else (RED_SUIT if pay < 0 else LIGHT_GRAY)
                status_line = f"{p_sum['hand_desc']} ({pay:+d})"
                st_surf = self.fonts["small"].render(status_line, True, res_col)
                self.screen.blit(st_surf, (bx + 12, by + 59))
            elif s_info["folded"]:
                st_surf = self.fonts["small"].render("RETIRADO (FOLD)", True, RED_SUIT)
                self.screen.blit(st_surf, (bx + 12, by + 59))
            elif is_turn:
                turn_lbl = "Pensando..." if p_name != "Humano" else "TU TURNO"
                st_surf = self.fonts["small"].render(turn_lbl, True, GOLD)
                self.screen.blit(st_surf, (bx + 12, by + 59))

            if not self.hand_over and s_info["bet"] > 0 and not is_bench_seat:
                bet_x, bet_y = anc["bet"]
                bet_rect = pygame.Rect(bet_x - 40, bet_y - 12, 80, 24)
                pygame.draw.rect(self.screen, (15, 22, 30), bet_rect, border_radius=12)
                pygame.draw.rect(self.screen, GOLD, bet_rect, width=1, border_radius=12)
                b_txt = self.fonts["small"].render(f"${s_info['bet']}", True, WHITE)
                self.screen.blit(b_txt, b_txt.get_rect(center=bet_rect.center))

            cx, cy = anc["cards"]
            if is_bench_seat:
                cards_to_show = ["??", "??"]
                face_down = True
            elif self.hand_over and p_sum:
                cards_to_show = p_sum["cards"]
                face_down = False
            else:
                cards_to_show = s_info["cards"]
                face_down = (p_name != "Humano") and (not self.reveal_cards)

            cw, ch = (62, 88) if p_name == "Humano" else (60, 84)
            for idx in range(2):
                target_pos = (cx + idx * 66, cy)
                draw_x, draw_y = self._resolve_card_pos(("hole", p_name, idx), target_pos, now_ms)
                c_str = cards_to_show[idx] if idx < len(cards_to_show) else "??"
                draw_card(
                    self.screen,
                    (draw_x, draw_y, cw, ch),
                    c_str,
                    self.fonts,
                    face_down=face_down,
                    dimmed=is_bench_seat or (s_info["folded"] and not self.hand_over),
                )

    def draw_profit_chart(self, rect):
        """Dibuja la curva acumulada de ganancia mano a mano."""
        pygame.draw.rect(self.screen, CARD_PANEL_BG, rect, border_radius=8)
        pygame.draw.rect(self.screen, PANEL_BORDER, rect, width=1, border_radius=8)

        title_lbl = "CURVA 1v1 EN TIEMPO REAL ($)" if self.spectator_mode else "CURVA DE GANANCIA ($)"
        hdr = self.fonts["tiny"].render(title_lbl, True, LIGHT_GRAY)
        self.screen.blit(hdr, (rect.x + 10, rect.y + 6))

        if self.spectator_mode:
            series_meta = [
                ("Bot AI Pro", ACCENT_GREEN, "AI Pro"),
                ("Bot Fuerza", ACCENT_BLUE, "Fuerza"),
            ]
            lx = rect.right - 114
        else:
            series_meta = [
                ("Bot AI Pro", ACCENT_GREEN, "AI Pro"),
                ("Bot Fuerza", ACCENT_BLUE, "Fuerza"),
                ("Humano", GOLD, "Hum"),
            ]
            lx = rect.right - 168

        for p_name, col, short_lbl in series_meta:
            pygame.draw.circle(self.screen, col, (lx, rect.y + 13), 4)
            lbl_s = self.fonts["tiny"].render(short_lbl, True, col)
            self.screen.blit(lbl_s, (lx + 7, rect.y + 6))
            lx += 56

        plot_x = rect.x + 42
        plot_y = rect.y + 26
        plot_w = rect.width - 54
        plot_h = rect.height - 42

        active_keys = [m[0] for m in series_meta]
        all_vals = [v for k in active_keys for v in self.profit_history.get(k, [0])]
        min_v = min(all_vals + [-40])
        max_v = max(all_vals + [40])
        span = max(max_v - min_v, 1)

        def to_py(val):
            ratio = (val - min_v) / span
            return int(plot_y + plot_h - ratio * plot_h)

        zero_y = to_py(0)
        pygame.draw.line(self.screen, (55, 68, 86), (plot_x, zero_y), (plot_x + plot_w, zero_y), 1)
        pygame.draw.line(self.screen, (40, 50, 65), (plot_x, plot_y), (plot_x, plot_y + plot_h), 1)

        max_s = self.fonts["tiny"].render(f"{max_v:+d}", True, MUTED_GRAY)
        min_s = self.fonts["tiny"].render(f"{min_v:+d}", True, MUTED_GRAY)
        zero_s = self.fonts["tiny"].render("0", True, LIGHT_GRAY)
        self.screen.blit(max_s, (rect.x + 6, plot_y - 4))
        self.screen.blit(min_s, (rect.x + 6, plot_y + plot_h - 10))
        if plot_y + 10 < zero_y < plot_y + plot_h - 10:
            self.screen.blit(zero_s, (rect.x + 24, zero_y - 6))

        for p_name, col, _ in series_meta:
            vals = self.profit_history.get(p_name, [0])
            if len(vals) > 220:
                step = len(vals) / 220.0
                vals = [vals[int(i * step)] for i in range(220)] + [vals[-1]]
            n_pts = len(vals)
            if n_pts == 1:
                pt = (plot_x, to_py(vals[0]))
                pygame.draw.circle(self.screen, col, pt, 3)
            else:
                pts = [
                    (int(plot_x + (idx / (n_pts - 1)) * plot_w), to_py(v))
                    for idx, v in enumerate(vals)
                ]
                pygame.draw.aalines(self.screen, col, False, pts)
                pygame.draw.circle(self.screen, col, pts[-1], 3)

    def draw_side_hud(self):
        """Panel lateral derecho con Perfilador IA, Estadísticas HUD y Gráfica en Vivo."""
        hud_rect = pygame.Rect(992, 58, 372, 532)
        pygame.draw.rect(self.screen, PANEL_BG, hud_rect, border_radius=12)
        pygame.draw.rect(self.screen, PANEL_BORDER, hud_rect, width=1, border_radius=12)

        hdr = self.fonts["subtitle"].render("HUD EN VIVO & TELEMETRÍA IA", True, GOLD)
        self.screen.blit(hdr, (hud_rect.x + 14, hud_rect.y + 10))
        pygame.draw.line(self.screen, PANEL_BORDER, (hud_rect.x + 12, hud_rect.y + 34), (hud_rect.right - 12, hud_rect.y + 34), 1)

        # Bloque 1: Perfilador IA / Motor activo
        prof_box = pygame.Rect(hud_rect.x + 12, hud_rect.y + 40, hud_rect.width - 24, 96)
        pygame.draw.rect(self.screen, CARD_PANEL_BG, prof_box, border_radius=8)
        pygame.draw.rect(self.screen, PANEL_BORDER, prof_box, width=1, border_radius=8)

        if self.spectator_mode:
            pill_rect = pygame.Rect(prof_box.x + 10, prof_box.y + 8, prof_box.width - 20, 22)
            pygame.draw.rect(self.screen, ACCENT_GREEN, pill_rect, border_radius=6)
            p_txt = self.fonts["tiny"].render("DUELO 1v1: BOT AI PRO (LGBM EV) VS BOT FUERZA", True, BG_DARK)
            self.screen.blit(p_txt, p_txt.get_rect(center=pill_rect.center))
        else:
            prof_code, prof_label = self.bot_ai.profiler.get_profile()
            pill_colors = {
                "CALLING_STATION": ACCENT_ORANGE,
                "TIGHT": ACCENT_BLUE,
                "MANIAC": RED_SUIT,
                "BALANCED": ACCENT_GREEN,
            }
            pill_col = pill_colors.get(prof_code, LIGHT_GRAY)
            pill_rect = pygame.Rect(prof_box.x + 10, prof_box.y + 8, prof_box.width - 20, 22)
            pygame.draw.rect(self.screen, pill_col, pill_rect, border_radius=6)
            p_txt = self.fonts["tiny"].render(f"PERFIL HUMANO: {prof_label}", True, BG_DARK if prof_code != "MANIAC" else WHITE)
            self.screen.blit(p_txt, p_txt.get_rect(center=pill_rect.center))

        pr = self.bot_ai.profiler
        tot_a = max(pr.total_actions, 1)
        bars = [
            ("Call", pr.calls / tot_a, ACCENT_BLUE),
            ("Fold/Bet", pr.folded_to_bet / max(pr.faced_bet, 1), ACCENT_ORANGE),
            ("Raise", pr.raises / tot_a, ACCENT_GREEN),
        ]
        for idx, (b_lbl, ratio, b_col) in enumerate(bars):
            by = prof_box.y + 36 + idx * 18
            lbl_s = self.fonts["tiny"].render(f"{b_lbl}: {ratio:.0%}", True, LIGHT_GRAY)
            self.screen.blit(lbl_s, (prof_box.x + 10, by - 2))
            draw_progress_bar(self.screen, pygame.Rect(prof_box.x + 95, by + 2, 238, 8), ratio, b_col)

        # Bloque 2: Tabla comparativa VPIP / PFR / AF / Fold-to-Bet
        tbl_box = pygame.Rect(hud_rect.x + 12, hud_rect.y + 142, hud_rect.width - 24, 168)
        pygame.draw.rect(self.screen, CARD_PANEL_BG, tbl_box, border_radius=8)
        pygame.draw.rect(self.screen, PANEL_BORDER, tbl_box, width=1, border_radius=8)

        tbl_hdr = self.fonts["tiny"].render("ESTADÍSTICAS DE MESA EN TIEMPO REAL", True, LIGHT_GRAY)
        self.screen.blit(tbl_hdr, (tbl_box.x + 10, tbl_box.y + 6))

        players_to_show = ["Bot AI Pro", "Bot Fuerza"] if self.spectator_mode else self.engine.base_players
        for idx, p_name in enumerate(players_to_show):
            st = self.live_stats.get_summary(p_name)
            row_y = tbl_box.y + 26 + idx * 46
            if idx > 0:
                pygame.draw.line(self.screen, (34, 42, 54), (tbl_box.x + 8, row_y - 4), (tbl_box.right - 8, row_y - 4), 1)

            name_col = GOLD if p_name == "Humano" else (ACCENT_GREEN if p_name == "Bot AI Pro" else ACCENT_BLUE)
            p_surf = self.fonts["small"].render(f"{p_name} ({st['hands']}m)", True, name_col)
            self.screen.blit(p_surf, (tbl_box.x + 10, row_y))

            metrics_line = (
                f"VPIP: {st['vpip']:.0f}% | PFR: {st['pfr']:.0f}% | "
                f"AF: {st['af']:.2f} | Fold: {st['ftb']:.0f}%"
            )
            m_surf = self.fonts["tiny"].render(metrics_line, True, WHITE)
            self.screen.blit(m_surf, (tbl_box.x + 10, row_y + 19))

        # Bloque 3: Gráfica de ganancia en tiempo real
        chart_rect = pygame.Rect(hud_rect.x + 12, hud_rect.y + 316, hud_rect.width - 24, 152)
        self.draw_profit_chart(chart_rect)

        # Bloque 4: Memoria continua LightGBM
        ai_box = pygame.Rect(hud_rect.x + 12, hud_rect.y + 474, hud_rect.width - 24, 48)
        pygame.draw.rect(self.screen, CARD_PANEL_BG, ai_box, border_radius=8)
        pygame.draw.rect(self.screen, PANEL_BORDER, ai_box, width=1, border_radius=8)

        cycle_step = ((self.engine.hand_num - 1) % 4) + 1
        buf_count = len(self.bot_ai.learned_buffer)
        info1 = self.fonts["tiny"].render(
            f"LightGBM Récord: {self.bot_ai.best_winrate:+.1f} bb/100  |  Ciclo: {cycle_step}/4  |  Buffer: {buf_count}",
            True,
            ACCENT_GREEN,
        )
        self.screen.blit(info1, (ai_box.x + 10, ai_box.y + 15))

    def draw_hud(self, snap, mouse_pos):
        top_bar = pygame.Rect(0, 0, WIDTH, 48)
        pygame.draw.rect(self.screen, PANEL_BG, top_bar)
        pygame.draw.line(self.screen, PANEL_BORDER, (0, 48), (WIDTH, 48), 1)

        title_txt = self.fonts["subtitle"].render(
            f"MANO #{snap['hand_num']}  |  {snap['street']}", True, GOLD
        )
        self.screen.blit(title_txt, (18, 14))

        profits = self.engine.session_profit
        if self.spectator_mode:
            score_str = (
                f"Duelo 1v1 -> Bot AI Pro: {profits['Bot AI Pro']:+d}   |   "
                f"Bot Fuerza: {profits['Bot Fuerza']:+d}"
            )
        else:
            score_str = (
                f"Sesión -> Humano: {profits['Humano']:+d}  |  "
                f"Bot AI Pro: {profits['Bot AI Pro']:+d}  |  "
                f"Bot Fuerza: {profits['Bot Fuerza']:+d}"
            )
        score_surf = self.fonts["body"].render(score_str, True, WHITE)
        self.screen.blit(score_surf, score_surf.get_rect(center=(505, 24)))

        self.btn_spectator.draw(self.screen, self.fonts["tiny"], mouse_pos)
        self.btn_reveal.draw(self.screen, self.fonts["tiny"], mouse_pos)
        self.btn_speed.draw(self.screen, self.fonts["tiny"], mouse_pos)
        self.btn_mute.draw(self.screen, self.fonts["tiny"], mouse_pos)

        # Panel inferior: Registro de jugadas + Controles
        bottom_panel = pygame.Rect(0, 600, WIDTH, HEIGHT - 600)
        pygame.draw.rect(self.screen, PANEL_BG, bottom_panel)
        pygame.draw.line(self.screen, PANEL_BORDER, (0, 600), (WIDTH, 600), 1)

        log_box = pygame.Rect(18, 612, 660, 134)
        pygame.draw.rect(self.screen, BG_DARK, log_box, border_radius=8)
        pygame.draw.rect(self.screen, PANEL_BORDER, log_box, width=1, border_radius=8)
        for i, line in enumerate(self.action_logs[-6:]):
            col = GOLD if "Humano" in line else (ACCENT_GREEN if "Bot AI" in line else LIGHT_GRAY)
            l_surf = self.fonts["small"].render(line, True, col)
            self.screen.blit(l_surf, (30, 620 + i * 20))

        # Controles inferiores si el Modo Espectador está activo
        if self.spectator_mode:
            banner_rect = pygame.Rect(730, 626, 600, 40)
            pygame.draw.rect(self.screen, CARD_PANEL_BG, banner_rect, border_radius=8)
            pygame.draw.rect(self.screen, ACCENT_GREEN if not self.spectator_paused else ACCENT_ORANGE, banner_rect, width=1, border_radius=8)
            state_txt = "SIMULACIÓN PAUSADA" if self.spectator_paused else f"DUELO 1v1: BOT AI PRO VS BOT FUERZA — VELOCIDAD {self._cur_speed()['name']}"
            b_surf = self.fonts["subtitle"].render(state_txt, True, GOLD)
            self.screen.blit(b_surf, b_surf.get_rect(center=banner_rect.center))

            self.btn_spec_pause.draw(self.screen, self.fonts["small"], mouse_pos)
            self.btn_spec_exit.draw(self.screen, self.fonts["small"], mouse_pos)
            return

        if self.hand_over:
            self.btn_next_hand.draw(self.screen, self.fonts["subtitle"], mouse_pos)
            return

        actor_info = self.engine.get_current_actor_info()
        is_human_turn = bool(actor_info and actor_info["player"] == "Humano")
        opts = self.engine.get_human_options() if is_human_turn else None

        if is_human_turn and opts and opts["can_raise"]:
            self.btn_raise.label = (
                f"ALL-IN (${self.slider.val})"
                if self.slider.val >= opts["max_raise"]
                else f"RAISE A ${self.slider.val}"
            )
            self.slider.draw(self.screen, enabled=True)
            for b in (self.btn_bet_min, self.btn_bet_half, self.btn_bet_pot, self.btn_bet_allin):
                b.enabled = True
                b.draw(self.screen, self.fonts["small"], mouse_pos)
        else:
            self.btn_raise.label = "RAISE"
            self.slider.draw(self.screen, enabled=False)

        if not is_human_turn:
            self.btn_fold.enabled = False
            self.btn_call.enabled = False
            self.btn_raise.enabled = False

        self.btn_fold.draw(self.screen, self.fonts["subtitle"], mouse_pos)
        self.btn_call.draw(self.screen, self.fonts["subtitle"], mouse_pos)
        self.btn_raise.draw(self.screen, self.fonts["subtitle"], mouse_pos)

    def run(self):
        while True:
            now_ms = pygame.time.get_ticks()
            mouse_pos = pygame.mouse.get_pos()
            self.handle_events()
            self.update()

            snap = self.engine.get_ui_snapshot()
            actor_info = None if self.hand_over else self.engine.get_current_actor_info()
            active_player = actor_info["player"] if actor_info else None

            self.screen.fill(BG_DARK)
            self.draw_table(snap, now_ms)
            self.draw_players(snap, active_player, now_ms)
            self.draw_side_hud()
            self.draw_hud(snap, mouse_pos)

            pygame.display.flip()
            self.clock.tick(FPS)


if __name__ == "__main__":
    PokerGUIApp().run()