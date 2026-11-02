"""
RoboEyes - Python/Pygame port of FluxGarage RoboEyes Arduino Library
Based on: https://github.com/FluxGarage/RoboEyes

Moods:    DEFAULT, HAPPY, TIRED, ANGRY
Anims:    blink(), anim_laugh(), anim_confused()
Macros:   set_autoblinker(), set_idle_mode()
Position: set_position(N/NE/E/SE/S/SW/W/NW/DEFAULT)

Face-driven reactions
----------------------
react_to_face() lets BehaviourManager drive mood + look-direction
straight from the vision pipeline (FaceDetector.detect() +
FaceRecogniser.identify()) instead of from UI buttons. See its
docstring below for the call pattern.
"""

import pygame
import math
import random
import time

# ─── CONSTANTS ────────────────────────────────────────────────────────────────
DEFAULT = "DEFAULT"
HAPPY   = "HAPPY"
TIRED   = "TIRED"
ANGRY   = "ANGRY"

N  = "N";  NE = "NE"; E  = "E";  SE = "SE"
S  = "S";  SW = "SW"; W  = "W";  NW = "NW"

ON  = True
OFF = False

# Colors
BLACK = (0,   0,   0  )
CYAN  = (0,   229, 255)
WHITE = (255, 255, 255)
GRAY  = (40,  40,  40 )
DARK  = (15,  15,  15 )


# ─── ROBOEYES CLASS ───────────────────────────────────────────────────────────
class RoboEyes:
    def __init__(self, surface: pygame.Surface):
        """
        Pass any pygame Surface (your display or a subsurface).
        Call begin() after to set screen size and framerate.
        """
        self._surf = surface
        self._w = surface.get_width()
        self._h = surface.get_height()
        self._fps = 60
        self._clock = pygame.time.Clock()

        # Eye geometry (public so user can tweak like the original lib)
        self.eye_l_width   = 110
        self.eye_l_height  = 140
        self.eye_l_radius  = 30
        self.eye_r_width   = 110
        self.eye_r_height  = 140
        self.eye_r_radius  = 30
        self.space_between = 40

        # Eyelid fractions (0=open, 1=closed) — current animated values
        self._l_top = 0.0;  self._l_bot = 0.0
        self._r_top = 0.0;  self._r_bot = 0.0
        # Targets
        self._tl_top = 0.0; self._tl_bot = 0.0
        self._tr_top = 0.0; self._tr_bot = 0.0

        # Angry overlay amount (0..1)
        self._angry_cur = 0.0
        self._angry_tgt = 0.0
        self._angry_mode = False

        # Eye position offset (pixels from center)
        self._off_x = 0.0;  self._off_y = 0.0
        self._toff_x = 0.0; self._toff_y = 0.0

        # Current mood
        self._mood = DEFAULT

        # Blink state machine
        self._blink_state = "open"   # open | closing | opening
        self._blink_lid   = 0.0

        # Laugh anim
        self._laugh_active = False
        self._laugh_y      = 0.0
        self._laugh_dir    = 1
        self._laugh_count  = 0

        # Confused anim
        self._conf_active = False
        self._conf_x      = 0.0
        self._conf_dir    = 1
        self._conf_count  = 0

        # Auto-blinker
        self._autoblink        = False
        self._autoblink_timer  = time.time()
        self._autoblink_interval  = 3.0
        self._autoblink_variation = 2.0
        self._autoblink_next   = 3.0

        # Idle mode
        self._idle        = False
        self._idle_timer  = time.time()
        self._idle_interval  = 3.5
        self._idle_variation = 2.0
        self._idle_next   = 3.5

        # Face-recognition reactive state (used by react_to_face())
        self._face_lost_at    = None   # timestamp since no face was seen
        self._known_name_seen = None   # last person name we greeted
        self._unknown_seen    = False  # already reacted to this unknown face

        # Lerp speeds (fraction of gap closed per frame at 60fps)
        self.LERP_LID = 0.12
        self.LERP_POS = 0.10

        # Mood table
        self._moods = {
            DEFAULT: dict(top=0.00, bot=0.00, angry=False),
            HAPPY:   dict(top=0.00, bot=0.28, angry=False),
            TIRED:   dict(top=0.42, bot=0.00, angry=False),
            ANGRY:   dict(top=0.00, bot=0.00, angry=True ),
        }

        # Position table (will be recalculated in begin)
        self._positions = {}
        self._build_positions()

    # ── SETUP ─────────────────────────────────────────────────────────────────
    def begin(self, screen_w: int, screen_h: int, max_fps: int = 60):
        """Match Arduino begin(screen_w, screen_h, framerate)."""
        self._w   = screen_w
        self._h   = screen_h
        self._fps = max_fps
        self._build_positions()

    def _build_positions(self):
        max_x = self._w // 2 - self.eye_l_width - self.space_between // 2 - 20
        max_y = self._h // 2 - self.eye_l_height // 2 - 16
        hx = max_x // 2
        self._positions = {
            DEFAULT: ( 0,    0   ),
            N:       ( 0,   -max_y),
            S:       ( 0,    max_y),
            W:       (-hx,   0   ),
            E:       ( hx,   0   ),
            NW:      (-hx,  -max_y),
            NE:      ( hx,  -max_y),
            SW:      (-hx,   max_y),
            SE:      ( hx,   max_y),
        }

    # ── PUBLIC API (matches Arduino library) ──────────────────────────────────
    def set_mood(self, mood: str):
        """Set mood: DEFAULT, HAPPY, TIRED, ANGRY"""
        self._mood = mood
        self._apply_mood()

    def set_position(self, direction: str):
        """Set eye position: N, NE, E, SE, S, SW, W, NW, DEFAULT"""
        pos = self._positions.get(direction, (0, 0))
        self._toff_x, self._toff_y = pos

    def open(self, left=True, right=True):
        """Open eyes (or individual eye)."""
        if left:  self._tl_top = self._moods[self._mood]['top']; self._tl_bot = self._moods[self._mood]['bot']
        if right: self._tr_top = self._moods[self._mood]['top']; self._tr_bot = self._moods[self._mood]['bot']

    def close(self, left=True, right=True):
        """Close eyes (or individual eye)."""
        if left:  self._tl_top = 1.0
        if right: self._tr_top = 1.0

    def blink(self, left=True, right=True):
        """Trigger one blink animation."""
        if self._blink_state != "open":
            return
        self._blink_state = "closing"
        self._blink_lid   = 0.0
        self._blink_left  = left
        self._blink_right = right

    def anim_laugh(self):
        """Trigger laugh animation (eyes shake up/down)."""
        if self._laugh_active or self._conf_active:
            return
        self._laugh_active = True
        self._laugh_y      = 0.0
        self._laugh_dir    = 1
        self._laugh_count  = 0

    def anim_confused(self):
        """Trigger confused animation (eyes shake left/right)."""
        if self._conf_active or self._laugh_active:
            return
        self._conf_active = True
        self._conf_x      = 0.0
        self._conf_dir    = 1
        self._conf_count  = 0

    def set_autoblinker(self, active: bool, interval: float = 3.0, variation: float = 2.0):
        """Enable/disable auto-blink. interval & variation in seconds."""
        self._autoblink          = active
        self._autoblink_interval = interval
        self._autoblink_variation= variation
        self._autoblink_timer    = time.time()
        self._autoblink_next     = interval + random.random() * variation

    def set_idle_mode(self, active: bool, interval: float = 3.5, variation: float = 2.0):
        """Enable/disable idle mode (random eye repositioning)."""
        self._idle          = active
        self._idle_interval = interval
        self._idle_variation= variation
        self._idle_timer    = time.time()
        self._idle_next     = interval + random.random() * variation
        if not active:
            self._toff_x = 0.0
            self._toff_y = 0.0

    def set_hflicker(self, active: bool, amplitude: int = 2):
        """Horizontal flicker (not used in update loop here — call manually if needed)."""
        self._hflicker     = active
        self._hflicker_amp = amplitude

    def set_vflicker(self, active: bool, amplitude: int = 2):
        self._vflicker     = active
        self._vflicker_amp = amplitude

    # ── FACE-DRIVEN REACTIVE API ────────────────────────────────────────────
    def react_to_face(self, result=None, face_box=None, frame_size=None,
                       no_face_timeout: float = 4.0, mirror: bool = True):
        """
        Drive mood + look-direction straight from the vision pipeline.
        Call this once per frame from BehaviourManager, after running
        FaceDetector.detect() and (optionally) FaceRecogniser.identify():

            faces = detector.detect(frame)
            if faces:
                face = max(faces, key=lambda f: f.w * f.h)   # closest/biggest
                result = (recogniser.identify(face)
                          if face.is_large_enough else None)
                eyes.react_to_face(
                    result=result,
                    face_box=face,
                    frame_size=(frame.shape[1], frame.shape[0]),
                )
            else:
                eyes.react_to_face()   # nothing detected this frame

        Behaviour
        ---------
        - No face for `no_face_timeout` seconds  → mood TIRED, idle mode
          kicks in (eyes wander) until a face reappears.
        - Face present, no result yet (too small / not identified)
          → mood DEFAULT, eyes track the face position.
        - Known person (result.is_known)         → mood HAPPY, eyes track
          the face, one blink fired on first recognition of that name.
        - Unknown person                          → mood DEFAULT, one
          anim_confused() fired the moment the unknown face appears
          (not repeated every frame while they stay unknown).

        Parameters
        ----------
        result      : RecognitionResult | None
                      Output of FaceRecogniser.identify(). Pass None when
                      no face was detected, or the face was too small/far
                      to identify yet (face_box.is_large_enough is False).
        face_box    : FaceBox | None
                      Output of FaceDetector.detect(); used only for eye
                      look-direction. Pass None when there's no face.
        frame_size  : (width, height) | None
                      Camera frame dimensions in pixels. Required whenever
                      face_box is given, so the position can be normalised.
        no_face_timeout : float
                      Seconds with no face before the eyes go TIRED and
                      start idling/looking around on their own.
        mirror      : bool
                      Flip horizontal look-direction. Most webcam frames
                      are not mirrored, so a face on the left of the frame
                      sits to the robot's own right — `mirror=True` (the
                      default) corrects for that. Flip it if your eyes end
                      up looking the wrong way on your rig.
        """
        now = time.time()
        face_present = face_box is not None

        # ── 1. No face this frame ───────────────────────────────────────
        if not face_present:
            if self._face_lost_at is None:
                self._face_lost_at = now
            if now - self._face_lost_at >= no_face_timeout:
                if self._mood != TIRED:
                    self.set_mood(TIRED)
                if not self._idle:
                    self.set_idle_mode(True, 3.5, 2.0)
            self._known_name_seen = None
            self._unknown_seen    = False
            return

        # Face is present → cancel "lost" state, stop autonomous wandering
        self._face_lost_at = None
        if self._idle:
            self.set_idle_mode(False)

        # ── 2. Look-direction tracking ───────────────────────────────────
        if frame_size:
            fw, fh = frame_size
            fcx = face_box.x + face_box.w / 2
            fcy = face_box.y + face_box.h / 2
            self._look_at(fcx, fcy, fw, fh, mirror=mirror)

        # ── 3. Mood from recognition result ──────────────────────────────
        if result is None:
            # Face seen but not yet identified (too small / pending)
            if self._mood != DEFAULT:
                self.set_mood(DEFAULT)
            self._known_name_seen = None
            self._unknown_seen    = False
            return

        if result.is_known:
            if self._mood != HAPPY:
                self.set_mood(HAPPY)
            if result.name != self._known_name_seen:
                self.blink()                      # little "oh, it's you!" greet
                self._known_name_seen = result.name
            self._unknown_seen = False
        else:
            if self._mood != DEFAULT:
                self.set_mood(DEFAULT)
            if not self._unknown_seen:
                self.anim_confused()
                self._unknown_seen = True
            self._known_name_seen = None

    def _look_at(self, face_cx: float, face_cy: float,
                 frame_w: int, frame_h: int, mirror: bool = True):
        """
        Point the eyes toward (face_cx, face_cy) within a frame_w x frame_h
        camera frame. Internal helper for react_to_face(); smoothly lerped
        by the normal _tick() update like any other target offset.
        """
        if frame_w <= 0 or frame_h <= 0:
            return
        nx = (face_cx - frame_w / 2) / (frame_w / 2)
        ny = (face_cy - frame_h / 2) / (frame_h / 2)
        nx = max(-1.0, min(1.0, nx))
        ny = max(-1.0, min(1.0, ny))
        if mirror:
            nx = -nx
        max_x = max(0, self._positions.get(E, (0, 0))[0])
        max_y = max(0, self._positions.get(S, (0, 0))[1])
        self._toff_x = nx * max_x
        self._toff_y = ny * max_y

    # ── UPDATE (call every frame in your loop) ────────────────────────────────
    def update(self):
        """
        Advance animations, lerp state, draw eyes.
        Call this once per frame inside your main loop.
        Returns the clock dt (ms) so you can use it if needed.
        """
        dt = self._clock.tick(self._fps)
        self._tick()
        return dt

    def draw_eyes(self):
        """Same as update() but without framerate limiting."""
        self._tick()

    # ── INTERNAL TICK ─────────────────────────────────────────────────────────
    def _tick(self):
        now = time.time()

        # Auto-blink
        if self._autoblink and self._blink_state == "open":
            if now - self._autoblink_timer >= self._autoblink_next:
                self.blink()
                self._autoblink_timer = now
                self._autoblink_next  = (self._autoblink_interval
                                         + random.random() * self._autoblink_variation)

        # Idle mode
        if self._idle and not self._laugh_active and not self._conf_active:
            if now - self._idle_timer >= self._idle_next:
                dirs = [DEFAULT, N, NE, E, SE, S, SW, W, NW]
                self.set_position(random.choice(dirs))
                self._idle_timer = now
                self._idle_next  = (self._idle_interval
                                    + random.random() * self._idle_variation)

        # Blink state machine
        self._update_blink()

        # Laugh jitter
        jx, jy = 0.0, 0.0
        if self._laugh_active:
            self._laugh_y += self._laugh_dir * 5
            if abs(self._laugh_y) >= 14:
                self._laugh_dir *= -1
                self._laugh_count += 1
            if self._laugh_count >= 8:
                self._laugh_active = False
                self._laugh_y = 0.0
            jy = self._laugh_y

        # Confused jitter
        if self._conf_active:
            self._conf_x += self._conf_dir * 6
            if abs(self._conf_x) >= 18:
                self._conf_dir *= -1
                self._conf_count += 1
            if self._conf_count >= 8:
                self._conf_active = False
                self._conf_x = 0.0
            jx = self._conf_x

        # Lerp all animated values
        self._l_top     = self._lerp(self._l_top,     self._tl_top,  self.LERP_LID)
        self._l_bot     = self._lerp(self._l_bot,     self._tl_bot,  self.LERP_LID)
        self._r_top     = self._lerp(self._r_top,     self._tr_top,  self.LERP_LID)
        self._r_bot     = self._lerp(self._r_bot,     self._tr_bot,  self.LERP_LID)
        self._angry_cur = self._lerp(self._angry_cur, self._angry_tgt, self.LERP_LID)
        self._off_x     = self._lerp(self._off_x,     self._toff_x,  self.LERP_POS)
        self._off_y     = self._lerp(self._off_y,     self._toff_y,  self.LERP_POS)

        # Draw
        self._draw(jx, jy)

    def _update_blink(self):
        if self._blink_state == "closing":
            self._blink_lid += 0.15
            lid = min(self._blink_lid, 1.0)
            if getattr(self, '_blink_left',  True): self._tl_top = lid
            if getattr(self, '_blink_right', True): self._tr_top = lid
            if self._blink_lid >= 1.0:
                self._blink_state = "opening"

        elif self._blink_state == "opening":
            self._blink_lid -= 0.12
            lid = max(self._blink_lid, 0.0)
            if getattr(self, '_blink_left',  True): self._tl_top = lid
            if getattr(self, '_blink_right', True): self._tr_top = lid
            if self._blink_lid <= 0.0:
                self._blink_lid   = 0.0
                self._blink_state = "open"
                self._apply_mood()   # restore mood lids

    def _apply_mood(self):
        m = self._moods.get(self._mood, self._moods[DEFAULT])
        if self._blink_state == "open":
            self._tl_top = m['top']
            self._tr_top = m['top']
        self._tl_bot    = m['bot']
        self._tr_bot    = m['bot']
        self._angry_tgt = 1.0 if m['angry'] else 0.0

    # ── DRAW ──────────────────────────────────────────────────────────────────
    def _draw(self, jx: float, jy: float):
        surf = self._surf
        surf.fill(BLACK)

        cx = self._w  // 2
        cy = self._h  // 2

        gap  = self.eye_l_width + self.space_between
        l_cx = cx - gap // 2 + int(self._off_x) + int(jx)
        r_cx = cx + gap // 2 + int(self._off_x) + int(jx)
        e_cy = cy + int(self._off_y) + int(jy)

        m = self._moods.get(self._mood, self._moods[DEFAULT])

        self._draw_eye(surf, l_cx, e_cy,
                       self.eye_l_width, self.eye_l_height, self.eye_l_radius,
                       self._l_top, self._l_bot,
                       m['angry'], 'L')

        self._draw_eye(surf, r_cx, e_cy,
                       self.eye_r_width, self.eye_r_height, self.eye_r_radius,
                       self._r_top, self._r_bot,
                       m['angry'], 'R')

    def _draw_eye(self, surf, cx, cy, w, h, r,
                  top_lid, bot_lid, angry, side):
        x = cx - w // 2
        y = cy - h // 2

        # ── 1. Draw base eye (cyan rounded rect) onto a temp surface + clip ──
        eye_surf = pygame.Surface((w, h), pygame.SRCALPHA)
        eye_surf.fill((0, 0, 0, 0))

        # Draw filled rounded rect (cyan)
        self._fill_rounded_rect(eye_surf, CYAN, 0, 0, w, h, r)

        # ── 2. Top eyelid overlay (black from top) ──
        if top_lid > 0.005:
            lid_h = int(h * top_lid)
            pygame.draw.rect(eye_surf, BLACK, (0, 0, w, lid_h))

        # ── 3. Bottom eyelid overlay (happy smile arc from bottom) ──
        if bot_lid > 0.005:
            cut_h = int(h * bot_lid)
            # Draw black polygon with curved top edge (arc-smile cut)
            pts = []
            steps = 30
            for i in range(steps + 1):
                t = i / steps
                px = int(t * w)
                # Sine curve: deepest at center, shallowest at edges
                arc_offset = int(cut_h * 1.6 * math.sin(t * math.pi))
                py = h - cut_h + arc_offset
                pts.append((px, py))
            # Close polygon at bottom corners
            pts.append((w + 1, h + 1))
            pts.append((-1,    h + 1))
            if len(pts) >= 3:
                pygame.draw.polygon(eye_surf, BLACK, pts)

        # ── 4. Angry overlay: black triangle on inner-top corner ──
        if angry and self._angry_cur > 0.01:
            a    = self._angry_cur
            tri_h = int(h * 0.52 * a)
            tri_w = int(w * 0.65 * a)
            if side == 'L':
                # inner corner = right side of left eye
                pts = [(w, 0), (w - tri_w, 0), (w, tri_h)]
            else:
                # inner corner = left side of right eye
                pts = [(0, 0), (tri_w, 0), (0, tri_h)]
            pygame.draw.polygon(eye_surf, BLACK, pts)

        # ── 5. Blit eye surface onto main surface ──
        surf.blit(eye_surf, (x, y))

    @staticmethod
    def _fill_rounded_rect(surf, color, x, y, w, h, r):
        """Draw a filled rounded rectangle onto surf."""
        r = min(r, w // 2, h // 2)
        pygame.draw.rect(surf,    color, (x + r, y,     w - 2*r, h))
        pygame.draw.rect(surf,    color, (x,     y + r, w,       h - 2*r))
        pygame.draw.circle(surf,  color, (x + r,     y + r    ), r)
        pygame.draw.circle(surf,  color, (x + w - r, y + r    ), r)
        pygame.draw.circle(surf,  color, (x + r,     y + h - r), r)
        pygame.draw.circle(surf,  color, (x + w - r, y + h - r), r)

    @staticmethod
    def _lerp(a, b, t):
        return a + (b - a) * t


# ─── DEMO / TEST RUNNER ───────────────────────────────────────────────────────
def run_demo():
    pygame.init()
    pygame.display.set_caption("RoboEyes — FluxGarage port")

    SCREEN_W, SCREEN_H = 640, 240
    screen = pygame.display.set_mode((SCREEN_W, SCREEN_H + 140))
    eye_surf = pygame.Surface((SCREEN_W, SCREEN_H))

    eyes = RoboEyes(eye_surf)
    eyes.begin(SCREEN_W, SCREEN_H, 60)
    eyes.set_autoblinker(ON, 3, 2)
    eyes.set_idle_mode(ON, 3, 1)

    # ── Simple UI ─────────────────────────────────────────────────────────────
    font   = pygame.font.SysFont("monospace", 13)
    font_s = pygame.font.SysFont("monospace", 11)

    current_mood = DEFAULT
    status_msg   = ""

    BUTTONS = [
        # (label, rect,          action_key)
        ("DEFAULT",   pygame.Rect(10,  260, 90,  30), "mood_default"),
        ("HAPPY",     pygame.Rect(108, 260, 80,  30), "mood_happy"),
        ("TIRED",     pygame.Rect(196, 260, 75,  30), "mood_tired"),
        ("ANGRY",     pygame.Rect(279, 260, 75,  30), "mood_angry"),

        ("Blink",     pygame.Rect(10,  300, 70,  28), "blink"),
        ("Laugh",     pygame.Rect(88,  300, 70,  28), "laugh"),
        ("Confused",  pygame.Rect(166, 300, 85,  28), "confused"),

        ("Auto-blink ON",  pygame.Rect(10,  338, 120, 28), "auto_on"),
        ("Auto-blink OFF", pygame.Rect(138, 338, 120, 28), "auto_off"),
        ("Idle ON",        pygame.Rect(266, 338, 80,  28), "idle_on"),
        ("Idle OFF",       pygame.Rect(354, 338, 80,  28), "idle_off"),

        ("N",   pygame.Rect(490, 258, 40, 28), "pos_N"),
        ("NE",  pygame.Rect(538, 258, 40, 28), "pos_NE"),
        ("E",   pygame.Rect(586, 258, 42, 28), "pos_E"),
        ("NW",  pygame.Rect(490, 293, 40, 28), "pos_NW"),
        ("·",   pygame.Rect(538, 293, 40, 28), "pos_DEFAULT"),
        ("W",   pygame.Rect(586, 293, 42, 28), "pos_W"),
        ("SW",  pygame.Rect(490, 328, 40, 28), "pos_SW"),
        ("S",   pygame.Rect(538, 328, 40, 28), "pos_S"),
        ("SE",  pygame.Rect(586, 328, 42, 28), "pos_SE"),
    ]

    MOOD_COLORS = {
        "mood_default": (20,  20,  20),
        "mood_happy":   (20,  20,  20),
        "mood_tired":   (20,  20,  20),
        "mood_angry":   (20,  20,  20),
    }
    active_mood_key = "mood_default"

    running = True
    while running:
        screen.fill(DARK)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_b: eyes.blink()
                elif event.key == pygame.K_l: eyes.anim_laugh()
                elif event.key == pygame.K_c: eyes.anim_confused()
                elif event.key == pygame.K_1: eyes.set_mood(DEFAULT);  active_mood_key="mood_default"; status_msg="Mood: DEFAULT"
                elif event.key == pygame.K_2: eyes.set_mood(HAPPY);   active_mood_key="mood_happy";   status_msg="Mood: HAPPY"
                elif event.key == pygame.K_3: eyes.set_mood(TIRED);   active_mood_key="mood_tired";   status_msg="Mood: TIRED"
                elif event.key == pygame.K_4: eyes.set_mood(ANGRY);   active_mood_key="mood_angry";   status_msg="Mood: ANGRY"

            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mp = event.pos
                for label, rect, key in BUTTONS:
                    if rect.collidepoint(mp):
                        if key == "mood_default": eyes.set_mood(DEFAULT); active_mood_key=key; status_msg="Mood: DEFAULT"
                        elif key == "mood_happy": eyes.set_mood(HAPPY);  active_mood_key=key; status_msg="Mood: HAPPY"
                        elif key == "mood_tired": eyes.set_mood(TIRED);  active_mood_key=key; status_msg="Mood: TIRED"
                        elif key == "mood_angry": eyes.set_mood(ANGRY);  active_mood_key=key; status_msg="Mood: ANGRY"
                        elif key == "blink":    eyes.blink();        status_msg="Blink!"
                        elif key == "laugh":    eyes.anim_laugh();   status_msg="Laughing!"
                        elif key == "confused": eyes.anim_confused();status_msg="Confused!"
                        elif key == "auto_on":  eyes.set_autoblinker(ON,  3, 2); status_msg="Auto-blink ON"
                        elif key == "auto_off": eyes.set_autoblinker(OFF);       status_msg="Auto-blink OFF"
                        elif key == "idle_on":  eyes.set_idle_mode(ON,  3, 1);   status_msg="Idle ON"
                        elif key == "idle_off": eyes.set_idle_mode(OFF);         status_msg="Idle OFF"
                        elif key.startswith("pos_"):
                            d = key[4:]
                            eyes.set_position(d)
                            status_msg = f"Position: {d}"

        # ── Draw eyes ──
        eyes.update()
        screen.blit(eye_surf, (0, 0))

        # ── Divider ──
        pygame.draw.line(screen, (40, 40, 40), (0, SCREEN_H + 2), (SCREEN_W, SCREEN_H + 2))

        # ── Buttons ──
        for label, rect, key in BUTTONS:
            is_mood_active = key == active_mood_key
            bg = (0, 40, 55) if is_mood_active else (18, 18, 18)
            bc = (0, 200, 220) if is_mood_active else (50, 50, 50)
            pygame.draw.rect(screen, bg, rect, border_radius=5)
            pygame.draw.rect(screen, bc, rect, 1, border_radius=5)
            tc = (0, 229, 255) if is_mood_active else (160, 160, 160)
            txt = font_s.render(label, True, tc)
            screen.blit(txt, txt.get_rect(center=rect.center))

        # ── Section labels ──
        for txt, pos in [("MOOD", (10, 247)), ("ANIMATIONS", (10, 288)),
                          ("MACROS", (10, 326)), ("POSITION", (480, 247))]:
            t = font_s.render(txt, True, (60, 60, 60))
            screen.blit(t, pos)

        # ── Status ──
        if status_msg:
            s = font_s.render(status_msg, True, (0, 180, 200))
            screen.blit(s, (10, 375))

        # ── Keyboard hint ──
        hint = font_s.render("Keys: 1-4=mood  B=blink  L=laugh  C=confused  ESC=quit", True, (45, 45, 45))
        screen.blit(hint, (10, 358))

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    run_demo()
