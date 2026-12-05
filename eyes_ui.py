"""Cyan neon robot eyes — dynamic emotion morphing.

Install:
    python -m pip install pygame

Run:
    python eyes_ui.py

Controls:
    1-7 or click the emotion buttons to change expression.
    ESC closes the window.

The seven expressions follow the "Neon Robo Eyes Emotion Guide":
NEUTRAL, HAPPY, SAD, ANGRY, SURPRISED, SLEEPY, CURIOUS.

How the shapes work
-------------------
Every eye is one rounded polygon with five corner points (top-outer,
top-inner, bottom-inner, bottom-centre, bottom-outer). Each expression is
just a set of numbers describing that polygon:

  * width / height / gap between the eyes
  * slant         tilts the top edge (SAD: inner side high, ANGRY: outer high)
  * corner roundness per corner (0 = sharp, 1 = fully round)
  * bite          scoops a round arc out of the bottom edge (HAPPY)

Capsules (SURPRISED, SLEEPY), circles (CURIOUS) and rounded squares
(NEUTRAL) are all the same polygon with different numbers.

How the morphing works
----------------------
Instead of jumping to the new numbers, each number is driven by its own
damped spring toward the new target:

  * Nothing ever snaps. The shape you see is always a blend between the
    expression you left and the one you are heading to.
  * Parameters move at slightly different speeds, so the change feels
    organic (the slant lags the eye size, the bite forms a little later).
  * You can press another button mid-transition. The eyes start from the
    exact shape and velocity they currently have, so the motion stays smooth.
  * A tiny overshoot at the end makes the settle feel alive, not robotic.

Tune the feel with TRANSITION_SPEED (lower = slower, more dreamy) and the
SPRING table (omega = speed, zeta = bounciness; 1.0 = no overshoot).
"""
import math
import sys
import pygame

pygame.init()
pygame.display.set_caption("Cyan Robot Eyes | Emotion Controller")

BASE_W, BASE_H = 1280, 720
screen = pygame.display.set_mode((BASE_W, BASE_H), pygame.RESIZABLE)
clock = pygame.time.Clock()

BG = (4, 10, 19)
PANEL = (7, 23, 35)
CYAN = (0, 235, 255)
CYAN_BRIGHT = (115, 250, 255)
CYAN_DIM = (0, 105, 130)
WHITE = (225, 255, 255)
MUTED = (105, 157, 174)
EYE_FILL = (0, 250, 254)          # solid neon cyan, as in the emotion guide

EXPRESSIONS = [
    ("1", "NEUTRAL"), ("2", "HAPPY"), ("3", "SAD"),
    ("4", "ANGRY"), ("5", "SURPRISED"), ("6", "SLEEPY"),
    ("7", "CURIOUS"),
]

# Eye sizes below are measured in "guide pixels" (the emotion-guide image).
# EYE_UNIT converts them to screen pixels at the 1280x720 base window.
EYE_UNIT = 1.8


# ── Expression definitions ───────────────────────────────────────────────────
# w / h       eye width / height (guide px)
# gap         empty space between the two eyes (guide px)
# slant       tilts the top edge, as a fraction of the eye height.
#             +  = inner side high, outer side low   (SAD:   /  \ )
#             -  = outer side high, inner side low   (ANGRY: \  / )
# r_to r_ti   roundness of the top-outer / top-inner corner       (0..1)
# r_bo r_bi   roundness of the bottom-outer / bottom-inner corner (0..1)
#             1 = as round as the eye allows (semicircle / capsule end)
# bite        round scoop cut into the bottom edge, as a fraction of the
#             eye width (HAPPY)
# yoff        vertical offset of both eyes (fraction of window height)
# r_w r_h     width / height multiplier of the RIGHT eye only
# r_round     extra corner roundness added to the RIGHT eye only
#             (CURIOUS: left eye is a rounded square, right eye a circle)
def P(w, h, gap, slant=0.0, r_to=0.42, r_ti=0.42, r_bo=0.42, r_bi=0.42,
      bite=0.0, yoff=0.0, r_w=1.0, r_h=1.0, r_round=0.0):
    return dict(w=w, h=h, gap=gap, slant=slant, r_to=r_to, r_ti=r_ti,
                r_bo=r_bo, r_bi=r_bi, bite=bite, yoff=yoff,
                r_w=r_w, r_h=r_h, r_round=r_round)


POSES = {
    # two soft rounded squares
    "NEUTRAL":   P(130, 120, 33),
    # arched "tombstone" top, round scoop cut out of the bottom
    "HAPPY":     P(101, 120, 84, r_to=1.0, r_ti=1.0, r_bo=0.0, r_bi=0.0, bite=0.25),
    # slanted top rising toward the nose, fully round bottom
    "SAD":       P(97, 148, 87, slant=0.44, r_to=0.20, r_ti=0.25, r_bo=1.0, r_bi=1.0, yoff=0.01),
    # slanted top falling toward the nose, fully round bottom
    "ANGRY":     P(98, 148, 86, slant=-0.44, r_to=0.25, r_ti=0.20, r_bo=1.0, r_bi=1.0),
    # tall capsules
    "SURPRISED": P(94, 163, 88, r_to=1.0, r_ti=1.0, r_bo=1.0, r_bi=1.0),
    # flat wide capsules, sitting a little low
    "SLEEPY":    P(146, 75, 37, r_to=1.0, r_ti=1.0, r_bo=1.0, r_bi=1.0, yoff=0.03),
    # left: rounded square, right: slightly larger circle
    "CURIOUS":   P(120, 114, 53, r_w=1.008, r_h=1.053, r_round=0.57),
}

# ── Spring settings per parameter: (omega, zeta) ─────────────────────────────
# omega  speed in rad/s   (settle time ~ 3 / (zeta * omega) seconds)
# zeta   damping          (<1 = slight overshoot, 1 = none)
# Different speeds per parameter are what make the morph feel staggered and
# natural instead of every value arriving at the same instant.
SPRING = {
    "w":       (7.5, 0.78),
    "h":       (7.5, 0.78),
    "gap":     (7.0, 0.85),
    "slant":   (6.0, 0.70),   # slant lags a bit and overshoots slightly
    "r_to":    (6.5, 0.90),
    "r_ti":    (6.5, 0.90),
    "r_bo":    (6.5, 0.90),
    "r_bi":    (6.5, 0.90),
    "bite":    (5.5, 0.95),   # scoop forms gradually, no overshoot
    "yoff":    (6.5, 0.85),
    "r_w":     (7.0, 0.78),
    "r_h":     (7.0, 0.78),
    "r_round": (6.5, 0.90),
}
TRANSITION_SPEED = 1.0      # global multiplier: 0.5 = twice as slow, 2.0 = twice as fast

current = "NEUTRAL"
target_pose = POSES[current]
pose = dict(POSES[current])                  # what is drawn right now
vel = {k: 0.0 for k in pose}                 # spring velocity per parameter

font = pygame.font.SysFont("consolas", 20, bold=True)
small_font = pygame.font.SysFont("consolas", 14)
title_font = pygame.font.SysFont("consolas", 27, bold=True)
buttons = []


def clamp(value, low, high):
    return max(low, min(high, value))


def step_pose(dt):
    """Advance every pose parameter one frame with a damped spring.

    Uses small fixed sub-steps so the motion stays stable and identical even
    if a frame takes longer than usual.
    """
    steps = max(1, int(math.ceil(dt / (1.0 / 240.0))))
    h = dt / steps
    for name, (omega, zeta) in SPRING.items():
        w = omega * TRANSITION_SPEED
        x, v, target = pose[name], vel[name], target_pose[name]
        for _ in range(steps):
            accel = w * w * (target - x) - 2.0 * zeta * w * v
            v += accel * h
            x += v * h
        pose[name], vel[name] = x, v


# ── Eye geometry ─────────────────────────────────────────────────────────────
def rounded_polygon(verts, requests, samples=14):
    """Round the corners of a polygon with exact circular arcs.

    verts     corner points in order
    requests  one entry per corner:
                a number         -> corner radius in pixels
                ("t", fraction)  -> tangent length as a fraction of the
                                    shorter neighbouring edge (used for the
                                    bottom scoop, which wants to be as large
                                    as the edge allows)
    Always returns len(verts) * samples points, even when a corner is sharp
    (its points just coincide), so two shapes can be morphed point by point.
    """
    n = len(verts)
    info = []
    for i in range(n):
        p, a, b = verts[i], verts[i - 1], verts[(i + 1) % n]
        d1 = (a[0] - p[0], a[1] - p[1])
        d2 = (b[0] - p[0], b[1] - p[1])
        l1, l2 = math.hypot(*d1), math.hypot(*d2)
        if l1 < 1e-6 or l2 < 1e-6:
            info.append(None)
            continue
        u1 = (d1[0] / l1, d1[1] / l1)
        u2 = (d2[0] / l2, d2[1] / l2)
        cos_a = clamp(u1[0] * u2[0] + u1[1] * u2[1], -1.0, 1.0)
        half = math.acos(cos_a) / 2.0                 # half the corner angle
        req = requests[i]
        if isinstance(req, tuple):
            t = req[1] * min(l1, l2)
        else:
            t = req / max(math.tan(half), 1e-9)       # tangent length of the arc
        info.append([p, u1, u2, t, math.sin(half)])

    # Make sure neighbouring arcs never need more room than their shared edge.
    edge_fit = []
    for i in range(n):
        j = (i + 1) % n
        if info[i] is None or info[j] is None:
            edge_fit.append(1.0)
            continue
        length = math.hypot(verts[j][0] - verts[i][0], verts[j][1] - verts[i][1])
        need = info[i][3] + info[j][3]
        edge_fit.append(1.0 if need <= length or need <= 1e-9 else length / need)

    points = []
    for i in range(n):
        if info[i] is None:
            points.extend([verts[i]] * samples)
            continue
        p, u1, u2, t, weight = info[i]
        t *= min(edge_fit[i - 1], edge_fit[i])
        t1 = (p[0] + u1[0] * t, p[1] + u1[1] * t)
        t2 = (p[0] + u2[0] * t, p[1] + u2[1] * t)
        for k in range(samples):
            s = k / (samples - 1)
            b0, b1, b2 = (1 - s) ** 2, 2 * s * (1 - s) * weight, s * s
            total = b0 + b1 + b2
            points.append(((b0 * t1[0] + b1 * p[0] + b2 * t2[0]) / total,
                           (b0 * t1[1] + b1 * p[1] + b2 * t2[1]) / total))
    return points


# Bite sizes (fraction of eye width) at which the scoop already spans the
# whole bottom edge; below this it fades in so corners never pop.
BITE_FULL = 0.08


def make_eye_points(cx, cy, w, h, slant, r_to, r_ti, r_bo, r_bi, bite, mirror=False):
    """Screen-space outline of one eye (left eye orientation, or mirrored)."""
    hw, hh = w / 2.0, h / 2.0
    drop_out = max(0.0, slant) * h        # how far the outer top corner is lowered
    drop_in = max(0.0, -slant) * h        # how far the inner top corner is lowered

    # Bottom scoop: a circular arc running corner to corner with depth `sag`.
    # `rise` is where the two tangent lines of that arc meet (the middle vertex).
    sag = clamp(bite * w, 0.0, min(0.45 * h, 0.8 * hw))
    rise = 0.0
    if sag > 1e-4:
        rise = min(2.0 * sag * hw * hw / (hw * hw - sag * sag), 0.95 * h)
    fade = clamp(sag / (BITE_FULL * w), 0.0, 1.0) if w > 1e-6 else 0.0

    verts = [
        (-hw, -hh + drop_out),    # top-outer
        (hw, -hh + drop_in),      # top-inner
        (hw, hh),                 # bottom-inner
        (0.0, hh - rise),         # bottom-centre (scoop apex)
        (-hw, hh),                # bottom-outer
    ]
    m = max(0.0, min(w, h)) / 2.0
    requests = [
        clamp(r_to, 0.0, 1.0) * m,
        clamp(r_ti, 0.0, 1.0) * m,
        clamp(r_bi, 0.0, 1.0) * m,
        ("t", fade),
        clamp(r_bo, 0.0, 1.0) * m,
    ]
    pts = rounded_polygon(verts, requests)
    sign = -1.0 if mirror else 1.0
    return [(int(cx + sign * x), int(cy + y)) for x, y in pts]


GLOW_LAYERS = ((28, 10), (19, 18), (11, 30), (5, 42))


def draw_neon_eye(surface, cx, cy, w, h, shape, mirror=False):
    """Draw one glowing eye. `shape` = (slant, r_to, r_ti, r_bo, r_bi, bite)."""
    points = make_eye_points(cx, cy, w, h, *shape, mirror=mirror)

    # Soft cyan halo. Each layer is drawn on a small surface covering only the
    # eye's bounding box (instead of a full-screen surface) so it is cheap.
    for pad, alpha in GLOW_LAYERS:
        expanded = make_eye_points(cx, cy, w + pad * 2, h + pad * 2, *shape,
                                   mirror=mirror)
        xs = [p[0] for p in expanded]
        ys = [p[1] for p in expanded]
        x0, y0 = min(xs) - 1, min(ys) - 1
        glow = pygame.Surface((max(xs) - x0 + 2, max(ys) - y0 + 2), pygame.SRCALPHA)
        pygame.draw.polygon(glow, (*CYAN, alpha),
                            [(x - x0, y - y0) for x, y in expanded])
        surface.blit(glow, (x0, y0))

    # Solid neon-cyan body.
    pygame.draw.polygon(surface, EYE_FILL, points)


def draw_button(surface, rect, number, label, active):
    edge = CYAN if active else CYAN_DIM
    fill = (7, 48, 61) if active else (7, 27, 40)
    pygame.draw.rect(surface, fill, rect, border_radius=11)
    pygame.draw.rect(surface, edge, rect, width=2 if active else 1, border_radius=11)
    surface.blit(font.render(number, True, WHITE if active else CYAN_BRIGHT),
                 (rect.x + 13, rect.y + 8))
    surface.blit(small_font.render(label, True, WHITE if active else MUTED),
                 (rect.x + 43, rect.y + 12))


def set_expression(name):
    """Change the target expression. The eyes morph there; nothing snaps."""
    global current, target_pose
    current = name
    target_pose = POSES[name]


def layout_buttons(width, height):
    global buttons
    buttons = []
    panel_width = min(900, width - 48)
    gap, cols, button_height = 12, 3, 44
    button_width = (panel_width - gap * (cols - 1)) // cols
    start_y = height - 166
    count = len(EXPRESSIONS)
    for i, (number, label) in enumerate(EXPRESSIONS):
        row, col = divmod(i, cols)
        # Centre a short last row instead of leaving it stuck on the left.
        in_row = min(cols, count - row * cols)
        row_width = in_row * button_width + (in_row - 1) * gap
        start_x = (width - row_width) // 2
        rect = pygame.Rect(start_x + col * (button_width + gap),
                           start_y + row * (button_height + 10),
                           button_width, button_height)
        buttons.append((rect, number, label))


def draw_scene(blink_amount):
    width, height = screen.get_size()
    scale = min(width / BASE_W, height / BASE_H)
    layout_buttons(width, height)

    screen.fill(BG)
    for y in range(0, height, 5):
        pygame.draw.line(screen, (6, 16, 26), (0, y), (width, y), 1)

    title = title_font.render("ROBOT EYES  /  EMOTION LAB", True, CYAN_BRIGHT)
    screen.blit(title, (40, 28))
    subtitle = small_font.render(
        "NEON CYAN EYES  |  CLICK A BUTTON OR PRESS 1-7  |  ESC TO EXIT",
        True, MUTED)
    screen.blit(subtitle, (42, 65))

    unit = EYE_UNIT * scale
    # A blink compresses the eyes themselves; no eyelid is drawn.
    blink_factor = max(0.035, 1.0 - blink_amount * 0.965)

    w_left = max(4.0, pose["w"] * unit)
    h_left = max(4.0, pose["h"] * unit) * blink_factor
    w_right = w_left * max(0.05, pose["r_w"])
    h_right = h_left * max(0.05, pose["r_h"])
    gap = max(0.0, pose["gap"] * unit)

    center_y = height * (0.405 + pose["yoff"])
    left_x = width / 2 - gap / 2 - w_left / 2
    right_x = width / 2 + gap / 2 + w_right / 2

    # The right eye is the mirror image of the left one. r_round lets it be
    # rounder (CURIOUS turns it into a circle) without a special case.
    shape_left = (pose["slant"], pose["r_to"], pose["r_ti"],
                  pose["r_bo"], pose["r_bi"], pose["bite"])
    extra = pose["r_round"]
    shape_right = (pose["slant"], pose["r_to"] + extra, pose["r_ti"] + extra,
                   pose["r_bo"] + extra, pose["r_bi"] + extra, pose["bite"])

    draw_neon_eye(screen, left_x, center_y, w_left, h_left, shape_left, mirror=False)
    draw_neon_eye(screen, right_x, center_y, w_right, h_right, shape_right, mirror=True)

    state = small_font.render("CURRENT EXPRESSION: " + current, True, CYAN_BRIGHT)
    screen.blit(state, state.get_rect(center=(width // 2, int(height * 0.66))))

    panel = pygame.Rect(max(20, (width - 940) // 2), height - 190,
                        min(940, width - 40), 174)
    pygame.draw.rect(screen, PANEL, panel, border_radius=18)
    pygame.draw.rect(screen, (0, 75, 96), panel, width=1, border_radius=18)
    for rect, number, label in buttons:
        draw_button(screen, rect, number, label, current == label)


def main():
    blink_timer = 2.5
    blink_amount = 0.0
    blink_direction = 0

    running = True
    while running:
        dt = min(clock.tick(60) / 1000.0, 0.05)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif pygame.K_1 <= event.key < pygame.K_1 + len(EXPRESSIONS):
                    set_expression(EXPRESSIONS[event.key - pygame.K_1][1])
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                for rect, number, label in buttons:
                    if rect.collidepoint(event.pos):
                        set_expression(label)

        # Spring-driven morph toward the target expression.
        step_pose(dt)

        # Automatic blink: the eyes briefly compress vertically.
        blink_timer -= dt
        if blink_timer <= 0 and blink_direction == 0:
            blink_direction = 1
        if blink_direction == 1:
            blink_amount = min(1.0, blink_amount + dt * 12)
            if blink_amount >= 1:
                blink_direction = -1
        elif blink_direction == -1:
            blink_amount = max(0.0, blink_amount - dt * 9)
            if blink_amount <= 0:
                blink_direction = 0
                blink_timer = 3.0 if current != "SLEEPY" else 1.8

        draw_scene(blink_amount)
        pygame.display.flip()

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()