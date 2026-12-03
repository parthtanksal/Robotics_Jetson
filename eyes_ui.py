# """Cyan neon robot eyes — box-only emotion controller.

# Install:
#     python -m pip install pygame

# Run:
#     python robot_eyes.py

# Controls:
#     1-9 or click the emotion buttons to change expression.
#     ESC closes the window.

# The eyes are solid cyan neon shapes. There are no pupils, irises, or eyelids.
# """
# import math
# import sys
# import pygame

# pygame.init()
# pygame.display.set_caption("Cyan Robot Eyes | Emotion Controller")

# BASE_W, BASE_H = 1280, 720
# screen = pygame.display.set_mode((BASE_W, BASE_H), pygame.RESIZABLE)
# clock = pygame.time.Clock()

# BG = (4, 10, 19)
# PANEL = (7, 23, 35)
# CYAN = (0, 235, 255)
# CYAN_BRIGHT = (115, 250, 255)
# CYAN_DIM = (0, 105, 130)
# WHITE = (225, 255, 255)
# MUTED = (105, 157, 174)

# EXPRESSIONS = [
#     ("1", "NEUTRAL"), ("2", "HAPPY"), ("3", "SAD"),
#     ("4", "ANGRY"), ("5", "SURPRISED"), ("6", "SLEEPY"),
#     ("7", "CURIOUS"), ("8", "EXCITED"), ("9", "LOVE"),
# ]

# # Each expression changes only the two cyan eye blocks:
# # width, height, left tilt, right tilt, vertical offset, corner roundness (0..1).
# POSES = {
#     # width, height, left tilt, right tilt, vertical offset,
#     # corner roundness, rainbow-arch amount, arch thickness
#     "NEUTRAL":   (0.78, 1.22,  0.00,  0.00, -0.02, 0.48, 0.00, 0.00),
#     "HAPPY":     (1.04, 0.78,  0.00,  0.00,  0.02, 0.55, 1.00, 0.78),
#     "SAD":       (0.98, 0.72, -0.10,  0.10,  0.04, 0.22, 0.00, 0.00),
#     "ANGRY":     (1.02, 0.76,  0.17, -0.17,  0.01, 0.12, 0.00, 0.00),
#     "SURPRISED": (0.88, 1.38,  0.00,  0.00, -0.03, 0.52, 0.00, 0.00),
#     "SLEEPY":    (1.02, 0.38,  0.00,  0.00,  0.05, 0.40, 0.00, 0.00),
#     "CURIOUS":   (0.98, 0.92,  0.00,  0.00,  0.00, 0.28, 0.00, 0.00),
#     "EXCITED":   (1.08, 1.12,  0.00,  0.00, -0.01, 0.38, 0.00, 0.00),
#     "LOVE":      (0.96, 0.86,  0.00,  0.00,  0.00, 0.50, 0.00, 0.00),
# }

# current = "NEUTRAL"
# pose = list(POSES[current])
# target_pose = POSES[current]
# blink_timer = 2.5
# blink_amount = 0.0
# blink_direction = 0
# elapsed = 0.0

# font = pygame.font.SysFont("consolas", 20, bold=True)
# small_font = pygame.font.SysFont("consolas", 14)
# title_font = pygame.font.SysFont("consolas", 27, bold=True)
# buttons = []


# def clamp(value, low, high):
#     return max(low, min(high, value))


# def lerp(a, b, amount):
#     return a + (b - a) * amount


# def make_eye_points(cx, cy, width, height, tilt, roundness,
#                     arch_amount=0.0, arch_thickness=0.0):
#     """Generate one eye contour that morphs continuously between expressions.

#     The same sampled top/bottom contour is used for every emotion. Happy
#     blends that contour into a thick rainbow arch; other expressions blend
#     into rounded eye geometry. This keeps the transition continuous.
#     """
#     count = 64
#     exponent = 2.0 + 5.0 * clamp(roundness, 0.0, 1.0)
#     arch_amount = clamp(arch_amount, 0.0, 1.0)
#     points = []

#     top_edge = []
#     bottom_edge = []
#     for index in range(count + 1):
#         x_norm = -1.0 + 2.0 * index / count
#         abs_x = abs(x_norm)

#         # Rounded, full eye silhouette.
#         base_curve = max(0.0, 1.0 - abs_x ** exponent) ** (1.0 / exponent)
#         base_top = -height * 0.5 * base_curve
#         base_bottom = height * 0.5 * base_curve

#         # Rainbow target: an arched upper edge and a parallel inner edge.
#         arch_outer = height * (0.28 - 1.23 * (1.0 - x_norm * x_norm))
#         arch_band = height * clamp(arch_thickness, 0.0, 1.0)
#         arch_inner = arch_outer + arch_band * (1.0 - abs_x ** 1.5)

#         top_y = lerp(base_top, arch_outer, arch_amount)
#         bottom_y = lerp(base_bottom, arch_inner, arch_amount)
#         top_edge.append((x_norm * width * 0.5, top_y))
#         bottom_edge.append((x_norm * width * 0.5, bottom_y))

#     local_points = top_edge + list(reversed(bottom_edge))
#     cos_a, sin_a = math.cos(tilt), math.sin(tilt)
#     for x, y in local_points:
#         points.append((
#             int(cx + x * cos_a - y * sin_a),
#             int(cy + x * sin_a + y * cos_a),
#         ))
#     return points


# def draw_neon_eye(surface, cx, cy, width, height, tilt, roundness,
#                   arch_amount=0.0, arch_thickness=0.0):
#     points = make_eye_points(
#         cx, cy, width, height, tilt, roundness, arch_amount, arch_thickness
#     )

#     # Soft cyan halo, then a crisp neon edge and solid cyan box.
#     for pad, alpha in ((28, 10), (19, 18), (11, 30), (5, 42)):
#         glow = pygame.Surface((surface.get_width(), surface.get_height()), pygame.SRCALPHA)
#         expanded = make_eye_points(
#             cx, cy, width + pad * 2, height + pad * 2, tilt, roundness,
#             arch_amount, arch_thickness
#         )
#         pygame.draw.polygon(glow, (*CYAN, alpha), expanded)
#         surface.blit(glow, (0, 0))

#     pygame.draw.polygon(surface, CYAN_BRIGHT, points)
#     pygame.draw.polygon(surface, CYAN, points, width=3)



# def draw_button(surface, rect, number, label, active):
#     edge = CYAN if active else CYAN_DIM
#     fill = (7, 48, 61) if active else (7, 27, 40)
#     pygame.draw.rect(surface, fill, rect, border_radius=11)
#     pygame.draw.rect(surface, edge, rect, width=2 if active else 1, border_radius=11)
#     surface.blit(font.render(number, True, WHITE if active else CYAN_BRIGHT),
#                  (rect.x + 13, rect.y + 8))
#     surface.blit(small_font.render(label, True, WHITE if active else MUTED),
#                  (rect.x + 43, rect.y + 12))


# def set_expression(name):
#     global current, target_pose
#     current = name
#     target_pose = POSES[name]


# def layout_buttons(width, height):
#     global buttons
#     buttons = []
#     panel_width = min(900, width - 48)
#     gap, cols, button_height = 12, 3, 44
#     button_width = (panel_width - gap * (cols - 1)) // cols
#     total_width = cols * button_width + (cols - 1) * gap
#     start_x = (width - total_width) // 2
#     start_y = height - 166
#     for i, (number, label) in enumerate(EXPRESSIONS):
#         row, col = divmod(i, cols)
#         rect = pygame.Rect(start_x + col * (button_width + gap),
#                            start_y + row * (button_height + 10),
#                            button_width, button_height)
#         buttons.append((rect, number, label))


# running = True
# while running:
#     dt = min(clock.tick(60) / 1000.0, 0.05)
#     elapsed += dt
#     width, height = screen.get_size()
#     scale = min(width / BASE_W, height / BASE_H)
#     layout_buttons(width, height)

#     for event in pygame.event.get():
#         if event.type == pygame.QUIT:
#             running = False
#         elif event.type == pygame.KEYDOWN:
#             if event.key == pygame.K_ESCAPE:
#                 running = False
#             elif pygame.K_1 <= event.key <= pygame.K_9:
#                 set_expression(EXPRESSIONS[event.key - pygame.K_1][1])
#         elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
#             for rect, number, label in buttons:
#                 if rect.collidepoint(event.pos):
#                     set_expression(label)

#     # Smoothly blend between box shapes.
#     for i in range(len(pose)):
#         pose[i] = lerp(pose[i], target_pose[i], min(1.0, dt * 7.5))

#     # Automatic blink: the cyan boxes briefly compress vertically.
#     blink_timer -= dt
#     if blink_timer <= 0 and blink_direction == 0:
#         blink_direction = 1
#     if blink_direction == 1:
#         blink_amount = min(1.0, blink_amount + dt * 12)
#         if blink_amount >= 1:
#             blink_direction = -1
#     elif blink_direction == -1:
#         blink_amount = max(0.0, blink_amount - dt * 9)
#         if blink_amount <= 0:
#             blink_direction = 0
#             blink_timer = 3.0 if current != "SLEEPY" else 1.8

#     screen.fill(BG)
#     for y in range(0, height, 5):
#         pygame.draw.line(screen, (6, 16, 26), (0, y), (width, y), 1)

#     title = title_font.render("ROBOT EYES  /  EMOTION LAB", True, CYAN_BRIGHT)
#     screen.blit(title, (40, 28))
#     subtitle = small_font.render(
#         "BOX-ONLY CYAN EYES  |  CLICK A BUTTON OR PRESS 1-9  |  ESC TO EXIT",
#         True, MUTED)
#     screen.blit(subtitle, (42, 65))

#     (width_factor, height_factor, left_tilt, right_tilt, y_offset,
#      roundness, arch_amount, arch_thickness) = pose

#     eye_w = 300 * scale * width_factor
#     eye_h = 205 * scale * height_factor
#     # A blink compresses the boxes themselves; no eyelid is drawn.
#     eye_h *= max(0.035, 1.0 - blink_amount * 0.965)

#     center_y = height * (0.405 + y_offset)
#     gap = 105 * scale
#     left_x = width / 2 - gap / 2 - eye_w / 2
#     right_x = width / 2 + gap / 2 + eye_w / 2
#     left_y = right_y = center_y

#     if current == "CURIOUS":
#         right_y -= 25 * scale
#         eye_h_right = eye_h * 1.18
#     else:
#         eye_h_right = eye_h

#     # Both eyes always use the exact same renderer and contour topology.
#     # Expression buttons only change the target shape; pose[] eases toward it.
#     draw_neon_eye(screen, left_x, left_y, eye_w, eye_h,
#                   left_tilt, roundness, arch_amount, arch_thickness)
#     draw_neon_eye(screen, right_x, right_y, eye_w, eye_h_right,
#                   right_tilt, roundness, arch_amount, arch_thickness)

#     state = small_font.render("CURRENT EXPRESSION: " + current, True, CYAN_BRIGHT)
#     screen.blit(state, state.get_rect(center=(width // 2, int(height * 0.66))))

#     panel = pygame.Rect(max(20, (width - 940) // 2), height - 190,
#                         min(940, width - 40), 174)
#     pygame.draw.rect(screen, PANEL, panel, border_radius=18)
#     pygame.draw.rect(screen, (0, 75, 96), panel, width=1, border_radius=18)
#     for rect, number, label in buttons:
#         draw_button(screen, rect, number, label, current == label)

#     pygame.display.flip()

# pygame.quit()
# sys.exit()










"""Cyan neon robot eyes — box-only emotion controller.

Install:
    python -m pip install pygame

Run:
    python robot_eyes.py

Controls:
    1-9 or click the emotion buttons to change expression.
    ESC closes the window.

The eyes are solid cyan neon shapes. There are no pupils, irises, or eyelids.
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

EXPRESSIONS = [
    ("1", "NEUTRAL"), ("2", "HAPPY"), ("3", "SAD"),
    ("4", "ANGRY"), ("5", "SURPRISED"), ("6", "SLEEPY"),
    ("7", "CURIOUS"), ("8", "EXCITED"), ("9", "LOVE"),
]

# Each expression changes only the two cyan eye blocks:
# width, height, left tilt, right tilt, vertical offset, corner roundness (0..1).
POSES = {
    # width, height, left tilt, right tilt, vertical offset,
    # corner roundness, rainbow-arch amount, arch thickness
    "NEUTRAL":   (0.78, 1.22,  0.00,  0.00, -0.02, 0.48, 0.00, 0.00),
    "HAPPY":     (1.04, 0.78,  0.00,  0.00,  0.02, 0.55, 1.00, 0.78),
    "SAD":       (0.98, 0.72, -0.10,  0.10,  0.04, 0.22, 0.00, 0.00),
    "ANGRY":     (1.02, 0.76,  0.17, -0.17,  0.01, 0.12, 0.00, 0.00),
    "SURPRISED": (0.88, 1.38,  0.00,  0.00, -0.03, 0.52, 0.00, 0.00),
    "SLEEPY":    (1.02, 0.38,  0.00,  0.00,  0.05, 0.40, 0.00, 0.00),
    "CURIOUS":   (0.98, 0.92,  0.00,  0.00,  0.00, 0.28, 0.00, 0.00),
    "EXCITED":   (1.08, 1.12,  0.00,  0.00, -0.01, 0.38, 0.00, 0.00),
    "LOVE":      (0.96, 0.86,  0.00,  0.00,  0.00, 0.50, 0.00, 0.00),
}

current = "NEUTRAL"
pose = list(POSES[current])
target_pose = POSES[current]
blink_timer = 2.5
blink_amount = 0.0
blink_direction = 0
elapsed = 0.0

font = pygame.font.SysFont("consolas", 20, bold=True)
small_font = pygame.font.SysFont("consolas", 14)
title_font = pygame.font.SysFont("consolas", 27, bold=True)
buttons = []


def clamp(value, low, high):
    return max(low, min(high, value))


def lerp(a, b, amount):
    return a + (b - a) * amount


def make_eye_points(cx, cy, width, height, tilt, roundness,
                    arch_amount=0.0, arch_thickness=0.0):
    """Generate one eye contour that morphs continuously between expressions.

    The same sampled top/bottom contour is used for every emotion. Happy
    blends that contour into a thick rainbow arch; other expressions blend
    into rounded eye geometry. This keeps the transition continuous.
    """
    count = 64
    exponent = 2.0 + 5.0 * clamp(roundness, 0.0, 1.0)
    arch_amount = clamp(arch_amount, 0.0, 1.0)
    points = []

    top_edge = []
    bottom_edge = []
    for index in range(count + 1):
        x_norm = -1.0 + 2.0 * index / count
        abs_x = abs(x_norm)

        # Rounded, full eye silhouette.
        base_curve = max(0.0, 1.0 - abs_x ** exponent) ** (1.0 / exponent)
        base_top = -height * 0.5 * base_curve
        base_bottom = height * 0.5 * base_curve

        # Rainbow target: an arched upper edge and a parallel inner edge.
        arch_outer = height * (0.28 - 1.23 * (1.0 - x_norm * x_norm))
        arch_band = height * clamp(arch_thickness, 0.0, 1.0)
        arch_inner = arch_outer + arch_band * (1.0 - abs_x ** 1.5)

        top_y = lerp(base_top, arch_outer, arch_amount)
        bottom_y = lerp(base_bottom, arch_inner, arch_amount)
        top_edge.append((x_norm * width * 0.5, top_y))
        bottom_edge.append((x_norm * width * 0.5, bottom_y))

    local_points = top_edge + list(reversed(bottom_edge))
    cos_a, sin_a = math.cos(tilt), math.sin(tilt)
    for x, y in local_points:
        points.append((
            int(cx + x * cos_a - y * sin_a),
            int(cy + x * sin_a + y * cos_a),
        ))
    return points


def draw_neon_eye(surface, cx, cy, width, height, tilt, roundness,
                  arch_amount=0.0, arch_thickness=0.0):
    points = make_eye_points(
        cx, cy, width, height, tilt, roundness, arch_amount, arch_thickness
    )

    # Soft cyan halo, then a crisp neon edge and solid cyan box.
    for pad, alpha in ((28, 10), (19, 18), (11, 30), (5, 42)):
        glow = pygame.Surface((surface.get_width(), surface.get_height()), pygame.SRCALPHA)
        expanded = make_eye_points(
            cx, cy, width + pad * 2, height + pad * 2, tilt, roundness,
            arch_amount, arch_thickness
        )
        pygame.draw.polygon(glow, (*CYAN, alpha), expanded)
        surface.blit(glow, (0, 0))

    pygame.draw.polygon(surface, CYAN_BRIGHT, points)
    pygame.draw.polygon(surface, CYAN, points, width=3)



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
    global current, target_pose
    current = name
    target_pose = POSES[name]


def layout_buttons(width, height):
    global buttons
    buttons = []
    panel_width = min(900, width - 48)
    gap, cols, button_height = 12, 3, 44
    button_width = (panel_width - gap * (cols - 1)) // cols
    total_width = cols * button_width + (cols - 1) * gap
    start_x = (width - total_width) // 2
    start_y = height - 166
    for i, (number, label) in enumerate(EXPRESSIONS):
        row, col = divmod(i, cols)
        rect = pygame.Rect(start_x + col * (button_width + gap),
                           start_y + row * (button_height + 10),
                           button_width, button_height)
        buttons.append((rect, number, label))


running = True
while running:
    dt = min(clock.tick(60) / 1000.0, 0.05)
    elapsed += dt
    width, height = screen.get_size()
    scale = min(width / BASE_W, height / BASE_H)
    layout_buttons(width, height)

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                running = False
            elif pygame.K_1 <= event.key <= pygame.K_9:
                set_expression(EXPRESSIONS[event.key - pygame.K_1][1])
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for rect, number, label in buttons:
                if rect.collidepoint(event.pos):
                    set_expression(label)

    # Smoothly blend between box shapes.
    for i in range(len(pose)):
        pose[i] = lerp(pose[i], target_pose[i], min(1.0, dt * 7.5))

    # Automatic blink: the cyan boxes briefly compress vertically.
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

    screen.fill(BG)
    for y in range(0, height, 5):
        pygame.draw.line(screen, (6, 16, 26), (0, y), (width, y), 1)

    title = title_font.render("ROBOT EYES  /  EMOTION LAB", True, CYAN_BRIGHT)
    screen.blit(title, (40, 28))
    subtitle = small_font.render(
        "BOX-ONLY CYAN EYES  |  CLICK A BUTTON OR PRESS 1-9  |  ESC TO EXIT",
        True, MUTED)
    screen.blit(subtitle, (42, 65))

    (width_factor, height_factor, left_tilt, right_tilt, y_offset,
     roundness, arch_amount, arch_thickness) = pose

    eye_w = 300 * scale * width_factor
    eye_h = 205 * scale * height_factor
    # A blink compresses the boxes themselves; no eyelid is drawn.
    eye_h *= max(0.035, 1.0 - blink_amount * 0.965)

    center_y = height * (0.405 + y_offset)
    gap = 105 * scale
    left_x = width / 2 - gap / 2 - eye_w / 2
    right_x = width / 2 + gap / 2 + eye_w / 2
    left_y = right_y = center_y

    if current == "CURIOUS":
        right_y -= 25 * scale
        eye_h_right = eye_h * 1.18
    else:
        eye_h_right = eye_h

    # Both eyes always use the exact same renderer and contour topology.
    # Expression buttons only change the target shape; pose[] eases toward it.
    draw_neon_eye(screen, left_x, left_y, eye_w, eye_h,
                  left_tilt, roundness, arch_amount, arch_thickness)
    draw_neon_eye(screen, right_x, right_y, eye_w, eye_h_right,
                  right_tilt, roundness, arch_amount, arch_thickness)

    state = small_font.render("CURRENT EXPRESSION: " + current, True, CYAN_BRIGHT)
    screen.blit(state, state.get_rect(center=(width // 2, int(height * 0.66))))

    panel = pygame.Rect(max(20, (width - 940) // 2), height - 190,
                        min(940, width - 40), 174)
    pygame.draw.rect(screen, PANEL, panel, border_radius=18)
    pygame.draw.rect(screen, (0, 75, 96), panel, width=1, border_radius=18)
    for rect, number, label in buttons:
        draw_button(screen, rect, number, label, current == label)

    pygame.display.flip()

pygame.quit()
sys.exit()

