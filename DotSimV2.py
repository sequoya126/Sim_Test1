"""
Dot simulation v2: random number of dots, each randomly assigned a
behavior case (A-D), with a live log panel showing what was randomized
and what happens as dots hit each other.

Cases:
  A - Avoids all dots
  B - Targets only dots that have hit it before (retaliation)
  C - Targets anyone (always chases nearest dot)
  D - Targets a specific color (assigned at random)

Requires: matplotlib, numpy
    pip3 install matplotlib numpy
"""

import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# ---------------- config ----------------
BOUNDS = 10.0
RADIUS = 0.3
HIT_DIST = RADIUS * 2.2      # distance counted as a "hit"
MIN_DIST = RADIUS * 3.0      # soft-avoidance distance for idle dots
MAX_SPEED = 0.15
STEER_BLEND = 0.12           # how fast velocity turns toward a target
JITTER_CHANCE = 0.03         # chance per frame an idle dot changes drift
DT = 1.0

MIN_DOTS = 3
MAX_DOTS = 6
MAX_LOG_LINES = 10

CASE_INFO = {
    "A": "Avoids all dots",
    "B": "Targets only dots that hit it before",
    "C": "Targets anyone (nearest dot)",
    "D": "Targets a specific color",
}

PALETTE = [
    ("Blue", "#378ADD"),
    ("Coral", "#D85A30"),
    ("Teal", "#1D9E75"),
    ("Purple", "#8B5FBF"),
    ("Gold", "#D9A02C"),
    ("Magenta", "#C43F8D"),
]

rng = np.random.default_rng()


# ---------------- dot definition ----------------
class Dot:
    def __init__(self, id_, color_name, color_hex, case):
        self.id = id_
        self.color_name = color_name
        self.color_hex = color_hex
        self.case = case
        self.target_color = None       # only used by case D
        self.hit_by = set()            # ids of dots that have hit this one
        self.current_target = None     # id this dot is actively chasing this frame
        self.hits_landed = 0
        self.times_hit = 0

        self.pos = rng.uniform(RADIUS * 4, BOUNDS - RADIUS * 4, size=2)
        angle = rng.uniform(0, 2 * np.pi)
        self.vel = np.array([np.cos(angle), np.sin(angle)]) * MAX_SPEED


# ---------------- setup ----------------
log_lines = []


def log(msg):
    log_lines.append(msg)
    print(msg)
    if len(log_lines) > MAX_LOG_LINES:
        del log_lines[: len(log_lines) - MAX_LOG_LINES]


n_dots = random.randint(MIN_DOTS, MAX_DOTS)
chosen = random.sample(PALETTE, n_dots)

dots = []
for i, (name, hexcode) in enumerate(chosen):
    case = random.choice(list(CASE_INFO.keys()))
    dots.append(Dot(i + 1, name, hexcode, case))

# assign target colors for case D dots (must differ from their own color)
for d in dots:
    if d.case == "D":
        options = [c.color_name for c in dots if c.color_name != d.color_name]
        d.target_color = random.choice(options) if options else None

log(f"Spawned {n_dots} dots")
for d in dots:
    line = f"Dot {d.id} ({d.color_name}) - Case {d.case}: {CASE_INFO[d.case]}"
    if d.case == "D":
        line += f" -> {d.target_color}"
    log(line)

previous_touching = set()


# ---------------- behavior ----------------
def nearest(dot, candidates):
    if not candidates:
        return None
    return min(candidates, key=lambda d: np.linalg.norm(d.pos - dot.pos))


def compute_desired_dir(dot):
    """Returns a unit vector to steer toward, or None to idle/wander.
    Also sets dot.current_target for hit-detection purposes."""
    others = [d for d in dots if d.id != dot.id]

    if dot.case == "A":
        dot.current_target = None
        threats = [d for d in others if np.linalg.norm(dot.pos - d.pos) < MIN_DIST * 2]
        if not threats:
            return None
        vecs = []
        for d in threats:
            delta = dot.pos - d.pos
            dist = np.linalg.norm(delta) or 1e-6
            vecs.append(delta / dist / dist)  # closer threats weigh more
        total = np.sum(vecs, axis=0)
        norm = np.linalg.norm(total)
        return total / norm if norm > 1e-6 else None

    if dot.case == "B":
        attackers = [d for d in others if d.id in dot.hit_by]
        target = nearest(dot, attackers)
        dot.current_target = target.id if target else None
        if target is None:
            return None
        delta = target.pos - dot.pos
        dist = np.linalg.norm(delta)
        return delta / dist if dist > 1e-6 else None

    if dot.case == "C":
        target = nearest(dot, others)
        dot.current_target = target.id if target else None
        if target is None:
            return None
        delta = target.pos - dot.pos
        dist = np.linalg.norm(delta)
        return delta / dist if dist > 1e-6 else None

    if dot.case == "D":
        candidates = [d for d in others if d.color_name == dot.target_color]
        target = nearest(dot, candidates)
        dot.current_target = target.id if target else None
        if target is None:
            return None
        delta = target.pos - dot.pos
        dist = np.linalg.norm(delta)
        return delta / dist if dist > 1e-6 else None

    dot.current_target = None
    return None


def step():
    global previous_touching

    # steer each dot
    for dot in dots:
        desired = compute_desired_dir(dot)
        if desired is not None:
            dot.vel = dot.vel * (1 - STEER_BLEND) + desired * MAX_SPEED * STEER_BLEND
        else:
            # idle: gentle separation from anyone too close, occasional jitter
            for other in dots:
                if other.id == dot.id:
                    continue
                delta = dot.pos - other.pos
                dist = np.linalg.norm(delta) or 1e-6
                if dist < MIN_DIST:
                    dot.vel += delta / dist * ((MIN_DIST - dist) / MIN_DIST) * 0.05
            if random.random() < JITTER_CHANCE:
                angle = random.uniform(0, 2 * np.pi)
                jitter = np.array([np.cos(angle), np.sin(angle)]) * MAX_SPEED
                dot.vel = dot.vel * 0.5 + jitter * 0.5

        speed = np.linalg.norm(dot.vel)
        if speed > MAX_SPEED:
            dot.vel = dot.vel / speed * MAX_SPEED

    # move + bounce off walls
    for dot in dots:
        dot.pos += dot.vel * DT
        for axis in (0, 1):
            if dot.pos[axis] - RADIUS < 0:
                dot.pos[axis] = RADIUS
                dot.vel[axis] *= -1
            elif dot.pos[axis] + RADIUS > BOUNDS:
                dot.pos[axis] = BOUNDS - RADIUS
                dot.vel[axis] *= -1

    # detect new hits
    touching_now = set()
    for i in range(len(dots)):
        for j in range(i + 1, len(dots)):
            d1, d2 = dots[i], dots[j]
            dist = np.linalg.norm(d1.pos - d2.pos)
            if dist < HIT_DIST:
                touching_now.add((d1.id, d2.id))

    new_touches = touching_now - previous_touching
    for (i, j) in new_touches:
        d1 = next(d for d in dots if d.id == i)
        d2 = next(d for d in dots if d.id == j)
        landed = False
        if d1.current_target == d2.id:
            d2.hit_by.add(d1.id)
            d1.hits_landed += 1
            d2.times_hit += 1
            log(f"Dot {d1.id} ({d1.color_name}) hit Dot {d2.id} ({d2.color_name})")
            landed = True
        if d2.current_target == d1.id:
            d1.hit_by.add(d2.id)
            d2.hits_landed += 1
            d1.times_hit += 1
            log(f"Dot {d2.id} ({d2.color_name}) hit Dot {d1.id} ({d1.color_name})")
            landed = True
        if not landed:
            log(f"Dot {d1.id} and Dot {d2.id} collided (no pursuit)")

    previous_touching = touching_now


# ---------------- drawing ----------------
fig, (ax_arena, ax_log) = plt.subplots(
    1, 2, figsize=(8, 5), gridspec_kw={"width_ratios": [3, 1.4]}
)

ax_arena.set_xlim(0, BOUNDS)
ax_arena.set_ylim(0, BOUNDS)
ax_arena.set_aspect("equal")
ax_arena.set_facecolor("#111111")
ax_arena.set_xticks([])
ax_arena.set_yticks([])

scatter = ax_arena.scatter(
    [d.pos[0] for d in dots],
    [d.pos[1] for d in dots],
    s=(RADIUS * 200),
    c=[d.color_hex for d in dots],
)
labels = [
    ax_arena.text(d.pos[0], d.pos[1], str(d.id), color="white",
                   ha="center", va="center", fontsize=9)
    for d in dots
]

ax_log.axis("off")
log_text = ax_log.text(
    0, 1, "", va="top", ha="left", fontsize=8, family="monospace", wrap=True
)


def update(frame):
    step()
    scatter.set_offsets([d.pos for d in dots])
    for label, d in zip(labels, dots):
        label.set_position((d.pos[0], d.pos[1]))
    log_text.set_text("\n".join(log_lines))
    return [scatter, log_text, *labels]


ani = animation.FuncAnimation(fig, update, interval=30, blit=False)
plt.tight_layout()
plt.show()