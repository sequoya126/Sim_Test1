"""
Simple 2D simulation: 3 dots with id/color properties, moving freely
inside a square. They bounce off the walls and gently repel each other
so they never overlap or touch.

Requires: matplotlib, numpy
    pip install matplotlib numpy
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# ---------- config ----------
BOUNDS = 10.0          # square goes from 0 to BOUNDS on each axis
RADIUS = 0.3            # visual + collision radius of each dot
MIN_DIST = RADIUS * 3   # distance at which repulsion kicks in
MAX_SPEED = 0.15
DT = 1.0                # timestep per frame

DOTS = [
    {"id": 1, "color": "#378ADD"},  # blue
    {"id": 2, "color": "#D85A30"},  # coral
    {"id": 3, "color": "#1D9E75"},  # teal
]

rng = np.random.default_rng(42)

# ---------- state ----------
# position and velocity for each dot, kept as numpy arrays
positions = rng.uniform(RADIUS * 4, BOUNDS - RADIUS * 4, size=(len(DOTS), 2))
velocities = rng.uniform(-1, 1, size=(len(DOTS), 2))
velocities *= MAX_SPEED / np.linalg.norm(velocities, axis=1, keepdims=True)


def step():
    """Advance the simulation by one tick: move, bounce, repel."""
    global positions, velocities

    positions += velocities * DT

    # bounce off walls
    for axis in (0, 1):
        too_low = positions[:, axis] - RADIUS < 0
        too_high = positions[:, axis] + RADIUS > BOUNDS
        velocities[too_low | too_high, axis] *= -1
        positions[too_low, axis] = RADIUS
        positions[too_high, axis] = BOUNDS - RADIUS

    # pairwise repulsion so dots never touch each other
    n = len(DOTS)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            delta = positions[i] - positions[j]
            dist = np.linalg.norm(delta) or 1e-6
            if dist < MIN_DIST:
                push = (MIN_DIST - dist) / MIN_DIST * 0.05
                velocities[i] += (delta / dist) * push

    # clamp speed so things don't blow up
    speeds = np.linalg.norm(velocities, axis=1, keepdims=True)
    too_fast = speeds[:, 0] > MAX_SPEED
    velocities[too_fast] = velocities[too_fast] / speeds[too_fast] * MAX_SPEED


# ---------- drawing ----------
fig, ax = plt.subplots(figsize=(5, 5))
ax.set_xlim(0, BOUNDS)
ax.set_ylim(0, BOUNDS)
ax.set_aspect("equal")
ax.set_facecolor("#111111")
ax.set_xticks([])
ax.set_yticks([])

scatter = ax.scatter(
    positions[:, 0],
    positions[:, 1],
    s=(RADIUS * 200) ** 1,
    c=[d["color"] for d in DOTS],
)

labels = [
    ax.text(0, 0, str(d["id"]), color="white", ha="center", va="center", fontsize=9)
    for d in DOTS
]


def update(frame):
    step()
    scatter.set_offsets(positions)
    for label, pos in zip(labels, positions):
        label.set_position((pos[0], pos[1]))
    return [scatter, *labels]


ani = animation.FuncAnimation(fig, update, interval=30, blit=False)
plt.show()