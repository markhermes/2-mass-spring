"""Resonance control demo for the double mass-spring plant.

Can you control resonance? Exhibits, all in one figure:
  1. Frequency response: undamped peak at w_res = sqrt(k/m1 + k/m2), the
     absorber notch in the u->x1 channel at sqrt(k/m2), and the LQR loop
     flattening the peak.
  2. Time simulation forced exactly at w_res: open loop grows without bound,
     closed loop stays bounded.
  3. Reference step on x2 (u = -Kx + Nbar*r): both masses settle at the
     commanded position.

State is assumed available via an estimator on (x1, x2).

Run:  .venv/bin/python resonance_control.py
Outputs: resonance_analysis.png + interactive window
"""

import numpy as np
import matplotlib.pyplot as plt
import control as ct

from plant import make_plant, m1, m2, k

sys = make_plant()
A, B = sys.A, sys.B
w_res = np.sqrt(k / m1 + k / m2)   # internal (breathing) mode
w_notch = np.sqrt(k / m2)          # absorber zero in the u->x1 channel

# --- LQR design ---------------------------------------------------------
# Weight positions heavily, velocities lightly; modest control cost.
Q = np.diag([10.0, 10.0, 0.0, 0.0])
R = np.array([[1.0]])
K, S, E = ct.lqr(A, B, Q, R)

A_cl = A - B @ K
cl_poles = np.linalg.eigvals(A_cl)

print(f"Resonant frequency: {w_res:.4f} rad/s   Absorber notch (u->x1): {w_notch:.4f} rad/s")
print(f"LQR gain K = {K}")
print("\nOpen-loop poles:")
for p in sys.poles():
    print(f"  {p:.4f}")
print("Closed-loop poles (damping ratio):")
for p in sorted(cl_poles, key=lambda p: p.imag):
    wn = abs(p)
    zeta = -p.real / wn if wn > 1e-9 else 1.0
    print(f"  {p:.4f}   (wn = {wn:.3f}, zeta = {zeta:.3f})")

C_pos = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
ol = ct.ss(A, B, C_pos, 0)
cl = ct.ss(A_cl, B, C_pos, 0)

# Reference feedforward for tracking x2: u = -Kx + Nbar*r
C_x2 = C_pos[1:2, :]
Nbar = 1.0 / (C_x2 @ np.linalg.solve(-A_cl, B)).item()
cl_ref = ct.ss(A_cl, B * Nbar, C_pos, 0)
print(f"\nFeedforward gain Nbar = {Nbar:.4f}")

# --- Combined figure -----------------------------------------------------
fig = plt.figure(figsize=(13, 10))
gs = fig.add_gridspec(3, 2, hspace=0.45, wspace=0.25)
fig.suptitle("Controlling resonance in the double mass-spring plant", fontsize=14)

# Row 1: frequency response, disturbance force -> x1 and x2
w = np.logspace(-1, 1, 2000)
mag_ol = ct.frequency_response(ol, w).magnitude
mag_cl = ct.frequency_response(cl, w).magnitude

for i, name in enumerate(["x1", "x2"]):
    ax = fig.add_subplot(gs[0, i])
    ax.loglog(w, mag_ol[i, 0], label="open loop", color="tab:red")
    ax.loglog(w, mag_cl[i, 0], label="closed loop (LQR)", color="tab:blue")
    ax.axvline(w_res, ls=":", color="gray")
    ax.text(w_res * 1.08, 1e-3, r"$\omega_{res}$", color="gray")
    if name == "x1":
        ax.axvline(w_notch, ls="--", color="tab:green", alpha=0.7)
        ax.text(w_notch * 0.6, 1e-3, "absorber\nnotch", color="tab:green")
        ax.set_ylabel("magnitude")
        ax.legend(fontsize=9)
    ax.set_title(f"disturbance force $\\to$ {name}")
    ax.set_xlabel("frequency (rad/s)")
    ax.grid(True, which="both", alpha=0.3)

# Row 2: forced exactly at the resonant frequency
T = np.linspace(0, 60, 6000)
d = np.sin(w_res * T)

resp_ol = ct.forced_response(ol, T, d)
resp_cl = ct.forced_response(cl, T, d)

ax = fig.add_subplot(gs[1, 0])
ax.plot(T, resp_ol.outputs[0], color="tab:red", label="x1")
ax.plot(T, resp_ol.outputs[1], color="tab:orange", alpha=0.7, label="x2")
ax.set_title(f"Open loop, forced at $\\omega_{{res}}$ = {w_res:.3f} rad/s")
ax.set_xlabel("time (s)")
ax.set_ylabel("position")
ax.legend(loc="upper left", fontsize=9)
ax.grid(alpha=0.3)

ax = fig.add_subplot(gs[1, 1])
ax.plot(T, resp_cl.outputs[0], color="tab:blue", label="x1")
ax.plot(T, resp_cl.outputs[1], color="tab:cyan", alpha=0.8, label="x2")
u_fb = -(K @ resp_cl.states).flatten()
ax.plot(T, u_fb, color="tab:purple", alpha=0.5, label="u (feedback)")
ax.set_title("Closed loop (LQR), same forcing — bounded")
ax.set_xlabel("time (s)")
ax.legend(loc="upper right", fontsize=9)
ax.grid(alpha=0.3)

# Row 3: reference step on x2
T_step = np.linspace(0, 15, 1500)
resp_step = ct.forced_response(cl_ref, T_step, np.ones_like(T_step))
u_step = (Nbar - (K @ resp_step.states)).flatten()

ax = fig.add_subplot(gs[2, 0])
ax.plot(T_step, resp_step.outputs[1], color="tab:cyan", label="x2 (commanded)")
ax.plot(T_step, resp_step.outputs[0], color="tab:blue", label="x1")
ax.axhline(1.0, ls=":", color="gray")
ax.set_title("Closed-loop step response: command x2 $\\to$ 1")
ax.set_xlabel("time (s)")
ax.set_ylabel("position")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

ax = fig.add_subplot(gs[2, 1])
ax.plot(T_step, u_step, color="tab:purple")
ax.set_title("Control effort during step")
ax.set_xlabel("time (s)")
ax.set_ylabel("u")
ax.grid(alpha=0.3)

fig.savefig("resonance_analysis.png", dpi=150)
print("Saved resonance_analysis.png")

print(f"\nAt t = {T[-1]:.0f} s forced at resonance:  |x1| open loop = "
      f"{abs(resp_ol.outputs[0][-1]):.2f}, closed loop = {abs(resp_cl.outputs[0][-1]):.3f}")
print(f"Step response: x2 final = {resp_step.outputs[1][-1]:.4f}, "
      f"x1 final = {resp_step.outputs[0][-1]:.4f}")

# --- Robustness: disk margins of the loop broken at the plant input ------
L = K * sys  # loop gain L(s) = K (sI - A)^{-1} B
omega = np.logspace(-2, 2, 1000)
DM, DGM, DPM = ct.disk_margins(L, omega, returnall=True)
i_min = np.argmin(DM)
print(f"\nDisk margins (loop at plant input), worst case at "
      f"{omega[i_min]:.3f} rad/s:")
print(f"  disk margin alpha = {DM[i_min]:.3f}")
print(f"  disk gain margin  = {DGM[i_min]:.2f} dB")
print(f"  disk phase margin = {DPM[i_min]:.1f} deg")

plt.show()
