"""Double mass-spring plant model.

Equations of motion:
    x1'' = -(k/m1) x1 + (k/m1) x2 + u
    x2'' =  (k/m2) x1 - (k/m2) x2

State vector: x = [x1, x2, x1', x2']
Input:  u (force on mass 1, normalized by m1 per the EOM as given)
Output: y = x2 (position of mass 2; the non-collocated case)
"""

import numpy as np
import control as ct

# --- Parameters ---
m1 = 1.0  # kg
m2 = 1.0  # kg
k = 1.0   # N/m


def make_plant(m1=m1, m2=m2, k=k):
    """Return the double mass-spring plant as a StateSpace system."""
    A = np.array([
        [0.0,      0.0,     1.0, 0.0],
        [0.0,      0.0,     0.0, 1.0],
        [-k / m1,  k / m1,  0.0, 0.0],
        [k / m2,  -k / m2,  0.0, 0.0],
    ])
    B = np.array([
        [0.0],
        [0.0],
        [1.0],
        [0.0],
    ])
    C = np.array([[0.0, 1.0, 0.0, 0.0]])  # measure x1 and x2
    D = np.array([[0.0]])
    sys = ct.ss(A, B, C, D,
                states=["x1", "x2", "x1dot", "x2dot"],
                inputs=["u"], outputs=["x2"])
    

    return sys


if __name__ == "__main__":
    sys = make_plant()
    print("State-space plant:")
    print(sys)

    print("\nTransfer function u -> x2:")
    print(ct.ss2tf(sys))

    print("Poles:", sys.poles())
    # print("Zeros:", sys.zeros())

    Wc = ct.ctrb(sys.A, sys.B)
    Wo = ct.obsv(sys.A, sys.C)
    print(f"Controllability matrix rank: {np.linalg.matrix_rank(Wc)} / {sys.nstates}")
    print(f"Observability matrix rank:   {np.linalg.matrix_rank(Wo)} / {sys.nstates}")
