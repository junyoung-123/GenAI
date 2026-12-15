"""How a soft fill (fibre, down, foam, springs in foam: a pillow, a cushion, a mattress) pushes back when squeezed: soft at first, stiffer
as it is packed (general behaviour of fibre and foam fills: little load for the first part of the squeeze, then it densifies). The
kind's Young's modulus E (deform_prior.py) is read as its secant modulus at half the height (a pillow: a head sinks to about half its
loft), so a load that sank it half way before still does; less sinks it deeper than a constant spring, more sinks it less.
    stress(e) = E e (1 - e_ref)^2 / (1 - e)^2,  e = squeeze / height, e_ref = 0.5  (= E e at e_ref; tangent E/4 at the start)
    force(d, E, A, H) = A stress(d / H);  stiff(d, ...) = d force / d d;  depth(F, ...) = the squeeze that holds F"""
import numpy as np
E_REF = 0.5; E_MAX = 0.95                                                                # beyond 95% of the height: packed solid (kept finite)
def stress(e, E):
    e = np.clip(e, 0.0, E_MAX); return E * e * (1 - E_REF) ** 2 / (1 - e) ** 2
def force(d, E, A, H): return A * stress(d / H, E)
def stiff(d, E, A, H):
    e = np.clip(d / H, 0.0, E_MAX); return A / H * E * (1 - E_REF) ** 2 * (1 + e) / (1 - e) ** 3
def depth(F, E, A, H):
    lo, hi = 0.0, E_MAX * H
    for _ in range(60):
        m = 0.5 * (lo + hi); lo, hi = (m, hi) if force(m, E, A, H) < F else (lo, m)
    return 0.5 * (lo + hi)
def landing(m, h, E, A, H, g=9.81):                                                       # a fall from h onto it: m g (h + d) = energy stored (its integral)
    lo, hi = 0.0, E_MAX * H; dd = np.linspace(0, 1, 400)
    for _ in range(60):
        d = 0.5 * (lo + hi); W = np.trapz(force(dd * d, E, A, H), dd * d)
        lo, hi = (d, hi) if W < m * g * (h + d) else (lo, d)
    return 0.5 * (lo + hi)
