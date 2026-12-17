"""NV-centre physics: where the ODMR dips sit for a given magnetic field.

This is standard textbook physics (spin-1 ground state of the NV centre),
not a guess. We diagonalise the 3x3 Hamiltonian exactly for each of the four
NV orientations in the diamond crystal, so it stays correct even when the field
is not aligned with an NV axis.

Units: frequencies in MHz, magnetic field in millitesla (mT).
"""
import numpy as np

D_ZFS_MHZ = 2870.0          # zero-field splitting at room temperature
DD_DT_MHZ_PER_K = -0.074    # temperature shift of D (about -74 kHz/K)
GAMMA_MHZ_PER_MT = 28.025   # electron gyromagnetic ratio, 28 GHz/T

# The four NV axes in a diamond crystal (unit vectors along <111> directions)
NV_AXES = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float) / np.sqrt(3)

_s = 1 / np.sqrt(2)
SX = np.array([[0, _s, 0], [_s, 0, _s], [0, _s, 0]], complex)
SY = np.array([[0, -1j * _s, 0], [1j * _s, 0, -1j * _s], [0, 1j * _s, 0]], complex)
SZ = np.diag([1.0, 0.0, -1.0]).astype(complex)


def _frame(axis):
    """Two unit vectors perpendicular to an NV axis (its local x and y)."""
    tmp = np.array([1.0, 0, 0]) if abs(axis[0]) < 0.9 else np.array([0, 1.0, 0])
    x = np.cross(axis, tmp); x /= np.linalg.norm(x)
    y = np.cross(axis, x)
    return x, y


_FRAMES = [(_frame(a)) for a in NV_AXES]


def transition_frequencies(B_vec_mT, D=D_ZFS_MHZ, E=0.0):
    """Return ODMR transition frequencies, shape (N, 4 orientations, 2 lines).

    B_vec_mT: (N, 3) field vectors in the crystal frame, in mT.
    D, E: zero-field splitting and strain splitting in MHz, scalar or (N,).
    """
    B = np.atleast_2d(B_vec_mT)
    n = B.shape[0]
    D = np.broadcast_to(np.asarray(D, float), (n,))
    E = np.broadcast_to(np.asarray(E, float), (n,))
    H0 = (D[:, None, None] * (SZ @ SZ - (2 / 3) * np.eye(3))
          + E[:, None, None] * (SX @ SX - SY @ SY))
    out = np.empty((n, 4, 2))
    for k, axis in enumerate(NV_AXES):
        ex, ey = _FRAMES[k]
        bz, bx, by = B @ axis, B @ ex, B @ ey
        H = H0 + GAMMA_MHZ_PER_MT * (bx[:, None, None] * SX + by[:, None, None] * SY
                                     + bz[:, None, None] * SZ)
        w, v = np.linalg.eigh(H)
        # the state that looks most like |ms=0> is the ground of the transitions
        i0 = np.argmax(np.abs(v[:, 1, :]) ** 2, axis=1)
        e0 = w[np.arange(n), i0]
        others = np.where(np.arange(3)[None, :] != i0[:, None])
        we = w[others].reshape(n, 2)
        out[:, k, :] = np.sort(np.abs(we - e0[:, None]), axis=1)
    return out


def random_unit_vectors(n, rng):
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)
