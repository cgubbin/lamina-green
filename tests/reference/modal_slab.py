"""Independent symmetric dielectric slab Green residues; Python standard library.

No Lamina imports. Scalar Helmholtz Wronskians impose TE derivative continuity
and TM epsilon^-1 derivative continuity. No core matching/projector code is used.
All coordinates here are SI; G has m and Res_betaSI G is dimensionless.
Run from the repository root to regenerate tests/fixtures/modal_slab.csv.
"""
import cmath
import csv
import math
from pathlib import Path

K0 = 240.0
WIDTH = 0.006
EPSILON = 4.0


def root(tm):
    a, b = math.nextafter(K0, math.inf), math.nextafter(2 * K0, -math.inf)
    def f(beta):
        q = math.sqrt(EPSILON * K0**2 - beta**2)
        alpha = math.sqrt(beta**2 - K0**2)
        return q * math.tan(q * WIDTH / 2) / (EPSILON if tm else 1) - alpha
    for _ in range(100):
        mid = (a + b) / 2
        if mid == a or mid == b:
            break
        if f(mid) > 0:
            a = mid
        else:
            b = mid
    return (a + b) / 2


def scalar(beta, tm, source, observer):
    q = cmath.sqrt(EPSILON * K0**2 - beta**2)
    alpha = cmath.sqrt(beta**2 - K0**2)
    gamma = alpha * (EPSILON if tm else 1)
    def left(z):
        return (cmath.cos(q*z) + gamma/q*cmath.sin(q*z),
                -q*cmath.sin(q*z) + gamma*cmath.cos(q*z))
    def right(z):
        v, d = left(WIDTH-z)
        return v, -d
    w = (q - gamma**2/q)*cmath.sin(q*WIDTH) - 2*gamma*cmath.cos(q*WIDTH)
    if observer < source:
        a, da = left(observer)
        b, db = right(source)
    else:
        a, da = right(observer)
        b, db = left(source)
    return (-a*b, -da*b, -a*db, -da*db), w


def residue(beta, tm, source, observer, h):
    numerator, _ = scalar(beta, tm, source, observer)
    wp = (scalar(beta+h, tm, source, observer)[1] -
          scalar(beta-h, tm, source, observer)[1]) / (2*h)
    g, dz, ds, mixed = (v/wp for v in numerator)
    r = [[0j]*3 for _ in range(3)]
    if tm:
        factor = 1/(EPSILON*K0**2)
        r[0][0] = factor*mixed
        r[0][2] = 1j*beta*factor*dz
        r[2][0] = -1j*beta*factor*ds
        r[2][2] = beta**2*factor*g
    else:
        r[1][1] = g
    return r


def main():
    output = Path(__file__).resolve().parents[1]/'fixtures'/'modal_slab.csv'
    with output.open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(['polarisation', 'k0_per_m', 'beta_per_m', 'width_m',
                         'source_m', 'observer_m', 'row', 'column', 'real', 'imag'])
        for tm in (False, True):
            beta = root(tm)
            for observer in (0.0017, 0.0047):
                fine = residue(beta, tm, 0.0039, observer, 1e-4)
                coarse = residue(beta, tm, 0.0039, observer, 2e-4)
                assert max(abs(fine[i][j]-coarse[i][j]) for i in range(3) for j in range(3)) < 1e-8
                for i in range(3):
                    for j in range(3):
                        value = fine[i][j]
                        writer.writerow(['TM' if tm else 'TE', K0, beta, WIDTH,
                                         0.0039, observer, i, j, value.real, value.imag])
            print('TM' if tm else 'TE', 'beta_per_m=', repr(beta))
    print(output)


if __name__ == '__main__':
    main()
