"""Independent full-tensor Maxwell/Taylor-propagator source Green calculation.

Requires only numpy; no Lamina, scipy or production matching/normalisation code.
Reference geometry is a reciprocal rotated anisotropic film, positive vacuum
exteriors, fixed k0=240/m, thickness0.006m. Contours extract all9 physical electric
residue components independently of modal null vectors and denominator formulas.
"""
import csv
from pathlib import Path
import numpy as np

K0, WIDTH, Z0 = 240.0, 0.006, 376.730313412
sx, cx = np.sin(0.45), np.cos(0.45)
sz, cz = np.sin(0.3), np.cos(0.3)
ROTATION = np.array([[cz, -sz*cx, sz*sx], [sz, cz*cx, -cz*sx], [0, sx, cx]])
EPSILON = ROTATION @ np.diag([4., 5., 6.]) @ ROTATION.T


def generator(beta):
    result = np.zeros((4, 4), complex)
    for column in range(4):
        t = np.eye(4)[column]
        ex, hy, ey, minus_hx = t
        hx = -minus_hx
        ez = (-beta*hy/K0-EPSILON[2, 0]*ex-EPSILON[2, 1]*ey)/EPSILON[2, 2]
        hz = beta*ey/K0
        displacement = EPSILON @ np.array([ex, ey, ez])
        result[:, column] = [beta*ez+K0*hy, K0*displacement[0],
                             -K0*hx, K0*displacement[1]-beta*hz]
    return result


def exponential(matrix):
    scaling = max(0, int(np.ceil(np.log2(max(np.linalg.norm(matrix, 1), 1.0)))))
    x = matrix/2**scaling
    total = np.eye(4, dtype=complex)
    term = total.copy()
    for n in range(1, 100):
        term = term @ x/n
        total += term
        if np.linalg.norm(term, 1) < 1e-17:
            break
    else:
        raise ArithmeticError('Taylor exponential did not converge')
    for _ in range(scaling):
        total = total @ total
    return total


def data(beta, source=0.0039):
    a = generator(beta)
    kappa = 1j*np.sqrt(beta**2-K0**2+0j)
    left = np.array([[-kappa/K0, 0], [1, 0], [0, 1], [0, -kappa/K0]], complex)
    right = np.array([[kappa/K0, 0], [1, 0], [0, 1], [0, kappa/K0]], complex)
    n = np.column_stack([exponential(1j*a*source)@left,
                         -exponential(1j*a*(source-WIDTH))@right])
    return a, left, right, n


def direct(beta, observer):
    a, left, right, n = data(beta)
    jump = np.zeros((4, 3), complex)
    jump[0, 2] = Z0*beta/(K0*EPSILON[2, 2])
    jump[1, :] = [-Z0, 0, Z0*EPSILON[0, 2]/EPSILON[2, 2]]
    jump[3, :] = [0, -Z0, Z0*EPSILON[1, 2]/EPSILON[2, 2]]
    coefficients = np.linalg.solve(n, -jump)
    if observer < 0.0039:
        state = exponential(1j*a*observer) @ left @ coefficients[:2, :]
    else:
        state = exponential(1j*a*(observer-WIDTH)) @ right @ coefficients[2:, :]
    ez = (-beta*state[1]/K0-EPSILON[2, 0]*state[0]-EPSILON[2, 1]*state[2])/EPSILON[2, 2]
    return np.array([state[0], state[2], ez])/(1j*K0*Z0)


def refine(guess):
    beta = complex(guess)
    for _ in range(12):
        f = np.linalg.det(data(beta)[3])
        h = 1e-3
        derivative = (np.linalg.det(data(beta+h)[3])-np.linalg.det(data(beta-h)[3]))/(2*h)
        correction = f/derivative
        beta -= correction
        if abs(correction) < 1e-11:
            break
    return beta


def contour(beta, observer, radius, count):
    result = np.zeros((3, 3), complex)
    for n in range(count):
        unit = np.exp(2j*np.pi*n/count)
        result += radius*unit*direct(beta+radius*unit, observer)/count
    return result


def main():
    samples = np.linspace(241., 550., 300)
    values = [abs(np.linalg.det(data(b)[3])) for b in samples]
    roots = []
    for n in range(1, len(samples)-1):
        if values[n] < min(values[n-1], values[n+1]):
            b = refine(samples[n])
            if K0 < b.real < 550 and abs(b.imag) < 1e-7 and all(abs(b-v)>1e-4 for v in roots):
                roots.append(b)
    assert roots, 'no independent guided tensor pole found'
    beta = max(roots, key=lambda b: b.real)
    print('independent tensor roots', roots, 'selected', beta)
    path = Path(__file__).resolve().parents[1]/'fixtures'/'modal_tensor.csv'
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(['k0_per_m', 'beta_real_per_m', 'beta_imag_per_m', 'source_m',
                         'observer_m', 'row', 'column', 'real', 'imag'])
        for observer in [0.0017, 0.0047]:
            coarse = contour(beta, observer, 0.2, 64)
            fine = contour(beta, observer, 0.1, 128)
            error = np.linalg.norm(fine-coarse)/np.linalg.norm(fine)
            assert error < 1e-8, error
            print('observer', observer, 'contour refinement', error)
            for i in range(3):
                for j in range(3):
                    v = fine[i, j]
                    writer.writerow([K0, beta.real, beta.imag, 0.0039, observer, i, j, v.real, v.imag])
    print(path)


if __name__ == '__main__':
    main()
