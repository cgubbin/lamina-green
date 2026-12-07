"""Independent scalar TE/TM bilayer dispersion, standard library only.

State is (f,f') for TE and (f,f'/epsilon) for TM. Propagate constant
Helmholtz solutions then impose the two decaying exterior Robin conditions.
No Lamina imports, characteristic, projectors, SVDs or residue denominator.
"""
import cmath
import math

K0 = 240.
LAYERS = ((4., .0025), (2.25, .0035))

def boundary(beta, tm):
    alpha = math.sqrt(beta*beta-K0*K0)
    f, g = complex(1.), complex(alpha)
    for eps, width in LAYERS:
        q = cmath.sqrt(eps*K0*K0-beta*beta)
        c = cmath.cos(q*width)
        s = width if abs(q) < 1e-10 else cmath.sin(q*width)/q
        metric = eps if tm else 1.
        f, g = c*f+metric*s*g, -q*q*s*f/metric+c*g
    value = g+alpha*f
    assert abs(value.imag) < 1e-9
    return value.real

def root(tm):
    a = math.nextafter(K0, math.inf)
    for n in range(1, 1025):
        b = K0+(2*K0-K0)*n/1024
        if boundary(a,tm)*boundary(b,tm) <= 0:
            for _ in range(80):
                m = (a+b)/2
                if m in (a,b):break
                if boundary(a,tm)*boundary(m,tm)<=0:b=m
                else:a=m
            return (a+b)/2
        a=b
    raise AssertionError('no isolated guided root')

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--odd-te', action='store_true', help='symmetric epsilon4 film, width .012m; lowest-beta TE root is odd')
    args = parser.parse_args()
    if args.odd_te:
        LAYERS = ((4., .012),)
        print('odd TE', repr(root(False)))
    else:
        for tm in (False, True):print('TM' if tm else 'TE', repr(root(tm)))
