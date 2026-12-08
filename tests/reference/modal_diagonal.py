"""Independent diagonal electric Green residues from scalar slab Wronskians.

Standard library and the independently derived scalar/Robin reference only.
W' is analytic, checked against two separately refined central differences.
No Lamina, SVD, matching factors or residue code is imported.
"""
import cmath
import csv
from pathlib import Path
import modal_slab as slab
import bilayer_poles as bilayer


def derivative(beta, tm):
    q = cmath.sqrt(slab.EPSILON*slab.K0**2-beta**2)
    alpha = cmath.sqrt(beta**2-slab.K0**2)
    chi = slab.EPSILON if tm else 1.
    gamma = chi*alpha
    qp = -beta/q
    gp = chi*beta/alpha
    a = q-gamma**2/q
    ap = qp-2*gamma*gp/q+gamma**2*qp/q**2
    d = slab.WIDTH
    return (ap*cmath.sin(q*d)+a*cmath.cos(q*d)*qp*d
            -2*gp*cmath.cos(q*d)+2*gamma*cmath.sin(q*d)*qp*d)


def diagonal(beta, tm, z):
    numerator, _ = slab.scalar(beta,tm,z,z)
    wp = derivative(beta,tm)
    for h in (2e-4,1e-4):
        fd = (slab.scalar(beta+h,tm,z,z)[1]-slab.scalar(beta-h,tm,z,z)[1])/(2*h)
        assert abs(fd-wp) < 1e-7*abs(wp)
    g,dz,ds,mixed = (v/wp for v in numerator)
    r = [[0j]*3 for _ in range(3)]
    if tm:
        factor = 1/(slab.EPSILON*slab.K0**2)
        r[0][0] = factor*mixed
        r[0][2] = 1j*beta*factor*dz
        r[2][0] = -1j*beta*factor*ds
        r[2][2] = beta**2*factor*g
    else:
        r[1][1] = g
    return r


def main():
    te,tm = slab.root(False),slab.root(True)
    bilayer.LAYERS = ((4.,.012),)
    odd = bilayer.root(False)
    path = Path(__file__).resolve().parents[1]/'fixtures/modal_diagonal.csv'
    with path.open('w',newline='') as stream:
        writer = csv.writer(stream,lineterminator='\n')
        writer.writerow(['case','width_m','beta_per_m','z_m','row','column','real','imag'])
        for name,is_tm,width,beta,points in [
            ('TE',False,.006,te,[.0017,.003,.0047]),
            ('TM',True,.006,tm,[.0017,.003,.0047]),
            ('odd_TE',False,.012,odd,[.004,.006,.008])]:
            slab.WIDTH = width
            for z in points:
                r = diagonal(beta,is_tm,z)
                for i in range(3):
                    for j in range(3):
                        v = r[i][j]
                        writer.writerow([name,width,beta,z,i,j,v.real,v.imag])
            print(name,'beta_per_m',repr(beta),'width_m',width)
    print(path)


if __name__ == '__main__':main()
