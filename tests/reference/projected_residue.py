"""Closed-form polynomial/trigonometric slab projection. No Lamina imports.

The Laurent coefficient separates analytically at a simple scalar Wronskian
zero. Integrals here are exponential polynomial primitives, not nested GK.
"""
import cmath,csv
from pathlib import Path
import modal_slab as slab
from modal_diagonal import derivative
S=[([.2+.3j,1.-.2j,.4j],.3+.2j),([1.-.5j,.3j,.7+.1j],-.4+.1j)]
O=[([1+.2j,.2-.1j,.6j],.2-.4j),([.4j,1+.3j,.2],-.7+.2j),([.3,.4+.1j,1-.2j],.1+.3j)]
LO,HI=.0007,.0053

def primitive(a,z):
    return cmath.exp(a*z)/a, cmath.exp(a*z)*(z/a-1/a**2)

def integral(q,gamma,lo,hi,weight,prime=False,right=False):
    result=0j
    for sign in [-1,1]:
        a=1j*sign*q
        coefficient=(1-1j*sign*gamma/q)/2
        if right:
            coefficient*=cmath.exp(a*slab.WIDTH)
            a=-a
        if prime:coefficient*=a
        x,y=primitive(a,hi);u,v=primitive(a,lo)
        result+=coefficient*((x-u)+weight/slab.WIDTH*(y-v))
    return result

def main():
    out=Path(__file__).resolve().parents[1]/'fixtures/projected_residue.csv'
    with out.open('w',newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n')
        writer.writerow(['tm','beta','row','column','real_m2','imag_m2'])
        for tm in [False,True]:
            beta=slab.root(tm);q=cmath.sqrt(4*slab.K0**2-beta**2)
            gamma=cmath.sqrt(beta**2-slab.K0**2)*(4 if tm else 1)
            wp=derivative(beta,tm)
            for m,(ov,ow) in enumerate(O):
                for n,(sv,sw) in enumerate(S):
                    l=integral(q,gamma,LO,HI,ow.conjugate())
                    ld=integral(q,gamma,LO,HI,ow.conjugate(),prime=True)
                    r=integral(q,gamma,LO,HI,sw,right=True)
                    rd=integral(q,gamma,LO,HI,sw,prime=True,right=True)
                    if tm:
                        factor=-1/(4*slab.K0**2*wp)
                        value=factor*(ov[0].conjugate()*sv[0]*ld*rd
                            +1j*beta*ov[0].conjugate()*sv[2]*ld*r
                            -1j*beta*ov[2].conjugate()*sv[0]*l*rd
                            +beta**2*ov[2].conjugate()*sv[2]*l*r)
                    else:value=-ov[1].conjugate()*sv[1]*l*r/wp
                    writer.writerow([int(tm),beta,m,n,value.real,value.imag])
    print(out)

# Optional independent contour check of the *off-pole* projected scalar dyad.
# Different Gauss rules and a split at zo avoid using any coincident trace.
def contour_reference(tm, vertical_order, nodes):
    import numpy as np
    x,w=np.polynomial.legendre.leggauss(vertical_order)
    xo,wo=np.polynomial.legendre.leggauss(vertical_order+1)
    beta=slab.root(tm)
    ov,ow=O[0];sv,sw=S[0]
    total=0j
    for angle in np.arange(nodes)*2*np.pi/nodes:
        offset=.1*cmath.exp(1j*angle);b=beta+offset
        q=cmath.sqrt(4*slab.K0**2-b*b);gamma=cmath.sqrt(b*b-slab.K0**2)*(4 if tm else 1)
        wr=(q-gamma**2/q)*cmath.sin(q*slab.WIDTH)-2*gamma*cmath.cos(q*slab.WIDTH)
        def left(z):return np.cos(q*z)+gamma/q*np.sin(q*z), -q*np.sin(q*z)+gamma*np.cos(q*z)
        def right(z):
            a,d=left(slab.WIDTH-z)
            return a,-d
        integral=0j
        for zo,weight_o in zip(LO+(xo+1)*(HI-LO)/2,wo*(HI-LO)/2):
            inner=0j
            for a,c in [(LO,zo),(zo,HI)]:
                zs=a+(x+1)*(c-a)/2;weights=w*(c-a)/2
                if c==zo:
                    aa,da=right(zo);bb,db=left(zs)
                else:
                    aa,da=left(zo);bb,db=right(zs)
                g=-aa*bb/wr
                phi=np.conjugate(np.asarray(ov)*(1+ow*zo/slab.WIDTH))
                psi=np.asarray(sv)[:,None]*(1+sw*zs/slab.WIDTH)
                if tm:
                    value=(-phi[0]*psi[0]*da*db/wr+1j*b*phi[0]*psi[2]*(-da*bb/wr)
                        -1j*b*phi[2]*psi[0]*(-aa*db/wr)+b*b*phi[2]*psi[2]*g)/(4*slab.K0**2)
                else:value=phi[1]*psi[1]*g
                inner+=np.sum(weights*value)
            integral+=weight_o*inner
        total+=offset*integral/nodes
    return total


if __name__ == '__main__':
    import argparse,json
    parser=argparse.ArgumentParser()
    parser.add_argument('--contours',action='store_true')
    args=parser.parse_args()
    if args.contours:
        rows=[]
        for tm in [False,True]:
            a=contour_reference(tm,8,32);b=contour_reference(tm,12,64)
            assert abs(a-b)<1e-10*(HI-LO)**2+1e-7*abs(b)
            rows.append(dict(tm=tm,coarse=[a.real,a.imag],fine=[b.real,b.imag],orders=[8,12],nodes=[32,64]))
        p=Path(__file__).resolve().parents[1]/'fixtures/projected_scalar_contour.json'
        p.write_text(json.dumps(rows,indent=2)+'\n')
        print(p)
    else:main()
