"""Independent tensor off-pole Maxwell contour and fixed Gauss projection.

No Lamina or modal factors. Source and observer Gaussian orders differ to avoid
coincident point traces. The analytic contact term has zero fixed-beta residue.
"""
import numpy as np
import modal_tensor as t
from projected_residue import S,O,LO,HI

def projected(order,nodes):
    beta=t.refine(449.45071613062333)
    x,w=np.polynomial.legendre.leggauss(order)
    xo,wo=np.polynomial.legendre.leggauss(order+1)
    source=LO+(x+1)*(HI-LO)/2;sw=w*(HI-LO)/2
    observation=LO+(xo+1)*(HI-LO)/2;ow=wo*(HI-LO)/2
    result=0j
    for theta in np.arange(nodes)*2*np.pi/nodes:
        offset=.1*np.exp(1j*theta);b=beta+offset
        integral=0j
        for zs,ws in zip(source,sw):
            a,left,right,n=t.data(b,zs)
            jump=np.zeros((4,3),complex)
            jump[0,2]=t.Z0*b/(t.K0*t.EPSILON[2,2])
            jump[1]=[-t.Z0,0,t.Z0*t.EPSILON[0,2]/t.EPSILON[2,2]]
            jump[3]=[0,-t.Z0,t.Z0*t.EPSILON[1,2]/t.EPSILON[2,2]]
            coefficients=np.linalg.solve(n,-jump)
            psi=np.asarray(S[0][0])*(1+S[0][1]*zs/t.WIDTH)
            for zo,ww in zip(observation,ow):
                if zo<zs:state=t.exponential(1j*a*zo)@left@coefficients[:2]
                else:state=t.exponential(1j*a*(zo-t.WIDTH))@right@coefficients[2:]
                ez=(-b*state[1]/t.K0-t.EPSILON[2,0]*state[0]-t.EPSILON[2,1]*state[2])/t.EPSILON[2,2]
                g=np.array([state[0],state[2],ez])/(1j*t.K0*t.Z0)
                phi=np.asarray(O[0][0])*(1+O[0][1]*zo/t.WIDTH)
                integral+=ws*ww*np.vdot(phi,g@psi)
        result+=offset*integral/nodes
    return beta,result

if __name__=='__main__':
    import json
    from pathlib import Path
    beta,a=projected(6,32);_,b=projected(8,64)
    assert abs(a-b)<1e-10*(HI-LO)**2+1e-7*abs(b),(a,b)
    p=Path(__file__).resolve().parents[1]/'fixtures/projected_tensor.json'
    p.write_text(json.dumps(dict(beta=[beta.real,beta.imag],coarse=[a.real,a.imag],fine=[b.real,b.imag],
        orders=[6,8],contour_nodes=[32,64]),indent=2)+'\n')
    print(p)
