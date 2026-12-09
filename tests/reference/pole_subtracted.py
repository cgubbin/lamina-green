"""Independent scalar TM Robin Green reference, SI, 80-digit arithmetic.

Does not import Lamina. The double integral is reduced analytically to one
triangular integral. Contact is integrated separately over overlapping support.
"""
import json
from pathlib import Path
import mpmath as m
m.mp.dps=80
k=m.mpf(240);eps=m.mpf(4);d=m.mpf('.006');a=m.mpf('.0007');b=m.mpf('.0053')
z0=m.mpf('376.730313412') # established Lamina vacuum-impedance convention is checked by the Rust test

def parts(beta):
 q=m.sqrt(eps*k*k-beta*beta);eta=eps*m.sqrt(beta*beta-k*k)
 def left(z):return m.cos(q*z)+eta/q*m.sin(q*z)
 def right(z):return left(d-z)
 def intleft(z):return (m.sin(q*z)-m.sin(q*a))/q+eta/(q*q)*(m.cos(q*a)-m.cos(q*z))
 W=q*m.sin(q*d)-2*eta*m.cos(q*d)-eta*eta/q*m.sin(q*d)
 I=m.quad(lambda z:right(z)*intleft(z),[a,(a+b)/2,b])
 return W,I
pole=m.findroot(lambda beta:parts(beta)[0],(m.mpf(304),m.mpf(305)))
Wprime=m.diff(lambda beta:parts(beta)[0],pole)
I=parts(pole)[1]
residue=1j*z0*pole*pole/(eps*k)*(-2*I/Wprime)
contact=-1j*z0/(eps*k)*(b-a)
def values(delta):
 beta=pole+delta;W,I=parts(beta)
 direct=1j*z0*beta*beta/(eps*k)*(-2*I/W)+contact
 return dict(offset=[float(m.re(delta)),float(m.im(delta))],direct=[float(m.re(direct)),float(m.im(direct))],remainder=[float(m.re(direct-residue/delta)),float(m.im(direct-residue/delta))])
# Physical homogeneous scale set before comparison: transverse response scale
# Z0*k0*L^3 plus longitudinal contact Z0*L/(epsilon*k0), in ohm m².
scale=z0*k*(b-a)**3+z0*(b-a)/(eps*k)
out=dict(pole=str(pole),z0=float(z0),residue=[float(m.re(residue)),float(m.im(residue))],contact=[0,float(m.im(contact))],homogeneous_scale_ohm_m2=float(scale),absolute_budget_ohm_m2=float(scale*m.mpf('1e-10')),real=[values(m.mpf(x)) for x in ['4','2','1','.5','-4','-2','-1','-.5']],complex=[values(1j*m.mpf(x)) for x in ['4','2','1','.5','-4','-2','-1','-.5']])
Path(__file__).resolve().parents[1].joinpath('fixtures/pole_subtracted.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))

# Reproduce the independent triangle quadrature rule used by the Rust check.
x,w=m.gauss_quadrature(12,"legendre")
Path(__file__).resolve().parents[1].joinpath("fixtures/gauss12.csv").write_text("\n".join(f"{float((a+1)/2):.17g},{float(b/2):.17g}" for a,b in zip(x,w))+"\n")
