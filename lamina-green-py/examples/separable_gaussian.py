"""Public-API radiation estimator: separable Gaussian planar electric current.

Planar quadrature here is example/validation infrastructure, not a library grid.
q_n(rho) [A/m²] = A_n exp(-rho²/(2 sigma²)); psi_n(z) is dimensionless.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import lamina
import lamina_green as green

WAVELENGTH=1.55e-6
K0=2*np.pi/WAVELENGTH
Z0=376.730313412
SIGMA=.35e-6
COEFFICIENTS=np.array([1e6,.6e6*np.exp(.7j)]) # physical planar amplitudes, A/m²
PLANES=(-.2e-6,.4e-6)
VECTORS=np.array([[0,1,0],[.4,.2+.1j,.6]],dtype=complex)

def source_basis(knots=9):
    z=np.linspace(.03e-6,.27e-6,knots)
    envelope=np.cos(np.pi*(z-.15e-6)/.24e-6)
    envelope[[0,-1]]=0. # exact analytic endpoint values
    return green.SourceBasis([green.SourceProfile(z,envelope[:,None]*v) for v in VECTORS])

def spectral_coordinates(order=12,azimuths=8):
    nodes,weights=np.polynomial.legendre.leggauss(order)
    t=(nodes+1)*np.pi/4
    dt=weights*np.pi/4
    coordinates=[];integration_weights=[]
    # q<K0: q=K0 sin(t); K0<q<1.5K0: q²=K0²+(1.5²-1)K0² sin²(t).
    # Both parameterisations remove the corresponding square-root endpoint.
    for above_lower in [False,True]:
        scale=(1.5**2-1)*K0*K0 if above_lower else K0*K0
        q=np.sqrt(K0*K0+scale*np.sin(t)**2) if above_lower else K0*np.sin(t)
        measure=scale*np.sin(t)*np.cos(t)*dt/(2*np.pi*azimuths)
        for radius,weight in zip(q,measure):
            for j in range(azimuths):
                phi=2*np.pi*(j+.5)/azimuths
                coordinates.append([radius*np.cos(phi),radius*np.sin(phi)])
                integration_weights.append(weight)
    return np.asarray(coordinates),np.asarray(integration_weights)

def gaussian_transform(coordinates):
    return 2*np.pi*SIGMA**2*np.exp(-.5*SIGMA**2*np.sum(coordinates**2,axis=1))

def numerical_gaussian_transform(coordinates,order):
    nodes,weights=np.polynomial.legendre.leggauss(order)
    x=nodes*8*SIGMA;weights=weights*8*SIGMA
    envelope=np.exp(-.5*(x/SIGMA)**2)
    parts=[np.exp(-1j*coordinates[:,i,None]*x)@(weights*envelope) for i in [0,1]]
    return parts[0]*parts[1]

def profile_transform(profile,a):
    """Exact Fourier integral of the actual piecewise-linear vector profile."""
    z=profile.z_m;values=profile.values;d=np.diff(z);centre=(z[:-1]+z[1:])/2
    x=a*d/2
    sinc=np.sinc(x/np.pi)
    small=abs(x)<1e-3
    odd=np.empty_like(x,dtype=complex)
    odd[small]=-x[small]/3+x[small]**3/30-x[small]**5/840+x[small]**7/45360
    odd[~small]=np.cos(x[~small])/x[~small]-np.sin(x[~small])/x[~small]**2
    mean=(values[:-1]+values[1:])/2;difference=values[1:]-values[:-1]
    integral=mean*(d*sinc)[:,None]+difference*(1j*d/2*odd)[:,None]
    return (np.exp(-1j*a*centre)[:,None]*integral).sum(axis=0)

def analytic_interface_map(coordinates,basis):
    """Independent homogeneous-source/Fresnel formula, no native solver calls."""
    t=np.empty((len(coordinates),4,len(basis)),complex);w=np.empty((len(coordinates),4))
    for row,(kx,ky) in enumerate(coordinates):
        q=np.hypot(kx,ky);p=np.array([kx/q,ky/q,0.]) if q else np.array([1.,0.,0.]);s=np.array([-p[1],p[0],0.])
        ku=np.sqrt(2.25*K0*K0-q*q+0j);kl=np.sqrt(K0*K0-q*q+0j)
        rte=(ku-kl)/(ku+kl);rtm=(ku/2.25-kl)/(ku/2.25+kl)
        w[row]=[kl.real/(2*K0*Z0),kl.real/(2*K0*Z0),ku.real/(2*K0*Z0),ku.real/(2*K0*Z0*2.25)]
        for column,profile in enumerate(basis.profiles):
            minus=profile_transform(profile,ku);plus=profile_transform(profile,-ku)
            down_te=-K0*Z0/(2*ku)*np.dot(s,plus)
            up_te=-K0*Z0/(2*ku)*np.dot(s,minus)
            down_tm=Z0/2*(np.dot(p,plus)+q/ku*plus[2])
            up_tm=Z0/2*(-np.dot(p,minus)+q/ku*minus[2])
            t[row,:,column]=[
                down_te*(1+rte)*np.exp(-1j*kl*PLANES[0]),
                down_tm*(1+rtm)*np.exp(-1j*kl*PLANES[0]),
                (up_te+rte*down_te)*np.exp(1j*ku*PLANES[1]),
                (up_tm+rtm*down_tm)*np.exp(1j*ku*PLANES[1]),
            ]
    return t,w

def compiled():
    # Existing stack/material classes; bare numbers denote epsilon, not index.
    stack=lamina.Stack(lamina.Material.from_index(1.),[],lamina.Material.from_index(1.5))
    return green.RadiationStack(stack,WAVELENGTH,reference_planes_m=PLANES,backend='scatter2')

def run_case(model,order=12,knots=9,azimuths=8,settings=None):
    coordinates,weights=spectral_coordinates(order,azimuths);basis=source_basis(knots)
    start=time.perf_counter();batch=model.evaluate(coordinates,basis,settings=settings)
    q=gaussian_transform(coordinates)[:,None]*COEFFICIENTS
    result=batch.apply(q)
    integrated=(weights[:,None]*result.channel_power_w_m2).sum(axis=0)
    expected_t,expected_w=analytic_interface_map(coordinates,basis)
    reference_b=np.einsum('kcn,kn->kc',expected_t,q)
    expected=(weights[:,None]*expected_w*abs(reference_b)**2).sum(axis=0)
    t_error=float(np.max(abs(batch.T_ohm_m-expected_t))/(Z0*.24e-6))
    power_error=float(np.max(abs(integrated-expected))/np.sum(expected))
    assert t_error<1e-8,(order,knots,t_error)
    assert power_error<1e-8,(order,knots,power_error)
    return dict(order=order,knots=knots,azimuths=azimuths,coordinates=len(coordinates),
        channel_power_w=integrated.tolist(),reference_power_w=expected.tolist(),
        amplitude_map_scaled_error=t_error,integrated_relative_error=power_error,
        seconds=time.perf_counter()-start,quadrature_evaluations=int(batch.quadrature_evaluations.sum())),batch,q,weights

def main(output):
    model=compiled();settings=green.QuadratureSettings(relative_tolerance=1e-10,absolute_tolerance_v_m=1e-17,max_evaluations=10000)
    cases=[]
    for order in [8,12,16]:
        record,batch,q,weights=run_case(model,order,9,8,settings);cases.append(record)
    integrated=np.array(cases[-1]['channel_power_w']);scale=float(integrated.sum())
    spectral_change=float(np.max(abs(np.array(cases[-2]['channel_power_w'])-integrated))/scale)
    assert spectral_change<1e-6,spectral_change
    coordinates=batch.k_parallel_per_m
    exact=gaussian_transform(coordinates)
    fourier={}
    for order in [48,96]:
        numerical=numerical_gaussian_transform(coordinates,order)
        error=float(np.max(abs(numerical-exact))/np.max(abs(exact)))
        assert error<1e-10,error
        fourier[str(order)]=error
    dense=batch.dense_kernel_ohm_m2()
    dense_power=np.einsum('km,kmn,kn->k',q.conj(),dense,q)
    factorised=batch.apply(q)
    dense_error=float(np.max(abs(dense_power-factorised.total_exterior_power_w_m2))/np.max(factorised.total_exterior_power_w_m2))
    assert dense_error<1e-12,dense_error
    direct_errors=[]
    profiles=source_basis(9).profiles
    for index in [0,len(q)//3,len(q)//2,len(q)-1]:
        values=sum(q[index,j]*p.values for j,p in enumerate(profiles))
        direct_basis=green.SourceBasis([green.SourceProfile(profiles[0].z_m,values)])
        direct=model.evaluate(coordinates[index:index+1],direct_basis,settings=settings).apply([1.])
        expected_b=factorised.amplitudes_v_m[index]
        error=float(np.max(abs(direct.amplitudes_v_m[0]-expected_b))/np.max(abs(expected_b)))
        assert error<1e-8,error
        direct_errors.append(error)
    # A complex source-coordinate change preserves Tq and the physical power.
    a=np.array([[1.,.3+.2j],[-.2j,1.1]])
    original=source_basis(9);v=np.stack([p.values for p in original.profiles],axis=1)
    changed=np.einsum('zmi,mn->zni',v,a)
    mixed=green.SourceBasis([green.SourceProfile(original.profiles[0].z_m,changed[:,j]) for j in range(2)])
    sampled=coordinates[[0,len(coordinates)//2]]
    original_batch=model.evaluate(sampled,original,settings=settings)
    mixed_batch=model.evaluate(sampled,mixed,settings=settings)
    source_q=q[[0,len(q)//2]];new_q=np.linalg.solve(a,source_q.T).T
    invariance=float(np.max(abs(original_batch.apply(source_q).amplitudes_v_m-mixed_batch.apply(new_q).amplitudes_v_m))/np.max(abs(original_batch.apply(source_q).amplitudes_v_m)))
    assert invariance<1e-8,invariance
    vertical=[]
    for knots in [5,9,17,33]:
        record,_,_,_=run_case(model,8,knots,8,settings);vertical.append(record)
    vertical_steps=[abs(sum(a['channel_power_w'])-sum(b['channel_power_w'])) for a,b in zip(vertical[:-1],vertical[1:])]
    assert all(b<a for a,b in zip(vertical_steps[:-1],vertical_steps[1:])),vertical_steps
    coarse_controls=green.QuadratureSettings(relative_tolerance=1e-5,absolute_tolerance_v_m=1e-12,max_evaluations=10000)
    coarse,_,_,_=run_case(model,8,9,8,coarse_controls)
    quadrature_change=float(np.max(abs(np.array(coarse['channel_power_w'])-np.array(vertical[1]['channel_power_w'])))/scale)
    assert quadrature_change<1e-8
    outside=model.evaluate([[1.8*K0,0.]],source_basis(5),settings=settings)
    assert np.all(outside.W_per_ohm==0) and np.any(abs(outside.T_ohm_m)>0)
    report=dict(conventions=dict(time='exp(-i omega t)',forward='exp(-i k.rho)',inverse_measure='d2k/(2pi)^2',shape='dimensionless',qhat='A',T='ohm m',W='1/ohm',spectral_power='W m2',integrated_power='W'),
        wavelength_m=WAVELENGTH,sigma_m=SIGMA,source_amplitude_a_per_m2=[[z.real,z.imag] for z in COEFFICIENTS],
        spectral_cases=cases,spectral_relative_change=spectral_change,fourier_scaled_errors=fourier,dense_relative_error=dense_error,
        direct_relative_errors=direct_errors,basis_invariance_error=invariance,vertical_cases=vertical,vertical_successive_changes_w=vertical_steps,
        quadrature_relative_change=quadrature_change,channel_order=green.CHANNEL_ORDER,
        lower_power_w=float(integrated[:2].sum()),upper_power_w=float(integrated[2:].sum()),total_exterior_power_w=scale,
        caveat='Synthetic operator/source benchmark, not a validated device loss estimator or self-consistent reduced solver.')
    Path(output).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['total_exterior_power_w','lower_power_w','upper_power_w','spectral_relative_change','direct_relative_errors','dense_relative_error','basis_invariance_error']}))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',default='separable-gaussian-results.json')
    main(parser.parse_args().output)
