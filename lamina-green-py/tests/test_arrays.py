import gc
import numpy as np
import pytest
import lamina
import lamina_green as green

WAVELENGTH=1.55e-6
K0=2*np.pi/WAVELENGTH
COORDINATES=np.array([[.4*K0,.3*K0],[0.,0.],[1.2*K0,0.],[2.5*K0,.2*K0]])
SETTINGS=green.QuadratureSettings(relative_tolerance=1e-10,absolute_tolerance_v_m=1e-17)

def stack():
    return lamina.Stack(1.,[(4.,220e-9)],2.25)

def profiles():
    z=np.array([-.15e-6,.05e-6,.25e-6])
    first=np.array([[0.,1.,0.]]*3,dtype=complex)
    second=np.array([[.3-.2j,-.2+.3j,.4],[.3+.1j,.1+.3j,.4],[.3+.4j,.4+.3j,.4]])
    return [green.SourceProfile(z,first),green.SourceProfile(z,second),green.SourceProfile(z,first+1j*second)]

def compiled(backend='scatter4',material=None):
    geometry=stack() if material is None else lamina.Stack(1.,[(material,270e-9)],2.25)
    return green.RadiationStack(geometry,WAVELENGTH,reference_planes_m=(-.3e-6,.5e-6),backend=backend)

@pytest.mark.parametrize('backend',['scatter2','transfer2','scatter4','transfer4'])
def test_arrays_native_factorised_dense_and_poynting(backend):
    basis=green.SourceBasis(profiles());batch=compiled(backend).evaluate(COORDINATES,basis,settings=SETTINGS)
    assert batch.T_ohm_m.shape==(4,4,3)
    assert batch.W_per_ohm.shape==(4,4)
    assert batch.T_ohm_m.dtype==np.complex128
    assert batch.W_per_ohm.dtype==np.float64
    np.testing.assert_array_equal(batch.propagating[2],[False,False,True,True])
    np.testing.assert_array_equal(batch.propagating[3],[False]*4)
    q=np.asfortranarray(np.array([[.2+.5j,-.3+.1j,.7-.4j]]*4))
    result=batch.apply(q)
    expected=np.einsum('kcn,kn->kc',batch.T_ohm_m,q)
    np.testing.assert_allclose(result.amplitudes_v_m,expected,rtol=1e-13,atol=1e-18)
    np.testing.assert_allclose(result.channel_power_w_m2,batch.W_per_ohm*abs(expected)**2,rtol=1e-13,atol=1e-28)
    r=batch.dense_kernel_ohm_m2()
    dense=np.einsum('kcm,kc,kcn->kmn',batch.T_ohm_m.conj(),batch.W_per_ohm,batch.T_ohm_m)
    np.testing.assert_allclose(r,dense,rtol=1e-13,atol=1e-27)
    quadratic=np.einsum('km,kmn,kn->k',q.conj(),r,q)
    np.testing.assert_allclose(result.total_exterior_power_w_m2,quadratic.real,rtol=1e-12,atol=1e-26)
    np.testing.assert_allclose(r,r.conj().transpose(0,2,1),rtol=1e-13,atol=1e-27)
    for offset,sign,power in [(0,-1,result.lower_power_w_m2),(2,1,result.upper_power_w_m2)]:
        e=np.einsum('kc,kci->ki',result.amplitudes_v_m[:,offset:offset+2],batch.electric_basis[:,offset:offset+2])
        h=np.einsum('kc,kci->ki',result.amplitudes_v_m[:,offset:offset+2],batch.impedance_scaled_magnetic_basis[:,offset:offset+2])/376.730313412
        flux=sign*.5*np.cross(e,h.conj())[:,2].real
        np.testing.assert_allclose(power,flux,rtol=1e-10,atol=1e-25)
    assert np.all(result.channel_power_w_m2>=0)
    assert result.accounting==green.ACCOUNTING
    np.testing.assert_array_equal(result.channel_power_w_m2[3],np.zeros(4))

def test_complex_source_basis_changes_and_dependent_profiles():
    model=compiled();basis=green.SourceBasis(profiles());original=model.evaluate(COORDINATES[:1],basis,settings=SETTINGS)
    a=np.array([[1,1j,.2],[.3,1.2,.2+.1j],[0,.4,1]],dtype=complex)
    values=np.stack([p.values for p in basis.profiles],axis=1)
    changed=np.einsum('zmi,mn->zni',values,a)
    new_basis=green.SourceBasis([green.SourceProfile(basis.profiles[0].z_m,changed[:,j]) for j in range(3)])
    transformed=model.evaluate(COORDINATES[:1],new_basis,settings=SETTINGS)
    np.testing.assert_allclose(transformed.T_ohm_m,original.T_ohm_m@a,rtol=1e-9,atol=1e-16)
    expected=a.conj().T@original.dense_kernel_ohm_m2()[0]@a
    np.testing.assert_allclose(transformed.dense_kernel_ohm_m2()[0],expected,rtol=1e-9,atol=1e-26)
    null=original.apply(np.array([-1,-1j,1]))
    assert np.max(abs(null.amplitudes_v_m))<1e-15

def test_ownership_empty_batch_order_and_broadcast():
    model=compiled();basis=green.SourceBasis(profiles());batch=model.evaluate(COORDINATES[:2],basis)
    for array in [batch.T_ohm_m,batch.W_per_ohm,batch.electric_basis,batch.kz_per_m,batch.propagating,batch.quadrature_error_v_m,batch.quadrature_evaluations]:
        assert not array.flags.writeable
        with pytest.raises(ValueError):array.setflags(write=True)
    np.testing.assert_array_equal(batch.k_parallel_per_m,COORDINATES[:2])
    retained=batch.T_ohm_m.copy();del model,basis;gc.collect()
    np.testing.assert_array_equal(batch.T_ohm_m,retained)
    broadcast=batch.apply([1,0,0])
    np.testing.assert_allclose(broadcast.amplitudes_v_m,batch.T_ohm_m[:,:,0],rtol=1e-14)
    empty=compiled().evaluate(np.empty((0,2)),green.SourceBasis(profiles()))
    assert empty.T_ohm_m.shape==(0,4,3)
    assert empty.apply([1,0,0]).channel_power_w_m2.shape==(0,4)

@pytest.mark.parametrize('backend',['scatter2','transfer2','scatter4','transfer4'])
def test_scalar_batch_parity_and_indexed_threshold_failure(backend):
    model=compiled(backend);basis=green.SourceBasis(profiles())
    batch=model.evaluate(COORDINATES[:2],basis,settings=SETTINGS)
    for i in range(2):
        single=model.evaluate(COORDINATES[i:i+1],basis,settings=SETTINGS)
        np.testing.assert_array_equal(batch.T_ohm_m[i],single.T_ohm_m[0])
    with pytest.raises(green.BatchEvaluationError) as error:
        model.evaluate(np.array([[.4*K0,.3*K0],[K0,0.]]),basis,settings=SETTINGS)
    assert error.value.index==1
    np.testing.assert_array_equal(error.value.wavevector_per_m,[K0,0.])
    assert error.value.cause

def test_tensor_stack_public_sampling_and_backend_eligibility():
    material=lamina.TensorMaterial([[3.,.3,.2],[.3,4.,.15],[.2,.15,5.]],rotation=lamina.Rotation.from_optic_axis(.43,.71))
    basis=green.SourceBasis([green.SourceProfile([.02e-6,.25e-6],[[.2,1,.3],[.4,.2,.1]])])
    results=[]
    for backend in ['scatter4','transfer4']:
        results.append(compiled(backend,material).evaluate(COORDINATES[:1],basis,settings=SETTINGS))
    np.testing.assert_allclose(results[0].T_ohm_m,results[1].T_ohm_m,rtol=1e-10,atol=1e-16)
    with pytest.raises(green.BatchEvaluationError) as error:
        compiled('scatter2',material).evaluate(COORDINATES[:1],basis)
    assert error.value.index==0
    assert 'scalar adapter requires' in str(error.value)

def test_invalid_inputs_and_open_termination_boundary():
    with pytest.raises(green.RadiationError):
        green.RadiationStack(lamina.Stack(1.,[],1.,left_termination=lamina.Wall('pec',0.)),WAVELENGTH,reference_planes_m=(-1e-6,1e-6))
    with pytest.raises(ValueError):green.SourceProfile([0.,0.],np.ones((2,3)))
    with pytest.raises(ValueError):green.SourceBasis([])
    with pytest.raises(ValueError):green.QuadratureSettings(relative_tolerance=-1.)
    model=compiled();basis=green.SourceBasis(profiles())
    with pytest.raises(green.BatchEvaluationError) as error:model.evaluate([[float('nan'),0.]],basis)
    assert error.value.index==0
    batch=model.evaluate(COORDINATES[:1],basis)
    with pytest.raises(green.RadiationError):batch.apply([complex(float('nan'),0),0,0])
    with pytest.raises(ValueError):batch.apply(np.ones((2,3)))
