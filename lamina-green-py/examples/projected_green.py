"""D08 candidate: independently analytic Green projection and measured scaling.

Homogeneous constant-profile references deliberately include redundant weights;
this is an operator/construction benchmark, not physical basis completeness.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import lamina
import lamina_green as green

LAMBDA = 1.55e-6
K0 = 2*np.pi/LAMBDA
Z0 = 376.730313412


def make_sources(vectors):
    return green.SourceBasis([green.SourceProfile([0., .3e-6], [v, v]) for v in vectors])


def make_observers(vectors):
    return green.ObservationBasis(tuple(green.SampledProfile(green.ProfileKind.DIMENSIONLESS_VECTOR,
        [([.4e-6, .6e-6], [v, v])]) for v in vectors))


def exact_matrix(k, source_vectors, observation_vectors, source=(0., .3e-6), observer=(.4e-6, .6e-6)):
    """Independent homogeneous dyad integrated analytically over disjoint intervals."""
    kx, ky = k
    kz = np.sqrt(complex(2.25*K0*K0-kx*kx-ky*ky))
    v = np.array([kx, ky, kz])
    dyad = np.eye(3)-np.outer(v, v)/(2.25*K0*K0)
    integral = lambda lo, hi, sign: np.exp(1j*sign*kz*lo)*np.expm1(1j*sign*kz*(hi-lo))/(1j*sign*kz)
    scalar = -K0*Z0/(2*kz)*integral(*observer, 1)*integral(*source, -1)
    return observation_vectors.conj()@dyad@source_vectors.T*scalar


def run(output, quick=False):
    rng = np.random.default_rng(20261206)
    all_sources = rng.normal(size=(16,3))+1j*rng.normal(size=(16,3))
    all_observers = rng.normal(size=(16,3))+1j*rng.normal(size=(16,3))
    all_sources /= np.linalg.norm(all_sources, axis=1)[:,None]
    all_observers /= np.linalg.norm(all_observers, axis=1)[:,None]
    cases = [(1,1,1),(4,4,2)] if quick else [(m,n,k) for m in [1,4,16] for n in [1,4,16] for k in [1,8]]
    result = dict(candidate_version=green.__version__, cases=[],
        caveat="Constant homogeneous profiles; redundant at large N/M. Includes construction, never a completeness or device-accuracy proof. General Green matrices are not PSD power kernels.")
    start = time.perf_counter()
    stack = green.SpectralGreenStack(lamina.Stack(2.25, [], 2.25), LAMBDA)
    result["stack_preparation_seconds"] = time.perf_counter()-start
    for m, n, k in cases:
        start = time.perf_counter()
        src, obs = make_sources(all_sources[:n]), make_observers(all_observers[:m])
        projection = stack.project_electric(source_basis=src, observation_basis=obs, pairing="sesquilinear_l2")
        profiles_seconds = time.perf_counter()-start
        coordinates = K0*np.column_stack([np.linspace(.1,.6,k), np.linspace(-.2,.15,k)])
        start = time.perf_counter()
        batch = projection.evaluate(coordinates)
        evaluation_seconds = time.perf_counter()-start
        q = rng.normal(size=n)+1j*rng.normal(size=n)
        start = time.perf_counter()
        response = batch.apply(q)
        apply_seconds = time.perf_counter()-start
        start = time.perf_counter()
        matrix = batch.current_response_ohm_m2
        dense_seconds = time.perf_counter()-start
        expected = np.array([exact_matrix(v, all_sources[:n], all_observers[:m]) for v in coordinates])
        scale = max(float(np.max(abs(expected))),1e-27)
        error = float(np.max(abs(matrix-expected))/scale)
        assert error < 1e-7
        np.testing.assert_allclose(response, np.einsum("kmn,n->km",expected,q), rtol=1e-7, atol=1e-25)
        assert matrix.nbytes == k*m*n*16
        result["cases"].append(dict(observations=m,sources=n,coordinates=k,
            profiles_seconds=profiles_seconds,evaluation_seconds=evaluation_seconds,apply_seconds=apply_seconds,
            dense_export_seconds=dense_seconds,dense_bytes=matrix.nbytes,
            diagnostic_bytes=batch.quadrature_evidence.nbytes+batch.evaluation_counts.nbytes+batch.attenuation_underflow_possible.nbytes,
            source_evaluations=int(batch.evaluation_counts[...,1].sum()),
            reused_field_samples=int(batch.evaluation_counts[...,2].sum()),
            max_outer_error_ohm_m2=float(batch.quadrature_evidence[...,0].max()),
            max_inner_indicator_ohm_m2=float(batch.quadrature_evidence[...,2].max()),
            analytic_error_over_scale=error))
        output.write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps(result["cases"][-1]),flush=True)
    # Independently vary inner/outer controls over several optical periods.
    source = green.SourceBasis([green.SourceProfile([0.,1.4e-6], [[0.,1.,0.]]*2)])
    observer = green.ObservationBasis((green.SampledProfile(green.ProfileKind.DIMENSIONLESS_VECTOR,
        [([1.7e-6,2.7e-6], [[0.,1.,0.]]*2)]),))
    exact = exact_matrix([0.,0.], np.array([[0.,1.,0.]]), np.array([[0.,1.,0.]]),
        source=(0.,1.4e-6), observer=(1.7e-6,2.7e-6))[0,0]
    refinements=[]
    for rs, ro in [(1e-5,1e-5),(1e-9,1e-5),(1e-5,1e-9),(1e-9,1e-9)]:
        settings=green.GreenProjectionSettings(source=green.QuadratureSettings(relative_tolerance=rs,absolute_tolerance_v_m=1e-17),
            observation=green.ObservationQuadratureSettings(relative_tolerance=ro,absolute_tolerance_ohm_m2=1e-23))
        p=stack.project_electric(source_basis=source,observation_basis=observer,pairing="sesquilinear_l2",settings=settings).evaluate([[0.,0.]])
        error=abs(p.current_response_ohm_m2[0,0,0]-exact)/max(abs(exact),1e-27)
        assert error<1e-7
        refinements.append(dict(source_rtol=rs,observation_rtol=ro,error_over_scale=float(error),counts=p.evaluation_counts.tolist(),estimates=p.quadrature_evidence.tolist()))
    result["independent_quadrature_refinement"]=refinements
    output.write_text(json.dumps(result,indent=2)+"\n")
    return result


def streaming_benchmark(output):
    rng=np.random.default_rng(20261206)
    src=rng.normal(size=(16,3))+1j*rng.normal(size=(16,3))
    obs=rng.normal(size=(16,3))+1j*rng.normal(size=(16,3))
    src/=np.linalg.norm(src,axis=1)[:,None];obs/=np.linalg.norm(obs,axis=1)[:,None]
    start=time.perf_counter()
    operator=green.SpectralGreenStack(lamina.Stack(2.25,[],2.25),LAMBDA).project_electric(
        source_basis=make_sources(src),observation_basis=make_observers(obs),pairing="sesquilinear_l2")
    preparation_seconds=time.perf_counter()-start
    coordinates=K0*np.column_stack([np.linspace(.1,.6,8),np.linspace(-.2,.15,8)])
    q=rng.normal(size=16)+1j*rng.normal(size=16)
    start=time.perf_counter();value=operator.apply(coordinates,q);seconds=time.perf_counter()-start
    expected=np.array([exact_matrix(k,src,obs)@q for k in coordinates])
    error=float(np.max(abs(value.electric_v_m2-expected))/max(float(np.max(abs(expected))),1e-27))
    assert error<1e-7
    result=dict(observations=16,sources=16,coordinates=8,preparation_seconds=preparation_seconds,
        coefficient_specific_action_seconds=seconds,paired_response_bytes=value.electric_v_m2.nbytes,
        diagnostic_bytes=value.quadrature_evidence.nbytes+value.evaluation_counts.nbytes+value.attenuation_underflow_possible.nbytes,
        source_evaluations=int(value.evaluation_counts[...,1].sum()),analytic_error_over_scale=error,
        caveat="Coefficient-specific action performs new field solves and has O(KM) result storage; cached matrix apply is a different workload.")
    output.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result),flush=True)
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--quick",action="store_true")
    parser.add_argument("--stream-only",action="store_true")
    args=parser.parse_args()
    if args.stream_only:
        streaming_benchmark(args.output)
    else:
        run(args.output,args.quick)
