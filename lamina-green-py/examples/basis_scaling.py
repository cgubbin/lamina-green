"""Fresh-process source-count benchmark; no production grid abstraction."""
import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import lamina
import lamina_green as green


def measure(count):
    k0 = 2*np.pi/1.55e-6
    coordinates = k0*np.array([[.1, .2], [.3, .1], [.2, .4], [.5, .2]])
    started = time.perf_counter()
    stack = green.RadiationStack(lamina.Stack(1., [], 2.25), 1.55e-6,
        reference_planes_m=(-.2e-6, .4e-6), backend='scatter2')
    # Dependent profiles are intentional: factorisation needs no inverse Gram matrix.
    profiles = [green.SourceProfile([.03e-6, .27e-6],
        [[0., 1., .1*np.sin(j)], [0., .8, .1*np.cos(j)]]) for j in range(count)]
    basis = green.SourceBasis(profiles)
    prepare = time.perf_counter()-started
    elapsed = []
    for _ in range(3):
        started = time.perf_counter()
        batch = stack.evaluate(coordinates, basis)
        elapsed.append(time.perf_counter()-started)
    rss_factor = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    q = np.exp(.1j*np.arange(count))/count
    started = time.perf_counter()
    result = batch.apply(q)
    apply_seconds = time.perf_counter()-started
    gradient_seconds, gradient_bytes = None, None
    if hasattr(batch, 'power_gradient_q_conjugate'):
        started = time.perf_counter()
        gradient = batch.power_gradient_q_conjugate(q)
        gradient_seconds = time.perf_counter()-started
        gradient_bytes = gradient.nbytes
    started = time.perf_counter()
    dense = batch.dense_kernel_ohm_m2()
    dense_seconds = time.perf_counter()-started
    rss_dense = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    power = np.einsum('n,knm,m->k', q.conj(), dense, q).real
    error = float(np.max(abs(power-result.total_exterior_power_w_m2))/np.max(abs(power)))
    assert error < 1e-12
    return dict(basis_size=count, coordinates=len(coordinates), prepare_seconds=prepare,
        projection_seconds=elapsed, projection_median_seconds=float(np.median(elapsed)),
        apply_seconds=apply_seconds, dense_seconds=dense_seconds,
        gradient_seconds=gradient_seconds, gradient_array_bytes=gradient_bytes,
        factor_array_bytes=batch.T_ohm_m.nbytes+batch.W_per_ohm.nbytes,
        dense_array_bytes=dense.nbytes, process_peak_factor_bytes=rss_factor,
        process_peak_dense_bytes=rss_dense, dense_relative_error=error)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--count', type=int)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.count:
        print(json.dumps(measure(args.count)))
    else:
        cases = [json.loads(subprocess.check_output(
            [sys.executable, __file__, '--count', str(n)], text=True)) for n in [1, 8, 32, 128]]
        report = dict(cases=cases, repeats=3,
            caveat='Single Linux host; fresh child per size. RSS includes interpreter and native copies; array bytes exclude metadata and retained native storage. No absolute performance guarantee.')
        args.output.write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(cases))
