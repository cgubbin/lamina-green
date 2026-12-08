"""Independent tensor diagonal residue: right off-pole trace contour.

Imports only the independent NumPy Maxwell/Taylor/pivoted-solve reference.
Core's coincident pole field uses the left homogeneous branch. Agreement checks
that the analytic trace jump contributes no pole; no contact is added to R.
"""
import csv
from pathlib import Path
import numpy as np
import modal_tensor as reference

beta = reference.refine(449.4507161306233)
coarse = reference.contour(beta, .0039, .2, 64)
fine = reference.contour(beta, .0039, .1, 128)
error = np.linalg.norm(fine-coarse)/np.linalg.norm(fine)
assert error < 1e-8, error
path = Path(__file__).resolve().parents[1]/'fixtures/modal_diagonal_tensor.csv'
with path.open('w', newline='') as stream:
    writer = csv.writer(stream,lineterminator='\n')
    writer.writerow(['beta_real_per_m','beta_imag_per_m','z_m','row','column','real','imag'])
    for i in range(3):
        for j in range(3):
            v = fine[i,j]
            writer.writerow([beta.real,beta.imag,.0039,i,j,v.real,v.imag])
print('beta',repr(beta),'right-trace contour refinement',error)
print(path)
