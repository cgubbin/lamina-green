//! Numeric wire boundary only. Existing lamina.Stack owns material interpretation.
mod modal;
use lamina_core::{
    ComplexScalar, MaterialRegion, Rotation, Sampled, Stack, Tensor3, TensorMaterial,
    TensorMaterialHandle, TensorStack,
    material::{Material, MaterialHandle},
};
use lamina_green::{
    AngularFrequency, ChannelRegime, Complex as C, DrivenError, GreenProjectionError,
    GreenProjectionQuadrature, Length, ObservationBasis, ObservationProfile, ObservationQuadrature,
    Pairing, PlanarBackend, PreparedBackground, ProfileQuadrature, ProjectedElectricGreen,
    ProjectedRadiation, ProjectionError, SourceBasis, SourceProfile,
};
use pyo3::{
    create_exception,
    exceptions::{PyException, PyValueError},
    prelude::*,
    types::PyBytes,
};
create_exception!(_native, RadiationError, PyException);
create_exception!(_native, BatchEvaluationError, RadiationError);
create_exception!(_native, GreenProjectionFailure, PyException);
create_exception!(_native, GreenBatchEvaluationError, GreenProjectionFailure);

fn fail(error: impl std::fmt::Display) -> PyErr {
    RadiationError::new_err(error.to_string())
}
fn raise(py: Python<'_>, error: ProjectionError) -> PyErr {
    let exception = match &error {
        ProjectionError::Coordinate { .. } => BatchEvaluationError::new_err(error.to_string()),
        _ => fail(&error),
    };
    if let ProjectionError::Coordinate {
        index,
        wavevector_per_m,
        source,
    } = &error
    {
        let value = exception.value(py);
        let _ = value.setattr("index", *index);
        let _ = value.setattr("wavevector_per_m", wavevector_per_m.to_vec());
        let _ = value.setattr("cause", source.to_string());
        if let ProjectionError::Profile { basis_index, .. } = source.as_ref() {
            let _ = value.setattr("basis_index", *basis_index);
        }
    }
    exception
}
fn f64_values(bytes: &[u8]) -> PyResult<Vec<f64>> {
    if !bytes.len().is_multiple_of(8) {
        return Err(PyValueError::new_err("invalid float64 buffer size"));
    }
    Ok(bytes
        .chunks_exact(8)
        .map(|v| f64::from_ne_bytes(v.try_into().unwrap()))
        .collect())
}
fn complex_values(bytes: &[u8]) -> PyResult<Vec<C>> {
    if !bytes.len().is_multiple_of(16) {
        return Err(PyValueError::new_err("invalid complex128 buffer size"));
    }
    let v = f64_values(bytes)?;
    Ok(v.chunks_exact(2).map(|p| C::new(p[0], p[1])).collect())
}
fn real_bytes(py: Python<'_>, values: impl IntoIterator<Item = f64>) -> Py<PyBytes> {
    let bytes: Vec<_> = values.into_iter().flat_map(f64::to_ne_bytes).collect();
    PyBytes::new(py, &bytes).unbind()
}
fn complex_bytes(py: Python<'_>, values: impl IntoIterator<Item = C>) -> Py<PyBytes> {
    real_bytes(py, values.into_iter().flat_map(|v| [v.re, v.im]))
}
#[derive(Clone)]
struct ScalarValue {
    epsilon: C,
    mu: C,
}
impl Material for ScalarValue {
    type Real = f64;
    fn relative_permittivity<I, T>(&self, k: I) -> I::Mapped<T>
    where
        I: Sampled<Elem = f64>,
        T: ComplexScalar<RealField = f64>,
    {
        k.map(|_| T::from_real(self.epsilon.re) + T::i() * T::from_real(self.epsilon.im))
    }
    fn relative_permeability<I, T>(&self, k: I) -> I::Mapped<T>
    where
        I: Sampled<Elem = f64>,
        T: ComplexScalar<RealField = f64>,
    {
        k.map(|_| T::from_real(self.mu.re) + T::i() * T::from_real(self.mu.im))
    }
}
#[derive(Clone)]
struct TensorValue {
    epsilon: Tensor3<C>,
    mu: Tensor3<C>,
}
impl TensorMaterial for TensorValue {
    type Real = f64;
    fn relative_permittivity_tensor<I, T>(&self, k: I) -> I::Mapped<Tensor3<T>>
    where
        I: Sampled<Elem = f64>,
        T: ComplexScalar<RealField = f64>,
    {
        k.map(|_| {
            self.epsilon
                .map(|r| r.map(|v| T::from_real(v.re) + T::i() * T::from_real(v.im)))
        })
    }
    fn relative_permeability_tensor<I, T>(&self, k: I) -> I::Mapped<Tensor3<T>>
    where
        I: Sampled<Elem = f64>,
        T: ComplexScalar<RealField = f64>,
    {
        k.map(|_| {
            self.mu
                .map(|r| r.map(|v| T::from_real(v.re) + T::i() * T::from_real(v.im)))
        })
    }
}
fn check_region_snapshot(epsilon: &Tensor3<C>, mu: &Tensor3<C>, isotropic: bool) -> PyResult<()> {
    if !epsilon
        .iter()
        .flatten()
        .chain(mu.iter().flatten())
        .all(|v| v.re.is_finite() && v.im.is_finite())
    {
        return Err(PyValueError::new_err("nonfinite constitutive snapshot"));
    }
    if isotropic {
        for tensor in [&epsilon, &mu] {
            for i in 0..3 {
                for j in 0..3 {
                    if tensor[i][j] != if i == j { tensor[0][0] } else { C::new(0., 0.) } {
                        return Err(PyValueError::new_err(
                            "structural isotropy metadata disagrees with snapshot",
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

fn region(epsilon: Tensor3<C>, mu: Tensor3<C>, isotropic: bool) -> PyResult<MaterialRegion<C>> {
    check_region_snapshot(&epsilon, &mu, isotropic)?;
    if isotropic {
        Ok(MaterialHandle::new(ScalarValue {
            epsilon: epsilon[0][0],
            mu: mu[0][0],
        })
        .into())
    } else {
        Ok(MaterialRegion::oriented(
            TensorMaterialHandle::new(TensorValue { epsilon, mu }),
            Rotation::identity(),
        ))
    }
}

#[pyclass(frozen)]
struct NativeSourceBasis {
    basis: SourceBasis,
}
#[pymethods]
impl NativeSourceBasis {
    #[new]
    fn new(py: Python<'_>, knots: Vec<Py<PyBytes>>, values: Vec<Py<PyBytes>>) -> PyResult<Self> {
        if knots.len() != values.len() {
            return Err(PyValueError::new_err("profile knot/value counts differ"));
        }
        let mut profiles = Vec::new();
        for (x, y) in knots.iter().zip(&values) {
            let x = f64_values(x.bind(py).as_bytes())?;
            let y = complex_values(y.bind(py).as_bytes())?;
            if y.len()
                != x.len()
                    .checked_mul(3)
                    .ok_or_else(|| PyValueError::new_err("profile size overflow"))?
            {
                return Err(PyValueError::new_err(
                    "profile values must have shape (knots,3)",
                ));
            }
            let data = y.chunks_exact(3).map(|v| [v[0], v[1], v[2]]).collect();
            profiles.push(
                SourceProfile::piecewise_linear(
                    x.into_iter()
                        .map(|v| Length::centimetres(v * 100.))
                        .collect(),
                    data,
                )
                .map_err(fail)?,
            );
        }
        Ok(Self {
            basis: SourceBasis::new(profiles).map_err(fail)?,
        })
    }
    #[staticmethod]
    fn from_segments(
        py: Python<'_>,
        knots: Vec<Vec<Py<PyBytes>>>,
        values: Vec<Vec<Py<PyBytes>>>,
    ) -> PyResult<Self> {
        if knots.len() != values.len() {
            return Err(PyValueError::new_err("source piece counts disagree"));
        }
        let mut profiles = Vec::new();
        for (xs, ys) in knots.iter().zip(&values) {
            if xs.len() != ys.len() {
                return Err(PyValueError::new_err(
                    "profile knot/value piece counts disagree",
                ));
            }
            let mut pieces = Vec::new();
            for (x, y) in xs.iter().zip(ys) {
                let x = f64_values(x.bind(py).as_bytes())?;
                let y = complex_values(y.bind(py).as_bytes())?;
                if y.len()
                    != x.len()
                        .checked_mul(3)
                        .ok_or_else(|| PyValueError::new_err("profile size overflow"))?
                {
                    return Err(PyValueError::new_err(
                        "piece values must have shape (knots,3)",
                    ));
                }
                pieces.push((
                    x.into_iter()
                        .map(|v| Length::centimetres(v * 100.))
                        .collect(),
                    y.chunks_exact(3).map(|v| [v[0], v[1], v[2]]).collect(),
                ));
            }
            profiles.push(SourceProfile::piecewise_linear_segments(pieces).map_err(fail)?);
        }
        Ok(Self {
            basis: SourceBasis::new(profiles).map_err(fail)?,
        })
    }
}

#[pyclass(frozen)]
struct NativeStack {
    prepared: PreparedBackground,
    backend: PlanarBackend,
    planes: [Length<f64>; 2],
}
#[pymethods]
impl NativeStack {
    #[new]
    fn new(
        wavelength_m: f64,
        epsilon: &[u8],
        mu: &[u8],
        isotropic: Vec<bool>,
        thickness_m: &[u8],
        planes_m: [f64; 2],
        backend: &str,
    ) -> PyResult<Self> {
        if !wavelength_m.is_finite() || wavelength_m <= 0. {
            return Err(PyValueError::new_err(
                "positive finite wavelength_m required",
            ));
        }
        let thickness = f64_values(thickness_m)?;
        let e = complex_values(epsilon)?;
        let m = complex_values(mu)?;
        let regions = thickness
            .len()
            .checked_add(2)
            .ok_or_else(|| PyValueError::new_err("region count overflow"))?;
        if e.len()
            != regions
                .checked_mul(9)
                .ok_or_else(|| PyValueError::new_err("tensor size overflow"))?
            || m.len() != e.len()
            || isotropic.len() != regions
        {
            return Err(PyValueError::new_err(
                "constitutive snapshot dimensions disagree",
            ));
        }
        if !thickness.iter().all(|v| v.is_finite() && *v > 0.)
            || !planes_m.into_iter().all(f64::is_finite)
            || planes_m[0] > 0.
            || planes_m[1] < thickness.iter().sum()
            || planes_m[0] > planes_m[1]
        {
            return Err(PyValueError::new_err(
                "invalid thicknesses or source-enclosing exterior planes",
            ));
        }
        let mut materials = Vec::new();
        for n in 0..regions {
            materials.push(region(
                std::array::from_fn(|i| std::array::from_fn(|j| e[n * 9 + i * 3 + j])),
                std::array::from_fn(|i| std::array::from_fn(|j| m[n * 9 + i * 3 + j])),
                isotropic[n],
            )?);
        }
        let mut builder = Stack::builder(materials[0].clone(), materials[regions - 1].clone());
        for (i, &d) in thickness.iter().enumerate() {
            builder = builder.layer(materials[i + 1].clone(), Length::centimetres(d * 100.));
        }
        let stack: TensorStack<C> = builder.finalise();
        let frequency = AngularFrequency::radians_per_second(
            std::f64::consts::TAU * 299_792_458. / wavelength_m,
        );
        let prepared = lamina_green::DrivenProblem::new(stack, frequency, [0., 0.])
            .map_err(fail)?
            .prepare()
            .map_err(fail)?;
        let backend = match backend {
            "scatter2" => PlanarBackend::Scatter2,
            "transfer2" => PlanarBackend::Transfer2,
            "scatter4" => PlanarBackend::Scatter4,
            "transfer4" => PlanarBackend::Transfer4,
            _ => return Err(PyValueError::new_err("unknown planar backend")),
        };
        Ok(Self {
            prepared,
            backend,
            planes: planes_m.map(|v| Length::centimetres(v * 100.)),
        })
    }
    // Numeric wire boundary: two roles and independently dimensioned controls.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn apply_electric(
        &self,
        py: Python<'_>,
        coordinates: &[u8],
        sources: &NativeSourceBasis,
        observations: &NativeSourceBasis,
        coefficients: &[u8],
        source_controls: (f64, f64, usize, f64),
        observation_controls: (f64, f64, usize, f64),
        max_source_evaluations: usize,
    ) -> PyResult<(Py<PyBytes>, Py<PyBytes>, Py<PyBytes>, Py<PyBytes>)> {
        let coordinates = f64_values(coordinates)?;
        if !coordinates.len().is_multiple_of(2) {
            return Err(PyValueError::new_err("coordinates must have shape (K,2)"));
        }
        let coordinates: Vec<_> = coordinates.chunks_exact(2).map(|v| [v[0], v[1]]).collect();
        let q = complex_values(coefficients)?;
        if coordinates.len().checked_mul(sources.basis.len()) != Some(q.len()) {
            return Err(PyValueError::new_err("coefficients must have shape (K,N)"));
        }
        let observers = ObservationBasis::new(
            observations
                .basis
                .profiles()
                .iter()
                .cloned()
                .map(ObservationProfile::from_dimensionless_shape)
                .collect(),
        )
        .map_err(fail)?;
        let (r, a, n, d) = source_controls;
        let source = ProfileQuadrature {
            relative_tolerance: r,
            absolute_tolerance_v_m: a,
            max_evaluations: n,
            minimum_interval: Length::centimetres(d * 100.),
        };
        let (r, a, n, d) = observation_controls;
        let observation = ObservationQuadrature {
            relative_tolerance: r,
            absolute_tolerance_ohm_m2: a,
            max_evaluations: n,
            minimum_interval: Length::centimetres(d * 100.),
        };
        let settings = GreenProjectionQuadrature {
            source,
            observation,
            max_source_evaluations_per_pair: max_source_evaluations,
        };
        let mut output = Vec::new();
        for (i, k) in coordinates.iter().enumerate() {
            let result = py.detach(|| {
                self.prepared
                    .compile(self.backend, *k)
                    .map_err(GreenProjectionError::from)?
                    .apply_electric_projected(
                        &sources.basis,
                        &observers,
                        &q[i * sources.basis.len()..(i + 1) * sources.basis.len()],
                        Pairing::SesquilinearL2,
                        settings,
                    )
            });
            match result {
                Ok(v) => output.push(v),
                Err(e) => {
                    let error = GreenBatchEvaluationError::new_err(e.to_string());
                    let value = error.value(py);
                    value.setattr("index", i)?;
                    value.setattr("wavevector_per_m", k.to_vec())?;
                    value.setattr("cause", e.to_string())?;
                    if let GreenProjectionError::Pair {
                        observation_index, ..
                    } = &e
                    {
                        value.setattr("observation_index", *observation_index)?;
                    }
                    // A coherent source is being integrated, not a single original column.
                    return Err(error);
                }
            }
        }
        let electric = complex_bytes(
            py,
            output.iter().flat_map(|v| v.electric_v_m2.iter().copied()),
        );
        let estimates = real_bytes(
            py,
            output.iter().flat_map(|v| {
                v.evidence.iter().flat_map(|e| {
                    [
                        e.observation_error_ohm_m2,
                        e.max_source_field_error_v_m,
                        e.source_error_indicator_ohm_m2,
                    ]
                })
            }),
        );
        let counts: Vec<u8> = output
            .iter()
            .flat_map(|v| {
                v.evidence.iter().flat_map(|e| {
                    [
                        e.observation_evaluations as u64,
                        e.source_evaluations as u64,
                        e.reused_field_samples as u64,
                    ]
                })
            })
            .flat_map(u64::to_ne_bytes)
            .collect();
        let flags: Vec<u8> = output
            .iter()
            .flat_map(|v| {
                v.evidence
                    .iter()
                    .map(|e| u8::from(e.attenuation_underflow_possible))
            })
            .collect();
        Ok((
            electric,
            estimates,
            PyBytes::new(py, &counts).unbind(),
            PyBytes::new(py, &flags).unbind(),
        ))
    }
    // Distinct bases and independently dimensioned integration controls.
    #[allow(clippy::too_many_arguments)]
    fn project_electric(
        &self,
        py: Python<'_>,
        coordinates: &[u8],
        sources: &NativeSourceBasis,
        observations: &NativeSourceBasis,
        source_controls: (f64, f64, usize, f64),
        observation_controls: (f64, f64, usize, f64),
        max_source_evaluations: usize,
    ) -> PyResult<NativeGreenBatch> {
        let coordinates = f64_values(coordinates)?;
        if !coordinates.len().is_multiple_of(2) {
            return Err(PyValueError::new_err("coordinates must have shape (K,2)"));
        }
        let coordinates: Vec<_> = coordinates.chunks_exact(2).map(|v| [v[0], v[1]]).collect();
        let observer = ObservationBasis::new(
            observations
                .basis
                .profiles()
                .iter()
                .cloned()
                .map(ObservationProfile::from_dimensionless_shape)
                .collect(),
        )
        .map_err(fail)?;
        let (r, a, n, d) = source_controls;
        let source = ProfileQuadrature {
            relative_tolerance: r,
            absolute_tolerance_v_m: a,
            max_evaluations: n,
            minimum_interval: Length::centimetres(d * 100.),
        };
        let (r, a, n, d) = observation_controls;
        let observation = ObservationQuadrature {
            relative_tolerance: r,
            absolute_tolerance_ohm_m2: a,
            max_evaluations: n,
            minimum_interval: Length::centimetres(d * 100.),
        };
        let controls = GreenProjectionQuadrature {
            source,
            observation,
            max_source_evaluations_per_pair: max_source_evaluations,
        };
        let mut output = Vec::new();
        for (index, k) in coordinates.iter().enumerate() {
            let result = py.detach(|| {
                self.prepared
                    .compile(self.backend, *k)
                    .map_err(GreenProjectionError::from)?
                    .project_electric_green(
                        &sources.basis,
                        &observer,
                        Pairing::SesquilinearL2,
                        controls,
                    )
            });
            match result {
                Ok(value) => output.push(value),
                Err(error) => {
                    let exception = GreenBatchEvaluationError::new_err(error.to_string());
                    let value = exception.value(py);
                    value.setattr("index", index)?;
                    value.setattr("wavevector_per_m", k.to_vec())?;
                    value.setattr("cause", error.to_string())?;
                    if let GreenProjectionError::Pair {
                        observation_index,
                        source_index,
                        ..
                    } = &error
                    {
                        value.setattr("observation_index", *observation_index)?;
                        value.setattr("source_index", *source_index)?;
                    }
                    return Err(exception);
                }
            }
        }
        Ok(NativeGreenBatch {
            output,
            observations: observer.len(),
            sources: sources.basis.len(),
        })
    }
    fn evaluate(
        &self,
        py: Python<'_>,
        coordinates: &[u8],
        basis: &NativeSourceBasis,
        settings: (f64, f64, usize, f64),
    ) -> PyResult<NativeBatch> {
        let coordinates = f64_values(coordinates)?;
        if !coordinates.len().is_multiple_of(2) {
            return Err(PyValueError::new_err("coordinates must have shape (K,2)"));
        }
        let coordinates: Vec<_> = coordinates.chunks_exact(2).map(|p| [p[0], p[1]]).collect();
        let (relative_tolerance, absolute_tolerance_v_m, max_evaluations, minimum_interval_m) =
            settings;
        let settings = ProfileQuadrature {
            relative_tolerance,
            absolute_tolerance_v_m,
            max_evaluations,
            minimum_interval: Length::centimetres(minimum_interval_m * 100.),
        };
        let output = py
            .detach(|| {
                self.prepared.project_batch(
                    self.backend,
                    &coordinates,
                    self.planes,
                    &basis.basis,
                    settings,
                )
            })
            .map_err(|e| raise(py, e))?;
        Ok(NativeBatch {
            output,
            basis_size: basis.basis.len(),
        })
    }
}

#[pyclass(frozen)]
struct NativeBatch {
    output: Vec<ProjectedRadiation>,
    basis_size: usize,
}
#[pymethods]
impl NativeBatch {
    fn shape(&self) -> (usize, usize, usize) {
        (self.output.len(), 4, self.basis_size)
    }
    fn t_bytes(&self, py: Python<'_>) -> Py<PyBytes> {
        complex_bytes(
            py,
            self.output
                .iter()
                .flat_map(|r| r.amplitude_map_ohm_m().iter().copied()),
        )
    }
    fn w_bytes(&self, py: Python<'_>) -> Py<PyBytes> {
        real_bytes(
            py,
            self.output.iter().flat_map(|r| r.flux_weights_per_ohm()),
        )
    }
    fn kz_bytes(&self, py: Python<'_>) -> Py<PyBytes> {
        complex_bytes(
            py,
            self.output
                .iter()
                .flat_map(|r| r.channels.iter().map(|c| c.normal_wavevector_per_m)),
        )
    }
    fn electric_basis_bytes(&self, py: Python<'_>) -> Py<PyBytes> {
        complex_bytes(
            py,
            self.output
                .iter()
                .flat_map(|r| r.channels.iter().flat_map(|c| c.electric_basis)),
        )
    }
    fn magnetic_basis_bytes(&self, py: Python<'_>) -> Py<PyBytes> {
        complex_bytes(
            py,
            self.output.iter().flat_map(|r| {
                r.channels
                    .iter()
                    .flat_map(|c| c.impedance_scaled_magnetic_basis)
            }),
        )
    }
    fn regime_bytes(&self, py: Python<'_>) -> Py<PyBytes> {
        let flags: Vec<u8> = self
            .output
            .iter()
            .flat_map(|r| {
                r.channels
                    .iter()
                    .map(|c| u8::from(c.regime == ChannelRegime::Propagating))
            })
            .collect();
        PyBytes::new(py, &flags).unbind()
    }
    fn underflow_bytes(&self, py: Python<'_>) -> Py<PyBytes> {
        let flags: Vec<u8> = self
            .output
            .iter()
            .map(|r| u8::from(r.attenuation_underflow_possible))
            .collect();
        PyBytes::new(py, &flags).unbind()
    }
    fn quadrature_error_bytes(&self, py: Python<'_>) -> Py<PyBytes> {
        real_bytes(
            py,
            self.output.iter().flat_map(|r| {
                r.quadrature
                    .iter()
                    .flat_map(|e| e.plane_error_estimates_v_m)
            }),
        )
    }
    fn quadrature_evaluations_bytes(&self, py: Python<'_>) -> Py<PyBytes> {
        let values: Vec<u8> = self
            .output
            .iter()
            .flat_map(|r| {
                r.quadrature
                    .iter()
                    .flat_map(|e| (e.evaluations as u64).to_ne_bytes())
            })
            .collect();
        PyBytes::new(py, &values).unbind()
    }
    fn apply(&self, py: Python<'_>, coefficients: &[u8]) -> PyResult<(Py<PyBytes>, Py<PyBytes>)> {
        let q = complex_values(coefficients)?;
        if q.len()
            != self
                .output
                .len()
                .checked_mul(self.basis_size)
                .ok_or_else(|| PyValueError::new_err("coefficient size overflow"))?
        {
            return Err(PyValueError::new_err("coefficients must have shape (K,N)"));
        }
        let result: Result<Vec<_>, DrivenError> = py.detach(|| {
            self.output
                .iter()
                .enumerate()
                .map(|(i, r)| r.apply(&q[i * self.basis_size..(i + 1) * self.basis_size]))
                .collect()
        });
        let result = result.map_err(fail)?;
        Ok((
            complex_bytes(py, result.iter().flat_map(|r| r.amplitudes_v_m)),
            real_bytes(
                py,
                result.iter().flat_map(|r| r.exterior_power.channel_w_m2),
            ),
        ))
    }
    fn gradient(
        &self,
        py: Python<'_>,
        coefficients: &[u8],
        channel_weights: &[u8],
    ) -> PyResult<Py<PyBytes>> {
        let q = complex_values(coefficients)?;
        let weights = f64_values(channel_weights)?;
        if self.output.len().checked_mul(self.basis_size) != Some(q.len())
            || self.output.len().checked_mul(4) != Some(weights.len())
        {
            return Err(PyValueError::new_err(
                "gradient requires q[K,N] and weights[K,4]",
            ));
        }
        let values: Result<Vec<_>, _> = py.detach(|| {
            self.output
                .iter()
                .enumerate()
                .map(|(i, r)| {
                    r.power_gradient_q_conjugate(
                        &q[i * self.basis_size..(i + 1) * self.basis_size],
                        std::array::from_fn(|c| weights[4 * i + c]),
                    )
                })
                .collect()
        });
        Ok(complex_bytes(
            py,
            values.map_err(fail)?.into_iter().flatten(),
        ))
    }
    fn dense_bytes(&self, py: Python<'_>) -> PyResult<Py<PyBytes>> {
        let values: Result<Vec<_>, _> = py.detach(|| {
            self.output
                .iter()
                .map(|r| r.dense_kernel_ohm_m2())
                .collect()
        });
        Ok(complex_bytes(
            py,
            values.map_err(|e| raise(py, e))?.into_iter().flatten(),
        ))
    }
}

#[pyclass(frozen)]
struct NativeGreenBatch {
    output: Vec<ProjectedElectricGreen>,
    observations: usize,
    sources: usize,
}
#[pymethods]
impl NativeGreenBatch {
    fn shape(&self) -> (usize, usize, usize) {
        (self.output.len(), self.observations, self.sources)
    }
    fn current_bytes(&self, py: Python<'_>) -> Py<PyBytes> {
        complex_bytes(
            py,
            self.output
                .iter()
                .flat_map(|v| v.current_response_ohm_m2().iter().copied()),
        )
    }
    fn green_bytes(&self, py: Python<'_>) -> PyResult<Py<PyBytes>> {
        let matrices: Result<Vec<_>, _> = self.output.iter().map(|v| v.green_matrix_m3()).collect();
        Ok(complex_bytes(
            py,
            matrices
                .map_err(|e| GreenProjectionFailure::new_err(e.to_string()))?
                .into_iter()
                .flatten(),
        ))
    }
    fn evidence_bytes(&self, py: Python<'_>) -> Py<PyBytes> {
        real_bytes(
            py,
            self.output.iter().flat_map(|v| {
                v.evidence.iter().flat_map(|e| {
                    [
                        e.observation_error_ohm_m2,
                        e.max_source_field_error_v_m,
                        e.source_error_indicator_ohm_m2,
                    ]
                })
            }),
        )
    }
    fn count_bytes(&self, py: Python<'_>) -> Py<PyBytes> {
        let bytes: Vec<u8> = self
            .output
            .iter()
            .flat_map(|v| {
                v.evidence.iter().flat_map(|e| {
                    [
                        e.observation_evaluations as u64,
                        e.source_evaluations as u64,
                        e.reused_field_samples as u64,
                    ]
                })
            })
            .flat_map(u64::to_ne_bytes)
            .collect();
        PyBytes::new(py, &bytes).unbind()
    }
    fn underflow_bytes(&self, py: Python<'_>) -> Py<PyBytes> {
        let bytes: Vec<u8> = self
            .output
            .iter()
            .flat_map(|v| {
                v.evidence
                    .iter()
                    .map(|e| u8::from(e.attenuation_underflow_possible))
            })
            .collect();
        PyBytes::new(py, &bytes).unbind()
    }
    fn apply(&self, py: Python<'_>, coefficients: &[u8]) -> PyResult<Py<PyBytes>> {
        let q = complex_values(coefficients)?;
        if self.output.len().checked_mul(self.sources) != Some(q.len()) {
            return Err(PyValueError::new_err("coefficients must have shape (K,N)"));
        }
        let result: Result<Vec<_>, _> = py.detach(|| {
            self.output
                .iter()
                .enumerate()
                .map(|(i, p)| p.apply(&q[i * self.sources..(i + 1) * self.sources]))
                .collect()
        });
        Ok(complex_bytes(
            py,
            result
                .map_err(|e| GreenProjectionFailure::new_err(e.to_string()))?
                .into_iter()
                .flatten(),
        ))
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("RadiationError", m.py().get_type::<RadiationError>())?;
    m.add(
        "BatchEvaluationError",
        m.py().get_type::<BatchEvaluationError>(),
    )?;
    m.add(
        "GreenProjectionFailure",
        m.py().get_type::<GreenProjectionFailure>(),
    )?;
    m.add(
        "GreenBatchEvaluationError",
        m.py().get_type::<GreenBatchEvaluationError>(),
    )?;
    modal::register(m)?;
    m.add_class::<NativeGreenBatch>()?;
    m.add_class::<NativeSourceBasis>()?;
    m.add_class::<NativeStack>()?;
    m.add_class::<NativeBatch>()?;
    Ok(())
}
