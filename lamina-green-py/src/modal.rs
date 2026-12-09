//! Fixed-frequency numeric wire bridge. Snapshots are constant only in beta;
//! no continuation/derivatives of the caller's frequency dispersion are claimed.
use super::{C, ScalarValue, TensorValue, complex_bytes, complex_values, f64_values};
use lamina_core::{
    AnalyticalMaterialHandle, AnalyticalMaterialRegion, AnalyticalTensorMaterialHandle,
    ComplexScalar, CoupledPoleError, CoupledPoleOrder, CoupledSourceJumpError, DerivativeOrder,
    DifferentiableMaterial, DifferentiableMeromorphicMaterial,
    DifferentiableMeromorphicTensorMaterial, DifferentiableTensorMaterial, MeromorphicMaterial,
    MeromorphicTensorMaterial, Rotation, Sampled, Stack, Tensor3,
};
use lamina_green::{
    AngularFrequency, GuidedBetaGreen, LayerPoint, Length, LocalAnalyticAssumption,
    ModalGreenError, PhysicalResidueFactor, PhysicalResidueFactors, PlanarBackend,
    ResidueFactorError, ResidueFactorReference,
};
use pyo3::{
    create_exception,
    exceptions::{PyException, PyValueError},
    prelude::*,
    types::PyBytes,
};
create_exception!(_native, ModalGreenFailure, PyException);

impl DifferentiableMaterial for ScalarValue {
    fn relative_permittivity_derivative<I, T>(&self, k: I, _order: DerivativeOrder) -> I::Mapped<T>
    where
        I: Sampled<Elem = f64>,
        T: ComplexScalar<RealField = f64>,
    {
        k.map(|_| T::zero())
    }
}
impl MeromorphicMaterial for ScalarValue {
    fn relative_permittivity_complex<I, T>(&self, k: I) -> I::Mapped<T>
    where
        I: Sampled<Elem = T>,
        T: ComplexScalar<RealField = f64>,
    {
        k.map(|_| T::from_real(self.epsilon.re) + T::i() * T::from_real(self.epsilon.im))
    }
    fn relative_permeability_complex<I, T>(&self, k: I) -> I::Mapped<T>
    where
        I: Sampled<Elem = T>,
        T: ComplexScalar<RealField = f64>,
    {
        k.map(|_| T::from_real(self.mu.re) + T::i() * T::from_real(self.mu.im))
    }
}
impl DifferentiableMeromorphicMaterial for ScalarValue {
    fn relative_permittivity_complex_derivative<I, T>(
        &self,
        k: I,
        _order: DerivativeOrder,
    ) -> I::Mapped<T>
    where
        I: Sampled<Elem = T>,
        T: ComplexScalar<RealField = f64>,
    {
        k.map(|_| T::zero())
    }
}
impl DifferentiableTensorMaterial for TensorValue {
    fn relative_permittivity_tensor_derivative<I, T>(
        &self,
        k: I,
        _order: DerivativeOrder,
    ) -> I::Mapped<Tensor3<T>>
    where
        I: Sampled<Elem = f64>,
        T: ComplexScalar<RealField = f64>,
    {
        k.map(|_| [[T::zero(); 3]; 3])
    }
}
impl MeromorphicTensorMaterial for TensorValue {
    fn relative_permittivity_tensor_complex<I, T>(&self, k: I) -> I::Mapped<Tensor3<T>>
    where
        I: Sampled<Elem = T>,
        T: ComplexScalar<RealField = f64>,
    {
        k.map(|_| {
            self.epsilon
                .map(|row| row.map(|v| T::from_real(v.re) + T::i() * T::from_real(v.im)))
        })
    }
    fn relative_permeability_tensor_complex<I, T>(&self, k: I) -> I::Mapped<Tensor3<T>>
    where
        I: Sampled<Elem = T>,
        T: ComplexScalar<RealField = f64>,
    {
        k.map(|_| {
            self.mu
                .map(|row| row.map(|v| T::from_real(v.re) + T::i() * T::from_real(v.im)))
        })
    }
}
impl DifferentiableMeromorphicTensorMaterial for TensorValue {
    fn relative_permittivity_tensor_complex_derivative<I, T>(
        &self,
        k: I,
        _order: DerivativeOrder,
    ) -> I::Mapped<Tensor3<T>>
    where
        I: Sampled<Elem = T>,
        T: ComplexScalar<RealField = f64>,
    {
        k.map(|_| [[T::zero(); 3]; 3])
    }
}

fn failure(py: Python<'_>, error: ModalGreenError) -> PyErr {
    let exception = ModalGreenFailure::new_err(error.to_string());
    let kind = match &error {
        ModalGreenError::InvalidInput(_) => "input",
        ModalGreenError::Unsupported(_) => "unsupported",
        ModalGreenError::AnalyticSheet { .. } => "analytic_sheet",
        ModalGreenError::Pole(CoupledPoleError::SpectralOrder(_)) => "pole_order",
        ModalGreenError::Pole(CoupledPoleError::Degenerate(_)) => "geometric_degeneracy",
        ModalGreenError::Pole(CoupledPoleError::Transversality(_)) => "transversality",
        ModalGreenError::Pole(CoupledPoleError::NotAtPole(_)) => "not_at_pole",
        ModalGreenError::Pole(_) => "pole_numerics",
        ModalGreenError::SourceResponse(_) => "source_response",
        _ => "numerics",
    };
    let value = exception.value(py);
    let _ = value.setattr("kind", kind);
    if let ModalGreenError::SourceResponse(CoupledSourceJumpError::UnresolvedMatching {
        relative_margin,
    }) = error
    {
        let _ = value.setattr("relative_matching_margin", relative_margin);
    }
    exception
}
fn point((layer, depth): (usize, f64)) -> LayerPoint {
    LayerPoint::new(layer, Length::centimetres(depth * 100.))
}

#[pyclass(frozen)]
struct NativeModalGreen {
    operator: GuidedBetaGreen<AnalyticalMaterialRegion<C>>,
}
#[pymethods]
impl NativeModalGreen {
    #[new]
    #[allow(clippy::too_many_arguments)] // Existing numeric Stack snapshot wire, not a new material schema.
    fn new(
        py: Python<'_>,
        wavelength_m: f64,
        epsilon: &[u8],
        mu: &[u8],
        isotropic: Vec<bool>,
        thickness_m: &[u8],
        anchor_beta_per_m: f64,
        backend: &str,
        declared_analytic: bool,
    ) -> PyResult<Self> {
        if !declared_analytic {
            return Err(PyValueError::new_err(
                "explicit local analytic premise required",
            ));
        }
        if !wavelength_m.is_finite() || wavelength_m <= 0. {
            return Err(PyValueError::new_err("positive real wavelength required"));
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
        if !thickness.iter().all(|v| v.is_finite() && *v > 0.) {
            return Err(PyValueError::new_err(
                "positive finite layer widths required",
            ));
        }
        let mut materials = Vec::new();
        for n in 0..regions {
            let epsilon = std::array::from_fn(|r| std::array::from_fn(|c| e[n * 9 + r * 3 + c]));
            let mu = std::array::from_fn(|r| std::array::from_fn(|c| m[n * 9 + r * 3 + c]));
            super::check_region_snapshot(&epsilon, &mu, isotropic[n])?;
            let region = if isotropic[n] {
                AnalyticalMaterialHandle::new(ScalarValue {
                    epsilon: epsilon[0][0],
                    mu: mu[0][0],
                })
                .into()
            } else {
                AnalyticalMaterialRegion::oriented(
                    AnalyticalTensorMaterialHandle::new(TensorValue { epsilon, mu }),
                    Rotation::identity(),
                )
            };
            materials.push(region);
        }
        let mut builder = Stack::builder(materials[0].clone(), materials[regions - 1].clone());
        for (i, &width) in thickness.iter().enumerate() {
            builder = builder.layer(materials[i + 1].clone(), Length::centimetres(width * 100.));
        }
        let backend = match backend {
            "transfer4" => PlanarBackend::Transfer4,
            "scatter4" => PlanarBackend::Scatter4,
            _ => {
                return Err(PyValueError::new_err(
                    "modal Green requires transfer4 or scatter4",
                ));
            }
        };
        let omega = AngularFrequency::radians_per_second(
            std::f64::consts::TAU * 299_792_458. / wavelength_m,
        );
        let operator = GuidedBetaGreen::compile(
            &builder.finalise(),
            omega,
            anchor_beta_per_m,
            backend,
            LocalAnalyticAssumption::DeclaredLocallyAnalytic,
        )
        .map_err(|e| failure(py, e))?;
        Ok(Self { operator })
    }
    fn k0_per_m(&self) -> f64 {
        self.operator.k0_per_m()
    }
    #[allow(clippy::type_complexity)] // Numeric result arrays and conditioning tuple.
    fn at(
        &self,
        py: Python<'_>,
        beta: (f64, f64),
        source: (usize, f64),
        observer: (usize, f64),
    ) -> PyResult<(Py<PyBytes>, Py<PyBytes>, f64)> {
        let result = py
            .detach(|| {
                self.operator
                    .at(C::new(beta.0, beta.1), point(source), point(observer))
            })
            .map_err(|e| failure(py, e))?;
        Ok((
            complex_bytes(py, result.regular_m.into_iter().flatten()),
            complex_bytes(py, result.contact_coefficient_m2.into_iter().flatten()),
            result.minimum_matching_margin,
        ))
    }
    #[allow(clippy::type_complexity)] // Two3x3 result arrays and explicit core diagnostics.
    #[pyo3(signature = (beta, source, observer, local_count))]
    fn residue(
        &self,
        py: Python<'_>,
        beta: (f64, f64),
        source: (usize, f64),
        observer: (usize, f64),
        local_count: Option<usize>,
    ) -> PyResult<(Py<PyBytes>, Py<PyBytes>, (f64, f64, f64), (f64, f64))> {
        let order = local_count.map_or(CoupledPoleOrder::Unresolved, CoupledPoleOrder::Count);
        let result = py
            .detach(|| {
                self.operator.residue(
                    C::new(beta.0, beta.1),
                    order,
                    point(source),
                    point(observer),
                )
            })
            .map_err(|e| failure(py, e))?;
        let evidence = result.core_evidence;
        Ok((
            complex_bytes(py, result.green_residue.into_iter().flatten()),
            complex_bytes(
                py,
                result
                    .current_response_residue_ohm_per_m
                    .into_iter()
                    .flatten(),
            ),
            (
                evidence.relative_boundary_defect,
                evidence.second_singular_ratio,
                evidence.relative_transversality,
            ),
            (evidence.denominator.re, evidence.denominator.im),
        ))
    }
    #[allow(clippy::type_complexity)] // Existing residue wire, qualified diagonal value.
    #[pyo3(signature = (beta, at, local_count))]
    fn coincident_residue(
        &self,
        py: Python<'_>,
        beta: (f64, f64),
        at: (usize, f64),
        local_count: Option<usize>,
    ) -> PyResult<(Py<PyBytes>, Py<PyBytes>, (f64, f64, f64), (f64, f64))> {
        let order = local_count.map_or(CoupledPoleOrder::Unresolved, CoupledPoleOrder::Count);
        let result = py
            .detach(|| {
                self.operator
                    .coincident_residue(C::new(beta.0, beta.1), order, point(at))
            })
            .map_err(|e| failure(py, e))?;
        let evidence = result.core_evidence;
        Ok((
            complex_bytes(py, result.green_residue.into_iter().flatten()),
            complex_bytes(
                py,
                result
                    .current_response_residue_ohm_per_m
                    .into_iter()
                    .flatten(),
            ),
            (
                evidence.relative_boundary_defect,
                evidence.second_singular_ratio,
                evidence.relative_transversality,
            ),
            (evidence.denominator.re, evidence.denominator.im),
        ))
    }
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    #[pyo3(signature = (beta, sources, observations, local_count, source_controls, observation_controls, max_points, declared_fixed))]
    fn project_residue(
        &self,
        py: Python<'_>,
        beta: (f64, f64),
        sources: &super::NativeSourceBasis,
        observations: &super::NativeSourceBasis,
        local_count: Option<usize>,
        source_controls: (f64, f64, usize, f64),
        observation_controls: (f64, f64, usize, f64),
        max_points: usize,
        declared_fixed: bool,
    ) -> PyResult<(
        Py<PyBytes>,
        Vec<(f64, f64, f64, usize, usize, Vec<f64>, Vec<f64>, f64, f64)>,
    )> {
        use lamina_green::{
            FixedProfileAssumption, FixedResidueProjection, ObservationBasis, ObservationProfile,
            ResidueIntegralControls, ResidueProjectionQuadrature,
        };
        if !declared_fixed {
            return Err(PyValueError::new_err(
                "explicit fixed-profile premise required",
            ));
        }
        let observations = ObservationBasis::new(
            observations
                .basis
                .profiles()
                .iter()
                .cloned()
                .map(ObservationProfile::from_dimensionless_shape)
                .collect(),
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let fixed = FixedResidueProjection::new(
            sources.basis.clone(),
            observations,
            lamina_green::Pairing::SesquilinearL2,
            FixedProfileAssumption::DeclaredSpectrallyFixed,
        );
        let controls = |(r, a, n, d)| ResidueIntegralControls {
            relative_tolerance: r,
            absolute_tolerance: a,
            max_evaluations: n,
            minimum_interval: Length::centimetres(d * 100.),
        };
        let settings = ResidueProjectionQuadrature {
            source: controls(source_controls),
            observation: controls(observation_controls),
            max_point_evaluations_per_pair: max_points,
        };
        let order = local_count.map_or(CoupledPoleOrder::Unresolved, CoupledPoleOrder::Count);
        let result = py
            .detach(|| fixed.project(&self.operator, C::new(beta.0, beta.1), order, settings))
            .map_err(|e| super::GreenProjectionFailure::new_err(e.to_string()))?;
        let info = result
            .evidence
            .iter()
            .map(|e| {
                (
                    e.observation_error_m2,
                    e.max_source_error_m,
                    e.source_error_indicator_m2,
                    e.observation_evaluations,
                    e.point_evaluations,
                    e.source_split_positions_m.clone(),
                    e.observation_split_positions_m.clone(),
                    e.maximum_boundary_defect,
                    e.minimum_transversality,
                )
            })
            .collect();
        Ok((
            complex_bytes(py, result.green_residue_m2().iter().copied()),
            info,
        ))
    }
    #[pyo3(signature = (beta, source, observer, component, local_count))]
    fn residue_factors(
        &self,
        py: Python<'_>,
        beta: (f64, f64),
        source: (usize, f64),
        observer: (usize, f64),
        component: (usize, usize),
        local_count: Option<usize>,
    ) -> PyResult<NativePhysicalResidueFactors> {
        let order = local_count.map_or(CoupledPoleOrder::Unresolved, CoupledPoleOrder::Count);
        let factors = py
            .detach(|| {
                self.operator.residue_factors(
                    C::new(beta.0, beta.1),
                    order,
                    ResidueFactorReference {
                        source: point(source),
                        observer: point(observer),
                        component: [component.0, component.1],
                    },
                )
            })
            .map_err(|e| factor_failure(py, e))?;
        Ok(NativePhysicalResidueFactors { factors })
    }
}

type FactorWire = (Py<PyBytes>, (f64, f64, f64), (f64, f64));
fn factor_wire(py: Python<'_>, factor: PhysicalResidueFactor) -> FactorWire {
    let e = factor.core_evidence;
    (
        complex_bytes(py, factor.values),
        (
            e.relative_boundary_defect,
            e.second_singular_ratio,
            e.relative_transversality,
        ),
        (e.denominator.re, e.denominator.im),
    )
}
fn factor_failure(py: Python<'_>, error: ResidueFactorError) -> PyErr {
    if let ResidueFactorError::Modal(error) = error {
        return failure(py, error);
    }
    let exception = ModalGreenFailure::new_err(error.to_string());
    let value = exception.value(py);
    let kind = match error {
        ResidueFactorError::UnresolvedReference {
            relative_pivot,
            minimum,
        } => {
            let _ = value.setattr("relative_pivot", relative_pivot);
            let _ = value.setattr("minimum", minimum);
            "factor_reference"
        }
        ResidueFactorError::UnresolvedStateReference { margin, minimum } => {
            let _ = value.setattr("state_pivot_margin", margin);
            let _ = value.setattr("minimum", minimum);
            "factor_reference"
        }
        ResidueFactorError::NotRankOne(_) => "factor_rank",
        _ => "numerics",
    };
    let _ = value.setattr("kind", kind);
    exception
}
#[pyclass(frozen)]
struct NativePhysicalResidueFactors {
    factors: PhysicalResidueFactors<AnalyticalMaterialRegion<C>>,
}
#[pymethods]
impl NativePhysicalResidueFactors {
    #[allow(clippy::too_many_arguments)]
    fn pole_subtracted(
        &self,
        py: Python<'_>,
        background: &super::NativeStack,
        sources: &super::NativeSourceBasis,
        observations: &super::NativeSourceBasis,
        source_controls: (f64, f64, usize, f64),
        observation_controls: (f64, f64, usize, f64),
        policy: (f64, f64, f64, f64),
        declared_fixed: bool,
    ) -> PyResult<NativePoleSubtracted> {
        use lamina_green::{
            FixedProfileAssumption, FixedResidueProjection, ObservationBasis, ObservationProfile,
            Pairing, PoleSubtractionControls, ResidueFactorQuadrature, ResidueIntegralControls,
        };
        if !declared_fixed {
            return Err(PyValueError::new_err(
                "explicit fixed-profile premise required",
            ));
        }
        let observations = ObservationBasis::new(
            observations
                .basis
                .profiles()
                .iter()
                .cloned()
                .map(ObservationProfile::from_dimensionless_shape)
                .collect(),
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let profiles = FixedResidueProjection::new(
            sources.basis.clone(),
            observations,
            Pairing::SesquilinearL2,
            FixedProfileAssumption::DeclaredSpectrallyFixed,
        );
        let control = |(r, a, n, d)| ResidueIntegralControls {
            relative_tolerance: r,
            absolute_tolerance: a,
            max_evaluations: n,
            minimum_interval: Length::centimetres(d * 100.),
        };
        let (r, a, c, radius) = policy;
        let operator = py
            .detach(|| {
                profiles.pole_subtracted(
                    background.prepared.clone(),
                    &self.factors,
                    background.backend,
                    ResidueFactorQuadrature {
                        source: control(source_controls),
                        observation: control(observation_controls),
                    },
                    PoleSubtractionControls {
                        relative_tolerance: r,
                        absolute_tolerance_ohm_m2: a,
                        centre_uncertainty_per_m: c,
                        radius_per_m: radius,
                    },
                )
            })
            .map_err(|e| super::GreenProjectionFailure::new_err(e.to_string()))?;
        Ok(NativePoleSubtracted { operator })
    }
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn project(
        &self,
        py: Python<'_>,
        sources: &super::NativeSourceBasis,
        observations: &super::NativeSourceBasis,
        source_controls: (f64, f64, usize, f64),
        observation_controls: (f64, f64, usize, f64),
        declared_fixed: bool,
    ) -> PyResult<(
        Py<PyBytes>,
        Py<PyBytes>,
        Vec<(f64, usize, Vec<f64>, f64, f64)>,
        Vec<(f64, usize, Vec<f64>, f64, f64)>,
        f64,
    )> {
        use lamina_green::{
            FixedProfileAssumption, FixedResidueProjection, ObservationBasis, ObservationProfile,
            ResidueCouplingEvidence, ResidueFactorQuadrature, ResidueIntegralControls,
        };
        if !declared_fixed {
            return Err(PyValueError::new_err(
                "explicit fixed-profile premise required",
            ));
        }
        let observations = ObservationBasis::new(
            observations
                .basis
                .profiles()
                .iter()
                .cloned()
                .map(ObservationProfile::from_dimensionless_shape)
                .collect(),
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let profiles = FixedResidueProjection::new(
            sources.basis.clone(),
            observations,
            lamina_green::Pairing::SesquilinearL2,
            FixedProfileAssumption::DeclaredSpectrallyFixed,
        );
        let controls = |(r, a, n, d)| ResidueIntegralControls {
            relative_tolerance: r,
            absolute_tolerance: a,
            max_evaluations: n,
            minimum_interval: Length::centimetres(d * 100.),
        };
        let settings = ResidueFactorQuadrature {
            source: controls(source_controls),
            observation: controls(observation_controls),
        };
        let result = py
            .detach(|| profiles.project_factors(&self.factors, settings))
            .map_err(|e| super::GreenProjectionFailure::new_err(e.to_string()))?;
        let wire = |e: &ResidueCouplingEvidence| {
            (
                e.estimated_error_m,
                e.evaluations,
                e.split_positions_m.clone(),
                e.maximum_boundary_defect,
                e.minimum_transversality,
            )
        };
        Ok((
            complex_bytes(py, result.source_couplings_m().iter().copied()),
            complex_bytes(py, result.observation_couplings_m().iter().copied()),
            result.source_evidence.iter().map(wire).collect(),
            result.observation_evidence.iter().map(wire).collect(),
            result.anchor_beta_per_m,
        ))
    }
    fn diagnostics(&self) -> (f64, f64, f64) {
        (
            self.factors.relative_pivot(),
            self.factors.state_pivot_margin(),
            self.factors.rank_one_defect(),
        )
    }
    fn observation(&self, py: Python<'_>, at: (usize, f64)) -> PyResult<FactorWire> {
        let f = py
            .detach(|| self.factors.observation(point(at)))
            .map_err(|e| factor_failure(py, e))?;
        Ok(factor_wire(py, f))
    }
    fn source(&self, py: Python<'_>, at: (usize, f64)) -> PyResult<FactorWire> {
        let f = py
            .detach(|| self.factors.source(point(at)))
            .map_err(|e| factor_failure(py, e))?;
        Ok(factor_wire(py, f))
    }
    #[allow(clippy::type_complexity)] // Two bulk matrices and two checked vector/evidence records.
    fn residue(
        &self,
        py: Python<'_>,
        source: (usize, f64),
        observer: (usize, f64),
    ) -> PyResult<(Py<PyBytes>, Py<PyBytes>, FactorWire, FactorWire)> {
        let r = py
            .detach(|| self.factors.residue(point(source), point(observer)))
            .map_err(|e| factor_failure(py, e))?;
        Ok((
            complex_bytes(py, r.green_residue.into_iter().flatten()),
            complex_bytes(
                py,
                r.current_response_residue_ohm_per_m.into_iter().flatten(),
            ),
            factor_wire(py, r.source),
            factor_wire(py, r.observation),
        ))
    }
    #[allow(clippy::type_complexity)] // Existing factor wire, qualified diagonal value.
    fn coincident_residue(
        &self,
        py: Python<'_>,
        at: (usize, f64),
    ) -> PyResult<(Py<PyBytes>, Py<PyBytes>, FactorWire, FactorWire)> {
        let r = py
            .detach(|| self.factors.coincident_residue(point(at)))
            .map_err(|e| factor_failure(py, e))?;
        Ok((
            complex_bytes(py, r.green_residue.into_iter().flatten()),
            complex_bytes(
                py,
                r.current_response_residue_ohm_per_m.into_iter().flatten(),
            ),
            factor_wire(py, r.source),
            factor_wire(py, r.observation),
        ))
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("ModalGreenFailure", m.py().get_type::<ModalGreenFailure>())?;
    m.add_class::<NativeModalGreen>()?;
    m.add_class::<NativePhysicalResidueFactors>()?;
    m.add_class::<NativePoleSubtracted>()?;
    Ok(())
}

#[pyclass(frozen)]
struct NativePoleSubtracted {
    operator: lamina_green::PoleSubtractedProjection,
}
#[pymethods]
impl NativePoleSubtracted {
    #[allow(clippy::type_complexity)]
    fn evaluate(
        &self,
        py: Python<'_>,
        beta: f64,
        source_controls: (f64, f64, usize, f64),
        observation_controls: (f64, f64, usize, f64),
        max_source_evaluations: usize,
    ) -> PyResult<(
        Py<PyBytes>,
        Py<PyBytes>,
        Py<PyBytes>,
        Py<PyBytes>,
        Py<PyBytes>,
        (f64, f64, (f64, f64)),
        Vec<(f64, f64, usize, usize)>,
    )> {
        let (r, a, n, d) = source_controls;
        let source = lamina_green::ProfileQuadrature {
            relative_tolerance: r,
            absolute_tolerance_v_m: a,
            max_evaluations: n,
            minimum_interval: Length::centimetres(d * 100.),
        };
        let (r, a, n, d) = observation_controls;
        let observation = lamina_green::ObservationQuadrature {
            relative_tolerance: r,
            absolute_tolerance_ohm_m2: a,
            max_evaluations: n,
            minimum_interval: Length::centimetres(d * 100.),
        };
        let result = py
            .detach(|| {
                self.operator.evaluate(
                    beta,
                    lamina_green::GreenProjectionQuadrature {
                        source,
                        observation,
                        max_source_evaluations_per_pair: max_source_evaluations,
                    },
                )
            })
            .map_err(|e| super::GreenProjectionFailure::new_err(e.to_string()))?;
        let evidence = &result.evidence;
        Ok((
            complex_bytes(py, result.direct.current_response_ohm_m2().iter().copied()),
            complex_bytes(py, result.pole_current_response_ohm_m2),
            complex_bytes(py, result.remainder_current_response_ohm_m2),
            super::real_bytes(py, evidence.cancellation_condition.iter().copied()),
            super::real_bytes(py, evidence.resolution_indicator_ohm_m2.iter().copied()),
            (
                evidence.offset_per_m,
                evidence.centre_uncertainty_per_m,
                (
                    evidence.newton_correction_per_m.re,
                    evidence.newton_correction_per_m.im,
                ),
            ),
            result
                .direct
                .evidence
                .iter()
                .map(|e| {
                    (
                        e.observation_error_ohm_m2,
                        e.source_error_indicator_ohm_m2,
                        e.observation_evaluations,
                        e.source_evaluations,
                    )
                })
                .collect(),
        ))
    }
}
