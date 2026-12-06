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
    ModalGreenError, PlanarBackend,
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
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("ModalGreenFailure", m.py().get_type::<ModalGreenFailure>())?;
    m.add_class::<NativeModalGreen>()?;
    Ok(())
}
