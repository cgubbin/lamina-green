//! Continuous electric Green weak projection, without a modal expansion.
//! Shapes are dimensionless. K=i omega mu0 G has ohm m²; G has m³.
use crate::{
    CompiledBackground, Complex as C, DrivenError, Length, LimitSide, ProfileError,
    ProfileQuadrature, SourceBasis, SourceProfile,
};
use quad_rs::{
    FallibleIntegrable, IntegrationOutput, IntegratorConfig, IntegratorError,
    integrate_real_fallible,
};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;

/// Observation weights, independent of an electric-current source profile.
#[derive(Clone)]
pub struct ObservationProfile {
    shape: SourceProfile,
}
impl ObservationProfile {
    pub(crate) fn dimensionless_shape(&self) -> &SourceProfile {
        &self.shape
    }
    /// Explicit role conversion of an already dimensionless shape. No normalisation.
    pub fn from_dimensionless_shape(shape: SourceProfile) -> Self {
        Self { shape }
    }
    pub fn new(
        support: [Length<f64>; 2],
        breaks: Vec<Length<f64>>,
        sample: impl Fn(Length<f64>, LimitSide) -> Result<[C; 3], DrivenError> + Send + Sync + 'static,
    ) -> Result<Self, DrivenError> {
        Ok(Self {
            shape: SourceProfile::new(support, breaks, sample)?,
        })
    }
    pub fn piecewise_linear(
        knots: Vec<Length<f64>>,
        values: Vec<[C; 3]>,
    ) -> Result<Self, DrivenError> {
        Ok(Self {
            shape: SourceProfile::piecewise_linear(knots, values)?,
        })
    }
    /// Directed adjacent pieces and zero gaps, with the source interpolator's semantics.
    #[allow(clippy::type_complexity)]
    pub fn piecewise_linear_segments(
        segments: Vec<(Vec<Length<f64>>, Vec<[C; 3]>)>,
    ) -> Result<Self, DrivenError> {
        Ok(Self {
            shape: SourceProfile::piecewise_linear_segments(segments)?,
        })
    }
    pub fn evaluate(&self, z: Length<f64>, side: LimitSide) -> Result<[C; 3], DrivenError> {
        let p = self.shape.unit_current();
        let x = z.as_centimetres();
        let [lo, hi] = p.support.map(|v| v.as_centimetres());
        if !x.is_finite() {
            return Err(DrivenError::InvalidInput(
                "nonfinite observation coordinate",
            ));
        }
        if x < lo
            || x > hi
            || (x == lo && matches!(side, LimitSide::Below))
            || (x == hi && matches!(side, LimitSide::Above))
        {
            return Ok([C::new(0., 0.); 3]);
        }
        let v = (p.sample)(z, side)?;
        if !v.iter().all(|v| v.re.is_finite() && v.im.is_finite()) {
            return Err(DrivenError::NonFiniteResult);
        }
        Ok(v)
    }
}
#[derive(Clone)]
pub struct ObservationBasis {
    profiles: Vec<ObservationProfile>,
}
impl ObservationBasis {
    pub(crate) fn profiles(&self) -> &[ObservationProfile] {
        &self.profiles
    }
    pub fn new(profiles: Vec<ObservationProfile>) -> Result<Self, DrivenError> {
        if profiles.is_empty() {
            return Err(DrivenError::InvalidInput(
                "observation collection must be nonempty",
            ));
        }
        Ok(Self { profiles })
    }
    pub fn len(&self) -> usize {
        self.profiles.len()
    }
    pub fn is_empty(&self) -> bool {
        self.profiles.is_empty()
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pairing {
    SesquilinearL2,
}
#[derive(Clone, Copy, Debug)]
pub struct ObservationQuadrature {
    pub relative_tolerance: f64,
    pub absolute_tolerance_ohm_m2: f64,
    pub max_evaluations: usize,
    pub minimum_interval: Length<f64>,
}
impl Default for ObservationQuadrature {
    fn default() -> Self {
        Self {
            relative_tolerance: 1e-7,
            absolute_tolerance_ohm_m2: 1e-20,
            max_evaluations: 2000,
            minimum_interval: Length::nanometres(0.001),
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct GreenProjectionQuadrature {
    pub source: ProfileQuadrature,
    pub observation: ObservationQuadrature,
    /// Shared source-quadrature callback budget for each observation/source pair.
    pub max_source_evaluations_per_pair: usize,
}
impl Default for GreenProjectionQuadrature {
    fn default() -> Self {
        Self {
            source: ProfileQuadrature::default(),
            observation: ObservationQuadrature::default(),
            max_source_evaluations_per_pair: 1_000_000,
        }
    }
}
#[derive(Debug, thiserror::Error)]
pub enum GreenIntegrandError {
    #[error(transparent)]
    Field(#[from] ProfileError),
    #[error(transparent)]
    Shape(#[from] DrivenError),
    #[error("projection {kind} callback budget exhausted at {limit}")]
    Budget { kind: &'static str, limit: usize },
}
#[derive(Debug, thiserror::Error)]
pub enum GreenProjectionError {
    #[error(transparent)]
    Source(#[from] DrivenError),
    #[error("invalid Green projection settings: {0}")]
    InvalidSettings(&'static str),
    #[error("projected Green capacity overflow")]
    Capacity,
    #[error("observation {observation_index}, source {source_index}: {source}")]
    Pair {
        observation_index: usize,
        source_index: usize,
        #[source]
        source: Box<GreenProjectionError>,
    },
    #[error("continuous observation quadrature failed")]
    Quadrature(#[source] Box<IntegratorError<f64, GreenIntegrandError>>),
    #[error(
        "observation quadrature did not converge: {reason}; estimate {estimated_error_ohm_m2:e}"
    )]
    NotConverged {
        reason: String,
        estimated_error_ohm_m2: f64,
    },
}
#[derive(Clone, Debug)]
pub struct GreenProjectionEvidence {
    /// Outer GK estimate for the represented nested integrand, not a total error bound.
    pub observation_error_ohm_m2: f64,
    pub observation_evaluations: usize,
    pub source_evaluations: usize,
    pub reused_field_samples: usize,
    pub max_source_field_error_v_m: f64,
    /// Support length times max sampled weighted inner error; an indicator, not a bound.
    pub source_error_indicator_ohm_m2: f64,
    pub observation_split_positions_m: Vec<f64>,
    pub attenuation_underflow_possible: bool,
    /// The retained profile application API does not expose successful matching margins.
    pub minimum_matching_margin: Option<f64>,
}
#[derive(Clone, Debug)]
pub struct ProjectedElectricGreen {
    observations: usize,
    sources: usize,
    k: Vec<C>,
    prefactor: C,
    pub pairing: Pairing,
    /// Row-major per-pair evidence in the same order as the matrix.
    pub evidence: Vec<GreenProjectionEvidence>,
}
impl ProjectedElectricGreen {
    pub fn shape(&self) -> [usize; 2] {
        [self.observations, self.sources]
    }
    /// Row-major K=i omega mu0 G, not a power kernel.
    pub fn current_response_ohm_m2(&self) -> &[C] {
        &self.k
    }
    /// Explicit optional allocation of the electric Green weak matrix, m³.
    pub fn green_matrix_m3(&self) -> Result<Vec<C>, DrivenError> {
        let matrix: Vec<C> = self.k.iter().map(|v| *v / self.prefactor).collect();
        if !matrix.iter().all(|v| v.re.is_finite() && v.im.is_finite()) {
            return Err(DrivenError::NonFiniteResult);
        }
        Ok(matrix)
    }
    /// Paired electric response in V m² for Fourier coefficients in A.
    pub fn apply(&self, q_fourier_a: &[C]) -> Result<Vec<C>, DrivenError> {
        if q_fourier_a.len() != self.sources
            || !q_fourier_a
                .iter()
                .all(|v| v.re.is_finite() && v.im.is_finite())
        {
            return Err(DrivenError::InvalidInput(
                "finite coefficients matching source count required",
            ));
        }
        let out: Vec<C> = self
            .k
            .chunks_exact(self.sources)
            .map(|row| row.iter().zip(q_fourier_a).map(|(a, b)| a * b).sum())
            .collect();
        if !out.iter().all(|v| v.re.is_finite() && v.im.is_finite()) {
            return Err(DrivenError::NonFiniteResult);
        }
        Ok(out)
    }
}
#[derive(Clone, Default)]
struct Scalar(C);
impl IntegrationOutput<f64> for Scalar {
    type Float = f64;
    fn add(&self, b: &Self) -> Self {
        Self(self.0 + b.0)
    }
    fn sub(&self, b: &Self) -> Self {
        Self(self.0 - b.0)
    }
    fn mul_scalar(&self, s: &f64) -> Self {
        Self(self.0 * s)
    }
    fn modulus(&self) -> f64 {
        self.0.norm()
    }
    fn max_component(&self) -> f64 {
        self.0.norm()
    }
    fn mean_component(&self) -> f64 {
        self.0.norm()
    }
    fn is_finite(&self) -> bool {
        self.0.re.is_finite() && self.0.im.is_finite()
    }
}
#[derive(Clone, Copy)]
struct CachedField {
    electric: [C; 3],
    error: f64,
    underflow: bool,
}

struct Integrand<'a> {
    background: &'a CompiledBackground,
    source: &'a SourceProfile,
    observation: &'a ObservationProfile,
    settings: GreenProjectionQuadrature,
    calls: Cell<usize>,
    source_calls: Cell<usize>,
    max_inner: Cell<f64>,
    max_weighted_inner: Cell<f64>,
    underflow: Cell<bool>,
    cache: &'a RefCell<HashMap<u64, CachedField>>,
    reused: Cell<usize>,
}
impl FallibleIntegrable for &Integrand<'_> {
    type Float = f64;
    type Input = f64;
    type Output = Scalar;
    type Error = GreenIntegrandError;
    fn fallible_integrand(&self, z: &f64) -> Result<Scalar, Self::Error> {
        let limit = self.settings.observation.max_evaluations;
        if self.calls.get() >= limit {
            return Err(GreenIntegrandError::Budget {
                kind: "observation",
                limit,
            });
        }
        self.calls.set(self.calls.get() + 1);
        let at = Length::centimetres(*z * 100.);
        let weight = self.observation.evaluate(at, LimitSide::Above)?;
        if weight.iter().all(|v| *v == C::new(0., 0.)) {
            return Ok(Scalar(C::new(0., 0.)));
        }
        let cached = self.cache.borrow().get(&z.to_bits()).copied();
        let field = if let Some(value) = cached {
            self.reused.set(self.reused.get() + 1);
            value
        } else {
            let limit = self.settings.max_source_evaluations_per_pair;
            let remaining = limit.saturating_sub(self.source_calls.get());
            if remaining == 0 {
                return Err(GreenIntegrandError::Budget {
                    kind: "source",
                    limit,
                });
            }
            let source_settings = ProfileQuadrature {
                max_evaluations: self.settings.source.max_evaluations.min(remaining),
                ..self.settings.source
            };
            let field = self
                .background
                .spectral_green()
                .apply_current_profile_limit(
                    &self.source.unit_current(),
                    at,
                    LimitSide::Above,
                    source_settings,
                )?;
            self.source_calls
                .set(self.source_calls.get() + field.quadrature_evaluations);
            let value = CachedField {
                electric: field.fields.electric_fourier_v_m,
                error: field.estimated_quadrature_error_v_m,
                underflow: field.fields.attenuation_underflow_possible,
            };
            // Exact-coordinate reuse for this one source and compiled background.
            // Bounded working storage; no interpolated field cache or grid.
            let mut cache = self.cache.borrow_mut();
            if cache.len() < 4096 && cache.try_reserve(1).is_ok() {
                cache.insert(z.to_bits(), value);
            }
            value
        };
        self.max_inner.set(self.max_inner.get().max(field.error));
        let weight_norm: f64 = weight.iter().map(|v| v.norm()).sum();
        if !weight_norm.is_finite() || !(weight_norm * field.error).is_finite() {
            return Err(DrivenError::NonFiniteResult.into());
        }
        self.max_weighted_inner
            .set(self.max_weighted_inner.get().max(weight_norm * field.error));
        self.underflow.set(self.underflow.get() || field.underflow);
        Ok(Scalar(
            (0..3).map(|j| weight[j].conj() * field.electric[j]).sum(),
        ))
    }
}
impl CompiledBackground {
    pub fn project_electric_green(
        &self,
        sources: &SourceBasis,
        observations: &ObservationBasis,
        pairing: Pairing,
        settings: GreenProjectionQuadrature,
    ) -> Result<ProjectedElectricGreen, GreenProjectionError> {
        let inner = settings.source;
        if !inner.relative_tolerance.is_finite()
            || inner.relative_tolerance < 0.
            || !inner.absolute_tolerance_v_m.is_finite()
            || inner.absolute_tolerance_v_m < 0.
            || (inner.relative_tolerance == 0. && inner.absolute_tolerance_v_m == 0.)
            || inner.max_evaluations == 0
            || !inner.minimum_interval.as_centimetres().is_finite()
            || inner.minimum_interval.as_centimetres() <= 0.
        {
            return Err(GreenProjectionError::InvalidSettings(
                "invalid source quadrature controls",
            ));
        }
        let controls = settings.observation;
        if !controls.relative_tolerance.is_finite()
            || controls.relative_tolerance < 0.
            || !controls.absolute_tolerance_ohm_m2.is_finite()
            || controls.absolute_tolerance_ohm_m2 < 0.
            || (controls.relative_tolerance == 0. && controls.absolute_tolerance_ohm_m2 == 0.)
            || controls.max_evaluations == 0
            || settings.max_source_evaluations_per_pair == 0
            || !controls.minimum_interval.as_centimetres().is_finite()
            || controls.minimum_interval.as_centimetres() <= 0.
        {
            return Err(GreenProjectionError::InvalidSettings(
                "finite nonnegative tolerances and positive budgets/interval required",
            ));
        }
        let count = observations
            .len()
            .checked_mul(sources.len())
            .ok_or(GreenProjectionError::Capacity)?;
        let mut matrix = Vec::new();
        let mut evidence = Vec::new();
        matrix
            .try_reserve_exact(count)
            .map_err(|_| GreenProjectionError::Capacity)?;
        evidence
            .try_reserve_exact(count)
            .map_err(|_| GreenProjectionError::Capacity)?;
        matrix.resize(count, C::new(0., 0.));
        evidence.resize(count, None);
        for (n, source) in sources.profiles().iter().enumerate() {
            let cache = RefCell::new(HashMap::new());
            for (m, observation) in observations.profiles.iter().enumerate() {
                let pair = || -> Result<(C, GreenProjectionEvidence), GreenProjectionError> {
                    let profile = observation.shape.unit_current();
                    let [lo, hi] = profile.support.map(|v| v.as_centimetres() * 0.01);
                    let current = source.unit_current();
                    let mut points = vec![lo, hi];
                    points.extend(
                        profile
                            .discontinuities
                            .iter()
                            .chain(current.discontinuities)
                            .chain(current.support.iter())
                            .map(|v| v.as_centimetres() * 0.01)
                            .filter(|v| lo < *v && *v < hi),
                    );
                    points.extend(
                        self.interface_positions_m()
                            .iter()
                            .copied()
                            .filter(|v| lo < *v && *v < hi),
                    );
                    points.sort_by(f64::total_cmp);
                    points.dedup();
                    let f = Integrand {
                        background: self,
                        source,
                        observation,
                        settings,
                        calls: Cell::new(0),
                        source_calls: Cell::new(0),
                        max_inner: Cell::new(0.),
                        max_weighted_inner: Cell::new(0.),
                        underflow: Cell::new(false),
                        cache: &cache,
                        reused: Cell::new(0),
                    };
                    let mut tolerance = controls
                        .absolute_tolerance_ohm_m2
                        .max(controls.relative_tolerance);
                    let result = loop {
                        let config = IntegratorConfig::default()
                            .with_relative_tolerance(0.)
                            .with_absolute_tolerance(tolerance)
                            .with_tolerance_window(1)
                            .with_minimum_segment_width(
                                controls.minimum_interval.as_centimetres() * 0.01,
                            )
                            .with_max_function_evalutions(controls.max_evaluations);
                        let result = integrate_real_fallible(&f, points.clone(), config)
                            .map_err(|e| GreenProjectionError::Quadrature(Box::new(e)))?;
                        if !matches!(result.termination, trellis_runner::Termination::Converged)
                            || !result.error.is_finite()
                        {
                            return Err(GreenProjectionError::NotConverged {
                                reason: format!("{:?}", result.termination),
                                estimated_error_ohm_m2: result.error,
                            });
                        }
                        let target = controls
                            .absolute_tolerance_ohm_m2
                            .max(controls.relative_tolerance * result.integral.0.norm());
                        if result.error <= target {
                            break result;
                        }
                        if target <= 0. || target >= tolerance {
                            return Err(GreenProjectionError::NotConverged {
                                reason: "unresolved relative scale".into(),
                                estimated_error_ohm_m2: result.error,
                            });
                        }
                        tolerance = target * 0.5;
                    };
                    if !((hi - lo) * f.max_weighted_inner.get()).is_finite() {
                        return Err(DrivenError::NonFiniteResult.into());
                    }
                    Ok((
                        result.integral.0,
                        GreenProjectionEvidence {
                            observation_error_ohm_m2: result.error,
                            observation_evaluations: f.calls.get(),
                            source_evaluations: f.source_calls.get(),
                            reused_field_samples: f.reused.get(),
                            max_source_field_error_v_m: f.max_inner.get(),
                            source_error_indicator_ohm_m2: (hi - lo) * f.max_weighted_inner.get(),
                            observation_split_positions_m: points,
                            attenuation_underflow_possible: f.underflow.get(),
                            minimum_matching_margin: None,
                        },
                    ))
                };
                let (value, info) = pair().map_err(|source| GreenProjectionError::Pair {
                    observation_index: m,
                    source_index: n,
                    source: Box::new(source),
                })?;
                if !value.re.is_finite() || !value.im.is_finite() {
                    return Err(DrivenError::NonFiniteResult.into());
                }
                let index = m * sources.len() + n;
                matrix[index] = value;
                evidence[index] = Some(info);
            }
        }
        Ok(ProjectedElectricGreen {
            observations: observations.len(),
            sources: sources.len(),
            k: matrix,
            prefactor: self.spectral_green().electric_prefactor(),
            pairing,
            evidence: evidence
                .into_iter()
                .map(|e| e.expect("every successful projection pair has evidence"))
                .collect(),
        })
    }
}

/// Coefficient-specific weak response, without assembling an M by N matrix.
#[derive(Clone, Debug)]
pub struct PairedElectricResponse {
    pub electric_v_m2: Vec<C>,
    pub evidence: Vec<GreenProjectionEvidence>,
}
impl CompiledBackground {
    /// Integrate a coherent Fourier current directly. O(M) result storage.
    /// This performs new field solves; use a projected matrix for repeated q.
    pub fn apply_electric_projected(
        &self,
        sources: &SourceBasis,
        observations: &ObservationBasis,
        q_fourier_a: &[C],
        pairing: Pairing,
        settings: GreenProjectionQuadrature,
    ) -> Result<PairedElectricResponse, GreenProjectionError> {
        if q_fourier_a.len() != sources.len()
            || !q_fourier_a
                .iter()
                .all(|v| v.re.is_finite() && v.im.is_finite())
        {
            return Err(DrivenError::InvalidInput(
                "finite coefficients matching source count required",
            )
            .into());
        }
        let profiles = sources.profiles().to_vec();
        let mut lower = f64::INFINITY;
        let mut upper = f64::NEG_INFINITY;
        let mut breaks = Vec::new();
        for profile in &profiles {
            let current = profile.unit_current();
            lower = lower.min(current.support[0].as_centimetres());
            upper = upper.max(current.support[1].as_centimetres());
            breaks.extend(
                current
                    .support
                    .iter()
                    .chain(current.discontinuities)
                    .map(|z| z.as_centimetres()),
            );
        }
        breaks.retain(|v| lower < *v && *v < upper);
        breaks.sort_by(f64::total_cmp);
        breaks.dedup();
        let q = q_fourier_a.to_vec();
        // q numerical values are referenced to 1 A. The combined dimensionless
        // shape at that reference gives the actual Fourier current on unit apply.
        let combined = SourceProfile::new(
            [Length::centimetres(lower), Length::centimetres(upper)],
            breaks.into_iter().map(Length::centimetres).collect(),
            move |z, side| {
                let mut value = [C::new(0., 0.); 3];
                let x = z.as_centimetres();
                for (profile, q) in profiles.iter().zip(&q) {
                    let current = profile.unit_current();
                    let [lo, hi] = current.support.map(|v| v.as_centimetres());
                    if x < lo
                        || x > hi
                        || (x == lo && matches!(side, LimitSide::Below))
                        || (x == hi && matches!(side, LimitSide::Above))
                    {
                        continue;
                    }
                    let v = (current.sample)(z, side)?;
                    for i in 0..3 {
                        value[i] += v[i] * q;
                    }
                }
                if !value.iter().all(|v| v.re.is_finite() && v.im.is_finite()) {
                    return Err(DrivenError::NonFiniteResult);
                }
                Ok(value)
            },
        )?;
        let matrix = self.project_electric_green(
            &SourceBasis::new(vec![combined])?,
            observations,
            pairing,
            settings,
        )?;
        Ok(PairedElectricResponse {
            electric_v_m2: matrix.apply(&[C::new(1., 0.)])?,
            evidence: matrix.evidence,
        })
    }
}
