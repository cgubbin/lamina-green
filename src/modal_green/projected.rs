//! Direct weak projection of point residues. No separated factors are used.
use super::*;
use crate::{LimitSide, ObservationBasis, Pairing, SourceBasis};
use quad_rs::{FallibleIntegrable, IntegrationOutput, IntegratorConfig, integrate_real_fallible};
use std::cell::Cell;

/// Caller premise: both represented profiles are held fixed in complex beta.
/// In particular a beta-dependent conjugated observation is not holomorphic.
#[derive(Clone, Copy, Debug)]
pub enum FixedProfileAssumption {
    DeclaredSpectrallyFixed,
}

/// Distinct dimensionless roles, with independent physical reference scales
/// already applied by the caller. No Gram inverse or power normalisation.
#[derive(Clone)]
pub struct FixedResidueProjection {
    pub(super) sources: SourceBasis,
    pub(super) observations: ObservationBasis,
    pub assumption: FixedProfileAssumption,
    pub(super) pairing: Pairing,
}
#[derive(Clone, Copy, Debug)]
pub struct ResidueIntegralControls {
    pub relative_tolerance: f64,
    /// Inner integral has metres; outer integral has square metres.
    pub absolute_tolerance: f64,
    pub max_evaluations: usize,
    pub minimum_interval: Length<f64>,
}
#[derive(Clone, Copy, Debug)]
pub struct ResidueProjectionQuadrature {
    /// Absolute tolerance in metres, for a dimensionless point residue.
    pub source: ResidueIntegralControls,
    /// Absolute tolerance in square metres.
    pub observation: ResidueIntegralControls,
    pub max_point_evaluations_per_pair: usize,
}
impl Default for ResidueProjectionQuadrature {
    fn default() -> Self {
        let source = ResidueIntegralControls {
            relative_tolerance: 1e-9,
            absolute_tolerance: 1e-16,
            max_evaluations: 5000,
            minimum_interval: Length::nanometres(0.001),
        };
        Self {
            source,
            observation: ResidueIntegralControls {
                absolute_tolerance: 1e-20,
                ..source
            },
            max_point_evaluations_per_pair: 1_000_000,
        }
    }
}
#[derive(Debug, thiserror::Error)]
pub enum ResidueProjectionError {
    #[error(transparent)]
    Factor(#[from] crate::ResidueFactorError),
    #[error(transparent)]
    Modal(#[from] ModalGreenError),
    #[error(transparent)]
    Profile(#[from] DrivenError),
    #[error("invalid residue projection: {0}")]
    Invalid(&'static str),
    #[error("residue projection {0} budget exhausted")]
    Budget(&'static str),
    #[error("residue projection {role} quadrature failed: {source}")]
    Quadrature {
        role: &'static str,
        #[source]
        source: Box<quad_rs::IntegratorError<f64, ResidueProjectionError>>,
    },
    #[error("residue projection {role} did not converge: {detail}")]
    NotConverged { role: &'static str, detail: String },
    #[error("observation {observation}, source {source_index}: {error}")]
    Pair {
        observation: usize,
        source_index: usize,
        #[source]
        error: Box<ResidueProjectionError>,
    },
}
#[derive(Clone, Debug)]
pub struct ResidueProjectionEvidence {
    /// Outer GK estimate only; not a total or rigorous error bound.
    pub observation_error_m2: f64,
    pub max_source_error_m: f64,
    /// Observation support length times max sampled inner estimate; an indicator.
    pub source_error_indicator_m2: f64,
    pub observation_evaluations: usize,
    pub point_evaluations: usize,
    pub source_split_positions_m: Vec<f64>,
    pub observation_split_positions_m: Vec<f64>,
    pub maximum_boundary_defect: f64,
    pub minimum_transversality: f64,
}
#[derive(Clone, Debug)]
pub struct ProjectedResidueReference {
    shape: [usize; 2],
    matrix: Vec<C>,
    pub beta_per_m: C,
    pub k0_per_m: f64,
    pub pairing: Pairing,
    pub profile_assumption: FixedProfileAssumption,
    pub analytic_assumption: LocalAnalyticAssumption,
    pub order: CoupledPoleOrder,
    #[cfg(feature = "modal")]
    pub source_mode_point: Option<lamina_mode::ModePoint>,
    pub evidence: Vec<ResidueProjectionEvidence>,
}
impl ProjectedResidueReference {
    pub fn shape(&self) -> [usize; 2] {
        self.shape
    }
    /// Row-major weak electric residue, square metres.
    pub fn green_residue_m2(&self) -> &[C] {
        &self.matrix
    }
    pub fn current_response_residue_ohm_m(&self) -> Result<Vec<C>, ResidueProjectionError> {
        let out: Vec<C> = self
            .matrix
            .iter()
            .map(|v| C::i() * self.k0_per_m * Z0_OHM * v)
            .collect();
        if !out.iter().copied().all(finite) {
            return Err(DrivenError::NonFiniteResult.into());
        }
        Ok(out)
    }
    /// Coherent complex-linear application, without a coefficient conjugation.
    /// Unit coefficient has amperes; the weak electric residue result is V m.
    pub fn apply_current(&self, coefficients_a: &[C]) -> Result<Vec<C>, ResidueProjectionError> {
        if coefficients_a.len() != self.shape[1] || !coefficients_a.iter().copied().all(finite) {
            return Err(ResidueProjectionError::Invalid(
                "finite source coefficients matching basis required",
            ));
        }
        let out: Vec<C> = self
            .matrix
            .chunks(self.shape[1])
            .map(|r| {
                C::i()
                    * self.k0_per_m
                    * Z0_OHM
                    * r.iter().zip(coefficients_a).map(|(a, b)| a * b).sum::<C>()
            })
            .collect();
        if !out.iter().copied().all(finite) {
            return Err(DrivenError::NonFiniteResult.into());
        }
        Ok(out)
    }
}
#[derive(Clone, Default)]
struct Value(C);
impl IntegrationOutput<f64> for Value {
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
        finite(self.0)
    }
}
struct Function<F>(F);
impl<F: Fn(f64) -> Result<C, ResidueProjectionError>> FallibleIntegrable for &Function<F> {
    type Float = f64;
    type Input = f64;
    type Output = Value;
    type Error = ResidueProjectionError;
    fn fallible_integrand(&self, z: &f64) -> Result<Value, Self::Error> {
        (self.0)(*z).map(Value)
    }
}
fn check(c: ResidueIntegralControls) -> Result<(), ResidueProjectionError> {
    if !c.relative_tolerance.is_finite()
        || c.relative_tolerance < 0.
        || !c.absolute_tolerance.is_finite()
        || c.absolute_tolerance < 0.
        || c.absolute_tolerance.max(c.relative_tolerance) == 0.
        || c.max_evaluations == 0
        || !c.minimum_interval.as_centimetres().is_finite()
        || c.minimum_interval.as_centimetres() <= 0.
    {
        return Err(ResidueProjectionError::Invalid(
            "finite nonnegative tolerances and positive interval/budget required",
        ));
    }
    Ok(())
}
fn integrate(
    f: impl Fn(f64) -> Result<C, ResidueProjectionError>,
    points: &[f64],
    c: ResidueIntegralControls,
    role: &'static str,
) -> Result<(C, f64, usize), ResidueProjectionError> {
    let calls = Cell::new(0);
    let f = Function(|z| {
        if calls.get() >= c.max_evaluations {
            return Err(ResidueProjectionError::Budget(role));
        }
        calls.set(calls.get() + 1);
        f(z)
    });
    let mut tolerance = c.absolute_tolerance.max(c.relative_tolerance);
    loop {
        let config = IntegratorConfig::default()
            .with_relative_tolerance(0.)
            .with_absolute_tolerance(tolerance)
            .with_tolerance_window(1)
            .with_max_function_evalutions(c.max_evaluations)
            .with_minimum_segment_width(c.minimum_interval.as_centimetres() * 0.01);
        let result = integrate_real_fallible(&f, points.to_vec(), config).map_err(|e| {
            ResidueProjectionError::Quadrature {
                role,
                source: Box::new(e),
            }
        })?;
        if !matches!(result.termination, trellis_runner::Termination::Converged)
            || !result.error.is_finite()
        {
            return Err(ResidueProjectionError::NotConverged {
                role,
                detail: format!("{:?}, estimate {}", result.termination, result.error),
            });
        }
        let target = c
            .absolute_tolerance
            .max(c.relative_tolerance * result.integral.0.norm());
        if result.error <= target {
            return Ok((result.integral.0, result.error, calls.get()));
        }
        if target <= 0. || target >= tolerance {
            return Err(ResidueProjectionError::Invalid(
                "unresolved quadrature scale",
            ));
        }
        tolerance = target * 0.5;
    }
}
impl FixedResidueProjection {
    pub fn new(
        sources: SourceBasis,
        observations: ObservationBasis,
        pairing: Pairing,
        assumption: FixedProfileAssumption,
    ) -> Self {
        Self {
            sources,
            observations,
            assumption,
            pairing,
        }
    }
    /// Independent nested quadrature of the physical point dyad, including its
    /// qualified regular diagonal. Profiles use global z in metres, from the
    /// lower interface of the first finite layer. Only finite-layer support.
    pub fn project<M: Clone>(
        &self,
        context: &GuidedBetaGreen<M>,
        beta: C,
        order: CoupledPoleOrder,
        settings: ResidueProjectionQuadrature,
    ) -> Result<ProjectedResidueReference, ResidueProjectionError>
    where
        J: TensorConstitutiveLift<ComplexPlane, M>,
    {
        check(settings.source)?;
        check(settings.observation)?;
        if settings.max_point_evaluations_per_pair == 0 {
            return Err(ResidueProjectionError::Invalid(
                "positive point budget required",
            ));
        }
        let mut interfaces = vec![0.];
        for h in &context.layers {
            interfaces.push(interfaces.last().unwrap() + h.width_cm * 0.01)
        }
        let split = |p: &crate::VerticalCurrent<'_>| -> Result<Vec<f64>, ResidueProjectionError> {
            let [lo, hi] = p.support.map(|z| z.as_centimetres() * 0.01);
            if lo < 0. || hi > *interfaces.last().unwrap() {
                return Err(ResidueProjectionError::Invalid(
                    "profiles must have finite-layer support",
                ));
            }
            let mut out = vec![lo, hi];
            out.extend(p.discontinuities.iter().map(|z| z.as_centimetres() * 0.01));
            out.extend(interfaces.iter().copied().filter(|z| lo < *z && *z < hi));
            out.sort_by(f64::total_cmp);
            out.dedup();
            Ok(out)
        };
        let point = |z: f64| -> Result<LayerPoint, ResidueProjectionError> {
            let n = interfaces.partition_point(|x| *x < z);
            if n == 0 || n >= interfaces.len() || z == interfaces[n] {
                return Err(ResidueProjectionError::Invalid(
                    "quadrature sampled a material interface",
                ));
            }
            Ok(LayerPoint::new(
                n - 1,
                Length::centimetres((z - interfaces[n - 1]) * 100.),
            ))
        };
        let size = self
            .observations
            .len()
            .checked_mul(self.sources.len())
            .ok_or(ResidueProjectionError::Invalid("matrix capacity overflow"))?;
        let mut matrix = Vec::new();
        let mut evidence = Vec::new();
        matrix
            .try_reserve_exact(size)
            .map_err(|_| ResidueProjectionError::Invalid("matrix allocation failed"))?;
        evidence
            .try_reserve_exact(size)
            .map_err(|_| ResidueProjectionError::Invalid("evidence allocation failed"))?;
        for (m, o) in self.observations.profiles().iter().enumerate() {
            let op = o.dimensionless_shape().unit_current();
            let outer = split(&op)?;
            for (n, s) in self.sources.profiles().iter().enumerate() {
                let pair = || -> Result<(C, ResidueProjectionEvidence), ResidueProjectionError> {
                    let sp = s.unit_current();
                    let inner = split(&sp)?;
                    let count = Cell::new(0);
                    let max_error = Cell::new(0_f64);
                    let defect = Cell::new(0_f64);
                    let transversality = Cell::new(f64::INFINITY);
                    let (value, error, outer_calls) = integrate(
                        |zo| {
                            let observation = point(zo)?;
                            let phi =
                                o.evaluate(Length::centimetres(zo * 100.), LimitSide::Above)?;
                            let (value, error, _) = integrate(
                                |zs| {
                                    if count.get() >= settings.max_point_evaluations_per_pair {
                                        return Err(ResidueProjectionError::Budget("point"));
                                    }
                                    count.set(count.get() + 1);
                                    let source = point(zs)?;
                                    let r = if source.layer == observation.layer
                                        && source.depth == observation.depth
                                    {
                                        context.coincident_residue(beta, order, source)?
                                    } else {
                                        context.residue(beta, order, source, observation)?
                                    };
                                    defect.set(
                                        defect.get().max(r.core_evidence.relative_boundary_defect),
                                    );
                                    transversality.set(
                                        transversality
                                            .get()
                                            .min(r.core_evidence.relative_transversality),
                                    );
                                    let psi = (sp.sample)(
                                        Length::centimetres(zs * 100.),
                                        LimitSide::Above,
                                    )?;
                                    if !psi.iter().copied().all(finite) {
                                        return Err(DrivenError::NonFiniteResult.into());
                                    }
                                    Ok((0..3)
                                        .flat_map(|i| (0..3).map(move |j| (i, j)))
                                        .map(|(i, j)| {
                                            phi[i].conj() * r.green_residue[i][j] * psi[j]
                                        })
                                        .sum())
                                },
                                &inner,
                                settings.source,
                                "source",
                            )?;
                            max_error.set(max_error.get().max(error));
                            Ok(value)
                        },
                        &outer,
                        settings.observation,
                        "observation",
                    )?;
                    Ok((
                        value,
                        ResidueProjectionEvidence {
                            observation_error_m2: error,
                            max_source_error_m: max_error.get(),
                            source_error_indicator_m2: (outer.last().unwrap() - outer[0])
                                * max_error.get(),
                            observation_evaluations: outer_calls,
                            point_evaluations: count.get(),
                            source_split_positions_m: inner,
                            observation_split_positions_m: outer.clone(),
                            maximum_boundary_defect: defect.get(),
                            minimum_transversality: transversality.get(),
                        },
                    ))
                };
                let (v, e) = pair().map_err(|error| ResidueProjectionError::Pair {
                    observation: m,
                    source_index: n,
                    error: Box::new(error),
                })?;
                matrix.push(v);
                evidence.push(e);
            }
        }
        Ok(ProjectedResidueReference {
            shape: [self.observations.len(), self.sources.len()],
            matrix,
            beta_per_m: beta,
            k0_per_m: context.k0_per_m(),
            pairing: self.pairing,
            profile_assumption: self.assumption,
            analytic_assumption: context.assumption,
            order,
            #[cfg(feature = "modal")]
            source_mode_point: context.source_mode_point.clone(),
            evidence,
        })
    }
}

mod factorised;
pub use factorised::{ProjectedResidueFactors, ResidueCouplingEvidence, ResidueFactorQuadrature};
