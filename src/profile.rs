//! Fallible continuous vertical-current application. No planar discretisation.
use crate::{
    CompiledBackground, Complex as C, DrivenError, FieldSample, Length, LimitSide, Z0_OHM,
};
use quad_rs::{
    FallibleIntegrable, IntegrationOutput, IntegratorConfig, IntegratorError,
    integrate_real_fallible,
};
use std::cell::Cell;

/// Fourier volume-current profile `Jhat(z)` in amperes, zero outside finite support.
/// Declare internal discontinuities; material interfaces are split automatically.
/// Limits at discontinuities use the supplied directed side. No source delta is
/// inferred from a sampled profile or its support boundary.
pub struct VerticalCurrent<'a> {
    pub support: [Length<f64>; 2],
    pub discontinuities: &'a [Length<f64>],
    pub sample: &'a (dyn Fn(Length<f64>, LimitSide) -> Result<[C; 3], DrivenError> + Sync),
}

#[derive(Clone, Copy, Debug)]
pub struct ProfileQuadrature {
    pub relative_tolerance: f64,
    /// Tolerance in the common (Ehat,Z0 Hhat) [V m] maximum-component norm.
    pub absolute_tolerance_v_m: f64,
    pub max_evaluations: usize,
    pub minimum_interval: Length<f64>,
}
impl Default for ProfileQuadrature {
    fn default() -> Self {
        Self {
            relative_tolerance: 1e-8,
            absolute_tolerance_v_m: 1e-14,
            max_evaluations: 5000,
            minimum_interval: Length::nanometres(0.001),
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ProfileIntegrandError {
    #[error(transparent)]
    Source(#[from] DrivenError),
    #[error("quadrature callback budget exhausted at {limit} evaluations")]
    Budget { limit: usize },
}
#[derive(Debug, thiserror::Error)]
pub enum ProfileError {
    #[error(transparent)]
    Source(#[from] DrivenError),
    #[error("one-sided limit required at a profile or material boundary")]
    LimitRequired,
    #[error("invalid profile quadrature settings or support: {0}")]
    InvalidInput(&'static str),
    #[error("continuous source quadrature failed")]
    Quadrature(#[source] Box<IntegratorError<f64, ProfileIntegrandError>>),
    #[error(
        "quadrature did not meet the declared tolerance: {reason}; estimate {estimated_error_v_m:e}"
    )]
    NotConverged {
        reason: String,
        estimated_error_v_m: f64,
        evaluations: usize,
    },
}

#[derive(Clone, Debug)]
pub struct ProfileFields {
    /// Total finite field, including the analytically applied local contact term.
    pub fields: FieldSample,
    pub contact_electric_fourier_v_m: [C; 3],
    /// Gauss-Kronrod estimate, not a rigorous physical/model error bound.
    pub estimated_quadrature_error_v_m: f64,
    pub quadrature_evaluations: usize,
    pub refinements: usize,
    pub split_positions_m: Vec<f64>,
}

// A small output adapter for quad-rs. E and impedance-scaled H have the same
// units. The integration algorithm and error estimation remain wholly quad-rs.
#[derive(Clone, Default)]
struct Six([C; 6]);
impl IntegrationOutput<f64> for Six {
    type Float = f64;
    fn add(&self, b: &Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] + b.0[i]))
    }
    fn sub(&self, b: &Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] - b.0[i]))
    }
    fn mul_scalar(&self, s: &f64) -> Self {
        Self(self.0.map(|v| v * s))
    }
    fn modulus(&self) -> f64 {
        self.max_component()
    }
    fn is_finite(&self) -> bool {
        self.0.iter().all(|v| v.re.is_finite() && v.im.is_finite())
    }
    fn max_component(&self) -> f64 {
        self.0.iter().map(|v| v.norm()).fold(0., f64::max)
    }
    fn mean_component(&self) -> f64 {
        self.0.iter().map(|v| v.norm()).sum::<f64>() / 6.
    }
}

struct Integrand<'a, 'p> {
    background: &'a CompiledBackground,
    current: &'a VerticalCurrent<'p>,
    observation: f64,
    side: LimitSide,
    calls: Cell<usize>,
    limit: usize,
    underflow: Cell<bool>,
}
impl FallibleIntegrable for Integrand<'_, '_> {
    type Float = f64;
    type Input = f64;
    type Output = Six;
    type Error = ProfileIntegrandError;
    fn fallible_integrand(&self, z: &f64) -> Result<Six, Self::Error> {
        if self.calls.get() >= self.limit {
            return Err(ProfileIntegrandError::Budget { limit: self.limit });
        }
        self.calls.set(self.calls.get() + 1);
        let position = Length::centimetres(*z * 100.);
        let current = (self.current.sample)(position, LimitSide::Above)?;
        // Linear point-response kernel times current density; quad-rs supplies
        // dz in metres, converting this field-density integrand to Ehat/Hhat.
        let point = self.background.electric_point(position, current)?;
        let f = point.field_limit(Length::centimetres(self.observation * 100.), self.side)?;
        self.underflow
            .set(self.underflow.get() || f.attenuation_underflow_possible);
        Ok(Six(std::array::from_fn(|i| {
            if i < 3 {
                f.electric_fourier_v_m[i]
            } else {
                Z0_OHM * f.magnetic_fourier_a_m[i - 3]
            }
        })))
    }
}

impl CompiledBackground {
    pub fn apply_profile(
        &self,
        current: &VerticalCurrent<'_>,
        observation: Length<f64>,
        settings: ProfileQuadrature,
    ) -> Result<ProfileFields, ProfileError> {
        let z = observation.as_centimetres() * 0.01;
        let boundary = current
            .support
            .iter()
            .chain(current.discontinuities.iter())
            .any(|v| v.as_centimetres() * 0.01 == z);
        if boundary || self.interface(z) {
            return Err(ProfileError::LimitRequired);
        }
        self.apply_profile_limit(current, observation, LimitSide::Above, settings)
    }
    pub fn apply_profile_limit(
        &self,
        current: &VerticalCurrent<'_>,
        observation: Length<f64>,
        side: LimitSide,
        settings: ProfileQuadrature,
    ) -> Result<ProfileFields, ProfileError> {
        let z = observation.as_centimetres() * 0.01;
        let [lo, hi] = current.support.map(|v| v.as_centimetres() * 0.01);
        let minimum = settings.minimum_interval.as_centimetres() * 0.01;
        if !z.is_finite()
            || !lo.is_finite()
            || !hi.is_finite()
            || lo >= hi
            || !(hi - lo).is_finite()
        {
            return Err(ProfileError::InvalidInput(
                "finite ordered support and observation required",
            ));
        }
        if !settings.relative_tolerance.is_finite()
            || !settings.absolute_tolerance_v_m.is_finite()
            || settings.relative_tolerance < 0.
            || settings.absolute_tolerance_v_m < 0.
            || (settings.relative_tolerance == 0. && settings.absolute_tolerance_v_m == 0.)
            || settings.max_evaluations == 0
            || !minimum.is_finite()
            || minimum <= 0.
        {
            return Err(ProfileError::InvalidInput(
                "finite nonnegative tolerances, positive budget/interval required",
            ));
        }
        let breaks: Vec<_> = current
            .discontinuities
            .iter()
            .map(|v| v.as_centimetres() * 0.01)
            .collect();
        if breaks
            .iter()
            .any(|v| !v.is_finite() || *v <= lo || *v >= hi)
            || breaks.windows(2).any(|v| v[0] >= v[1])
        {
            return Err(ProfileError::InvalidInput(
                "profile discontinuities must be strictly ordered inside support",
            ));
        }
        let mut points = vec![lo, hi];
        points.extend(breaks);
        points.extend(
            self.interface_positions_m()
                .iter()
                .copied()
                .filter(|v| lo < *v && *v < hi),
        );
        if lo < z && z < hi {
            points.push(z);
        }
        points.sort_by(f64::total_cmp);
        points.dedup();
        let integrand = Integrand {
            background: self,
            current,
            observation: z,
            side,
            calls: Cell::new(0),
            limit: settings.max_evaluations,
            underflow: Cell::new(false),
        };
        // Borrowing keeps per-evaluation diagnostic state available afterwards.
        struct Borrowed<'a, 'b, 'p>(&'a Integrand<'b, 'p>);
        impl FallibleIntegrable for Borrowed<'_, '_, '_> {
            type Float = f64;
            type Input = f64;
            type Output = Six;
            type Error = ProfileIntegrandError;
            fn fallible_integrand(&self, z: &f64) -> Result<Six, Self::Error> {
                self.0.fallible_integrand(z)
            }
        }
        // quad-rs 0.4 normalises relative error by max(mean_component, 1).
        // Use its absolute controller to enforce our SI max-component norm.
        // Every pass shares the callback budget, including discarded pilot work.
        let mut tolerance = settings
            .absolute_tolerance_v_m
            .max(settings.relative_tolerance);
        let mut refinements = 0;
        let result = loop {
            let config = IntegratorConfig::default()
                .with_relative_tolerance(0.)
                .with_absolute_tolerance(tolerance)
                .with_tolerance_window(1)
                .with_minimum_segment_width(minimum)
                .with_max_function_evalutions(settings.max_evaluations);
            let result = integrate_real_fallible(Borrowed(&integrand), points.clone(), config)
                .map_err(|e| ProfileError::Quadrature(Box::new(e)))?;
            refinements += result.refinements;
            if !matches!(result.termination, trellis_runner::Termination::Converged)
                || !result.error.is_finite()
            {
                return Err(ProfileError::NotConverged {
                    reason: format!("{:?}", result.termination),
                    estimated_error_v_m: result.error,
                    evaluations: integrand.calls.get(),
                });
            }
            let target = settings
                .absolute_tolerance_v_m
                .max(settings.relative_tolerance * result.integral.max_component());
            if result.error <= target {
                break result;
            }
            if target <= 0. || target >= tolerance {
                return Err(ProfileError::NotConverged {
                    reason: "unresolved relative scale".into(),
                    estimated_error_v_m: result.error,
                    evaluations: integrand.calls.get(),
                });
            }
            tolerance = target * 0.5;
        };
        let inside = (lo < z && z < hi)
            || (z == lo && matches!(side, LimitSide::Above))
            || (z == hi && matches!(side, LimitSide::Below));
        let contact = if inside {
            self.profile_contact_field(z, side, (current.sample)(observation, side)?)?
        } else {
            [C::new(0., 0.); 3]
        };
        let electric = std::array::from_fn(|i| result.integral.0[i] + contact[i]);
        let magnetic = std::array::from_fn(|i| result.integral.0[i + 3] / Z0_OHM);
        if !electric
            .into_iter()
            .chain(magnetic)
            .all(|v| v.re.is_finite() && v.im.is_finite())
        {
            return Err(DrivenError::NonFiniteResult.into());
        }
        Ok(ProfileFields {
            fields: FieldSample {
                electric_fourier_v_m: electric,
                magnetic_fourier_a_m: magnetic,
                attenuation_underflow_possible: integrand.underflow.get(),
            },
            contact_electric_fourier_v_m: contact,
            estimated_quadrature_error_v_m: result.error,
            quadrature_evaluations: integrand.calls.get(),
            refinements,
            split_positions_m: points,
        })
    }
}
