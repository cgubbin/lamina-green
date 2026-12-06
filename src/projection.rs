//! Factorised radiation for dimensionless vector source shapes psi_n(z).
//! qhat is in A; T in ohm m; W in inverse ohms; R in ohm m²; power in W m².
use crate::{
    ChannelProfileError, ChannelQuadratureEvidence, Complex as C, DrivenError, ExteriorPower,
    Length, LimitSide, OutgoingChannel, OutgoingChannels, PlanarBackend, PreparedBackground,
    ProfileQuadrature, VerticalCurrent,
};
use std::sync::Arc;

type Shape = dyn Fn(Length<f64>, LimitSide) -> Result<[C; 3], DrivenError> + Send + Sync;

/// Owned continuous current shape; it is not a mode or a power-normalised basis.
#[derive(Clone)]
pub struct SourceProfile {
    support: [Length<f64>; 2],
    breaks: Vec<Length<f64>>,
    sample: Arc<Shape>,
}
impl SourceProfile {
    pub fn new(
        support: [Length<f64>; 2],
        breaks: Vec<Length<f64>>,
        sample: impl Fn(Length<f64>, LimitSide) -> Result<[C; 3], DrivenError> + Send + Sync + 'static,
    ) -> Result<Self, DrivenError> {
        let [lo, hi] = support.map(|v| v.as_centimetres() * 0.01);
        let points: Vec<_> = breaks.iter().map(|v| v.as_centimetres() * 0.01).collect();
        if !lo.is_finite()
            || !hi.is_finite()
            || lo >= hi
            || !(hi - lo).is_finite()
            || points
                .iter()
                .any(|p| !p.is_finite() || *p <= lo || *p >= hi)
            || points.windows(2).any(|p| p[0] >= p[1])
        {
            return Err(DrivenError::InvalidInput(
                "finite ordered source support and interior breaks required",
            ));
        }
        Ok(Self {
            support,
            breaks,
            sample: Arc::new(sample),
        })
    }
    /// Explicit piecewise-linear continuous interpolation; zero outside support.
    /// Nonzero endpoints have directed limits, rather than implicit delta sources.
    pub fn piecewise_linear(
        knots: Vec<Length<f64>>,
        values: Vec<[C; 3]>,
    ) -> Result<Self, DrivenError> {
        let x: Vec<_> = knots.iter().map(|v| v.as_centimetres() * 0.01).collect();
        if x.len() < 2
            || x.len() != values.len()
            || x.iter().any(|v| !v.is_finite())
            || x.windows(2).any(|p| p[0] >= p[1])
            || !values
                .iter()
                .flatten()
                .all(|v| v.re.is_finite() && v.im.is_finite())
        {
            return Err(DrivenError::InvalidInput(
                "finite ordered knots and matching finite vector values required",
            ));
        }
        let lo = x[0];
        let hi = *x.last().unwrap();
        Self::new(
            [knots[0], *knots.last().unwrap()],
            knots[1..knots.len() - 1].to_vec(),
            move |position, side| {
                let z = position.as_centimetres() * 0.01;
                if !z.is_finite() {
                    return Err(DrivenError::InvalidInput("nonfinite profile coordinate"));
                }
                if z < lo
                    || z > hi
                    || (z == lo && matches!(side, LimitSide::Below))
                    || (z == hi && matches!(side, LimitSide::Above))
                {
                    return Ok([C::new(0., 0.); 3]);
                }
                let j = x.partition_point(|p| *p < z).clamp(1, x.len() - 1);
                let f = (z - x[j - 1]) / (x[j] - x[j - 1]);
                Ok(std::array::from_fn(|i| {
                    (1. - f) * values[j - 1][i] + f * values[j][i]
                }))
            },
        )
    }
    /// Interpret this shape as a Fourier volume current at unit coefficient 1 A.
    pub fn unit_current(&self) -> VerticalCurrent<'_> {
        VerticalCurrent {
            support: self.support,
            discontinuities: &self.breaks,
            sample: self.sample.as_ref(),
        }
    }
}

#[derive(Clone)]
pub struct SourceBasis {
    profiles: Vec<SourceProfile>,
}
impl SourceBasis {
    pub fn new(profiles: Vec<SourceProfile>) -> Result<Self, DrivenError> {
        if profiles.is_empty() {
            return Err(DrivenError::InvalidInput(
                "source collection must be nonempty",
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
    /// Independent profiles share planes; no orthogonality/completeness assumed.
    pub fn project(
        &self,
        operator: &OutgoingChannels<'_>,
        settings: ProfileQuadrature,
    ) -> Result<ProjectedRadiation, ProjectionError> {
        let weights = operator.power_operator()?.flux_weights_per_ohm();
        let size = self.len().checked_mul(4).ok_or(ProjectionError::Capacity)?;
        let mut t = Vec::new();
        t.try_reserve_exact(size)
            .map_err(|_| ProjectionError::Capacity)?;
        t.resize(size, C::new(0., 0.));
        let mut evidence = Vec::with_capacity(self.len());
        let mut underflow = false;
        for (column, profile) in self.profiles.iter().enumerate() {
            let response = operator
                .apply_current_profile(&profile.unit_current(), settings)
                .map_err(|source| ProjectionError::Profile {
                    basis_index: column,
                    source,
                })?;
            for row in 0..4 {
                t[row * self.len() + column] = response.amplitudes_v_m[row];
            }
            underflow |= response.attenuation_underflow_possible;
            evidence.push(
                response
                    .quadrature
                    .expect("C03 profile responses retain quadrature evidence"),
            );
        }
        Ok(ProjectedRadiation {
            basis_size: self.len(),
            t,
            weights,
            channels: operator.channels().clone(),
            quadrature: evidence,
            attenuation_underflow_possible: underflow,
        })
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ProjectionError {
    #[error(transparent)]
    Source(#[from] DrivenError),
    #[error("source profile {basis_index} failed: {source}")]
    Profile {
        basis_index: usize,
        #[source]
        source: ChannelProfileError,
    },
    #[error("projected operator capacity/allocation unavailable")]
    Capacity,
    #[error("spectral coordinate {index} at {wavevector_per_m:?} failed: {source}")]
    Coordinate {
        index: usize,
        wavevector_per_m: [f64; 2],
        #[source]
        source: Box<ProjectionError>,
    },
}

#[derive(Clone, Debug)]
pub struct ProjectionResponse {
    pub amplitudes_v_m: [C; 4],
    pub exterior_power: ExteriorPower,
}

#[derive(Clone, Debug)]
pub struct ProjectedRadiation {
    basis_size: usize,
    t: Vec<C>,
    weights: [f64; 4],
    pub channels: [OutgoingChannel; 4],
    /// Per-unit-profile field estimates, not rigorous total-power error bounds.
    pub quadrature: Vec<ChannelQuadratureEvidence>,
    pub attenuation_underflow_possible: bool,
}
impl ProjectedRadiation {
    pub fn basis_size(&self) -> usize {
        self.basis_size
    }
    /// Row-major `T[channel,basis]` in ohm m; no dense N by N matrix is stored.
    pub fn amplitude_map_ohm_m(&self) -> &[C] {
        &self.t
    }
    pub fn flux_weights_per_ohm(&self) -> [f64; 4] {
        self.weights
    }
    pub fn apply(&self, q_fourier_a: &[C]) -> Result<ProjectionResponse, DrivenError> {
        if q_fourier_a.len() != self.basis_size
            || !q_fourier_a
                .iter()
                .all(|v| v.re.is_finite() && v.im.is_finite())
        {
            return Err(DrivenError::InvalidInput(
                "finite coefficient vector matching source basis required",
            ));
        }
        let amplitudes_v_m = std::array::from_fn(|row| {
            (0..self.basis_size)
                .map(|j| self.t[row * self.basis_size + j] * q_fourier_a[j])
                .sum()
        });
        let exterior_power = crate::power::evaluate_flux(self.weights, amplitudes_v_m)?;
        Ok(ProjectionResponse {
            amplitudes_v_m,
            exterior_power,
        })
    }
    /// Optional row-major R = T† W T in ohm m². Explicit O(N²) storage/cost.
    pub fn dense_kernel_ohm_m2(&self) -> Result<Vec<C>, ProjectionError> {
        let size = self
            .basis_size
            .checked_mul(self.basis_size)
            .ok_or(ProjectionError::Capacity)?;
        let mut r = Vec::new();
        r.try_reserve_exact(size)
            .map_err(|_| ProjectionError::Capacity)?;
        for i in 0..self.basis_size {
            for j in 0..self.basis_size {
                let value = (0..4)
                    .map(|c| {
                        self.t[c * self.basis_size + i].conj()
                            * self.weights[c]
                            * self.t[c * self.basis_size + j]
                    })
                    .sum::<C>();
                if !value.re.is_finite() || !value.im.is_finite() {
                    return Err(DrivenError::NonFiniteResult.into());
                }
                r.push(value);
            }
        }
        Ok(r)
    }
}

impl PreparedBackground {
    pub fn project_at(
        &self,
        backend: PlanarBackend,
        wavevector_per_m: [f64; 2],
        planes: [Length<f64>; 2],
        basis: &SourceBasis,
        settings: ProfileQuadrature,
    ) -> Result<ProjectedRadiation, ProjectionError> {
        let compiled = self.compile(backend, wavevector_per_m)?;
        let channels = compiled.outgoing_channels(planes[0], planes[1])?;
        basis.project(&channels, settings)
    }
    /// Caller order, arbitrary coordinates. Any failure returns its index/cause;
    /// no zero/NaN placeholders or partially valid numeric rows are returned.
    pub fn project_batch(
        &self,
        backend: PlanarBackend,
        coordinates: &[[f64; 2]],
        planes: [Length<f64>; 2],
        basis: &SourceBasis,
        settings: ProfileQuadrature,
    ) -> Result<Vec<ProjectedRadiation>, ProjectionError> {
        let mut results = Vec::new();
        results
            .try_reserve_exact(coordinates.len())
            .map_err(|_| ProjectionError::Capacity)?;
        for (index, &wavevector_per_m) in coordinates.iter().enumerate() {
            results.push(
                self.project_at(backend, wavevector_per_m, planes, basis, settings)
                    .map_err(|source| ProjectionError::Coordinate {
                        index,
                        wavevector_per_m,
                        source: Box::new(source),
                    })?,
            );
        }
        Ok(results)
    }
}
