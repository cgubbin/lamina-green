//! Continuous source-to-exterior amplitudes at common physical reference planes.
//! TE means E_s; TM means h_s=Z0 H_s. Both amplitudes have V m units, not power.
use crate::{
    CompiledBackground, Complex as C, DrivenError, FieldSample, Length, LimitSide, ProfileError,
    ProfileQuadrature, VerticalCurrent, Z0_OHM,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExteriorSide {
    Lower,
    Upper,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Polarisation {
    TE,
    TM,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChannelRegime {
    Propagating,
    Evanescent,
}

/// Unit-primary lab-frame basis and coordinate metadata for one outgoing wave.
#[derive(Clone, Debug)]
pub struct OutgoingChannel {
    pub side: ExteriorSide,
    pub polarisation: Polarisation,
    pub regime: ChannelRegime,
    pub reference_z: Length<f64>,
    /// Signed lab-frame kz in inverse metres: positive/outgoing above the stack.
    pub normal_wavevector_per_m: C,
    pub transverse_wavevector_per_m: [f64; 2],
    pub relative_permittivity: f64,
    pub relative_permeability: f64,
    /// Dimensionless Ehat / primary amplitude, in lab-frame Cartesian axes.
    pub electric_basis: [C; 3],
    /// Dimensionless Z0 Hhat / primary amplitude in the same lab frame.
    pub impedance_scaled_magnetic_basis: [C; 3],
}

#[derive(Clone, Debug)]
pub struct ChannelQuadratureEvidence {
    /// Separate C01 max-component field estimates at lower and upper planes.
    pub plane_error_estimates_v_m: [f64; 2],
    pub evaluations: usize,
    pub refinements: usize,
}
#[derive(Clone, Debug)]
pub struct ChannelAmplitudes {
    /// Order: lower TE, lower TM, upper TE, upper TM. Units V m.
    pub amplitudes_v_m: [C; 4],
    pub channels: [OutgoingChannel; 4],
    pub attenuation_underflow_possible: bool,
    /// Point-source matching margin; profile solves retain C01 failure checks.
    pub point_matching_margin: Option<f64>,
    pub quadrature: Option<ChannelQuadratureEvidence>,
}
#[derive(Debug, thiserror::Error)]
pub enum ChannelProfileError {
    #[error(transparent)]
    Source(#[from] DrivenError),
    #[error(transparent)]
    Profile(#[from] ProfileError),
}

/// Borrowed continuous outgoing operator, with fixed source-enclosing planes.
pub struct OutgoingChannels<'a> {
    background: &'a CompiledBackground,
    planes_m: [f64; 2],
    s: [f64; 3],
    metadata: [OutgoingChannel; 4],
}
impl CompiledBackground {
    /// Planes must be in the exterior closures and enclose the entire source.
    /// Exactly unresolved thresholds are refused; no grazing regularisation.
    pub fn outgoing_channels(
        &self,
        lower_plane: Length<f64>,
        upper_plane: Length<f64>,
    ) -> Result<OutgoingChannels<'_>, DrivenError> {
        let (k0, q, p, height, last_region) = self.channel_coordinates();
        let planes_m = [lower_plane, upper_plane].map(|z| z.as_centimetres() * 0.01);
        if !planes_m.into_iter().all(f64::is_finite)
            || planes_m[0] > 0.
            || planes_m[1] < height
            || planes_m[0] > planes_m[1]
        {
            return Err(DrivenError::InvalidInput(
                "reference planes must enclose stack in lower/upper exteriors",
            ));
        }
        let materials = self.isotropic_exteriors()?;
        for (epsilon, mu) in materials {
            if epsilon.im != 0. || mu.im != 0. || epsilon.re <= 0. || mu.re <= 0. {
                return Err(DrivenError::Unsupported(
                    "initial TE/TM channels require positive lossless exterior epsilon/mu",
                ));
            }
        }
        let mut records = Vec::with_capacity(4);
        for (index, side, sign, plane) in [
            (0, ExteriorSide::Lower, -1., lower_plane),
            (1, ExteriorSide::Upper, 1., upper_plane),
        ] {
            let (epsilon, mu) = materials[index];
            let radicand = epsilon.re * mu.re * k0 * k0 - q * q;
            let scale = epsilon.re * mu.re * k0 * k0 + q * q;
            if radicand.abs() <= 64. * f64::EPSILON * scale {
                return Err(DrivenError::Threshold {
                    region: if index == 0 { 0 } else { last_region },
                });
            }
            let a = C::new(radicand, 0.).sqrt() / k0;
            let regime = if radicand > 0. {
                ChannelRegime::Propagating
            } else {
                ChannelRegime::Evanescent
            };
            let zero = C::new(0., 0.);
            let s = [-p[1], p[0], 0.];
            for polarisation in [Polarisation::TE, Polarisation::TM] {
                let (electric_basis, magnetic) = match polarisation {
                    Polarisation::TE => (
                        s.map(|v| C::new(v, 0.)),
                        [
                            -sign * a * p[0] / mu.re,
                            -sign * a * p[1] / mu.re,
                            C::new(q / (k0 * mu.re), 0.),
                        ],
                    ),
                    Polarisation::TM => (
                        [
                            sign * a * p[0] / epsilon.re,
                            sign * a * p[1] / epsilon.re,
                            C::new(-q / (k0 * epsilon.re), 0.),
                        ],
                        [-C::new(p[1], 0.), C::new(p[0], 0.), zero],
                    ),
                };
                records.push(OutgoingChannel {
                    side,
                    polarisation,
                    regime,
                    reference_z: plane,
                    normal_wavevector_per_m: sign * a * k0,
                    transverse_wavevector_per_m: [q * p[0], q * p[1]],
                    relative_permittivity: epsilon.re,
                    relative_permeability: mu.re,
                    electric_basis,
                    impedance_scaled_magnetic_basis: magnetic,
                });
            }
        }
        Ok(OutgoingChannels {
            background: self,
            planes_m,
            s: [-p[1], p[0], 0.],
            metadata: records.try_into().unwrap(),
        })
    }
}
impl OutgoingChannels<'_> {
    pub(crate) fn vacuum_wavenumber_per_m(&self) -> f64 {
        self.background.channel_coordinates().0
    }
    pub fn channels(&self) -> &[OutgoingChannel; 4] {
        &self.metadata
    }
    fn check_support(&self, lo: f64, hi: f64) -> Result<(), DrivenError> {
        if !lo.is_finite()
            || !hi.is_finite()
            || lo > hi
            || lo < self.planes_m[0]
            || hi > self.planes_m[1]
        {
            return Err(DrivenError::InvalidInput(
                "source support must lie between fixed reference planes",
            ));
        }
        Ok(())
    }
    fn project(&self, lower: &FieldSample, upper: &FieldSample) -> [C; 4] {
        let project = |f: &FieldSample| {
            [
                (0..3).map(|i| self.s[i] * f.electric_fourier_v_m[i]).sum(),
                (0..3)
                    .map(|i| self.s[i] * Z0_OHM * f.magnetic_fourier_a_m[i])
                    .sum(),
            ]
        };
        let lo = project(lower);
        let hi = project(upper);
        [lo[0], lo[1], hi[0], hi[1]]
    }
    pub fn electric_point(
        &self,
        source_z: Length<f64>,
        moment_a_m: [C; 3],
    ) -> Result<ChannelAmplitudes, DrivenError> {
        let z = source_z.as_centimetres() * 0.01;
        self.check_support(z, z)?;
        let point = self.background.electric_point(source_z, moment_a_m)?;
        let lower = point.field_limit(self.metadata[0].reference_z, LimitSide::Below)?;
        let upper = point.field_limit(self.metadata[2].reference_z, LimitSide::Above)?;
        let amplitudes_v_m = self.project(&lower, &upper);
        if !amplitudes_v_m
            .iter()
            .all(|v| v.re.is_finite() && v.im.is_finite())
        {
            return Err(DrivenError::NonFiniteResult);
        }
        Ok(ChannelAmplitudes {
            amplitudes_v_m,
            channels: self.metadata.clone(),
            point_matching_margin: Some(point.matching_margin),
            quadrature: None,
            attenuation_underflow_possible: point.attenuation_underflow_possible
                || lower.attenuation_underflow_possible
                || upper.attenuation_underflow_possible,
        })
    }
    pub fn apply_current_profile(
        &self,
        current: &VerticalCurrent<'_>,
        settings: ProfileQuadrature,
    ) -> Result<ChannelAmplitudes, ChannelProfileError> {
        let [lo, hi] = current.support.map(|z| z.as_centimetres() * 0.01);
        self.check_support(lo, hi)?;
        let lower = self.background.apply_profile_limit(
            current,
            self.metadata[0].reference_z,
            LimitSide::Below,
            settings,
        )?;
        let remaining = settings
            .max_evaluations
            .saturating_sub(lower.quadrature_evaluations);
        if remaining == 0 {
            return Err(ProfileError::NotConverged {
                reason: "channel quadrature budget exhausted".into(),
                estimated_error_v_m: lower.estimated_quadrature_error_v_m,
                evaluations: lower.quadrature_evaluations,
            }
            .into());
        }
        let upper = self.background.apply_profile_limit(
            current,
            self.metadata[2].reference_z,
            LimitSide::Above,
            ProfileQuadrature {
                max_evaluations: remaining,
                ..settings
            },
        )?;
        let amplitudes_v_m = self.project(&lower.fields, &upper.fields);
        if !amplitudes_v_m
            .iter()
            .all(|v| v.re.is_finite() && v.im.is_finite())
        {
            return Err(DrivenError::NonFiniteResult.into());
        }
        Ok(ChannelAmplitudes {
            amplitudes_v_m,
            channels: self.metadata.clone(),
            point_matching_margin: None,
            attenuation_underflow_possible: lower.fields.attenuation_underflow_possible
                || upper.fields.attenuation_underflow_possible,
            quadrature: Some(ChannelQuadratureEvidence {
                plane_error_estimates_v_m: [
                    lower.estimated_quadrature_error_v_m,
                    upper.estimated_quadrature_error_v_m,
                ],
                evaluations: lower.quadrature_evaluations + upper.quadrature_evaluations,
                refinements: lower.refinements + upper.refinements,
            }),
        })
    }
}
