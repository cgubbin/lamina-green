//! Exterior propagating power: P_c=|b_c|² W_c, in spectral W m².
//! No total-work, absorption, guided-power or reactive-power inference is made.
use crate::{
    ChannelAmplitudes, ChannelProfileError, ChannelRegime, Complex as C, DrivenError, ExteriorSide,
    Length, OutgoingChannels, Polarisation, ProfileQuadrature, VerticalCurrent, Z0_OHM,
};

/// Identifies exactly which physical channels are included, without zero-filling
/// unavailable absorption, guided excitation or source-work results.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PowerAccounting {
    LowerUpperPropagatingExteriorsOnly,
}

#[derive(Clone, Debug)]
pub struct ExteriorPower {
    /// Lower TE, lower TM, upper TE, upper TM. Each entry is spectral W m².
    pub channel_w_m2: [f64; 4],
    pub accounting: PowerAccounting,
}
impl ExteriorPower {
    pub fn lower_w_m2(&self) -> f64 {
        self.channel_w_m2[0] + self.channel_w_m2[1]
    }
    pub fn upper_w_m2(&self) -> f64 {
        self.channel_w_m2[2] + self.channel_w_m2[3]
    }
    pub fn total_w_m2(&self) -> f64 {
        self.channel_w_m2.iter().sum()
    }
}
#[derive(Clone, Debug)]
pub struct RadiationResult {
    /// Retain evanescent amplitudes and the C03 quadrature/conditioning evidence.
    pub response: ChannelAmplitudes,
    pub exterior_power: ExteriorPower,
}

/// Power metric tied to the immutable, qualified channel operator and its planes.
pub struct ChannelPowerOperator<'operator, 'background> {
    channels: &'operator OutgoingChannels<'background>,
    weights_per_ohm: [f64; 4],
}
impl<'background> OutgoingChannels<'background> {
    pub fn power_operator(&self) -> Result<ChannelPowerOperator<'_, 'background>, DrivenError> {
        let k0 = self.vacuum_wavenumber_per_m();
        let mut weights = [0.; 4];
        for (weight, channel) in weights.iter_mut().zip(self.channels()) {
            let sign = match channel.side {
                ExteriorSide::Lower => -1.,
                ExteriorSide::Upper => 1.,
            };
            let normal = sign * channel.normal_wavevector_per_m;
            let constitutive = match channel.polarisation {
                Polarisation::TE => channel.relative_permeability,
                Polarisation::TM => channel.relative_permittivity,
            };
            let denominator = 2. * k0 * Z0_OHM * constitutive;
            if !denominator.is_finite()
                || denominator <= 0.
                || !normal.re.is_finite()
                || !normal.im.is_finite()
            {
                return Err(DrivenError::NonFiniteResult);
            }
            *weight = match channel.regime {
                ChannelRegime::Propagating if normal.re > 0. && normal.im == 0. => {
                    normal.re / denominator
                }
                ChannelRegime::Evanescent if normal.re == 0. && normal.im > 0. => 0.,
                _ => return Err(DrivenError::Unsupported("unqualified outgoing flux metric")),
            };
        }
        Ok(ChannelPowerOperator {
            channels: self,
            weights_per_ohm: weights,
        })
    }
}
impl ChannelPowerOperator<'_, '_> {
    /// Diagonal metric entries in inverse ohms; order matches C03 amplitudes.
    pub fn flux_weights_per_ohm(&self) -> [f64; 4] {
        self.weights_per_ohm
    }
    /// Evaluate amplitudes in this operator's physical bases and reference planes.
    /// Arbitrary core-gauge or differently referenced coefficients are not valid.
    pub fn evaluate_amplitudes(
        &self,
        amplitudes_v_m: [C; 4],
    ) -> Result<ExteriorPower, DrivenError> {
        evaluate_flux(self.weights_per_ohm, amplitudes_v_m)
    }
    pub fn electric_point(
        &self,
        source_z: Length<f64>,
        moment_a_m: [C; 3],
    ) -> Result<RadiationResult, DrivenError> {
        let response = self.channels.electric_point(source_z, moment_a_m)?;
        let exterior_power = self.evaluate_amplitudes(response.amplitudes_v_m)?;
        Ok(RadiationResult {
            response,
            exterior_power,
        })
    }
    pub fn apply_current_profile(
        &self,
        current: &VerticalCurrent<'_>,
        settings: ProfileQuadrature,
    ) -> Result<RadiationResult, ChannelProfileError> {
        let response = self.channels.apply_current_profile(current, settings)?;
        let exterior_power = self.evaluate_amplitudes(response.amplitudes_v_m)?;
        Ok(RadiationResult {
            response,
            exterior_power,
        })
    }
}

// Shared by direct and factorised application; one physical power convention.
pub(crate) fn evaluate_flux(
    weights: [f64; 4],
    amplitudes_v_m: [C; 4],
) -> Result<ExteriorPower, DrivenError> {
    if !amplitudes_v_m
        .iter()
        .all(|v| v.re.is_finite() && v.im.is_finite())
    {
        return Err(DrivenError::InvalidInput("nonfinite channel amplitude"));
    }
    let channel_w_m2 = std::array::from_fn(|i| {
        if weights[i] == 0. {
            0.
        } else {
            weights[i] * amplitudes_v_m[i].norm_sqr()
        }
    });
    let total: f64 = channel_w_m2.iter().sum();
    if !total.is_finite() || !channel_w_m2.iter().all(|p| p.is_finite() && *p >= 0.) {
        return Err(DrivenError::NonFiniteResult);
    }
    Ok(ExteriorPower {
        channel_w_m2,
        accounting: PowerAccounting::LowerUpperPropagatingExteriorsOnly,
    })
}
