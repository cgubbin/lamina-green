//! Electric spectral Green dyad: Ehat = i omega mu0 integral Gtilde Jhat dz'.
//! The delta coefficient is a distribution at the source, never a point value.
use crate::{
    CompiledBackground, Complex as C, DrivenError, Length, LimitSide, ProfileError, ProfileFields,
    ProfileQuadrature, VerticalCurrent,
};

/// Regular dyad and a separate contact distribution at `source_z`.
/// Matrix rows are observation electric components, columns electric source axes.
/// Neither tensor is Hermitian-conjugated when applied to a complex source.
#[derive(Clone, Debug)]
pub struct SpectralDyad {
    pub source_z: Length<f64>,
    /// Regular Fourier electric Green tensor, in metres.
    pub regular_m: [[C; 3]; 3],
    /// Coefficient in square metres of delta(z-source_z), not an evaluated field.
    /// Returned even away from the source to keep its distribution explicit.
    pub contact_coefficient_m2: [[C; 3]; 3],
    /// Smallest matching margin across the three unit-current source solves.
    pub minimum_matching_margin: f64,
    pub attenuation_underflow_possible: bool,
    pub(crate) prefactor: C,
}
impl SpectralDyad {
    /// Apply the regular dyad to an electric moment in A m; return Ehat in V m.
    /// The contact distribution remains separate, including at directed limits.
    pub fn regular_electric_from_moment(&self, moment_a_m: [C; 3]) -> Result<[C; 3], DrivenError> {
        if !moment_a_m
            .iter()
            .all(|v| v.re.is_finite() && v.im.is_finite())
        {
            return Err(DrivenError::InvalidInput("nonfinite electric moment"));
        }
        let e = std::array::from_fn(|i| {
            self.prefactor
                * (0..3)
                    .map(|j| self.regular_m[i][j] * moment_a_m[j])
                    .sum::<C>()
        });
        if !e.iter().all(|v| v.re.is_finite() && v.im.is_finite()) {
            return Err(DrivenError::NonFiniteResult);
        }
        Ok(e)
    }
}

/// Borrowed spectral operator over the accepted compiled physical background.
/// No resampling, grid, artificial loss or complete modal expansion is introduced.
#[derive(Clone, Copy)]
pub struct SpectralGreen<'a> {
    background: &'a CompiledBackground,
}
impl CompiledBackground {
    pub fn spectral_green(&self) -> SpectralGreen<'_> {
        SpectralGreen { background: self }
    }
}
impl SpectralGreen<'_> {
    /// i omega mu0 = i k0 Z0, in ohms per metre, using C01's constants.
    pub fn electric_prefactor(&self) -> C {
        self.background.electric_green_prefactor()
    }
    /// Regular off-source/non-interface value, plus the separate source contact.
    pub fn at(
        &self,
        source_z: Length<f64>,
        observation_z: Length<f64>,
    ) -> Result<SpectralDyad, DrivenError> {
        self.evaluate(source_z, observation_z, None)
    }
    /// Directed regular observation limit. No finite coincident 3D value is implied.
    /// Point sources exactly at material interfaces remain explicitly unsupported.
    pub fn at_limit(
        &self,
        source_z: Length<f64>,
        observation_z: Length<f64>,
        side: LimitSide,
    ) -> Result<SpectralDyad, DrivenError> {
        self.evaluate(source_z, observation_z, Some(side))
    }
    /// Apply to a continuous Fourier volume current; return physical Ehat/Hhat.
    /// This delegates directly to C01's fallible quadrature/contact formulation.
    pub fn apply_current_profile(
        &self,
        current: &VerticalCurrent<'_>,
        observation_z: Length<f64>,
        settings: ProfileQuadrature,
    ) -> Result<ProfileFields, ProfileError> {
        self.background
            .apply_profile(current, observation_z, settings)
    }
    pub fn apply_current_profile_limit(
        &self,
        current: &VerticalCurrent<'_>,
        observation_z: Length<f64>,
        side: LimitSide,
        settings: ProfileQuadrature,
    ) -> Result<ProfileFields, ProfileError> {
        self.background
            .apply_profile_limit(current, observation_z, side, settings)
    }
    fn evaluate(
        &self,
        source_z: Length<f64>,
        observation_z: Length<f64>,
        side: Option<LimitSide>,
    ) -> Result<SpectralDyad, DrivenError> {
        let prefactor = self.electric_prefactor();
        let mut result = SpectralDyad {
            source_z,
            regular_m: [[C::new(0., 0.); 3]; 3],
            contact_coefficient_m2: [[C::new(0., 0.); 3]; 3],
            minimum_matching_margin: f64::INFINITY,
            attenuation_underflow_possible: false,
            prefactor,
        };
        for column in 0..3 {
            let mut moment = [C::new(0., 0.); 3];
            moment[column] = C::new(1., 0.);
            let point = self.background.electric_point(source_z, moment)?;
            let field = match side {
                Some(side) => point.field_limit(observation_z, side)?,
                None => point.field_at(observation_z)?,
            };
            for row in 0..3 {
                result.regular_m[row][column] = field.electric_fourier_v_m[row] / prefactor;
                result.contact_coefficient_m2[row][column] =
                    point.contact_electric_v_m2[row] / prefactor;
            }
            result.minimum_matching_margin =
                result.minimum_matching_margin.min(point.matching_margin);
            result.attenuation_underflow_possible |=
                point.attenuation_underflow_possible || field.attenuation_underflow_possible;
        }
        if !result
            .regular_m
            .iter()
            .flatten()
            .chain(result.contact_coefficient_m2.iter().flatten())
            .all(|v| v.re.is_finite() && v.im.is_finite())
        {
            return Err(DrivenError::NonFiniteResult);
        }
        Ok(result)
    }
}
