//! Matched, real-spectral pole subtraction. Direct quadrature stays independent.
use super::*;
use crate::{
    GreenProjectionError, GreenProjectionQuadrature, PreparedBackground, ProjectedElectricGreen,
};

/// Resolution policy, not a rigorous error bound. SI absolute budget must be
/// chosen from a physical reference scale before numerical comparisons.
#[derive(Clone, Copy, Debug)]
pub struct PoleSubtractionControls {
    pub relative_tolerance: f64,
    pub absolute_tolerance_ohm_m2: f64,
    /// Caller uncertainty in the supplied pole centre, inverse metres.
    /// The implementation also includes a Newton correction and roundoff floor.
    pub centre_uncertainty_per_m: f64,
    /// Punctured local window; must exclude thresholds and other poles by premise.
    pub radius_per_m: f64,
}
#[derive(Debug, thiserror::Error)]
pub enum PoleSubtractionError {
    #[error("invalid pole subtraction: {0}")]
    Invalid(&'static str),
    #[error(transparent)]
    Modal(#[from] ModalGreenError),
    #[error(transparent)]
    Projection(#[from] ResidueProjectionError),
    #[error(transparent)]
    Direct(#[from] GreenProjectionError),
    #[error(transparent)]
    Physical(#[from] DrivenError),
    #[error(
        "unresolved pole centre: correction {correction_per_m:e}, uncertainty {uncertainty_per_m:e}"
    )]
    Centre {
        correction_per_m: f64,
        uncertainty_per_m: f64,
    },
    #[error(
        "unresolved subtraction at pair {pair}: indicator {indicator_ohm_m2:e} exceeds budget {budget_ohm_m2:e}"
    )]
    Cancellation {
        pair: usize,
        indicator_ohm_m2: f64,
        budget_ohm_m2: f64,
    },
}
#[derive(Clone, Debug)]
pub struct PoleSubtractionEvidence {
    pub offset_per_m: f64,
    pub centre_uncertainty_per_m: f64,
    pub newton_correction_per_m: C,
    /// Per-pair (|direct|+|pole|)/max(|remainder|, absolute budget).
    pub cancellation_condition: Vec<f64>,
    /// Quadrature, centre displacement and arithmetic indicators; not error bounds.
    pub resolution_indicator_ohm_m2: Vec<f64>,
}
#[derive(Clone, Debug)]
pub struct PoleSubtractedResponse {
    pub direct: ProjectedElectricGreen,
    pub pole_current_response_ohm_m2: Vec<C>,
    pub remainder_current_response_ohm_m2: Vec<C>,
    pub evidence: PoleSubtractionEvidence,
}
impl PoleSubtractedResponse {
    pub fn apply_remainder(&self, q_fourier_a: &[C]) -> Result<Vec<C>, DrivenError> {
        let [m, n] = self.direct.shape();
        if q_fourier_a.len() != n || !q_fourier_a.iter().copied().all(finite) {
            return Err(DrivenError::InvalidInput(
                "finite matching source coefficients required",
            ));
        }
        let out: Vec<C> = self
            .remainder_current_response_ohm_m2
            .chunks_exact(n)
            .map(|row| row.iter().zip(q_fourier_a).map(|(a, b)| a * b).sum())
            .collect();
        debug_assert_eq!(out.len(), m);
        if !out.iter().copied().all(finite) {
            return Err(DrivenError::NonFiniteResult);
        }
        Ok(out)
    }
}
/// Owns exactly the same fixed profiles for both direct and modal paths.
/// No arbitrary precomputed matrix/factor can be attached to a different context.
#[derive(Clone)]
pub struct PoleSubtractedProjection {
    background: PreparedBackground,
    profiles: FixedResidueProjection,
    factors: ProjectedResidueFactors,
    backend: PlanarBackend,
    controls: PoleSubtractionControls,
    correction: C,
    centre_uncertainty: f64,
}
impl FixedResidueProjection {
    pub fn pole_subtracted<M: Clone>(
        &self,
        background: PreparedBackground,
        factors: &PhysicalResidueFactors<M>,
        backend: PlanarBackend,
        factor_quadrature: ResidueFactorQuadrature,
        controls: PoleSubtractionControls,
    ) -> Result<PoleSubtractedProjection, PoleSubtractionError>
    where
        J: TensorConstitutiveLift<ComplexPlane, M>,
    {
        let ctx = factors.context();
        let beta = factors.beta_per_m();
        if beta.im != 0. || !finite(beta) {
            return Err(PoleSubtractionError::Invalid(
                "initial direct remainder requires a real signed beta pole at ky=0",
            ));
        }
        if !controls.relative_tolerance.is_finite()
            || controls.relative_tolerance <= 0.
            || !controls.absolute_tolerance_ohm_m2.is_finite()
            || controls.absolute_tolerance_ohm_m2 <= 0.
            || !controls.centre_uncertainty_per_m.is_finite()
            || controls.centre_uncertainty_per_m < 0.
            || !controls.radius_per_m.is_finite()
            || controls.radius_per_m <= 0.
        {
            return Err(PoleSubtractionError::Invalid(
                "positive finite resolution budgets and radius, nonnegative centre uncertainty required",
            ));
        }
        // Compare full lab-frame tensors, frequency and all layer interfaces.
        // Equal epsilon*mu products alone would miss impedance mismatches.
        let tensor_close = |a: &Tensor3<C>, b: &Tensor3<C>| {
            let scale = a
                .iter()
                .flatten()
                .chain(b.iter().flatten())
                .map(|v| v.norm())
                .fold(f64::MIN_POSITIVE, f64::max);
            a.iter()
                .flatten()
                .zip(b.iter().flatten())
                .all(|(x, y)| (*x - *y).norm() <= 64. * f64::EPSILON * scale)
        };
        let regions = background.physical_regions();
        let diagonal = |v: C| {
            std::array::from_fn(|r| std::array::from_fn(|c| if r == c { v } else { C::from(0.) }))
        };
        let mut expected = vec![(
            diagonal(ctx.exterior_values[0].0),
            diagonal(ctx.exterior_values[0].1),
        )];
        expected.extend(ctx.layers.iter().map(|h| (h.epsilon, h.mu)));
        expected.push((
            diagonal(ctx.exterior_values[1].0),
            diagonal(ctx.exterior_values[1].1),
        ));
        let k0 = background.angular_frequency().as_radians_per_second() / 299_792_458.;
        let mut interfaces = vec![0.];
        for h in &ctx.layers {
            interfaces.push(interfaces.last().unwrap() + h.width_cm * 0.01);
        }
        if (k0 - ctx.k0_per_m()).abs() > 64. * f64::EPSILON * k0.abs().max(ctx.k0_per_m().abs())
            || regions.len() != expected.len()
            || !regions
                .iter()
                .zip(expected)
                .all(|((e, m), (a, b))| tensor_close(e, &a) && tensor_close(m, &b))
            || background.physical_interfaces().len() != interfaces.len()
            || !background
                .physical_interfaces()
                .iter()
                .zip(interfaces)
                .all(|(a, b)| {
                    (a - b).abs()
                        <= 64. * f64::EPSILON * a.abs().max(b.abs()).max(f64::MIN_POSITIVE)
                })
        {
            return Err(PoleSubtractionError::Invalid(
                "direct and modal frequency, geometry or constitutive context differs",
            ));
        }
        // Proper real evanescent sheets only; no silent continuation of real D08.
        for x in [
            beta.re - controls.radius_per_m,
            beta.re + controls.radius_per_m,
        ] {
            ctx.analytic_inputs(C::from(x))?;
            if x.signum() != beta.re.signum()
                || ctx
                    .exterior_epsilon_mu
                    .iter()
                    .any(|em| x * x <= em * k0 * k0)
            {
                return Err(PoleSubtractionError::Invalid(
                    "local window crosses a radiation threshold or signed-beta origin",
                ));
            }
        }
        // Unsplit transfer characteristic avoids an intermediate scattering gauge.
        // This is only a centre diagnostic; no caller pole is silently refined.
        let stack = match &ctx.evaluator {
            Evaluator::Transfer(e) => e.clone().into_parts().0,
            Evaluator::Scatter(e) => e.clone().into_parts().0,
        };
        let diagnostic = ComplexPlaneEvaluator::from_canonical_stack(stack, Transfer4::new());
        let (coordinates, exterior) = ctx.analytic_inputs(beta)?;
        let state = diagnostic
            .retain(coordinates, exterior, Channel::Coupled)
            .map_err(ModalGreenError::from)?;
        let determinant = state.determinant();
        let jet = determinant.value();
        let correction = 100. * jet.value()[()] / jet.first()[()];
        let floor = 64. * f64::EPSILON * beta.norm().max(k0);
        if !finite(correction) || correction.norm() > controls.centre_uncertainty_per_m.max(floor) {
            return Err(PoleSubtractionError::Centre {
                correction_per_m: correction.norm(),
                uncertainty_per_m: controls.centre_uncertainty_per_m.max(floor),
            });
        }
        let centre_uncertainty = controls
            .centre_uncertainty_per_m
            .max(correction.norm())
            .max(floor);
        let projected = self.project_factors(factors, factor_quadrature)?;
        Ok(PoleSubtractedProjection {
            background,
            profiles: self.clone(),
            factors: projected,
            backend,
            controls,
            correction,
            centre_uncertainty,
        })
    }
}
impl PoleSubtractedProjection {
    pub fn factors(&self) -> &ProjectedResidueFactors {
        &self.factors
    }
    /// Fresh independent D08 construction at real signed kx=beta, ky=0.
    /// The contact term enters through D08 exactly once; subtraction adds none.
    pub fn evaluate(
        &self,
        beta_per_m: f64,
        quadrature: GreenProjectionQuadrature,
    ) -> Result<PoleSubtractedResponse, PoleSubtractionError> {
        let offset = beta_per_m - self.factors.beta_per_m.re;
        if !beta_per_m.is_finite() || offset.abs() > self.controls.radius_per_m {
            return Err(PoleSubtractionError::Invalid(
                "coordinate outside the declared punctured local window",
            ));
        }
        if offset.abs() <= 32. * self.centre_uncertainty {
            return Err(PoleSubtractionError::Invalid(
                "pole offset unresolved relative to centre uncertainty",
            ));
        }
        let direct = self
            .background
            .compile(self.backend, [beta_per_m, 0.])?
            .project_electric_green(
                &self.profiles.sources,
                &self.profiles.observations,
                self.profiles.pairing,
                quadrature,
            )?;
        let residue = self.factors.dense_green_residue_m2()?;
        let prefactor = C::i() * self.factors.k0_per_m * Z0_OHM;
        let mut pole = Vec::new();
        let mut remainder = Vec::new();
        let mut conditions = Vec::new();
        let mut indicators = Vec::new();
        for (i, (&d, r)) in direct
            .current_response_ohm_m2()
            .iter()
            .zip(residue)
            .enumerate()
        {
            let p = prefactor * r / offset;
            let rem = d - p;
            let m = i / self.factors.shape()[1];
            let n = i % self.factors.shape()[1];
            let ue = self.factors.observation_evidence[m].estimated_error_m;
            let ve = self.factors.source_evidence[n].estimated_error_m;
            let u = self.factors.observation_couplings_m()[m].norm();
            let v = self.factors.source_couplings_m()[n].norm();
            let modal_error = prefactor.norm() * (ue * v + ve * u + ue * ve) / offset.abs();
            let evidence = &direct.evidence[i];
            let indicator = evidence.observation_error_ohm_m2
                + evidence.source_error_indicator_ohm_m2
                + modal_error
                + p.norm() * self.centre_uncertainty / (offset.abs() - self.centre_uncertainty)
                + 16. * f64::EPSILON * (d.norm() + p.norm());
            let budget = self.controls.absolute_tolerance_ohm_m2
                + self.controls.relative_tolerance * rem.norm();
            if !finite(p) || !finite(rem) || !indicator.is_finite() || indicator > budget {
                return Err(PoleSubtractionError::Cancellation {
                    pair: i,
                    indicator_ohm_m2: indicator,
                    budget_ohm_m2: budget,
                });
            }
            conditions.push(
                (d.norm() + p.norm()) / rem.norm().max(self.controls.absolute_tolerance_ohm_m2),
            );
            indicators.push(indicator);
            pole.push(p);
            remainder.push(rem);
        }
        Ok(PoleSubtractedResponse {
            direct,
            pole_current_response_ohm_m2: pole,
            remainder_current_response_ohm_m2: remainder,
            evidence: PoleSubtractionEvidence {
                offset_per_m: offset,
                centre_uncertainty_per_m: self.centre_uncertainty,
                newton_correction_per_m: self.correction,
                cancellation_condition: conditions,
                resolution_indicator_ohm_m2: indicators,
            },
        })
    }
}
