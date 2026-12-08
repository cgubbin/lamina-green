//! Independent single coupling integrals; no pairwise point integration.
use super::*;
use crate::{PhysicalResidueFactors, ResidueFactorReference};

#[derive(Clone, Copy, Debug)]
pub struct ResidueFactorQuadrature {
    /// Source coupling absolute tolerance in metres.
    pub source: ResidueIntegralControls,
    /// Observation coupling absolute tolerance in metres (not direct outer m²).
    pub observation: ResidueIntegralControls,
}
impl Default for ResidueFactorQuadrature {
    fn default() -> Self {
        let controls = ResidueProjectionQuadrature::default().source;
        Self {
            source: controls,
            observation: controls,
        }
    }
}
#[derive(Clone, Debug)]
pub struct ResidueCouplingEvidence {
    /// GK estimate for this coupling; not a rigorous error bound.
    pub estimated_error_m: f64,
    pub evaluations: usize,
    pub split_positions_m: Vec<f64>,
    pub maximum_boundary_defect: f64,
    pub minimum_transversality: f64,
}
/// One individually qualified simple pole. A Vec of these is a collection,
/// never a spectral completeness certificate or an implicit modal expansion.
#[derive(Clone, Debug)]
pub struct ProjectedResidueFactors {
    source: Vec<C>,
    observation: Vec<C>,
    pub beta_per_m: C,
    pub k0_per_m: f64,
    pub anchor_beta_per_m: f64,
    pub order: CoupledPoleOrder,
    pub reference: ResidueFactorReference,
    pub relative_pivot: f64,
    pub state_pivot_margin: f64,
    pub rank_one_defect: f64,
    pub pairing: Pairing,
    pub profile_assumption: FixedProfileAssumption,
    pub analytic_assumption: LocalAnalyticAssumption,
    pub source_evidence: Vec<ResidueCouplingEvidence>,
    pub observation_evidence: Vec<ResidueCouplingEvidence>,
    #[cfg(feature = "modal")]
    pub source_mode_point: Option<lamina_mode::ModePoint>,
}
impl ProjectedResidueFactors {
    pub fn shape(&self) -> [usize; 2] {
        [self.observation.len(), self.source.len()]
    }
    pub fn source_couplings_m(&self) -> &[C] {
        &self.source
    }
    pub fn observation_couplings_m(&self) -> &[C] {
        &self.observation
    }
    /// O(M+N) coherent application; never allocates an M by N matrix.
    pub fn apply_current(&self, q_fourier_a: &[C]) -> Result<Vec<C>, ResidueProjectionError> {
        if q_fourier_a.len() != self.source.len() || !q_fourier_a.iter().copied().all(finite) {
            return Err(ResidueProjectionError::Invalid(
                "finite source coefficients matching basis required",
            ));
        }
        let amplitude: C = self
            .source
            .iter()
            .zip(q_fourier_a)
            .map(|(v, q)| v * q)
            .sum();
        let prefactor = C::i() * self.k0_per_m * Z0_OHM;
        let result: Vec<C> = self
            .observation
            .iter()
            .map(|u| prefactor * u * amplitude)
            .collect();
        if !finite(amplitude) || !result.iter().copied().all(finite) {
            return Err(DrivenError::NonFiniteResult.into());
        }
        Ok(result)
    }
    /// Explicit optional dense materialisation, row-major M by N, square metres.
    pub fn dense_green_residue_m2(&self) -> Result<Vec<C>, ResidueProjectionError> {
        let size = self
            .source
            .len()
            .checked_mul(self.observation.len())
            .ok_or(ResidueProjectionError::Invalid("matrix capacity overflow"))?;
        let mut result = Vec::new();
        result
            .try_reserve_exact(size)
            .map_err(|_| ResidueProjectionError::Invalid("matrix allocation failed"))?;
        for u in &self.observation {
            for v in &self.source {
                result.push(u * v)
            }
        }
        if !result.iter().copied().all(finite) {
            return Err(DrivenError::NonFiniteResult.into());
        }
        Ok(result)
    }
}
impl FixedResidueProjection {
    /// Integrate common physical source and observation factors separately.
    /// Both dimensional coupling tolerances are in metres. The chart is the
    /// already checked common physical chart; no new gauge alignment or normalisation.
    pub fn project_factors<M: Clone>(
        &self,
        factors: &PhysicalResidueFactors<M>,
        settings: ResidueFactorQuadrature,
    ) -> Result<ProjectedResidueFactors, ResidueProjectionError>
    where
        J: TensorConstitutiveLift<ComplexPlane, M>,
    {
        check(settings.source)?;
        check(settings.observation)?;
        let context = factors.context();
        // Independent geometry/sampling loop: the nested point integrand is
        // not called. Only the generic one-dimensional quad-rs adapter is shared.
        let mut interfaces = vec![0.];
        for h in &context.layers {
            interfaces.push(interfaces.last().unwrap() + h.width_cm * 0.01)
        }
        let split = |p: crate::VerticalCurrent<'_>| -> Result<Vec<f64>, ResidueProjectionError> {
            let [lo, hi] = p.support.map(|z| z.as_centimetres() * 0.01);
            if lo < 0. || hi > *interfaces.last().unwrap() {
                return Err(ResidueProjectionError::Invalid(
                    "profiles must have finite-layer support",
                ));
            }
            let mut points = vec![lo, hi];
            points.extend(p.discontinuities.iter().map(|z| z.as_centimetres() * 0.01));
            points.extend(interfaces.iter().copied().filter(|z| lo < *z && *z < hi));
            points.sort_by(f64::total_cmp);
            points.dedup();
            Ok(points)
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
        let mut source = Vec::new();
        let mut observation = Vec::new();
        let mut source_evidence = Vec::new();
        let mut observation_evidence = Vec::new();
        for (target, info, count) in [
            (&mut source, &mut source_evidence, self.sources.len()),
            (
                &mut observation,
                &mut observation_evidence,
                self.observations.len(),
            ),
        ] {
            target
                .try_reserve_exact(count)
                .map_err(|_| ResidueProjectionError::Invalid("coupling allocation failed"))?;
            info.try_reserve_exact(count)
                .map_err(|_| ResidueProjectionError::Invalid("evidence allocation failed"))?;
        }
        let count = self
            .sources
            .len()
            .checked_add(self.observations.len())
            .ok_or(ResidueProjectionError::Invalid("coupling count overflow"))?;
        for n in 0..count {
            let is_source = n < self.sources.len();
            let index = if is_source { n } else { n - self.sources.len() };
            let shape = if is_source {
                &self.sources.profiles()[index]
            } else {
                self.observations.profiles()[index].dimensionless_shape()
            };
            let points = split(shape.unit_current())?;
            let defect = Cell::new(0_f64);
            let transversality = Cell::new(f64::INFINITY);
            let role = if is_source {
                "source factor"
            } else {
                "observation factor"
            };
            let controls = if is_source {
                settings.source
            } else {
                settings.observation
            };
            let (value, error, calls) = integrate(
                |z| {
                    let at = point(z)?;
                    let factor = if is_source {
                        factors.source(at)?
                    } else {
                        factors.observation(at)?
                    };
                    defect.set(
                        defect
                            .get()
                            .max(factor.core_evidence.relative_boundary_defect),
                    );
                    transversality.set(
                        transversality
                            .get()
                            .min(factor.core_evidence.relative_transversality),
                    );
                    let profile = if is_source {
                        (shape.unit_current().sample)(
                            Length::centimetres(z * 100.),
                            LimitSide::Above,
                        )?
                    } else {
                        self.observations.profiles()[index]
                            .evaluate(Length::centimetres(z * 100.), LimitSide::Above)?
                    };
                    if !profile.iter().copied().all(finite) {
                        return Err(DrivenError::NonFiniteResult.into());
                    }
                    Ok((0..3)
                        .map(|j| {
                            if is_source {
                                factor.values[j] * profile[j]
                            } else {
                                profile[j].conj() * factor.values[j]
                            }
                        })
                        .sum())
                },
                &points,
                controls,
                role,
            )?;
            let evidence = ResidueCouplingEvidence {
                estimated_error_m: error,
                evaluations: calls,
                split_positions_m: points,
                maximum_boundary_defect: defect.get(),
                minimum_transversality: transversality.get(),
            };
            if is_source {
                source.push(value);
                source_evidence.push(evidence)
            } else {
                observation.push(value);
                observation_evidence.push(evidence)
            }
        }
        Ok(ProjectedResidueFactors {
            source,
            observation,
            beta_per_m: factors.beta_per_m(),
            k0_per_m: factors.k0_per_m(),
            anchor_beta_per_m: context.anchor_beta_per_m(),
            order: factors.pole_order(),
            reference: factors.reference(),
            relative_pivot: factors.relative_pivot(),
            state_pivot_margin: factors.state_pivot_margin(),
            rank_one_defect: factors.rank_one_defect(),
            pairing: self.pairing,
            profile_assumption: self.assumption,
            analytic_assumption: context.assumption,
            source_evidence,
            observation_evidence,
            #[cfg(feature = "modal")]
            source_mode_point: context.source_mode_point.clone(),
        })
    }
}
