//! Fixed-frequency physical electric Green residues on a local guided beta sheet.
//! See docs/MODAL_GREEN.md. This module does not enumerate modes or sum poles.
use crate::{
    AngularFrequency, Complex as C, DrivenError, Length, PlanarBackend, SpectralDyad, Z0_OHM,
    adapter::value_tensor,
    source::{TangentialState, electric_jump_analytic, reconstruct_analytic},
};
use lamina_core::{
    CanonicalCoordinates, Channel, ComplexPlane, ComplexPlaneEvaluator, ConstitutiveError,
    ConstitutiveTensor, CoupledPoleError, CoupledPoleOrder, CoupledPolePoint, CoupledPoleResidue,
    CoupledSourceJumpError, ExteriorBranch, ExteriorWavevectors, FiniteLayerIndex, ModeJet1,
    PoleVariable, ScalarAlgebra, Scatter4, Scatter4Error, SeedJet, Stack, StackCompileError,
    StackRegion, Tensor3, TensorConstitutiveLift, Termination, Transfer4, Transfer4Error,
};
use lamina_units::SPEED_OF_LIGHT_CM_PER_SECOND;
use ndarray::{Ix0, arr0};

// Core's retained state is intentionally not re-exported by name. Keep type
// inference inside each backend arm rather than asking core for a new public API.
macro_rules! retained {
    ($evaluator:expr, $coordinates:expr, $exterior:expr, |$state:ident| $body:block) => {{
        match $evaluator {
            Evaluator::Transfer(e) => {
                let $state = e.retain($coordinates, $exterior, Channel::Coupled)?;
                $body
            }
            Evaluator::Scatter(e) => {
                let $state = e.retain($coordinates, $exterior, Channel::Coupled)?;
                $body
            }
        }
    }};
}

type J = ModeJet1<C, Ix0>;
fn constant(v: C) -> J {
    <J as SeedJet>::constant(arr0(v))
}
fn finite(v: C) -> bool {
    v.re.is_finite() && v.im.is_finite()
}

/// An explicit caller premise, not a numerical certificate of analyticity or order.
/// Initial beta sheets hold frequency/materials fixed and exclude exterior roots.
#[derive(Clone, Copy, Debug)]
pub enum LocalAnalyticAssumption {
    /// No material/operator singularity in the tested local beta neighborhood.
    DeclaredLocallyAnalytic,
}

/// A physical point strictly inside a finite layer; depth is from its lower interface.
#[derive(Clone, Copy, Debug)]
pub struct LayerPoint {
    pub layer: FiniteLayerIndex,
    pub depth: Length<f64>,
}
impl LayerPoint {
    pub fn new(layer: usize, depth: Length<f64>) -> Self {
        Self {
            layer: FiniteLayerIndex::new(layer),
            depth,
        }
    }
    fn core(self) -> CoupledPolePoint {
        CoupledPolePoint {
            layer: self.layer,
            depth_cm: self.depth.as_centimetres(),
        }
    }
}

/// Numerical unavailability is distinct from physical infeasibility and modal order.
#[derive(Debug, thiserror::Error)]
pub enum ModalGreenError {
    #[error("invalid physical modal Green input: {0}")]
    InvalidInput(&'static str),
    #[error("unsupported physical modal Green regime: {0}")]
    Unsupported(&'static str),
    #[error("beta {beta_per_m} leaves the declared local outgoing sheet at exterior {side}")]
    AnalyticSheet { beta_per_m: C, side: usize },
    #[error(transparent)]
    Compile(#[from] StackCompileError<f64>),
    #[error(transparent)]
    Constitutive(#[from] ConstitutiveError),
    #[error(transparent)]
    Transfer(#[from] Transfer4Error),
    #[error(transparent)]
    Scatter(#[from] Scatter4Error),
    #[error(transparent)]
    SourceResponse(#[from] CoupledSourceJumpError),
    #[error(transparent)]
    Pole(#[from] CoupledPoleError),
    #[error(transparent)]
    Physical(#[from] DrivenError),
}

#[derive(Clone, Debug)]
struct Host {
    epsilon: Tensor3<C>,
    mu: Tensor3<C>,
    width_cm: f64,
}
#[derive(Clone, Debug)]
enum Evaluator<M> {
    Transfer(ComplexPlaneEvaluator<J, M, Transfer4>),
    Scatter(ComplexPlaneEvaluator<J, M, Scatter4>),
}

/// Reusable fixed-frequency analytic reference, using the original core Stack.
///
/// Beta is the **signed** kx at ky=0, in inverse metres. Initial exteriors are
/// positive real structurally isotropic media, evanescent at the real anchor.
/// Tensor interiors are supported through core. No frequency derivative is
/// implied by fixed-frequency material values. Direct/radiation APIs are unchanged.
#[derive(Clone, Debug)]
pub struct GuidedBetaGreen<M> {
    evaluator: Evaluator<M>,
    k0_cm: f64,
    anchor_beta_cm: f64,
    exterior_epsilon_mu: [f64; 2],
    exterior_values: [(C, C); 2],
    anchor_kappa_cm: [C; 2],
    layers: Vec<Host>,
    assumption: LocalAnalyticAssumption,
    #[cfg(feature = "modal")]
    source_mode_point: Option<lamina_mode::ModePoint>,
}

/// Physical electric residue with respect to signed beta in inverse metres.
/// Neither dyadic application nor source factors conjugate a complex current.
#[derive(Clone, Debug)]
pub struct ElectricGreenResidue {
    pub source: LayerPoint,
    pub observer: LayerPoint,
    pub k0_per_m: f64,
    pub beta_per_m: C,
    /// Res_betaSI G, dimensionless; rows electric fields, columns current axes.
    pub green_residue: [[C; 3]; 3],
    /// Res_betaSI H = i k0SI Z0 Res_betaSI G, in ohms/metre.
    pub current_response_residue_ohm_per_m: [[C; 3]; 3],
    /// Original canonical-coordinate nullity/transversality and state-jump evidence.
    pub core_evidence: CoupledPoleResidue,
    pub assumption: LocalAnalyticAssumption,
    /// Actual accepted-point provenance, only when created through the optional bridge.
    #[cfg(feature = "modal")]
    pub source_mode_point: Option<lamina_mode::ModePoint>,
}
impl ElectricGreenResidue {
    /// Apply Res_betaSI H to a Fourier electric moment p in A m; result has V.
    pub fn electric_from_moment(&self, moment_a_m: [C; 3]) -> Result<[C; 3], ModalGreenError> {
        if !moment_a_m.into_iter().all(finite) {
            return Err(ModalGreenError::InvalidInput("nonfinite current moment"));
        }
        let result = std::array::from_fn(|r| {
            (0..3)
                .map(|c| self.current_response_residue_ohm_per_m[r][c] * moment_a_m[c])
                .sum()
        });
        if !result.into_iter().all(finite) {
            return Err(DrivenError::NonFiniteResult.into());
        }
        Ok(result)
    }
    /// Res_neff G at fixed k0, in metres: betaSI=k0SI*n_eff.
    pub fn effective_index_green_residue_m(&self) -> [[C; 3]; 3] {
        self.green_residue.map(|row| row.map(|v| v / self.k0_per_m))
    }
}

impl<M: Clone> GuidedBetaGreen<M>
where
    J: TensorConstitutiveLift<ComplexPlane, M>,
{
    /// Compile an original scalar or tensor analytical Stack, with a declared
    /// local analytic premise and a real guided beta anchor. No discovery occurs.
    pub fn compile(
        stack: &Stack<M, f64>,
        omega: AngularFrequency<f64>,
        anchor_beta_per_m: f64,
        backend: PlanarBackend,
        assumption: LocalAnalyticAssumption,
    ) -> Result<Self, ModalGreenError> {
        let w = omega.as_radians_per_second();
        if !w.is_finite() || w <= 0. || !anchor_beta_per_m.is_finite() {
            return Err(ModalGreenError::InvalidInput(
                "positive real frequency and finite real beta anchor required",
            ));
        }
        if !matches!(stack.left_termination(), Termination::Open)
            || !matches!(stack.right_termination(), Termination::Open)
        {
            return Err(ModalGreenError::Unsupported("open exteriors required"));
        }
        let k0_cm = w / SPEED_OF_LIGHT_CM_PER_SECOND;
        let k0 = constant(C::from(k0_cm));
        let mut exterior_epsilon_mu = [0.; 2];
        let mut exterior_values = [(C::from(0.), C::from(0.)); 2];
        let mut anchor_kappa_cm = [C::from(0.); 2];
        let anchor_beta_cm = anchor_beta_per_m * 0.01;
        for (side, (region, material)) in [
            (StackRegion::LeftExterior, stack.left_exterior()),
            (StackRegion::RightExterior, stack.right_exterior()),
        ]
        .into_iter()
        .enumerate()
        {
            let [e, m] = J::constitutive_tensors(region, material, &k0)?;
            let (ConstitutiveTensor::Isotropic(e), ConstitutiveTensor::Isotropic(m)) = (e, m)
            else {
                return Err(ModalGreenError::Unsupported(
                    "initial modal exteriors must be structurally isotropic",
                ));
            };
            let (e, m) = (e.value()[()], m.value()[()]);
            if !finite(e) || !finite(m) || e.im != 0. || m.im != 0. || e.re <= 0. || m.re <= 0. {
                return Err(ModalGreenError::Unsupported(
                    "initial modal exteriors require positive real epsilon and mu",
                ));
            }
            exterior_epsilon_mu[side] = e.re * m.re;
            exterior_values[side] = (e, m);
            let q2 = e.re * m.re * k0_cm * k0_cm - anchor_beta_cm * anchor_beta_cm;
            let scale = (e.re * m.re * k0_cm * k0_cm).max(anchor_beta_cm * anchor_beta_cm);
            if !q2.is_finite() || q2 >= -64. * f64::EPSILON * scale {
                return Err(ModalGreenError::Unsupported(
                    "guided anchor must be resolved and evanescent in both exteriors",
                ));
            }
            anchor_kappa_cm[side] = C::new(0., (-q2).sqrt());
        }
        let mut layers = Vec::new();
        for (i, layer) in stack.layers_left_to_right().iter().enumerate() {
            let [e, m] = J::constitutive_tensors(
                StackRegion::Layer(FiniteLayerIndex::new(i)),
                layer.material(),
                &k0,
            )?;
            layers.push(Host {
                epsilon: value_tensor(e).0,
                mu: value_tensor(m).0,
                width_cm: layer.thickness().as_centimetres(),
            });
        }
        let evaluator = match backend {
            PlanarBackend::Transfer4 => {
                Evaluator::Transfer(ComplexPlaneEvaluator::compile(stack, Transfer4::new())?)
            }
            PlanarBackend::Scatter4 => {
                Evaluator::Scatter(ComplexPlaneEvaluator::compile(stack, Scatter4::new())?)
            }
            _ => {
                return Err(ModalGreenError::Unsupported(
                    "use Transfer4 or Scatter4, including for scalar stacks",
                ));
            }
        };
        Ok(Self {
            evaluator,
            k0_cm,
            anchor_beta_cm,
            exterior_epsilon_mu,
            exterior_values,
            anchor_kappa_cm,
            layers,
            assumption,
            #[cfg(feature = "modal")]
            source_mode_point: None,
        })
    }

    pub fn k0_per_m(&self) -> f64 {
        self.k0_cm * 100.
    }
    pub fn anchor_beta_per_m(&self) -> f64 {
        self.anchor_beta_cm * 100.
    }

    fn host(&self, point: LayerPoint) -> Result<&Host, ModalGreenError> {
        let host = self
            .layers
            .get(point.layer.get())
            .ok_or(ModalGreenError::InvalidInput("finite layer index"))?;
        let depth = point.depth.as_centimetres();
        if !depth.is_finite() || depth <= 0. || depth >= host.width_cm {
            return Err(ModalGreenError::InvalidInput(
                "point must be strictly inside a finite layer",
            ));
        }
        Ok(host)
    }
    fn global(&self, point: LayerPoint) -> Length<f64> {
        Length::centimetres(
            self.layers[..point.layer.get()]
                .iter()
                .map(|h| h.width_cm)
                .sum::<f64>()
                + point.depth.as_centimetres(),
        )
    }
    fn analytic_inputs(
        &self,
        beta_per_m: C,
    ) -> Result<(CanonicalCoordinates<J>, ExteriorWavevectors<J>), ModalGreenError> {
        if !finite(beta_per_m) {
            return Err(ModalGreenError::InvalidInput("nonfinite beta"));
        }
        let beta = <J as SeedJet>::variable(arr0(beta_per_m * 0.01), 0)
            .map_err(|_| ModalGreenError::InvalidInput("beta derivative seed"))?;
        let k0 = constant(C::from(self.k0_cm));
        let mut branches = Vec::with_capacity(2);
        for side in 0..2 {
            let q2 = k0
                .square()
                .scale(C::from(self.exterior_epsilon_mu[side]))
                .subtract(&beta.square());
            let anchor2 = self.anchor_kappa_cm[side] * self.anchor_kappa_cm[side];
            let ratio = q2.scale(C::from(1.) / anchor2);
            let value = ratio.value()[()];
            // An explicit local chart: relative squared root stays in the open
            // right half-plane. No adaptive square-root sign or branch crossing.
            if !finite(value) || value.re <= 64. * f64::EPSILON {
                return Err(ModalGreenError::AnalyticSheet { beta_per_m, side });
            }
            let q = ratio.sqrt().scale(self.anchor_kappa_cm[side]);
            branches.push(ExteriorBranch::Pair([q.clone(), q]));
        }
        let exterior =
            ExteriorWavevectors::from_branches(Some(branches.remove(0)), Some(branches.remove(0)));
        let coordinates = CanonicalCoordinates::new(k0, beta);
        Ok((coordinates, exterior))
    }

    /// Regular physical electric dyad and separate contact coefficient, in SI.
    /// Sources/observers must be distinct finite-layer interior points.
    pub fn at(
        &self,
        beta_per_m: C,
        source: LayerPoint,
        observer: LayerPoint,
    ) -> Result<SpectralDyad, ModalGreenError> {
        let source_host = self.host(source)?;
        let observer_host = self.host(observer)?;
        let (coordinates, exterior) = self.analytic_inputs(beta_per_m)?;
        let k0 = self.k0_per_m();
        let k = [beta_per_m, C::from(0.)];
        let prefactor = C::i() * k0 * Z0_OHM;
        let mut result = SpectralDyad {
            source_z: self.global(source),
            regular_m: [[C::from(0.); 3]; 3],
            contact_coefficient_m2: [[C::from(0.); 3]; 3],
            minimum_matching_margin: f64::INFINITY,
            attenuation_underflow_possible: false,
            prefactor,
        };
        let mut jumps = Vec::new();
        for column in 0..3 {
            let mut p = [C::from(0.); 3];
            p[column] = C::from(1.);
            jumps.push(electric_jump_analytic(&source_host.epsilon, k0, k, p)?);
        }
        let responses = retained!(&self.evaluator, coordinates, exterior, |state| {
            let mut responses = Vec::new();
            for jump in &jumps {
                responses.push(state.coupled_source_jump_response(
                    source.core(),
                    observer.core(),
                    jump.tangential.into(),
                )?);
            }
            responses
        });
        for (column, (jump, response)) in jumps.iter().zip(responses).enumerate() {
            let field = reconstruct_analytic(
                &observer_host.epsilon,
                &observer_host.mu,
                k0,
                k,
                &TangentialState::from(response.tangential_state),
            )?;
            for row in 0..3 {
                result.regular_m[row][column] = field.electric_fourier_v_m[row] / prefactor;
                result.contact_coefficient_m2[row][column] =
                    jump.contact_electric_v_m2[row] / prefactor;
            }
            result.minimum_matching_margin = result
                .minimum_matching_margin
                .min(response.relative_matching_margin);
        }
        Ok(result)
    }

    /// Physical simple-pole residue. `order` is caller-supplied reconciled local
    /// spectral evidence; this operation neither counts roots nor assumes Count(1).
    pub fn residue(
        &self,
        beta_per_m: C,
        order: CoupledPoleOrder,
        source: LayerPoint,
        observer: LayerPoint,
    ) -> Result<ElectricGreenResidue, ModalGreenError> {
        let source_host = self.host(source)?;
        let observer_host = self.host(observer)?;
        if source.layer == observer.layer
            && source.depth.as_centimetres() == observer.depth.as_centimetres()
        {
            return Err(ModalGreenError::Unsupported(
                "use coincident_residue for the regular interior residue limit",
            ));
        }
        self.residue_value(
            beta_per_m,
            order,
            source,
            observer,
            [source_host, observer_host],
        )
    }

    /// Unique regular modal residue at a strict finite-layer interior point.
    ///
    /// The analytic source jump has zero beta residue. Its Laurent coefficient
    /// therefore obeys homogeneous Maxwell continuity; both directed interior
    /// limits agree. This returns that coefficient, not a directed off-pole
    /// Green trace or a contact distribution. No epsilon averaging is performed.
    /// Pole order, local sheet, nullity and conditioning checks remain mandatory.
    pub fn coincident_residue(
        &self,
        beta_per_m: C,
        order: CoupledPoleOrder,
        point: LayerPoint,
    ) -> Result<ElectricGreenResidue, ModalGreenError> {
        let host = self.host(point)?;
        self.residue_value(beta_per_m, order, point, point, [host, host])
    }

    fn residue_value(
        &self,
        beta_per_m: C,
        order: CoupledPoleOrder,
        source: LayerPoint,
        observer: LayerPoint,
        hosts: [&Host; 2],
    ) -> Result<ElectricGreenResidue, ModalGreenError> {
        let [source_host, observer_host] = hosts;
        let (coordinates, exterior) = self.analytic_inputs(beta_per_m)?;
        let core = retained!(&self.evaluator, coordinates, exterior, |state| {
            state.coupled_pole_residue(
                PoleVariable::BetaAtFixedK0,
                order,
                source.core(),
                observer.core(),
            )?
        });
        let k0 = self.k0_per_m();
        let physical = physical_residue(&core, source_host, observer_host, k0, beta_per_m)?;
        let green_residue = physical.map(|row| row.map(|v| v / (C::i() * k0 * Z0_OHM)));
        if !green_residue.iter().flatten().copied().all(finite) {
            return Err(DrivenError::NonFiniteResult.into());
        }
        Ok(ElectricGreenResidue {
            source,
            observer,
            k0_per_m: self.k0_per_m(),
            beta_per_m,
            green_residue,
            current_response_residue_ohm_per_m: physical,
            core_evidence: core,
            assumption: self.assumption,
            #[cfg(feature = "modal")]
            source_mode_point: self.source_mode_point.clone(),
        })
    }
}

// Core's analytic left source row is bilinear, never additionally conjugated.
// Factoring here also keeps future source/observation projections separable.
fn physical_residue(
    core: &CoupledPoleResidue,
    source: &Host,
    observer: &Host,
    k0: f64,
    beta: C,
) -> Result<[[C; 3]; 3], ModalGreenError> {
    let k = [beta, C::from(0.)];
    let right = reconstruct_analytic(
        &observer.epsilon,
        &observer.mu,
        k0,
        k,
        &TangentialState::from(core.right_field),
    )?
    .electric_fourier_v_m;
    let mut result = [[C::from(0.); 3]; 3];
    for column in 0..3 {
        let mut p = [C::from(0.); 3];
        p[column] = C::from(1.);
        let jump = electric_jump_analytic(&source.epsilon, k0, k, p)?;
        let left: C = (0..4)
            .map(|i| core.left_source[i] * jump.tangential[i])
            .sum();
        for row in 0..3 {
            result[row][column] = -100. * right[row] * left / core.denominator;
        }
    }
    Ok(result)
}

#[cfg(feature = "modal")]
impl GuidedBetaGreen<lamina_core::AnalyticalMaterialRegion<C>> {
    /// Adapt an existing accepted fixed-frequency ModePoint without rediscovery.
    /// The local premise and reconciled order are still separate obligations.
    /// Returns an explicit refusal if its exterior signature is not on this
    /// bounded positive-isotropic guided sheet. Requires the modal feature/Rust1.94.
    pub fn from_mode_point(
        point: &lamina_mode::ModePoint,
        backend: PlanarBackend,
        assumption: LocalAnalyticAssumption,
    ) -> Result<Self, ModalGreenError> {
        let provenance = point.provenance();
        let lamina_mode::SearchCoordinate::InPlane { fixed_k0 } = provenance.direction() else {
            return Err(ModalGreenError::Unsupported(
                "mode point must solve beta at fixed real frequency",
            ));
        };
        let signature = point
            .signature()
            .map_err(|_| ModalGreenError::Unsupported("mode branch signature unavailable"))?;
        if !finite(signature.k0)
            || signature.k0.im != 0.
            || (signature.k0.re - fixed_k0).abs() > 64. * f64::EPSILON * fixed_k0.abs().max(1.)
        {
            return Err(ModalGreenError::InvalidInput(
                "mode held frequency/signature mismatch",
            ));
        }
        let mut context = Self::compile(
            provenance.stack(),
            AngularFrequency::radians_per_second(fixed_k0 * SPEED_OF_LIGHT_CM_PER_SECOND),
            signature.k_parallel.re * 100.,
            backend,
            assumption,
        )?;
        let (_, exterior) = context.analytic_inputs(signature.k_parallel * 100.)?;
        for (side, branch) in [exterior.left(), exterior.right()].into_iter().enumerate() {
            let expected = signature.pairs[side]
                .or_else(|| [signature.left, signature.right][side].map(|v| [v, v]))
                .ok_or(ModalGreenError::Unsupported(
                    "mode requires open exterior signatures",
                ))?;
            let actual = branch
                .and_then(|b| match b {
                    ExteriorBranch::Pair(p) => Some(p),
                    _ => None,
                })
                .ok_or(ModalGreenError::Unsupported(
                    "coupled branch signature unavailable",
                ))?;
            for i in 0..2 {
                if (actual[i].value()[()] - expected[i]).norm() > 1e-10 + 1e-8 * expected[i].norm()
                {
                    return Err(ModalGreenError::Unsupported(
                        "mode signature belongs to a different analytic sheet",
                    ));
                }
            }
        }
        context.source_mode_point = Some(point.clone());
        Ok(context)
    }
    pub fn source_mode_point(&self) -> Option<&lamina_mode::ModePoint> {
        self.source_mode_point.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lamina_core::material::Constant;
    #[test]
    fn frozen_exterior_derivatives_fail_the_independent_residue_contract()
    -> Result<(), ModalGreenError> {
        let stack = Stack::from_analytical_materials(Constant::vacuum(), Constant::vacuum())
            .analytical_layer(Constant::dielectric(4.), Length::centimetres(0.6))
            .finalise();
        let beta = C::from(390.8154005915595);
        let context = GuidedBetaGreen::compile(
            &stack,
            AngularFrequency::radians_per_second(240. * 299_792_458.),
            beta.re,
            PlanarBackend::Scatter4,
            LocalAnalyticAssumption::DeclaredLocallyAnalytic,
        )
        .unwrap();
        let source = LayerPoint::new(0, Length::centimetres(0.39));
        let observer = LayerPoint::new(0, Length::centimetres(0.17));
        let correct = context
            .residue(beta, CoupledPoleOrder::Count(1), source, observer)
            .unwrap();
        let (coordinates, exterior) = context.analytic_inputs(beta).unwrap();
        let freeze = |b: Option<&ExteriorBranch<J>>| match b.unwrap() {
            ExteriorBranch::Pair(p) => {
                ExteriorBranch::Pair(p.each_ref().map(|v| constant(v.value()[()])))
            }
            ExteriorBranch::Scalar(_) => unreachable!(),
        };
        let wrong = ExteriorWavevectors::from_branches(
            Some(freeze(exterior.left())),
            Some(freeze(exterior.right())),
        );
        let core = retained!(&context.evaluator, coordinates, wrong, |state| {
            state
                .coupled_pole_residue(
                    PoleVariable::BetaAtFixedK0,
                    CoupledPoleOrder::Count(1),
                    source.core(),
                    observer.core(),
                )
                .unwrap()
        });
        let wrong = physical_residue(
            &core,
            context.host(source).unwrap(),
            context.host(observer).unwrap(),
            240.,
            beta,
        )
        .unwrap();
        let difference: f64 = wrong
            .iter()
            .flatten()
            .zip(correct.current_response_residue_ohm_per_m.iter().flatten())
            .map(|(a, b)| (*a - *b).norm_sqr())
            .sum();
        let scale: f64 = correct
            .current_response_residue_ohm_per_m
            .iter()
            .flatten()
            .map(|v| v.norm_sqr())
            .sum();
        assert!(difference.sqrt() / scale.sqrt() > 1e-3);
        Ok(())
    }

    #[test]
    fn physical_factors_are_covariant_under_complex_modal_gauges() {
        let stack = Stack::from_analytical_materials(Constant::vacuum(), Constant::vacuum())
            .analytical_layer(Constant::dielectric(4.), Length::centimetres(0.6))
            .finalise();
        let context = GuidedBetaGreen::compile(
            &stack,
            AngularFrequency::radians_per_second(240. * 299_792_458.),
            390.8154005915595,
            PlanarBackend::Scatter4,
            LocalAnalyticAssumption::DeclaredLocallyAnalytic,
        )
        .unwrap();
        let source = LayerPoint::new(0, Length::centimetres(0.39));
        let observer = LayerPoint::new(0, Length::centimetres(0.17));
        let residue = context
            .residue(
                C::from(390.8154005915595),
                CoupledPoleOrder::Count(1),
                source,
                observer,
            )
            .unwrap();
        let a = C::new(0.3, 0.7);
        let b = C::new(-0.4, 0.2);
        let mut core = residue.core_evidence;
        core.right_field = core.right_field.map(|v| a * v);
        core.left_source = core.left_source.map(|v| b * v);
        core.denominator *= a * b;
        let transformed = physical_residue(
            &core,
            context.host(source).unwrap(),
            context.host(observer).unwrap(),
            240.,
            residue.beta_per_m,
        )
        .unwrap();
        for (actual, expected) in transformed
            .iter()
            .flatten()
            .zip(residue.current_response_residue_ohm_per_m.iter().flatten())
        {
            assert!((*actual - *expected).norm() < 1e-8 + 1e-10 * expected.norm());
        }
        // Extra left conjugation does not preserve the complex gauge contract.
        core.left_source = core.left_source.map(|v| v.conj());
        let wrong = physical_residue(
            &core,
            context.host(source).unwrap(),
            context.host(observer).unwrap(),
            240.,
            residue.beta_per_m,
        )
        .unwrap();
        let difference: f64 = wrong
            .iter()
            .flatten()
            .zip(transformed.iter().flatten())
            .map(|(a, b)| (*a - *b).norm_sqr())
            .sum();
        assert!(difference.sqrt() > 1.);
    }
}

mod factors;
pub use factors::{
    FactorisedElectricResidue, PhysicalResidueFactor, PhysicalResidueFactors, ResidueFactorError,
    ResidueFactorReference, ResidueFactorRole,
};

mod projected;
pub use projected::{
    FixedProfileAssumption, FixedResidueProjection, ProjectedResidueReference,
    ResidueIntegralControls, ResidueProjectionError, ResidueProjectionEvidence,
    ResidueProjectionQuadrature,
};

pub use projected::{ProjectedResidueFactors, ResidueCouplingEvidence, ResidueFactorQuadrature};

mod remainder;
pub use remainder::*;
