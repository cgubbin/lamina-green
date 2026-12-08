//! Common physical pivot chart, independent of local matching/SVD gauges.
use super::*;

/// Reference chart for a rank-one physical residue, never an L2/power norm.
#[derive(Clone, Copy, Debug)]
pub struct ResidueFactorReference {
    pub source: LayerPoint,
    pub observer: LayerPoint,
    /// Electric observation row and electric-current column, each in 0..3.
    pub component: [usize; 2],
}

#[derive(Debug, thiserror::Error)]
pub enum ResidueFactorError {
    #[error(transparent)]
    Modal(#[from] ModalGreenError),
    #[error(
        "reference pivot is unresolved: |pivot|/||R||F={relative_pivot:e}, minimum {minimum:e}"
    )]
    UnresolvedReference { relative_pivot: f64, minimum: f64 },
    #[error("reference physical/state pivot margin is unresolved: {margin:e}, minimum {minimum:e}")]
    UnresolvedStateReference { margin: f64, minimum: f64 },
    #[error("reference residue is not numerically rank one: relative defect {0:e}")]
    NotRankOne(f64),
    #[error("nonfinite physical residue factor")]
    NonFinite,
}

/// Source rows are linear, without conjugation; observation factors are columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidueFactorRole {
    Source,
    Observation,
}

#[derive(Clone, Debug)]
pub struct PhysicalResidueFactor {
    pub point: LayerPoint,
    pub role: ResidueFactorRole,
    /// Dimensionless, in the explicit reference-component convention.
    pub values: [C; 3],
    /// Actual local simple-pole/nullity/transversality checks, not a physical norm.
    pub core_evidence: CoupledPoleResidue,
}

#[derive(Clone, Debug)]
pub struct FactorisedElectricResidue {
    pub green_residue: [[C; 3]; 3],
    pub current_response_residue_ohm_per_m: [[C; 3]; 3],
    pub source: PhysicalResidueFactor,
    pub observation: PhysicalResidueFactor,
}

/// A fixed-pole, common physical chart: R(z,s)=u(z) v(s)^T.
///
/// `u=R(z,s0)[:,j]/p`, `v=R(o0,s)[i,:]`, `p=R(o0,s0)[i,j]`.
/// Every R in this identity is gauge-invariant. No local SVD vectors are aligned
/// or assumed to share a phase. u_i(o0)=1; neither factor is power normalised.
#[derive(Clone, Debug)]
pub struct PhysicalResidueFactors<M> {
    context: GuidedBetaGreen<M>,
    beta: C,
    order: CoupledPoleOrder,
    reference: ResidueFactorReference,
    seed: ElectricGreenResidue,
    relative_pivot: f64,
    rank_one_defect: f64,
    state_pivot_margin: f64,
}

fn norm(matrix: &[[C; 3]; 3]) -> f64 {
    matrix
        .iter()
        .flatten()
        .fold(0_f64, |n, v| n.hypot(v.norm()))
}
fn same(a: LayerPoint, b: LayerPoint) -> bool {
    a.layer == b.layer && a.depth.as_centimetres() == b.depth.as_centimetres()
}

impl<M: Clone> GuidedBetaGreen<M>
where
    J: TensorConstitutiveLift<ComplexPlane, M>,
{
    /// Construct one explicitly chosen, resolved physical reference chart.
    /// The simple-pole order and local analytic premise remain caller obligations.
    pub fn residue_factors(
        &self,
        beta: C,
        order: CoupledPoleOrder,
        reference: ResidueFactorReference,
    ) -> Result<PhysicalResidueFactors<M>, ResidueFactorError> {
        let [i, j] = reference.component;
        if i >= 3 || j >= 3 {
            return Err(ModalGreenError::InvalidInput(
                "factor reference components must be in 0..3",
            )
            .into());
        }
        let seed = self.residue(beta, order, reference.source, reference.observer)?;
        let matrix = &seed.green_residue;
        let scale = norm(matrix);
        let pivot = matrix[i][j];
        let relative_pivot = if scale > 0. { pivot.norm() / scale } else { 0. };
        // Bound chart amplification explicitly. This is an availability guard,
        // not an error bound; callers choose a different reference if refused.
        const MINIMUM: f64 = 1e-4;
        if !relative_pivot.is_finite() || relative_pivot < MINIMUM {
            return Err(ResidueFactorError::UnresolvedReference {
                relative_pivot,
                minimum: MINIMUM,
            });
        }
        // A matrix-relative pivot alone misses a TOTAL electric field/source
        // node: the whole matrix is small. Use a gauge-invariant bound formed
        // from the full impedance-scaled state, left row and electric jump map.
        // This is a conditioning diagnostic, not a physical energy/L2 norm.
        let host = self.host(reference.observer)?;
        let k0 = self.k0_per_m();
        let k = [beta, C::from(0.)];
        let field = reconstruct_analytic(
            &host.epsilon,
            &host.mu,
            k0,
            k,
            &TangentialState::from(seed.core_evidence.right_field),
        )
        .map_err(ModalGreenError::from)?;
        let state_norm = field
            .electric_fourier_v_m
            .into_iter()
            .chain(field.magnetic_fourier_a_m.map(|v| v * Z0_OHM))
            .fold(0_f64, |n, v| n.hypot(v.norm()));
        let left_norm = seed
            .core_evidence
            .left_source
            .into_iter()
            .fold(0_f64, |n, v| n.hypot(v.norm()));
        let mut jump_norm = 0_f64;
        for c in 0..3 {
            let mut moment = [C::from(0.); 3];
            moment[c] = C::from(1.);
            let jump = electric_jump_analytic(&self.host(reference.source)?.epsilon, k0, k, moment)
                .map_err(ModalGreenError::from)?;
            for v in jump.tangential.iter() {
                jump_norm = jump_norm.hypot(v.norm());
            }
        }
        let bound = 100. * state_norm * left_norm * jump_norm
            / (seed.core_evidence.denominator.norm() * k0 * Z0_OHM);
        let state_pivot_margin = pivot.norm() / bound;
        if !state_pivot_margin.is_finite() || state_pivot_margin < MINIMUM {
            return Err(ResidueFactorError::UnresolvedStateReference {
                margin: state_pivot_margin,
                minimum: MINIMUM,
            });
        }
        let error = std::array::from_fn(|r| {
            std::array::from_fn(|c| matrix[r][c] - matrix[r][j] * (matrix[i][c] / pivot))
        });
        let rank_one_defect = norm(&error) / scale;
        if !rank_one_defect.is_finite() || rank_one_defect > 1e-8 {
            return Err(ResidueFactorError::NotRankOne(rank_one_defect));
        }
        Ok(PhysicalResidueFactors {
            context: self.clone(),
            beta,
            order,
            reference,
            seed,
            relative_pivot,
            rank_one_defect,
            state_pivot_margin,
        })
    }
}

impl<M: Clone> PhysicalResidueFactors<M>
where
    J: TensorConstitutiveLift<ComplexPlane, M>,
{
    pub(super) fn context(&self) -> &GuidedBetaGreen<M> {
        &self.context
    }
    pub fn beta_per_m(&self) -> C {
        self.beta
    }
    pub fn k0_per_m(&self) -> f64 {
        self.context.k0_per_m()
    }
    pub fn pole_order(&self) -> CoupledPoleOrder {
        self.order
    }
    pub fn reference(&self) -> ResidueFactorReference {
        self.reference
    }
    pub fn reference_residue(&self) -> &ElectricGreenResidue {
        &self.seed
    }
    pub fn relative_pivot(&self) -> f64 {
        self.relative_pivot
    }
    pub fn rank_one_defect(&self) -> f64 {
        self.rank_one_defect
    }

    /// Gauge-invariant reference-component margin relative to a bound using
    /// the full impedance-scaled state and the electric source jump map.
    pub fn state_pivot_margin(&self) -> f64 {
        self.state_pivot_margin
    }

    // Factor samples describe homogeneous pole fields/coupling, not a directed
    // off-pole Green trace. Core already evaluates these at the matching plane.
    // This keeps the chart defined at its own anchors without broadening the
    // published physical coincident-residue/complete-distribution contract.
    fn sample(
        &self,
        source: LayerPoint,
        observer: LayerPoint,
    ) -> Result<([[C; 3]; 3], CoupledPoleResidue), ResidueFactorError> {
        let source_host = self.context.host(source)?;
        let observer_host = self.context.host(observer)?;
        let (coordinates, exterior) = self.context.analytic_inputs(self.beta)?;
        let core = (|| -> Result<CoupledPoleResidue, ModalGreenError> {
            Ok(retained!(
                &self.context.evaluator,
                coordinates,
                exterior,
                |state| {
                    state.coupled_pole_residue(
                        PoleVariable::BetaAtFixedK0,
                        self.order,
                        source.core(),
                        observer.core(),
                    )?
                }
            ))
        })()?;
        let k0 = self.k0_per_m();
        let h = physical_residue(&core, source_host, observer_host, k0, self.beta)?;
        let g = h.map(|row| row.map(|v| v / (C::i() * k0 * Z0_OHM)));
        if !g.iter().flatten().copied().all(finite) {
            return Err(ResidueFactorError::NonFinite);
        }
        Ok((g, core))
    }
    pub fn observation(
        &self,
        point: LayerPoint,
    ) -> Result<PhysicalResidueFactor, ResidueFactorError> {
        let (matrix, core_evidence) = self.sample(self.reference.source, point)?;
        let [i, j] = self.reference.component;
        let pivot = self.seed.green_residue[i][j];
        let values = std::array::from_fn(|r| matrix[r][j] / pivot);
        if !values.into_iter().all(finite) {
            return Err(ResidueFactorError::NonFinite);
        }
        Ok(PhysicalResidueFactor {
            point,
            role: ResidueFactorRole::Observation,
            values,
            core_evidence,
        })
    }
    pub fn source(&self, point: LayerPoint) -> Result<PhysicalResidueFactor, ResidueFactorError> {
        let (matrix, core_evidence) = self.sample(point, self.reference.observer)?;
        let values = matrix[self.reference.component[0]];
        Ok(PhysicalResidueFactor {
            point,
            role: ResidueFactorRole::Source,
            values,
            core_evidence,
        })
    }
    /// Reconstruct supported distinct-interior physical residues. Diagonal
    /// acceptance remains P02; no contact term or off-pole trace is added here.
    pub fn residue(
        &self,
        source: LayerPoint,
        observer: LayerPoint,
    ) -> Result<FactorisedElectricResidue, ResidueFactorError> {
        if same(source, observer) {
            return Err(ModalGreenError::Unsupported(
                "coincident source/observer residue is unsupported by this factor contract",
            )
            .into());
        }
        self.product(source, observer)
    }

    /// Unique regular coincident interior pole coefficient. No off-pole trace
    /// averaging, contact term or interface source is included.
    pub fn coincident_residue(
        &self,
        point: LayerPoint,
    ) -> Result<FactorisedElectricResidue, ResidueFactorError> {
        self.product(point, point)
    }

    fn product(
        &self,
        source: LayerPoint,
        observer: LayerPoint,
    ) -> Result<FactorisedElectricResidue, ResidueFactorError> {
        let source = self.source(source)?;
        let observation = self.observation(observer)?;
        let green_residue: [[C; 3]; 3] = std::array::from_fn(|r| {
            std::array::from_fn(|c| observation.values[r] * source.values[c])
        });
        let current_response_residue_ohm_per_m =
            green_residue.map(|row| row.map(|v| C::i() * self.k0_per_m() * Z0_OHM * v));
        if !green_residue
            .iter()
            .flatten()
            .chain(current_response_residue_ohm_per_m.iter().flatten())
            .copied()
            .all(finite)
        {
            return Err(ResidueFactorError::NonFinite);
        }
        Ok(FactorisedElectricResidue {
            green_residue,
            current_response_residue_ohm_per_m,
            source,
            observation,
        })
    }
}
