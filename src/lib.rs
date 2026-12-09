//! Continuous driven Maxwell foundations, independent of numerical backend.
//!
//! Accept existing core/mode `Stack` structures, including isotropic and full
//! tensor regions. The common source jump and reconstruction use the canonical
//! state `(Ex, Z0 Hy, Ey, -Z0 Hx)`. There is no Green-specific material schema.
//! Four-backend validation uses published core 0.2.3. This alpha exposes bounded
//! continuous operators; it does not solve a self-consistent patterned device.

mod adapter;
mod isotropic;
pub use adapter::{CompiledBackground, PlanarBackend, PointResponse, PreparedBackground};
mod channels;
mod power;
mod projected_green;
pub use projected_green::PairedElectricResponse;
mod projection;
pub use power::{ChannelPowerOperator, ExteriorPower, PowerAccounting, RadiationResult};
pub use projected_green::{
    GreenIntegrandError, GreenProjectionError, GreenProjectionEvidence, GreenProjectionQuadrature,
    ObservationBasis, ObservationProfile, ObservationQuadrature, Pairing, ProjectedElectricGreen,
};
pub use projection::{
    ProjectedRadiation, ProjectionError, ProjectionResponse, SourceBasis, SourceProfile,
};
mod green;
pub use channels::{
    ChannelAmplitudes, ChannelProfileError, ChannelQuadratureEvidence, ChannelRegime, ExteriorSide,
    OutgoingChannel, OutgoingChannels, Polarisation,
};
mod profile;
pub use green::{SpectralDyad, SpectralGreen};
pub mod source;
pub use isotropic::{DrivenError, FieldSample, LimitSide, Z0_OHM};
use lamina_core::Stack;
pub use lamina_units::{AngularFrequency, Length};
pub use num_complex::Complex64 as Complex;
pub use profile::{
    ProfileError, ProfileFields, ProfileIntegrandError, ProfileQuadrature, VerticalCurrent,
};

/// Existing scalar implementations retained as reference adapters, not the
/// general structure/API boundary. No anisotropic solve is implied by this module.
pub mod reference {
    pub use crate::isotropic::{DrivenPoint, ScalarBackend, SpectralBackground};
}

/// A continuous physical problem over an existing Lamina stack representation.
/// `M` can be a scalar handle or the same tensor region used by mode's ModeStack.
/// Backend compatibility and numerical eligibility are checked by `compile`.
#[derive(Clone, Debug)]
pub struct DrivenProblem<M> {
    stack: Stack<M, f64>,
    omega: AngularFrequency<f64>,
    parallel_per_m: [f64; 2],
}
impl<M> DrivenProblem<M> {
    pub fn new(
        stack: Stack<M, f64>,
        omega: AngularFrequency<f64>,
        parallel_per_m: [f64; 2],
    ) -> Result<Self, DrivenError> {
        let w = omega.as_radians_per_second();
        if !w.is_finite() || w <= 0. || !parallel_per_m.into_iter().all(f64::is_finite) {
            return Err(DrivenError::InvalidInput("spectral coordinates"));
        }
        Ok(Self {
            stack,
            omega,
            parallel_per_m,
        })
    }
    pub fn stack(&self) -> &Stack<M, f64> {
        &self.stack
    }
    pub fn angular_frequency(&self) -> AngularFrequency<f64> {
        self.omega
    }
    pub fn transverse_wavevector_per_m(&self) -> [f64; 2] {
        self.parallel_per_m
    }
}

mod modal_green;
pub use modal_green::{
    ElectricGreenResidue, FactorisedElectricResidue, GuidedBetaGreen, LayerPoint,
    LocalAnalyticAssumption, ModalGreenError, PhysicalResidueFactor, PhysicalResidueFactors,
    ResidueFactorError, ResidueFactorReference, ResidueFactorRole,
};

pub use modal_green::{
    FixedProfileAssumption, FixedResidueProjection, ProjectedResidueReference,
    ResidueIntegralControls, ResidueProjectionError, ResidueProjectionEvidence,
    ResidueProjectionQuadrature,
};

pub use modal_green::{ProjectedResidueFactors, ResidueCouplingEvidence, ResidueFactorQuadrature};

pub use modal_green::{
    PoleSubtractedProjection, PoleSubtractedResponse, PoleSubtractionControls,
    PoleSubtractionError, PoleSubtractionEvidence,
};
