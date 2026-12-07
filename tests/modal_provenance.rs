#![cfg(feature = "modal")]
use lamina_core::{CoupledPoleOrder, Polarisation, Stack, material::Constant};
use lamina_green::{
    GuidedBetaGreen, LayerPoint, Length, LocalAnalyticAssumption, PlanarBackend,
    ResidueFactorReference,
};
use lamina_mode::{AnalyticAssumption, GuidedDirection, GuidedWindow, enumerate_guided_modes};

#[test]
fn accepted_mode_point_preserves_provenance_and_requires_separate_local_order() {
    let stack = Stack::from_analytical_materials(Constant::vacuum(), Constant::vacuum())
        .analytical_layer(Constant::dielectric(4.), Length::centimetres(0.6))
        .finalise();
    let request = GuidedWindow {
        wavelength: Length::centimetres(std::f64::consts::TAU / 2.4),
        family: Polarisation::TransverseElectric.into(),
        direction: GuidedDirection::Forward,
        abs_beta: [2.401, 4.799],
        cutoff_margin: 1e-7,
        phase_tolerance: 1e-12,
        max_subdivisions: 1000,
        refinement: Default::default(),
        assumption: AnalyticAssumption::CallerAssumedHolomorphicPoleFree,
    };
    let basis = enumerate_guided_modes(stack, request).unwrap();
    assert!(basis.is_complete());
    assert_eq!(basis.modes.len(), 1);
    let point = &basis.modes[0];
    let context = GuidedBetaGreen::from_mode_point(
        point,
        PlanarBackend::Scatter4,
        LocalAnalyticAssumption::DeclaredLocallyAnalytic,
    )
    .unwrap();
    let source = LayerPoint::new(0, Length::centimetres(0.39));
    let observer = LayerPoint::new(0, Length::centimetres(0.17));
    let beta = point.signature().unwrap().k_parallel * 100.;
    assert!(
        context
            .residue(beta, CoupledPoleOrder::Unresolved, source, observer)
            .is_err()
    );
    let result = context
        .residue(beta, CoupledPoleOrder::Count(1), source, observer)
        .unwrap();
    let retained = result.source_mode_point.as_ref().unwrap();
    assert!(retained.provenance().same_domain(&point.provenance()));
    assert_eq!(retained.chart(), point.chart());
    assert_eq!(retained.candidate(), point.candidate());
    assert_eq!(
        context.source_mode_point().unwrap().physical_coordinate(),
        point.physical_coordinate()
    );
    let f = context
        .residue_factors(
            beta,
            CoupledPoleOrder::Count(1),
            ResidueFactorReference {
                source,
                observer,
                component: [1, 1],
            },
        )
        .unwrap();
    let factor_provenance = f.reference_residue().source_mode_point.as_ref().unwrap();
    assert!(
        factor_provenance
            .provenance()
            .same_domain(&point.provenance())
    );
    assert_eq!(factor_provenance.candidate(), point.candidate());
}
