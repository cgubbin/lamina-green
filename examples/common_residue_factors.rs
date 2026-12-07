//! Manual P01 point-factor benchmark, not a projected-operator performance claim.
use lamina_core::{CoupledPoleOrder, Stack, material::Constant};
use lamina_green::{
    AngularFrequency, Complex as C, GuidedBetaGreen, LayerPoint, Length, LocalAnalyticAssumption,
    PhysicalResidueFactor, PlanarBackend, ResidueFactorReference,
};
use std::{hint::black_box, time::Instant};
fn p(z: f64) -> LayerPoint {
    LayerPoint::new(0, Length::centimetres(z * 100.))
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let stack = Stack::from_analytical_materials(Constant::vacuum(), Constant::vacuum())
        .analytical_layer(Constant::dielectric(4.), Length::centimetres(0.6))
        .finalise();
    let ctx = GuidedBetaGreen::compile(
        &stack,
        AngularFrequency::radians_per_second(240. * 299_792_458.),
        390.8154005915595,
        PlanarBackend::Scatter4,
        LocalAnalyticAssumption::DeclaredLocallyAnalytic,
    )?;
    let beta = C::from(390.8154005915595);
    let start = Instant::now();
    let factors = ctx.residue_factors(
        beta,
        CoupledPoleOrder::Count(1),
        ResidueFactorReference {
            source: p(0.0039),
            observer: p(0.0017),
            component: [1, 1],
        },
    )?;
    let preparation = start.elapsed().as_secs_f64();
    println!(
        "{{\"reference_seconds\":{preparation},\"relative_pivot\":{},\"state_pivot_margin\":{},\"cases\":[",
        factors.relative_pivot(),
        factors.state_pivot_margin()
    );
    for (index, n) in [4, 8, 16].into_iter().enumerate() {
        let sources: Vec<_> = (0..n)
            .map(|i| p(0.0004 + 0.005 * (i as f64 + 0.25) / n as f64))
            .collect();
        let observations: Vec<_> = (0..n)
            .map(|i| p(0.0004 + 0.005 * (i as f64 + 0.75) / n as f64))
            .collect();
        let start = Instant::now();
        let mut direct = Vec::new();
        for &o in &observations {
            for &s in &sources {
                direct.push(
                    ctx.residue(beta, CoupledPoleOrder::Count(1), s, o)?
                        .green_residue,
                );
            }
        }
        let direct_seconds = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let u: Vec<_> = observations
            .iter()
            .map(|&o| factors.observation(o))
            .collect::<Result<_, _>>()?;
        let v: Vec<_> = sources
            .iter()
            .map(|&s| factors.source(s))
            .collect::<Result<_, _>>()?;
        let factor_seconds = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let mut error = 0_f64;
        for (i, observation) in u.iter().enumerate() {
            for (j, source) in v.iter().enumerate() {
                for (r, &ur) in observation.values.iter().enumerate() {
                    for (c, &vc) in source.values.iter().enumerate() {
                        let actual = black_box(ur * vc);
                        error = error.max((actual - direct[i * n + j][r][c]).norm());
                    }
                }
            }
        }
        let reconstruct_seconds = start.elapsed().as_secs_f64();
        assert!(error < 1e-10);
        if index > 0 {
            println!(",");
        }
        print!(
            "{{\"n_source\":{n},\"n_observation\":{n},\"direct_calls\":{},\"factor_calls\":{},\"direct_seconds\":{direct_seconds},\"factor_seconds\":{factor_seconds},\"cached_reconstruct_seconds\":{reconstruct_seconds},\"max_absolute_error\":{error},\"factor_value_bytes\":{},\"factor_record_bytes\":{},\"dense_value_bytes\":{}}}",
            n * n,
            2 * n,
            2 * n * 3 * std::mem::size_of::<C>(),
            2 * n * std::mem::size_of::<PhysicalResidueFactor>(),
            n * n * 9 * std::mem::size_of::<C>()
        );
    }
    println!("]}}");
    Ok(())
}
