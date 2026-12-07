//! Fixed-frequency electric Green residue; no modal discovery or complete sum.
use lamina_core::{CoupledPoleOrder, Stack, material::Constant};
use lamina_green::{
    AngularFrequency, Complex as C, GuidedBetaGreen, LayerPoint, Length, LocalAnalyticAssumption,
    PlanarBackend,
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let stack = Stack::from_analytical_materials(Constant::vacuum(), Constant::vacuum())
        .analytical_layer(Constant::dielectric(4.), Length::centimetres(0.6))
        .finalise();
    // Independently solved symmetric-slab TE pole; canonical and SI units differ.
    let beta = C::from(390.8154005915595); // signed kx in rad/m, ky=0.
    let context = GuidedBetaGreen::compile(
        &stack,
        AngularFrequency::radians_per_second(240. * 299_792_458.),
        beta.re,
        PlanarBackend::Scatter4,
        LocalAnalyticAssumption::DeclaredLocallyAnalytic,
    )?;
    let source = LayerPoint::new(0, Length::centimetres(0.39));
    let observer = LayerPoint::new(0, Length::centimetres(0.17));
    // Count(1) is an explicit local spectral-order declaration, not inferred here.
    let started = std::time::Instant::now();
    let residue = context.residue(beta, CoupledPoleOrder::Count(1), source, observer)?;
    println!("Res_betaSI G (dimensionless): {:?}", residue.green_residue);
    println!("residue_seconds={:e}", started.elapsed().as_secs_f64());
    let offset = C::new(6e-6, 8e-6);
    let started = std::time::Instant::now();
    let direct = context.at(beta + offset, source, observer)?;
    println!(
        "scaled near-pole G: {:?}",
        direct.regular_m.map(|row| row.map(|v| offset * v))
    );
    println!(
        "direct_seconds={:e}; matching_margin={:e}",
        started.elapsed().as_secs_f64(),
        direct.minimum_matching_margin
    );
    println!(
        "separate analytic contact coefficient (m²): {:?}",
        direct.contact_coefficient_m2
    );
    // Moment p is a vertical-integrated planar Fourier current, in A m.
    let moment = [C::new(0.2, 0.1), C::new(0.3, -0.2), C::new(-0.1, 0.4)];
    println!(
        "current-response residue applied to p (V): {:?}",
        residue.electric_from_moment(moment)?
    );
    Ok(())
}
