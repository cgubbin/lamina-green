//! A continuous weak electric response, not a point field or a power kernel.
use lamina_core::{Stack, material::Constant};
use lamina_green::{
    AngularFrequency, Complex as C, DrivenProblem, GreenProjectionQuadrature, Length,
    ObservationBasis, ObservationProfile, Pairing, PlanarBackend, SourceBasis, SourceProfile,
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let zero = C::new(0., 0.);
    let vector = [zero, zero, C::new(1., 0.)];
    let positions = vec![Length::nanometres(0.), Length::nanometres(300.)];
    let sources = SourceBasis::new(vec![SourceProfile::piecewise_linear(
        positions.clone(),
        vec![vector; 2],
    )?])?;
    let observations = ObservationBasis::new(vec![ObservationProfile::piecewise_linear(
        positions,
        vec![vector; 2],
    )?])?;
    let stack =
        Stack::from_materials(Constant::dielectric(2.25), Constant::dielectric(2.25)).finalise();
    let omega =
        AngularFrequency::radians_per_second(2. * std::f64::consts::PI * 299_792_458. / 1.55e-6);
    let compiled = DrivenProblem::new(stack, omega, [0., 0.])?.compile(PlanarBackend::Scatter4)?;
    let response = compiled.project_electric_green(
        &sources,
        &observations,
        Pairing::SesquilinearL2,
        GreenProjectionQuadrature::default(),
    )?;
    println!("G [m^3]: {:?}", response.green_matrix_m3()?);
    println!(
        "paired E [V m^2]: {:?}",
        response.apply(&[C::new(1e-12, 0.)])?
    );
    Ok(())
}
