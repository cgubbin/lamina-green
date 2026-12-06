//! A continuous vertical electric current; the caller provides physical profiles.
use lamina_core::{MaterialStack, Stack, material::Constant};
use lamina_green::{
    AngularFrequency, Complex as C, DrivenProblem, Length, LimitSide, PlanarBackend,
    ProfileQuadrature, VerticalCurrent,
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let stack: MaterialStack<C> =
        Stack::from_materials(Constant::dielectric(1.), Constant::dielectric(2.25))
            .material_layer(Constant::dielectric(4.), Length::nanometres(220.))
            .finalise();
    let problem = DrivenProblem::new(
        stack,
        AngularFrequency::radians_per_second(2. * std::f64::consts::PI * 299_792_458. / 1.55e-6),
        [1e6, 0.],
    )?;
    let background = problem.compile(PlanarBackend::Scatter4)?;
    // Jhat(z) [A], the planar Fourier transform of volume current density.
    let sample =
        |_: Length<f64>, _: LimitSide| Ok([C::new(0., 0.), C::new(1., 0.), C::new(0., 0.)]);
    let current = VerticalCurrent {
        support: [Length::nanometres(20.), Length::nanometres(200.)],
        discontinuities: &[],
        sample: &sample,
    };
    let response = background.apply_profile(
        &current,
        Length::nanometres(400.),
        ProfileQuadrature::default(),
    )?;
    println!(
        "E Fourier [V m]: {:?}",
        response.fields.electric_fourier_v_m
    );
    println!(
        "quadrature estimate [V m]: {}, evaluations: {}",
        response.estimated_quadrature_error_v_m, response.quadrature_evaluations
    );
    Ok(())
}
