//! Manual baseline: compile, point+field and profile costs are reported separately.
use lamina_core::{MaterialStack, Stack, material::Constant};
use lamina_green::{
    AngularFrequency, Complex as C, DrivenProblem, Length, LimitSide, PlanarBackend,
    ProfileQuadrature, VerticalCurrent,
};
use std::{hint::black_box, time::Instant};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    for layers in [2, 10] {
        let mut builder =
            Stack::from_materials(Constant::dielectric(1.), Constant::dielectric(2.25));
        for i in 0..layers {
            builder.push_material_layer(
                Constant::dielectric(if i % 2 == 0 { 4. } else { 2.25 }),
                Length::nanometres(100.),
            );
        }
        let stack: MaterialStack<C> = builder.finalise();
        let problem = DrivenProblem::new(
            stack,
            AngularFrequency::radians_per_second(
                2. * std::f64::consts::PI * 299_792_458. / 1.55e-6,
            ),
            [1e6, 0.],
        )?;
        for backend in [
            PlanarBackend::Scatter2,
            PlanarBackend::Transfer2,
            PlanarBackend::Scatter4,
            PlanarBackend::Transfer4,
        ] {
            let start = Instant::now();
            for _ in 0..10 {
                black_box(problem.compile(backend)?);
            }
            let compile = start.elapsed().as_secs_f64() / 10.;
            let background = problem.compile(backend)?;
            let start = Instant::now();
            for _ in 0..100 {
                black_box(
                    background
                        .electric_point(
                            Length::nanometres(50.),
                            [C::new(0., 0.), C::new(1., 0.), C::new(0., 0.)],
                        )?
                        .field_at(Length::nanometres(150.))?,
                );
            }
            let point = start.elapsed().as_secs_f64() / 100.;
            let sample =
                |_: Length<f64>, _: LimitSide| Ok([C::new(0., 0.), C::new(1., 0.), C::new(0., 0.)]);
            let current = VerticalCurrent {
                support: [Length::nanometres(20.), Length::nanometres(80.)],
                discontinuities: &[],
                sample: &sample,
            };
            let start = Instant::now();
            let profile = background.apply_profile(
                &current,
                Length::nanometres(150.),
                ProfileQuadrature::default(),
            )?;
            println!(
                "{layers},{backend:?},{compile:.9},{point:.9},{:.9},{}",
                start.elapsed().as_secs_f64(),
                profile.quadrature_evaluations
            );
            black_box(profile);
        }
    }
    Ok(())
}
