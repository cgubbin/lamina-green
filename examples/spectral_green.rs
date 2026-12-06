//! Green dyad demonstration and a small matched-workload timing baseline.
use lamina_core::{MaterialStack, Stack, material::Constant};
use lamina_green::{AngularFrequency, Complex as C, DrivenProblem, Length, PlanarBackend};
use std::{hint::black_box, time::Instant};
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
    let source = Length::nanometres(100.);
    let observation = Length::nanometres(400.);
    for backend in [
        PlanarBackend::Scatter2,
        PlanarBackend::Transfer2,
        PlanarBackend::Scatter4,
        PlanarBackend::Transfer4,
    ] {
        let background = problem.compile(backend)?;
        let green = background.spectral_green();
        let dyad = green.at(source, observation)?;
        println!("{backend:?} G regular [m]: {:?}", dyad.regular_m);
        // Contact is a coefficient at source, not added to this off-source value.
        println!(
            "{backend:?} delta coefficient [m^2]: {:?}",
            dyad.contact_coefficient_m2
        );
        let moment = [C::new(0., 0.), C::new(1e-18, 0.), C::new(0., 0.)];
        println!(
            "{backend:?} Ehat [V m]: {:?}",
            dyad.regular_electric_from_moment(moment)?
        );
        for repeat in 0..5 {
            let start = Instant::now();
            for _ in 0..100 {
                black_box(
                    background
                        .electric_point(source, moment)?
                        .field_at(observation)?,
                );
            }
            let point = start.elapsed().as_secs_f64() / 100.;
            let start = Instant::now();
            for _ in 0..100 {
                black_box(green.at(source, observation)?);
            }
            let tensor = start.elapsed().as_secs_f64() / 100.;
            println!("timing,{backend:?},{repeat},{point:.9},{tensor:.9}");
        }
    }
    Ok(())
}
