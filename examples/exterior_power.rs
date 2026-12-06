//! Spectral exterior radiation power, retaining amplitudes and numerical evidence.
use lamina_core::{MaterialStack, Stack, material::Constant};
use lamina_green::{
    AngularFrequency, Complex as C, DrivenProblem, Length, LimitSide, PlanarBackend,
    ProfileQuadrature, VerticalCurrent,
};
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
    let moment = [C::new(0.3, 0.2), C::new(-0.4, 0.1), C::new(0.7, -0.2)];
    let sample = |_: Length<f64>, _: LimitSide| Ok(moment);
    let profile = VerticalCurrent {
        support: [Length::nanometres(20.), Length::nanometres(200.)],
        discontinuities: &[],
        sample: &sample,
    };
    for backend in [
        PlanarBackend::Scatter2,
        PlanarBackend::Transfer2,
        PlanarBackend::Scatter4,
        PlanarBackend::Transfer4,
    ] {
        let background = problem.compile(backend)?;
        let channels =
            background.outgoing_channels(Length::nanometres(-200.), Length::nanometres(400.))?;
        let power = channels.power_operator()?;
        let result = power.electric_point(source, moment)?;
        println!(
            "{backend:?} channel spectral power [W m^2]: {:?}; accounting {:?}",
            result.exterior_power.channel_w_m2, result.exterior_power.accounting
        );
        println!(
            "{backend:?} lower {}, upper {}, total exterior {} [W m^2]",
            result.exterior_power.lower_w_m2(),
            result.exterior_power.upper_w_m2(),
            result.exterior_power.total_w_m2()
        );
        // To obtain physical watts, the caller integrates d²k/(2π)².
        for repeat in 0..5 {
            let start = Instant::now();
            for _ in 0..100 {
                black_box(channels.electric_point(source, moment)?);
            }
            let amplitudes = start.elapsed().as_secs_f64() / 100.;
            let start = Instant::now();
            for _ in 0..100 {
                black_box(power.electric_point(source, moment)?);
            }
            let point = start.elapsed().as_secs_f64() / 100.;
            let start = Instant::now();
            for _ in 0..100_000 {
                black_box(power.evaluate_amplitudes(black_box(result.response.amplitudes_v_m))?);
            }
            let metric = start.elapsed().as_secs_f64() / 100_000.;
            let start = Instant::now();
            let integrated = power.apply_current_profile(&profile, ProfileQuadrature::default())?;
            let elapsed = start.elapsed().as_secs_f64();
            println!(
                "timing,{backend:?},{repeat},{amplitudes:.9},{point:.9},{metric:.12},{elapsed:.9},{}",
                integrated.response.quadrature.as_ref().unwrap().evaluations
            );
            black_box(integrated);
        }
    }
    Ok(())
}
