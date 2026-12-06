//! Generic continuous electric-current example using the shared backend API.
use lamina_core::{MaterialStack, Stack, material::Constant};
use lamina_green::{AngularFrequency, Complex, DrivenProblem, Length, PlanarBackend};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let stack: MaterialStack<Complex> =
        Stack::from_materials(Constant::dielectric(1.), Constant::dielectric(2.25))
            .material_layer(Constant::dielectric(4.), Length::nanometres(220.))
            .finalise();
    let omega =
        AngularFrequency::radians_per_second(2. * std::f64::consts::PI * 299_792_458. / 1.55e-6);
    let problem = DrivenProblem::new(stack, omega, [1e6, 0.])?;
    let background = problem.compile(PlanarBackend::Scatter4)?;
    let response = background.electric_point(
        Length::nanometres(100.),
        [
            Complex::new(0., 0.),
            Complex::new(1e-18, 0.),
            Complex::new(0., 0.),
        ],
    )?;
    let fields = response.field_at(Length::micrometres(0.4))?;
    println!("E Fourier [V m]: {:?}", fields.electric_fourier_v_m);
    println!("H Fourier [A m]: {:?}", fields.magnetic_fourier_a_m);
    println!(
        "point-source exterior reference planes [m]: {:?}",
        response.reference_planes_m
    );
    Ok(())
}
