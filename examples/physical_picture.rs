//! Caller-coordinate scientific diagnostics only: no production planar grid API.
use lamina_core::{
    ComplexScalar, MaterialRegion, MaterialStack, Rotation, Sampled, Stack, Tensor3,
    TensorMaterial, TensorMaterialHandle, TensorStack,
    material::{Constant, MaterialHandle},
};
use lamina_green::{
    AngularFrequency, Complex as C, DrivenProblem, Length, LimitSide, PlanarBackend,
    ProfileQuadrature, VerticalCurrent, Z0_OHM,
};
fn c(x: f64) -> C {
    C::new(x, 0.)
}
fn z(x: f64) -> Length<f64> {
    Length::micrometres(x)
}
fn omega(wavelength_um: f64) -> AngularFrequency<f64> {
    AngularFrequency::radians_per_second(
        std::f64::consts::TAU * 299_792_458. / (wavelength_um * 1e-6),
    )
}
struct Crystal;
impl TensorMaterial for Crystal {
    type Real = f64;
    fn relative_permittivity_tensor<I, T>(&self, k: I) -> I::Mapped<Tensor3<T>>
    where
        I: Sampled<Elem = f64>,
        T: ComplexScalar<RealField = f64>,
    {
        k.map(|_| {
            std::array::from_fn(|i| {
                std::array::from_fn(|j| T::from_real(if i == j { [9., 4., 2.25][i] } else { 0. }))
            })
        })
    }
    fn relative_permeability_tensor<I, T>(&self, k: I) -> I::Mapped<Tensor3<T>>
    where
        I: Sampled<Elem = f64>,
        T: ComplexScalar<RealField = f64>,
    {
        k.map(|_| {
            std::array::from_fn(|i| {
                std::array::from_fn(|j| T::from_real(if i == j { 1. } else { 0. }))
            })
        })
    }
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let k0 = std::f64::consts::TAU / 1.55e-6;
    let slab: MaterialStack<C> =
        Stack::from_materials(Constant::dielectric(1.), Constant::dielectric(2.25))
            .material_layer(Constant::dielectric(9.), z(0.6))
            .finalise();
    for q in [0.8, 3.5] {
        let bg = DrivenProblem::new(slab.clone(), omega(1.55), [q * k0, 0.])?
            .compile(PlanarBackend::Scatter4)?;
        let point = bg.electric_point(z(0.22), [c(0.), c(1.), c(0.)])?;
        for i in 0..=360 {
            let position = -0.6 + i as f64 * 1.8 / 360.;
            let at_source = (position - 0.22).abs() < 1e-9;
            for side in if at_source {
                vec![LimitSide::Below, LimitSide::Above]
            } else {
                vec![LimitSide::Above]
            } {
                let f = point.field_limit(if at_source { z(0.22) } else { z(position) }, side)?;
                println!(
                    "field,{q},{position},{},{},{},{}",
                    f.electric_fourier_v_m[1].re / Z0_OHM,
                    f.electric_fourier_v_m[1].im / Z0_OHM,
                    f.electric_fourier_v_m[1].norm() / Z0_OHM,
                    f.magnetic_fourier_a_m[0].re
                );
            }
        }
    }
    let interface: MaterialStack<C> =
        Stack::from_materials(Constant::dielectric(1.), Constant::dielectric(2.25)).finalise();
    for i in 0..240 {
        let q = (i as f64 + 0.5) * 1.8 / 240.;
        let bg = DrivenProblem::new(interface.clone(), omega(1.55), [q * k0, 0.])?
            .compile(PlanarBackend::Scatter4)?;
        let channels = bg.outgoing_channels(z(-0.2), z(0.4))?;
        let power = channels.power_operator()?;
        for (label, moment) in [
            ("parallel", [c(0.), c(1.), c(0.)]),
            ("normal", [c(0.), c(0.), c(1.)]),
        ] {
            let r = power.electric_point(z(0.12), moment)?;
            let lower_amp = (r.response.amplitudes_v_m[0].norm_sqr()
                + r.response.amplitudes_v_m[1].norm_sqr())
            .sqrt()
                / Z0_OHM;
            println!(
                "cones,{label},{q},{},{},{}",
                r.exterior_power.lower_w_m2() / Z0_OHM,
                r.exterior_power.upper_w_m2() / Z0_OHM,
                lower_amp
            );
        }
    }
    for i in 0..=260 {
        let wavelength = 0.9 + i as f64 * 1.6 / 260.;
        let stack: MaterialStack<C> =
            Stack::from_materials(Constant::dielectric(1.), Constant::dielectric(1.))
                .material_layer(Constant::dielectric(9.), z(0.7))
                .finalise();
        let bg = DrivenProblem::new(stack, omega(wavelength), [0., 0.])?
            .compile(PlanarBackend::Scatter4)?;
        let channels = bg.outgoing_channels(z(-0.1), z(0.8))?;
        let power = channels.power_operator()?;
        for source in [0.35, 0.21] {
            let r = power.electric_point(z(source), [c(0.), c(1.), c(0.)])?;
            println!(
                "cavity,{wavelength},{source},{}",
                r.exterior_power.total_w_m2() / (Z0_OHM / 12.)
            );
        }
    }
    for i in 0..=90 {
        let degrees = i as f64 * 4.;
        let phi = degrees.to_radians();
        let theta = 25_f64.to_radians();
        let ry = [
            [theta.cos(), 0., theta.sin()],
            [0., 1., 0.],
            [-theta.sin(), 0., theta.cos()],
        ];
        let rz = [
            [phi.cos(), -phi.sin(), 0.],
            [phi.sin(), phi.cos(), 0.],
            [0., 0., 1.],
        ];
        let rotation = Rotation::from_matrix(std::array::from_fn(|i| {
            std::array::from_fn(|j| (0..3).map(|k| rz[i][k] * ry[k][j]).sum())
        }))?;
        let lower: MaterialRegion<C> = MaterialHandle::new(Constant::dielectric(1.)).into();
        let upper: MaterialRegion<C> = MaterialHandle::new(Constant::dielectric(2.25)).into();
        let stack: TensorStack<C> = Stack::builder(lower, upper)
            .layer(
                MaterialRegion::oriented(TensorMaterialHandle::new(Crystal), rotation),
                z(0.27),
            )
            .finalise();
        let bg = DrivenProblem::new(stack, omega(1.55), [0.6 * k0, 0.])?
            .compile(PlanarBackend::Scatter4)?;
        let channels = bg.outgoing_channels(z(-0.1), z(0.4))?;
        let r = channels
            .power_operator()?
            .electric_point(z(0.135), [c(0.), c(1.), c(0.)])?;
        println!(
            "rotation,{degrees},{},{}",
            r.exterior_power.channel_w_m2[2] / Z0_OHM,
            r.exterior_power.channel_w_m2[3] / Z0_OHM
        );
    }
    let homogeneous: MaterialStack<C> =
        Stack::from_materials(Constant::dielectric(2.25), Constant::dielectric(2.25)).finalise();
    let bg =
        DrivenProblem::new(homogeneous, omega(1.55), [0., 0.])?.compile(PlanarBackend::Scatter2)?;
    let channels = bg.outgoing_channels(z(-1.), z(1.))?;
    let power = channels.power_operator()?;
    let reference = power
        .electric_point(z(0.1), [c(0.), c(1.), c(0.)])?
        .exterior_power
        .total_w_m2();
    let width = 0.02e-6;
    for i in 0..=40 {
        let separation = (0.03 + i as f64 * 1.27 / 40.) * 1e-6;
        let support = [
            Length::centimetres((-separation / 2. - width / 2.) * 100.),
            Length::centimetres((separation / 2. + width / 2.) * 100.),
        ];
        let breaks = [
            Length::centimetres((-separation / 2. + width / 2.) * 100.),
            Length::centimetres((separation / 2. - width / 2.) * 100.),
        ];
        for relative_sign in [1., -1.] {
            let sample = |position: Length<f64>, _: LimitSide| {
                let value = position.as_centimetres() * 0.01;
                let density = if (value + separation / 2.).abs() < width / 2. {
                    0.5 / width
                } else if (value - separation / 2.).abs() < width / 2. {
                    relative_sign * 0.5 / width
                } else {
                    0.
                };
                Ok([c(0.), c(density), c(0.)])
            };
            let profile = VerticalCurrent {
                support,
                discontinuities: &breaks,
                sample: &sample,
            };
            let settings = ProfileQuadrature {
                relative_tolerance: 1e-9,
                absolute_tolerance_v_m: 1e-12,
                ..Default::default()
            };
            let r = power.apply_current_profile(&profile, settings)?;
            println!(
                "coherence,{},{relative_sign},{}",
                separation * 1e6,
                r.exterior_power.total_w_m2() / reference
            );
        }
    }
    Ok(())
}
