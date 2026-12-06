use lamina_core::{
    ComplexScalar, MaterialStack, Sampled, Stack,
    material::{Constant, Material},
};
use lamina_green::{
    AngularFrequency, Complex as C, DrivenError, DrivenProblem, Length, PlanarBackend, Z0_OHM,
};
const K0: f64 = 2. * std::f64::consts::PI / 1.55e-6;
#[test]
fn absorbing_slab_radiation_plus_absorption_matches_supplied_sheet_work() {
    let epsilon = C::new(3.1, 0.6);
    let thickness = 0.7e-6;
    let source = 0.35e-6;
    let q = 0.3 * K0;
    let current = C::new(0.7, 0.2);
    // Independent composite Simpson quadrature over analytic Helmholtz fields.
    let absorption = |n: usize| {
        let mut integral = 0.;
        for (lo, hi) in [(0., source), (source, thickness)] {
            let step = (hi - lo) / n as f64;
            let mut sum = 0.;
            for i in 0..=n {
                let position = lo + step * i as f64;
                let electric = slab_te(epsilon, thickness, source, position, q).0 * current;
                let weight = if i == 0 || i == n {
                    1.
                } else if i % 2 == 0 {
                    2.
                } else {
                    4.
                };
                sum += weight * electric.norm_sqr();
            }
            integral += step * sum / 3.;
        }
        K0 * epsilon.im / (2. * Z0_OHM) * integral
    };
    let coarse = absorption(256);
    let absorbed = absorption(512);
    assert!((coarse - absorbed).abs() / absorbed < 1e-9);
    let stack: MaterialStack<C> =
        Stack::from_materials(Constant::dielectric(1.), Constant::dielectric(1.))
            .material_layer(Absorber(epsilon), z(0.7))
            .finalise();
    for backend in [
        PlanarBackend::Scatter2,
        PlanarBackend::Transfer2,
        PlanarBackend::Scatter4,
        PlanarBackend::Transfer4,
    ] {
        let bg = DrivenProblem::new(stack.clone(), omega(), [q, 0.])
            .unwrap()
            .compile(backend)
            .unwrap();
        let channels = bg.outgoing_channels(z(-0.1), z(0.8)).unwrap();
        let power = channels.power_operator().unwrap();
        let result = power
            .electric_point(z(0.35), [c(0.), current, c(0.)])
            .unwrap();
        let point = bg.electric_point(z(0.35), [c(0.), current, c(0.)]).unwrap();
        let field = point
            .field_limit(z(0.35), lamina_green::LimitSide::Above)
            .unwrap();
        let supplied = -0.5 * (field.electric_fourier_v_m[1] * current.conj()).re;
        let radiated = result.exterior_power.total_w_m2();
        assert!(supplied > 0. && absorbed > 0. && radiated > 0.);
        assert!(
            (supplied - radiated - absorbed).abs() / supplied < 1e-9,
            "{backend:?}: supplied={supplied:e}, ext={radiated:e}, absorbed={absorbed:e}"
        );
        println!(
            "absorbing balance {backend:?}: supplied {supplied:e}, exterior {radiated:e}, absorption {absorbed:e}"
        );
    }
}
#[test]
fn absorbing_exterior_channels_are_refused_without_classification_guessing() {
    let stack: MaterialStack<C> =
        Stack::from_materials(Absorber(C::new(2.25, 0.1)), Constant::dielectric(1.)).finalise();
    for backend in [
        PlanarBackend::Scatter2,
        PlanarBackend::Transfer2,
        PlanarBackend::Scatter4,
        PlanarBackend::Transfer4,
    ] {
        let bg = DrivenProblem::new(stack.clone(), omega(), [0.4 * K0, 0.])
            .unwrap()
            .compile(backend)
            .unwrap();
        assert!(matches!(
            bg.outgoing_channels(z(-0.6), z(0.8)),
            Err(DrivenError::Unsupported(_))
        ));
    }
}
fn c(x: f64) -> C {
    C::new(x, 0.)
}
fn z(x: f64) -> Length<f64> {
    Length::micrometres(x)
}
fn omega() -> AngularFrequency<f64> {
    AngularFrequency::radians_per_second(K0 * 299_792_458.)
}
struct Absorber(C);
impl Material for Absorber {
    type Real = f64;
    fn relative_permittivity<I, T>(&self, k: I) -> I::Mapped<T>
    where
        I: Sampled<Elem = f64>,
        T: ComplexScalar<RealField = f64>,
    {
        k.map(|_| T::from_real(self.0.re) + T::i() * T::from_real(self.0.im))
    }
    fn relative_permeability<I, T>(&self, k: I) -> I::Mapped<T>
    where
        I: Sampled<Elem = f64>,
        T: ComplexScalar<RealField = f64>,
    {
        k.map(|_| T::from_real(1.))
    }
}

// Independent scalar Helmholtz image sum for a y-current in a symmetric slab.
// Only decaying exponentials occur; the expression remains safe at large d.
fn slab_te(eps: C, d: f64, s: f64, o: f64, q: f64) -> (C, C, C) {
    let k = (eps * K0 * K0 - q * q).sqrt();
    let exterior = c(K0 * K0 - q * q).sqrt();
    let r = (k - exterior) / (k + exterior);
    let phase = |distance: f64| (C::i() * k * distance).exp();
    let denominator = c(1.) - r * r * phase(2. * d);
    let amplitude = -K0 * Z0_OHM / (2. * k);
    let (e, hx) = if o >= s {
        let up = amplitude * (c(1.) + r * phase(2. * s)) / denominator;
        if o <= d {
            let a = up * phase(o - s);
            let b = up * r * phase(2. * d - o - s);
            (a + b, -k / (K0 * Z0_OHM) * (a - b))
        } else {
            let e =
                up * phase(d - s) * (2. * k / (k + exterior)) * (C::i() * exterior * (o - d)).exp();
            (e, -exterior / (K0 * Z0_OHM) * e)
        }
    } else {
        let down = amplitude * (c(1.) + r * phase(2. * (d - s))) / denominator;
        let a = down * phase(s - o);
        let b = down * r * phase(s + o);
        (a + b, k / (K0 * Z0_OHM) * (a - b))
    };
    (e, hx, q / (K0 * Z0_OHM) * e)
}

#[test]
fn absorbing_slab_matches_independent_helmholtz_sum() {
    let eps = C::new(3.1, 0.6);
    let q = 0.3 * K0;
    let mut comparisons = 0;
    for d in [0.7, 1000.] {
        let stack: MaterialStack<C> =
            Stack::from_materials(Constant::dielectric(1.), Constant::dielectric(1.))
                .material_layer(Absorber(eps), z(d))
                .finalise();
        let problem = DrivenProblem::new(stack, omega(), [q, 0.]).unwrap();
        for backend in [
            PlanarBackend::Scatter2,
            PlanarBackend::Scatter4,
            PlanarBackend::Transfer2,
            PlanarBackend::Transfer4,
        ] {
            // Transfer products are qualified only at moderate optical thickness.
            if d > 1. && matches!(backend, PlanarBackend::Transfer2 | PlanarBackend::Transfer4) {
                continue;
            }
            let background = problem.compile(backend).unwrap();
            let channel = background
                .outgoing_channels(z(-0.1), z(d + 0.1))
                .unwrap()
                .electric_point(z(d / 2.), [c(0.), c(1.), c(0.)])
                .unwrap();
            let expected_upper = slab_te(eps, d * 1e-6, d * 0.5e-6, (d + 0.1) * 1e-6, q).0;
            assert!((channel.amplitudes_v_m[2] - expected_upper).norm() / Z0_OHM < 1e-10);
            let source = background
                .electric_point(z(d / 2.), [c(0.), c(1.), c(0.)])
                .unwrap();
            for observation in [d / 2. - 0.02, d / 2. + 0.02, d + 0.1] {
                let f = source.field_at(z(observation)).unwrap();
                let (ey, hx, hz) = slab_te(eps, d * 1e-6, d * 0.5e-6, observation * 1e-6, q);
                for (actual, expected) in [
                    (f.electric_fourier_v_m[1], ey),
                    (Z0_OHM * f.magnetic_fourier_a_m[0], Z0_OHM * hx),
                    (Z0_OHM * f.magnetic_fourier_a_m[2], Z0_OHM * hz),
                ] {
                    assert!(
                        (actual - expected).norm() / Z0_OHM < 1e-10,
                        "{backend:?} d={d} {actual:?} {expected:?}"
                    );
                }
                for value in [
                    f.electric_fourier_v_m[0],
                    f.electric_fourier_v_m[2],
                    Z0_OHM * f.magnetic_fourier_a_m[1],
                ] {
                    assert!(value.norm() / Z0_OHM < 1e-10);
                }
                comparisons += 1;
            }
        }
    }
    println!("absorbing slab: {comparisons} analytic six-field comparisons");
}

#[test]
fn strongly_evanescent_thick_layer_matches_independent_local_limit() {
    let stack: MaterialStack<C> =
        Stack::from_materials(Constant::dielectric(1.), Constant::dielectric(1.))
            .material_layer(Constant::dielectric(2.25), z(1000.))
            .finalise();
    let q = 5. * K0;
    for backend in [PlanarBackend::Scatter2, PlanarBackend::Scatter4] {
        let background = DrivenProblem::new(stack.clone(), omega(), [q, 0.])
            .unwrap()
            .compile(backend)
            .unwrap();
        let source = background
            .electric_point(z(500.), [c(0.), c(1.), c(0.)])
            .unwrap();
        let f = source.field_at(z(500.01)).unwrap();
        let (ey, hx, hz) = slab_te(c(2.25), 1000e-6, 500e-6, 500.01e-6, q);
        for (a, b) in [
            (f.electric_fourier_v_m[1], ey),
            (Z0_OHM * f.magnetic_fourier_a_m[0], Z0_OHM * hx),
            (Z0_OHM * f.magnetic_fourier_a_m[2], Z0_OHM * hz),
        ] {
            assert!((a - b).norm() / Z0_OHM < 1e-10);
        }
        assert!(source.attenuation_underflow_possible || f.attenuation_underflow_possible);
    }
}

#[test]
fn scalar_threshold_and_longitudinal_singularity_are_explicit() {
    for backend in [PlanarBackend::Scatter2, PlanarBackend::Transfer2] {
        let stack: MaterialStack<C> =
            Stack::from_materials(Constant::dielectric(1.), Constant::dielectric(1.)).finalise();
        assert!(matches!(
            DrivenProblem::new(stack, omega(), [K0, 0.])
                .unwrap()
                .compile(backend),
            Err(DrivenError::Threshold { .. })
        ));
    }
    for backend in [
        PlanarBackend::Scatter2,
        PlanarBackend::Transfer2,
        PlanarBackend::Scatter4,
        PlanarBackend::Transfer4,
    ] {
        let stack: MaterialStack<C> =
            Stack::from_materials(Constant::dielectric(0.), Constant::dielectric(1.)).finalise();
        assert!(matches!(
            DrivenProblem::new(stack, omega(), [0.1 * K0, 0.])
                .unwrap()
                .compile(backend),
            Err(DrivenError::Unsupported(_))
        ));
    }
}

#[test]
fn guided_pole_is_unresolved_instead_of_regularised() {
    let d = 0.5e-6;
    // Fundamental even TE mode, located from the independent slab dispersion.
    let residual = |q: f64| {
        let h = (4. * K0 * K0 - q * q).sqrt();
        let decay = (q * q - K0 * K0).sqrt();
        h * (h * d / 2.).tan() - decay
    };
    // Restrict to the fundamental interval, away from tangent poles.
    let mut lo = (4. * K0 * K0 - (std::f64::consts::PI / d).powi(2))
        .max(K0 * K0)
        .sqrt()
        * (1. + 1e-10);
    let mut hi = 2. * K0 * (1. - 1e-10);
    assert!(residual(lo) > 0. && residual(hi) < 0.);
    for _ in 0..100 {
        let mid = (lo + hi) / 2.;
        if residual(mid) > 0. {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let pole = (lo + hi) / 2.;
    let stack: MaterialStack<C> =
        Stack::from_materials(Constant::dielectric(1.), Constant::dielectric(1.))
            .material_layer(Constant::dielectric(4.), z(0.5))
            .finalise();
    for backend in [
        PlanarBackend::Scatter2,
        PlanarBackend::Transfer2,
        PlanarBackend::Scatter4,
        PlanarBackend::Transfer4,
    ] {
        let at = DrivenProblem::new(stack.clone(), omega(), [pole, 0.])
            .unwrap()
            .compile(backend)
            .unwrap();
        let error = at
            .electric_point(z(0.25), [c(0.), c(1.), c(0.)])
            .unwrap_err();
        assert!(
            matches!(error, DrivenError::UnresolvedSystem { .. }),
            "{backend:?}: {error:?}"
        );
        assert!(matches!(
            at.spectral_green().at(z(0.25), z(0.3)),
            Err(DrivenError::UnresolvedSystem { .. })
        ));
        let mut values = Vec::new();
        for delta in [1e-4, 1e-5, 1e-6] {
            let near = DrivenProblem::new(stack.clone(), omega(), [pole * (1. + delta), 0.])
                .unwrap()
                .compile(backend)
                .unwrap();
            let dyad = near.spectral_green().at(z(0.25), z(0.3)).unwrap();
            let field = dyad
                .regular_electric_from_moment([c(0.), c(1.), c(0.)])
                .unwrap();
            let direct = near
                .electric_point(z(0.25), [c(0.), c(1.), c(0.)])
                .unwrap()
                .field_at(z(0.3))
                .unwrap();
            assert!(
                (field[1] - direct.electric_fourier_v_m[1]).norm()
                    / direct.electric_fourier_v_m[1].norm()
                    < 1e-10
            );
            values.push(
                near.electric_point(z(0.25), [c(0.), c(1.), c(0.)])
                    .unwrap()
                    .field_at(z(0.3))
                    .unwrap()
                    .electric_fourier_v_m[1]
                    .norm(),
            );
        }
        for pair in values.windows(2) {
            assert!(pair[1] / pair[0] > 9.9 && pair[1] / pair[0] < 10.1);
        }
    }
}
