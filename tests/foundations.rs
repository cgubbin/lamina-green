use lamina_core::{MaterialStack, Stack, material::Constant};
use lamina_green::reference::{ScalarBackend, SpectralBackground};
use lamina_green::{
    AngularFrequency, Complex as C, DrivenError, FieldSample, Length, LimitSide, Z0_OHM,
};
const K0: f64 = 2. * std::f64::consts::PI / 1.55e-6;
fn omega() -> AngularFrequency<f64> {
    AngularFrequency::radians_per_second(K0 * 299_792_458.)
}
fn z(v: f64) -> Length<f64> {
    Length::micrometres(v)
}
fn c(v: f64) -> C {
    C::new(v, 0.)
}
fn background(lo: f64, hi: f64, backend: ScalarBackend, k: [f64; 2]) -> SpectralBackground {
    let s: MaterialStack<C> =
        Stack::from_materials(Constant::dielectric(lo), Constant::dielectric(hi)).finalise();
    SpectralBackground::new(&s, omega(), k[0], k[1], backend).unwrap()
}
fn close(a: C, b: C, scale: f64) {
    assert!(
        (a - b).norm() <= 1e-10 * scale,
        "a={a:?}, b={b:?}, scaled error={:e}",
        (a - b).norm() / scale
    );
}
fn norm(v: &[C]) -> f64 {
    v.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt()
}
fn cross(a: [C; 3], b: [C; 3]) -> [C; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn analytic_homogeneous(
    eps: f64,
    k: [f64; 2],
    src_z: f64,
    obs_z: f64,
    moment: [C; 3],
) -> FieldSample {
    let kz = (c(eps * K0 * K0 - k[0] * k[0] - k[1] * k[1])).sqrt();
    let sign = if obs_z > src_z { 1. } else { -1. };
    let wave = [c(k[0]), c(k[1]), kz * sign];
    let dot: C = wave.into_iter().zip(moment).map(|(a, b)| a * b).sum();
    let prefactor = -K0 * Z0_OHM / (2. * kz) * (C::i() * kz * (obs_z - src_z).abs()).exp();
    let e = std::array::from_fn(|i| prefactor * (moment[i] - wave[i] * dot / (eps * K0 * K0)));
    let h = cross(wave, e).map(|v| v / (K0 * Z0_OHM));
    FieldSample {
        electric_fourier_v_m: e,
        magnetic_fourier_a_m: h,
        attenuation_underflow_possible: false,
    }
}
fn fields_close(a: &FieldSample, b: &FieldSample, source_scale: f64) {
    // Source-based absolute scaling remains meaningful for a zero radiative field.
    let scale = source_scale;
    for i in 0..3 {
        close(a.electric_fourier_v_m[i], b.electric_fourier_v_m[i], scale);
        close(
            a.magnetic_fourier_a_m[i] * Z0_OHM,
            b.magnetic_fourier_a_m[i] * Z0_OHM,
            scale,
        );
    }
}

#[test]
fn homogeneous_dyadic_all_axes_both_backends_and_directions() {
    let mut count = 0;
    for backend in [ScalarBackend::Scatter2, ScalarBackend::Transfer2] {
        for k in [[0., 0.], [0.4 * K0, 0.3 * K0], [2. * K0, 1.5 * K0]] {
            let bg = background(2.25, 2.25, backend, k);
            for axis in 0..3 {
                let mut moment = [c(0.); 3];
                moment[axis] = C::new(0.7, -0.2);
                let source = bg.electric_point(z(0.2), moment).unwrap();
                for obs in [-0.3, 0.6] {
                    let actual = source.field_at(z(obs)).unwrap();
                    let expected = analytic_homogeneous(2.25, k, 0.2e-6, obs * 1e-6, moment);
                    fields_close(&actual, &expected, Z0_OHM * norm(&moment));
                    count += 1;
                }
            }
        }
    }
    println!("homogeneous dyadic: {count} six-field comparisons");
}

#[test]
fn source_jumps_contact_and_explicit_limits() {
    let k = [0.4 * K0, 0.3 * K0];
    let bg = background(2.25, 2.25, ScalarBackend::Scatter2, k);
    let moment = [C::new(0.2, 0.1), C::new(0.7, -0.3), C::new(-0.1, 0.5)];
    let source = bg.electric_point(z(0.2), moment).unwrap();
    assert!(matches!(
        source.field_at(z(0.2)),
        Err(DrivenError::SourceLimitRequired)
    ));
    let a = source.field_limit(z(0.2), LimitSide::Above).unwrap();
    let b = source.field_limit(z(0.2), LimitSide::Below).unwrap();
    let dh: [C; 3] = std::array::from_fn(|i| a.magnetic_fourier_a_m[i] - b.magnetic_fourier_a_m[i]);
    close(-dh[1], moment[0], norm(&moment));
    close(dh[0], moment[1], norm(&moment));
    for (i, kv) in k.into_iter().enumerate() {
        close(
            a.electric_fourier_v_m[i] - b.electric_fourier_v_m[i],
            kv * Z0_OHM * moment[2] / (K0 * 2.25),
            Z0_OHM * norm(&moment),
        );
    }
    close(
        source.contact_electric_v_m2[2],
        -C::i() * Z0_OHM * moment[2] / (K0 * 2.25),
        Z0_OHM * norm(&moment) / K0,
    );
}

#[test]
fn independent_single_interface_fresnel_source() {
    let k = [0.6 * K0, 0.];
    let zs = 0.3e-6;
    let zo = 0.7e-6;
    let upper = 2.25;
    let lower = 1.;
    let ku = c(upper * K0 * K0 - k[0] * k[0]).sqrt();
    let kl = c(lower * K0 * K0 - k[0] * k[0]).sqrt();
    for backend in [ScalarBackend::Scatter2, ScalarBackend::Transfer2] {
        let bg = background(lower, upper, backend, k);
        for axis in 0..3 {
            let mut moment = [c(0.); 3];
            moment[axis] = c(1.);
            let source = bg.electric_point(z(0.3), moment).unwrap();
            let actual = source.field_at(z(0.7)).unwrap();
            let mut expected = analytic_homogeneous(upper, k, zs, zo, moment);
            let down_te = -K0 * Z0_OHM * moment[1] / (2. * ku);
            let down_tm = Z0_OHM * moment[0] / 2. + k[0] * Z0_OHM * moment[2] / (2. * ku);
            let r_te = (ku - kl) / (ku + kl);
            let r_tm = (ku / upper - kl / lower) / (ku / upper + kl / lower);
            let te = r_te * down_te * (C::i() * ku * (zs + zo)).exp();
            let tm = r_tm * down_tm * (C::i() * ku * (zs + zo)).exp();
            expected.electric_fourier_v_m[0] += ku / (K0 * upper) * tm;
            expected.electric_fourier_v_m[1] += te;
            expected.electric_fourier_v_m[2] -= k[0] / (K0 * upper) * tm;
            expected.magnetic_fourier_a_m[0] -= ku / K0 * te / Z0_OHM;
            expected.magnetic_fourier_a_m[1] += tm / Z0_OHM;
            expected.magnetic_fourier_a_m[2] += k[0] / K0 * te / Z0_OHM;
            fields_close(&actual, &expected, Z0_OHM * norm(&moment));
            let a = source.field_limit(z(0.), LimitSide::Above).unwrap();
            let b = source.field_limit(z(0.), LimitSide::Below).unwrap();
            let scale = Z0_OHM;
            for j in 0..2 {
                close(a.electric_fourier_v_m[j], b.electric_fourier_v_m[j], scale);
                close(
                    a.magnetic_fourier_a_m[j] * Z0_OHM,
                    b.magnetic_fourier_a_m[j] * Z0_OHM,
                    scale,
                );
            }
            close(
                upper * a.electric_fourier_v_m[2],
                lower * b.electric_fourier_v_m[2],
                scale,
            );
            close(
                a.magnetic_fourier_a_m[2] * Z0_OHM,
                b.magnetic_fourier_a_m[2] * Z0_OHM,
                scale,
            );
        }
    }
}

#[test]
fn reciprocal_electric_response_with_reversed_parallel_wavevector() {
    let mut builder = Stack::from_materials(Constant::dielectric(1.), Constant::dielectric(2.25));
    builder.push_material_layer(Constant::dielectric(4.), z(0.23));
    let stack: MaterialStack<C> = builder.finalise();
    let a = SpectralBackground::new(&stack, omega(), 0.5 * K0, 0.2 * K0, ScalarBackend::Scatter2)
        .unwrap();
    let b = SpectralBackground::new(
        &stack,
        omega(),
        -0.5 * K0,
        -0.2 * K0,
        ScalarBackend::Scatter2,
    )
    .unwrap();
    let mut first = [[c(0.); 3]; 3];
    let mut second = first;
    for axis in 0..3 {
        let mut moment = [c(0.); 3];
        moment[axis] = c(1.);
        first[axis] = a
            .electric_point(z(0.1), moment)
            .unwrap()
            .field_at(z(0.4))
            .unwrap()
            .electric_fourier_v_m;
        second[axis] = b
            .electric_point(z(0.4), moment)
            .unwrap()
            .field_at(z(0.1))
            .unwrap()
            .electric_fourier_v_m;
    }
    for i in 0..3 {
        for j in 0..3 {
            close(first[i][j], second[j][i], Z0_OHM);
        }
    }
}

#[test]
fn thresholds_and_source_interfaces_are_explicit_refusals() {
    let stack: MaterialStack<C> =
        Stack::from_materials(Constant::dielectric(1.), Constant::dielectric(2.25)).finalise();
    assert!(matches!(
        SpectralBackground::new(&stack, omega(), K0, 0., ScalarBackend::Scatter2),
        Err(DrivenError::Threshold { .. })
    ));
    let bg = SpectralBackground::new(&stack, omega(), 0., 0., ScalarBackend::Scatter2).unwrap();
    assert!(matches!(
        bg.electric_point(z(0.), [c(1.); 3]),
        Err(DrivenError::InterfaceLimitRequired)
    ));
}

#[test]
fn thick_evanescent_layer_stays_finite_and_reports_underflow() {
    let stack: MaterialStack<C> =
        Stack::from_materials(Constant::dielectric(1.), Constant::dielectric(1.))
            .material_layer(Constant::dielectric(2.25), z(1000.))
            .finalise();
    let bg =
        SpectralBackground::new(&stack, omega(), 5. * K0, 0., ScalarBackend::Scatter2).unwrap();
    let moment = [c(0.2), c(0.7), c(0.1)];
    let source = bg.electric_point(z(500.), moment).unwrap();
    let f = source.field_at(z(500.01)).unwrap();
    let reference = analytic_homogeneous(2.25, [5. * K0, 0.], 500e-6, 500.01e-6, moment);
    fields_close(&f, &reference, Z0_OHM * norm(&moment));
    assert!(source.attenuation_underflow_possible);
}
