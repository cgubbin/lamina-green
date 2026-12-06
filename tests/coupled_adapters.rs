use lamina_core::{
    ComplexScalar, MaterialRegion, MaterialStack, Rotation, Sampled, Stack, Tensor3,
    TensorMaterial, TensorMaterialHandle, TensorStack, material::Constant,
};
use lamina_green::reference::{ScalarBackend, SpectralBackground};
use lamina_green::{
    AngularFrequency, Complex as C, DrivenError, DrivenProblem, Length, LimitSide, PlanarBackend,
    Z0_OHM,
};

const K0: f64 = 2. * std::f64::consts::PI / 1.55e-6;
#[test]
fn prepared_tensor_projection_matches_direct_profiles_and_refuses_scalar_adapters() {
    use lamina_green::{ProfileQuadrature, SourceBasis, SourceProfile};
    let problem = DrivenProblem::new(layered_stack(0.), omega(), [0.4 * K0, 0.25 * K0]).unwrap();
    let prepared = problem.prepare().unwrap();
    let profile = SourceProfile::piecewise_linear(
        vec![z(0.02), z(0.13), z(0.25)],
        vec![
            [c(0.2), c(1.), c(0.3)],
            [c(0.4), c(0.7), c(0.1)],
            [c(0.1), c(0.2), c(0.5)],
        ],
    )
    .unwrap();
    let current = profile.unit_current();
    let basis = SourceBasis::new(vec![profile.clone()]).unwrap();
    let settings = ProfileQuadrature {
        relative_tolerance: 1e-10,
        absolute_tolerance_v_m: 1e-17,
        ..Default::default()
    };
    for backend in [PlanarBackend::Scatter4, PlanarBackend::Transfer4] {
        let projected = prepared
            .project_at(
                backend,
                [0.4 * K0, 0.25 * K0],
                [z(-0.2), z(0.5)],
                &basis,
                settings,
            )
            .unwrap();
        let bg = problem.compile(backend).unwrap();
        let channels = bg.outgoing_channels(z(-0.2), z(0.5)).unwrap();
        let direct = channels.apply_current_profile(&current, settings).unwrap();
        let actual = projected.apply(&[c(1.)]).unwrap();
        for (a, b) in actual.amplitudes_v_m.into_iter().zip(direct.amplitudes_v_m) {
            assert!((a - b).norm() / (Z0_OHM * 0.23e-6) < 1e-10);
        }
    }
    assert!(matches!(
        prepared.compile(PlanarBackend::Scatter2, [0.4 * K0, 0.25 * K0]),
        Err(DrivenError::Unsupported(_))
    ));
}
#[test]
fn tensor_interior_power_matches_direct_outward_poynting() {
    for backend in [PlanarBackend::Scatter4, PlanarBackend::Transfer4] {
        let bg = DrivenProblem::new(layered_stack(0.), omega(), [0.4 * K0, 0.25 * K0])
            .unwrap()
            .compile(backend)
            .unwrap();
        let channels = bg.outgoing_channels(z(-0.2), z(0.5)).unwrap();
        let power = channels.power_operator().unwrap();
        let moment = [C::new(0.3, 0.2), C::new(-0.4, 0.1), C::new(0.7, -0.2)];
        let result = power.electric_point(z(0.12), moment).unwrap();
        let point = bg.electric_point(z(0.12), moment).unwrap();
        for (position, side, sign, actual) in [
            (
                -0.2,
                LimitSide::Below,
                -1.,
                result.exterior_power.lower_w_m2(),
            ),
            (
                0.5,
                LimitSide::Above,
                1.,
                result.exterior_power.upper_w_m2(),
            ),
        ] {
            let field = point.field_limit(z(position), side).unwrap();
            let e = field.electric_fourier_v_m;
            let h = field.magnetic_fourier_a_m;
            let flux = sign * 0.5 * (e[0] * h[1].conj() - e[1] * h[0].conj()).re;
            assert!((actual - flux).abs() / Z0_OHM < 1e-9);
        }
    }
}
#[test]
fn tensor_interiors_preserve_physical_exterior_channel_reconstruction() {
    for backend in [PlanarBackend::Scatter4, PlanarBackend::Transfer4] {
        let bg = DrivenProblem::new(layered_stack(0.), omega(), [0.4 * K0, 0.25 * K0])
            .unwrap()
            .compile(backend)
            .unwrap();
        let op = bg.outgoing_channels(z(-0.2), z(0.5)).unwrap();
        let moment = [C::new(0.3, 0.2), C::new(-0.4, 0.1), C::new(0.7, -0.2)];
        let result = op.electric_point(z(0.12), moment).unwrap();
        let point = bg.electric_point(z(0.12), moment).unwrap();
        for (offset, position, side) in [(0, -0.2, LimitSide::Below), (2, 0.5, LimitSide::Above)] {
            let field = point.field_limit(z(position), side).unwrap();
            for i in 0..3 {
                let electric: C = (offset..offset + 2)
                    .map(|j| result.amplitudes_v_m[j] * result.channels[j].electric_basis[i])
                    .sum();
                let magnetic: C = (offset..offset + 2)
                    .map(|j| {
                        result.amplitudes_v_m[j]
                            * result.channels[j].impedance_scaled_magnetic_basis[i]
                    })
                    .sum();
                assert!((electric - field.electric_fourier_v_m[i]).norm() / Z0_OHM < 1e-10);
                assert!(
                    (magnetic - Z0_OHM * field.magnetic_fourier_a_m[i]).norm() / Z0_OHM < 1e-10
                );
            }
        }
        let r = region(full(), Rotation::identity());
        let stack: TensorStack<C> = Stack::builder(r.clone(), r).finalise();
        let anisotropic_exterior = DrivenProblem::new(stack, omega(), [0.4 * K0, 0.25 * K0])
            .unwrap()
            .compile(backend)
            .unwrap();
        assert!(matches!(
            anisotropic_exterior.outgoing_channels(z(-0.2), z(0.5)),
            Err(DrivenError::Unsupported(_))
        ));
    }
}
#[test]
fn layered_tensor_green_is_reciprocal_under_transverse_reversal() {
    for backend in [PlanarBackend::Transfer4, PlanarBackend::Scatter4] {
        let a = DrivenProblem::new(layered_stack(0.), omega(), [0.4 * K0, 0.25 * K0])
            .unwrap()
            .compile(backend)
            .unwrap();
        let b = DrivenProblem::new(layered_stack(0.), omega(), [-0.4 * K0, -0.25 * K0])
            .unwrap()
            .compile(backend)
            .unwrap();
        let g = a.spectral_green().at(z(0.12), z(0.5)).unwrap();
        let h = b.spectral_green().at(z(0.5), z(0.12)).unwrap();
        for i in 0..3 {
            for j in 0..3 {
                assert!((g.regular_m[i][j] - h.regular_m[j][i]).norm() * K0 < 1e-9);
            }
        }
    }
}
#[test]
fn full_tensor_green_action_matches_independent_maxwell_resolvent() {
    for line in include_str!("fixtures/homogeneous_tensor.csv")
        .lines()
        .filter(|s| !s.starts_with('#') && !s.is_empty())
    {
        let v: Vec<f64> = line.split(',').map(|s| s.parse().unwrap()).collect();
        let r = region(full(), Rotation::identity());
        let stack: TensorStack<C> = Stack::builder(r.clone(), r).finalise();
        let problem = DrivenProblem::new(stack, omega(), [v[0] * K0, v[1] * K0]).unwrap();
        for backend in [PlanarBackend::Transfer4, PlanarBackend::Scatter4] {
            let background = problem.compile(backend).unwrap();
            let g = background.spectral_green().at(z(v[2]), z(v[3])).unwrap();
            let moment = std::array::from_fn(|i| C::new(v[4 + 2 * i], v[5 + 2 * i]));
            let electric = g.regular_electric_from_moment(moment).unwrap();
            for (i, actual) in electric.iter().enumerate() {
                assert!((*actual - C::new(v[10 + 2 * i], v[11 + 2 * i])).norm() / Z0_OHM < 1e-10);
            }
            assert!(
                (g.contact_coefficient_m2[2][2] + 1. / (5. * K0 * K0)).norm() * K0 * K0 < 1e-10
            );
        }
    }
}
#[test]
fn tensor_profiles_match_independently_integrated_maxwell_residues() {
    use lamina_green::{ProfileQuadrature, VerticalCurrent};
    for line in include_str!("fixtures/tensor_profiles.csv")
        .lines()
        .filter(|s| !s.starts_with('#') && !s.is_empty())
    {
        let v: Vec<f64> = line.split(',').map(|s| s.parse().unwrap()).collect();
        let r = region(full(), Rotation::identity());
        let stack: TensorStack<C> = Stack::builder(r.clone(), r).finalise();
        let problem = DrivenProblem::new(stack, omega(), [v[0] * K0, v[1] * K0]).unwrap();
        let current = std::array::from_fn(|i| C::new(v[3 + 2 * i], v[4 + 2 * i]));
        let sample = |_: Length<f64>, _: LimitSide| Ok(current);
        let profile = VerticalCurrent {
            support: [z(-0.15), z(0.25)],
            discontinuities: &[],
            sample: &sample,
        };
        for backend in [PlanarBackend::Transfer4, PlanarBackend::Scatter4] {
            let background = problem.compile(backend).unwrap();
            let actual = background
                .apply_profile(
                    &profile,
                    z(v[2]),
                    ProfileQuadrature {
                        relative_tolerance: 1e-10,
                        absolute_tolerance_v_m: 1e-17,
                        ..Default::default()
                    },
                )
                .unwrap();
            for i in 0..3 {
                let e = C::new(v[9 + 2 * i], v[10 + 2 * i]);
                let h = C::new(v[15 + 2 * i], v[16 + 2 * i]);
                assert!(
                    (actual.fields.electric_fourier_v_m[i] - e).norm() / (Z0_OHM * 0.4e-6) < 1e-9
                );
                assert!((actual.fields.magnetic_fourier_a_m[i] - h).norm() / 0.4e-6 < 1e-9);
            }
        }
    }
}
fn omega() -> AngularFrequency<f64> {
    AngularFrequency::radians_per_second(K0 * 299_792_458.)
}
fn z(v: f64) -> Length<f64> {
    Length::micrometres(v)
}
fn c(v: f64) -> C {
    C::new(v, 0.)
}
fn compare(a: &lamina_green::FieldSample, b: &lamina_green::FieldSample, tolerance: f64) {
    for i in 0..3 {
        assert!(
            (a.electric_fourier_v_m[i] - b.electric_fourier_v_m[i]).norm() / Z0_OHM < tolerance,
            "E: {:?} {:?}",
            a,
            b
        );
        assert!(
            (a.magnetic_fourier_a_m[i] - b.magnetic_fourier_a_m[i]).norm() < tolerance,
            "H: {:?} {:?}",
            a,
            b
        );
    }
}

#[test]
fn four_backends_reduce_to_the_scalar_reference() {
    let stack: MaterialStack<C> =
        Stack::from_materials(Constant::dielectric(1.), Constant::dielectric(2.25))
            .material_layer(Constant::dielectric(4.), z(0.23))
            .finalise();
    let mut count = 0;
    for k in [[0., 0.], [0.4 * K0, 0.3 * K0], [2.3 * K0, 0.2 * K0]] {
        let reference =
            SpectralBackground::new(&stack, omega(), k[0], k[1], ScalarBackend::Scatter2).unwrap();
        let problem = DrivenProblem::new(stack.clone(), omega(), k).unwrap();
        for backend in [
            PlanarBackend::Transfer2,
            PlanarBackend::Scatter2,
            PlanarBackend::Transfer4,
            PlanarBackend::Scatter4,
        ] {
            let compiled = problem
                .compile(backend)
                .unwrap_or_else(|e| panic!("{backend:?} k={k:?}: {e}"));
            for axis in 0..3 {
                let mut moment = [c(0.); 3];
                moment[axis] = C::new(0.7, -0.2);
                for source in [-0.1, 0.1, 0.4] {
                    let actual = compiled
                        .electric_point(z(source), moment)
                        .unwrap_or_else(|e| {
                            panic!("{backend:?} k={k:?} source={source}, axis={axis}: {e:?}")
                        });
                    let expected = reference.electric_point(z(source), moment).unwrap();
                    for observation in [-0.3, 0.15, 0.6] {
                        compare(
                            &actual.field_at(z(observation)).unwrap(),
                            &expected.field_at(z(observation)).unwrap(),
                            1e-9,
                        );
                        count += 1;
                    }
                }
            }
        }
    }
    println!("four-backend reductions: {count} six-field comparisons");
}

#[derive(Clone)]
struct FullTensor {
    epsilon: [[f64; 3]; 3],
    mu: [[f64; 3]; 3],
}
impl TensorMaterial for FullTensor {
    type Real = f64;
    fn relative_permittivity_tensor<I, T>(&self, k: I) -> I::Mapped<Tensor3<T>>
    where
        I: Sampled<Elem = f64>,
        T: ComplexScalar<RealField = f64>,
    {
        k.map(|_| self.epsilon.map(|r| r.map(T::from_real)))
    }
    fn relative_permeability_tensor<I, T>(&self, k: I) -> I::Mapped<Tensor3<T>>
    where
        I: Sampled<Elem = f64>,
        T: ComplexScalar<RealField = f64>,
    {
        k.map(|_| self.mu.map(|r| r.map(T::from_real)))
    }
}
fn full() -> FullTensor {
    FullTensor {
        epsilon: [[3., 0.3, 0.2], [0.3, 4., 0.15], [0.2, 0.15, 5.]],
        mu: [[1.1, 0.04, 0.03], [0.04, 0.9, 0.02], [0.03, 0.02, 1.2]],
    }
}
fn region(material: FullTensor, rotation: Rotation<f64>) -> MaterialRegion<C> {
    MaterialRegion::oriented(TensorMaterialHandle::new(material), rotation)
}

#[test]
fn homogeneous_full_tensor_backends_and_jumps() {
    let r = region(full(), Rotation::identity());
    let stack: TensorStack<C> = Stack::builder(r.clone(), r).finalise();
    let problem = DrivenProblem::new(stack, omega(), [0.4 * K0, 0.25 * K0]).unwrap();
    assert!(matches!(
        problem.compile(PlanarBackend::Scatter2),
        Err(DrivenError::Unsupported(_))
    ));
    let transfer = problem.compile(PlanarBackend::Transfer4).unwrap();
    let scatter = problem.compile(PlanarBackend::Scatter4).unwrap();
    let moment = [C::new(0.3, 0.2), C::new(-0.4, 0.1), C::new(0.7, -0.2)];
    let a = transfer.electric_point(z(0.2), moment).unwrap();
    let b = scatter.electric_point(z(0.2), moment).unwrap();
    for observation in [-0.2, 0.8] {
        compare(
            &a.field_at(z(observation)).unwrap(),
            &b.field_at(z(observation)).unwrap(),
            1e-10,
        );
    }
    let above = b.field_limit(z(0.2), LimitSide::Above).unwrap();
    let below = b.field_limit(z(0.2), LimitSide::Below).unwrap();
    let expected = lamina_green::source::electric_jump(
        &full().epsilon.map(|r| r.map(c)),
        K0,
        [0.4 * K0, 0.25 * K0],
        moment,
    )
    .unwrap();
    let actual = [
        above.electric_fourier_v_m[0] - below.electric_fourier_v_m[0],
        Z0_OHM * (above.magnetic_fourier_a_m[1] - below.magnetic_fourier_a_m[1]),
        above.electric_fourier_v_m[1] - below.electric_fourier_v_m[1],
        -Z0_OHM * (above.magnetic_fourier_a_m[0] - below.magnetic_fourier_a_m[0]),
    ];
    for (a, e) in actual.into_iter().zip(expected.tangential.iter()) {
        assert!((a - e).norm() / Z0_OHM < 1e-10);
    }
}

#[test]
fn homogeneous_full_tensor_matches_independent_fourier_resolvent() {
    let mut comparisons = 0;
    for line in include_str!("fixtures/homogeneous_tensor.csv")
        .lines()
        .filter(|s| !s.starts_with('#') && !s.is_empty())
    {
        let v: Vec<f64> = line.split(',').map(|s| s.parse().unwrap()).collect();
        let r = region(full(), Rotation::identity());
        let stack: TensorStack<C> = Stack::builder(r.clone(), r).finalise();
        let problem = DrivenProblem::new(stack, omega(), [v[0] * K0, v[1] * K0]).unwrap();
        let moment = std::array::from_fn(|i| C::new(v[4 + 2 * i], v[5 + 2 * i]));
        let expected = lamina_green::FieldSample {
            electric_fourier_v_m: std::array::from_fn(|i| C::new(v[10 + 2 * i], v[11 + 2 * i])),
            magnetic_fourier_a_m: std::array::from_fn(|i| C::new(v[16 + 2 * i], v[17 + 2 * i])),
            attenuation_underflow_possible: false,
        };
        for backend in [PlanarBackend::Transfer4, PlanarBackend::Scatter4] {
            let compiled = problem.compile(backend).unwrap();
            let source = compiled.electric_point(z(v[2]), moment).unwrap();
            compare(&source.field_at(z(v[3])).unwrap(), &expected, 1e-10);
            comparisons += 1;
        }
    }
    println!("independent anisotropic resolvent: {comparisons} six-field comparisons");
}

fn rotation_z(phi: f64) -> Rotation<f64> {
    let (s, c) = phi.sin_cos();
    Rotation::from_matrix([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]).unwrap()
}
fn rotate_vector(v: [C; 3], phi: f64) -> [C; 3] {
    let (s, c) = phi.sin_cos();
    [c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]]
}
fn layer_rotation(phi: f64) -> Rotation<f64> {
    let r = Rotation::from_euler(0.3, 0.45, -0.2);
    let z = rotation_z(phi);
    Rotation::from_matrix(std::array::from_fn(|i| {
        std::array::from_fn(|j| (0..3).map(|k| z.matrix()[i][k] * r.matrix()[k][j]).sum())
    }))
    .unwrap()
}
fn layered_stack(phi: f64) -> TensorStack<C> {
    let lower: MaterialRegion<C> =
        lamina_core::material::MaterialHandle::new(Constant::dielectric(1.2)).into();
    let upper: MaterialRegion<C> =
        lamina_core::material::MaterialHandle::new(Constant::dielectric(2.1)).into();
    Stack::builder(lower, upper)
        .layer(region(full(), layer_rotation(phi)), z(0.27))
        .finalise()
}

#[test]
fn rotated_tensor_layer_covariance_interfaces_and_reciprocity() {
    let k = [0.35 * K0, 0.2 * K0];
    let phi = 0.67;
    let rotated_k = rotate_vector([c(k[0]), c(k[1]), c(0.)], phi);
    let p = DrivenProblem::new(layered_stack(0.), omega(), k).unwrap();
    let pr = DrivenProblem::new(
        layered_stack(phi),
        omega(),
        [rotated_k[0].re, rotated_k[1].re],
    )
    .unwrap();
    let a = p.compile(PlanarBackend::Scatter4).unwrap();
    let t = p.compile(PlanarBackend::Transfer4).unwrap();
    let ar = pr.compile(PlanarBackend::Scatter4).unwrap();
    let moment = [C::new(0.3, 0.2), C::new(-0.4, 0.1), C::new(0.7, -0.2)];
    let source = a.electric_point(z(0.1), moment).unwrap();
    let sr = ar
        .electric_point(z(0.1), rotate_vector(moment, phi))
        .unwrap();
    let st = t.electric_point(z(0.1), moment).unwrap();
    for observation in [-0.2, 0.2, 0.6] {
        let f = source.field_at(z(observation)).unwrap();
        compare(&f, &st.field_at(z(observation)).unwrap(), 1e-10);
        let transformed = lamina_green::FieldSample {
            electric_fourier_v_m: rotate_vector(f.electric_fourier_v_m, phi),
            magnetic_fourier_a_m: rotate_vector(f.magnetic_fourier_a_m, phi),
            attenuation_underflow_possible: false,
        };
        compare(&sr.field_at(z(observation)).unwrap(), &transformed, 1e-10);
    }
    let epsilon = layer_rotation(0.).rotate(&full().epsilon.map(|r| r.map(c)));
    let mu = layer_rotation(0.).rotate(&full().mu.map(|r| r.map(c)));
    for (coordinate, eps_below, eps_above, mu_below, mu_above) in [
        (
            0.,
            std::array::from_fn(|i| std::array::from_fn(|j| c(if i == j { 1.2 } else { 0. }))),
            epsilon,
            std::array::from_fn(|i| std::array::from_fn(|j| c(if i == j { 1. } else { 0. }))),
            mu,
        ),
        (
            0.27,
            epsilon,
            std::array::from_fn(|i| std::array::from_fn(|j| c(if i == j { 2.1 } else { 0. }))),
            mu,
            std::array::from_fn(|i| std::array::from_fn(|j| c(if i == j { 1. } else { 0. }))),
        ),
    ] {
        let lo = source.field_limit(z(coordinate), LimitSide::Below).unwrap();
        let hi = source.field_limit(z(coordinate), LimitSide::Above).unwrap();
        for j in 0..2 {
            assert!(
                (lo.electric_fourier_v_m[j] - hi.electric_fourier_v_m[j]).norm() / Z0_OHM < 1e-10
            );
            assert!((lo.magnetic_fourier_a_m[j] - hi.magnetic_fourier_a_m[j]).norm() < 1e-10);
        }
        let d: C = (0..3)
            .map(|j| {
                eps_below[2][j] * lo.electric_fourier_v_m[j]
                    - eps_above[2][j] * hi.electric_fourier_v_m[j]
            })
            .sum();
        let b: C = (0..3)
            .map(|j| {
                mu_below[2][j] * lo.magnetic_fourier_a_m[j]
                    - mu_above[2][j] * hi.magnetic_fourier_a_m[j]
            })
            .sum();
        assert!(d.norm() / Z0_OHM < 1e-10);
        assert!(b.norm() < 1e-10);
    }
    let reverse = DrivenProblem::new(layered_stack(0.), omega(), [-k[0], -k[1]])
        .unwrap()
        .compile(PlanarBackend::Scatter4)
        .unwrap();
    let mut forward = [[c(0.); 3]; 3];
    let mut backward = forward;
    for j in 0..3 {
        let mut moment = [c(0.); 3];
        moment[j] = c(1.);
        forward[j] = a
            .electric_point(z(0.1), moment)
            .unwrap()
            .field_at(z(0.6))
            .unwrap()
            .electric_fourier_v_m;
        backward[j] = reverse
            .electric_point(z(0.6), moment)
            .unwrap()
            .field_at(z(0.1))
            .unwrap()
            .electric_fourier_v_m;
    }
    for i in 0..3 {
        for j in 0..3 {
            assert!((forward[i][j] - backward[j][i]).norm() / Z0_OHM < 1e-9);
        }
    }
}

#[test]
fn source_free_anisotropic_fields_satisfy_both_curl_equations() {
    let k = [0.35 * K0, 0.2 * K0];
    let a = DrivenProblem::new(layered_stack(0.), omega(), k)
        .unwrap()
        .compile(PlanarBackend::Scatter4)
        .unwrap();
    let source = a.electric_point(z(0.1), [c(0.3), c(0.5), c(0.7)]).unwrap();
    let mut maximum: f64 = 0.;
    for observation in [0.16, 0.21] {
        let sample = |offset: f64| source.field_at(z(observation + offset)).unwrap();
        let f = sample(0.);
        let h_um = 0.0001;
        let pp = sample(2. * h_um);
        let p = sample(h_um);
        let m = sample(-h_um);
        let mm = sample(-2. * h_um);
        let e = f.electric_fourier_v_m;
        let h = f.magnetic_fourier_a_m.map(|v| v * Z0_OHM);
        let de: [C; 3] = std::array::from_fn(|i| {
            (-pp.electric_fourier_v_m[i] + 8. * p.electric_fourier_v_m[i]
                - 8. * m.electric_fourier_v_m[i]
                + mm.electric_fourier_v_m[i])
                / (12. * h_um * 1e-6)
        });
        let dh: [C; 3] = std::array::from_fn(|i| {
            Z0_OHM
                * (-pp.magnetic_fourier_a_m[i] + 8. * p.magnetic_fourier_a_m[i]
                    - 8. * m.magnetic_fourier_a_m[i]
                    + mm.magnetic_fourier_a_m[i])
                / (12. * h_um * 1e-6)
        });
        let curl_e = [
            C::i() * k[1] * e[2] - de[1],
            de[0] - C::i() * k[0] * e[2],
            C::i() * (k[0] * e[1] - k[1] * e[0]),
        ];
        let curl_h = [
            C::i() * k[1] * h[2] - dh[1],
            dh[0] - C::i() * k[0] * h[2],
            C::i() * (k[0] * h[1] - k[1] * h[0]),
        ];
        let epsilon = layer_rotation(0.).rotate(&full().epsilon.map(|r| r.map(c)));
        let mu = layer_rotation(0.).rotate(&full().mu.map(|r| r.map(c)));
        let norm = |v: [C; 3]| v.into_iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
        let rhs_e: [C; 3] =
            std::array::from_fn(|i| C::i() * K0 * (0..3).map(|j| mu[i][j] * h[j]).sum::<C>());
        let rhs_h: [C; 3] =
            std::array::from_fn(|i| -C::i() * K0 * (0..3).map(|j| epsilon[i][j] * e[j]).sum::<C>());
        for (curl, rhs) in [(curl_e, rhs_e), (curl_h, rhs_h)] {
            let residual =
                norm(std::array::from_fn(|i| curl[i] - rhs[i])) / (norm(curl) + norm(rhs));
            maximum = maximum.max(residual);
            assert!(residual < 1e-9, "{residual}");
        }
    }
    println!("independent full Maxwell curl maximum {maximum:e}");
}
