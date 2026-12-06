use lamina_core::{
    AnalyticalMaterialStack, AnalyticalTensorStack, ComplexScalar, MaterialRegion, Rotation,
    Sampled, Stack, Tensor3, TensorMaterial, TensorMaterialHandle, TensorStack, material::Constant,
};
use lamina_green::source::{
    DirectionalBasis, Reflection, TangentialState, electric_jump, reconstruct, solve_jump,
};
use lamina_green::{AngularFrequency, Complex as C, DrivenProblem, Z0_OHM};

fn c(v: f64) -> C {
    C::new(v, 0.)
}
fn norm(v: &[C]) -> f64 {
    v.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt()
}
fn tensors() -> (Tensor3<C>, Tensor3<C>) {
    let rotation = Rotation::from_euler(0.3, 0.4, -0.2);
    let diagonal = |a: [f64; 3]| {
        std::array::from_fn(|r| std::array::from_fn(|s| if r == s { c(a[r]) } else { c(0.) }))
    };
    (
        rotation.rotate(&diagonal([2., 3., 5.])),
        rotation.rotate(&diagonal([0.9, 1.2, 1.1])),
    )
}
fn assert_small(v: &[C], scale: f64) {
    assert!(norm(v) / scale < 1e-12, "{}", norm(v) / scale);
}

#[test]
fn full_tensor_jump_satisfies_distributional_maxwell_equations() {
    let (eps, _) = tensors();
    let k0 = 4e6;
    let k = [1.3e6, -0.7e6];
    let moment = [C::new(0.3, 0.2), C::new(-0.4, 0.1), C::new(0.7, -0.2)];
    let source = electric_jump(&eps, k0, k, moment).unwrap();
    let a = source.contact_electric_v_m2;
    let t = source.tangential;
    // Independent distributional curl equations, not source-coordinate formulas.
    let curl_e = [
        C::i() * k[1] * a[2] - t[2],
        t[0] - C::i() * k[0] * a[2],
        c(0.),
    ];
    let curl_h = [-t[1], -t[3], c(0.)];
    let ampere: [C; 3] = std::array::from_fn(|i| {
        curl_h[i] + C::i() * k0 * (0..3).map(|j| eps[i][j] * a[j]).sum::<C>() - Z0_OHM * moment[i]
    });
    assert_small(&curl_e, Z0_OHM * norm(&moment));
    assert_small(&ampere, Z0_OHM * norm(&moment));
    // Removing the contact term must fail for this normal-current fixture.
    let wrong: [C; 3] = std::array::from_fn(|i| curl_h[i] - Z0_OHM * moment[i]);
    assert!(norm(&wrong) / (Z0_OHM * norm(&moment)) > 0.1);
}

#[test]
fn anisotropic_reconstruction_obeys_normal_maxwell_rows() {
    let (eps, mu) = tensors();
    let k0 = 4e6;
    let k = [1.3e6, -0.7e6];
    let t = TangentialState::new(
        C::new(0.2, 0.1),
        C::new(0.3, -0.1),
        C::new(-0.1, 0.4),
        C::new(0.5, 0.2),
    );
    let f = reconstruct(&eps, &mu, k0, k, &t).unwrap();
    let e = f.electric_fourier_v_m;
    let h = f.magnetic_fourier_a_m.map(|v| v * Z0_OHM);
    let d_z: C = (0..3).map(|j| eps[2][j] * e[j]).sum();
    let b_z: C = (0..3).map(|j| mu[2][j] * h[j]).sum();
    let residual = [
        k[0] * e[1] - k[1] * e[0] - k0 * b_z,
        k[0] * h[1] - k[1] * h[0] + k0 * d_z,
    ];
    assert_small(&residual, k0 * (norm(&e) + norm(&h)));
}

#[test]
fn matching_is_invariant_under_independent_directional_basis_changes() {
    let up = DirectionalBasis::from_columns(&[
        TangentialState::new(c(1.), c(1.), c(0.), c(0.)),
        TangentialState::new(c(0.), c(0.), c(1.), c(1.)),
    ]);
    let down = DirectionalBasis::from_columns(&[
        TangentialState::new(c(1.), c(-1.), c(0.), c(0.)),
        TangentialState::new(c(0.), c(0.), c(1.), c(-1.)),
    ]);
    let lower = Reflection::new(c(0.1), c(0.03), c(-0.02), c(0.2));
    let upper = Reflection::new(c(-0.2), c(0.02), c(0.01), c(0.1));
    let jump = TangentialState::new(c(0.3), c(-0.4), c(0.2), c(0.7));
    let (a, b, _) = solve_jump(&up, &down, &lower, &upper, &jump).unwrap();
    let x = Reflection::new(c(2.), c(0.3), c(0.1), c(0.8));
    let y = Reflection::new(c(0.7), c(-0.2), c(0.2), c(1.4));
    let (ap, bp, _) = solve_jump(
        &(up * x),
        &(down * y),
        &(x.try_inverse().unwrap() * lower * y),
        &(y.try_inverse().unwrap() * upper * x),
        &jump,
    )
    .unwrap();
    assert_small((up * a - up * x * ap).as_slice(), 1.);
    assert_small((down * b - down * y * bp).as_slice(), 1.);
}

#[derive(Clone)]
struct TensorMaterialFixture;
impl TensorMaterial for TensorMaterialFixture {
    type Real = f64;
    fn relative_permittivity_tensor<I, T>(&self, input: I) -> I::Mapped<Tensor3<T>>
    where
        I: Sampled<Elem = f64>,
        T: ComplexScalar<RealField = f64>,
    {
        let e = tensors().0;
        input.map(|_| std::array::from_fn(|i| std::array::from_fn(|j| T::from_real(e[i][j].re))))
    }
}

#[test]
fn problem_accepts_existing_scalar_tensor_and_mode_stack_types() {
    let omega = AngularFrequency::radians_per_second(1.2e15);
    let scalar: AnalyticalMaterialStack<C> =
        Stack::from_analytical_materials(Constant::dielectric(1.), Constant::dielectric(2.25))
            .finalise();
    let mode_stack: AnalyticalTensorStack<C> = scalar.clone().into();
    DrivenProblem::new(scalar, omega, [0., 0.]).unwrap();
    DrivenProblem::new(mode_stack, omega, [0., 0.]).unwrap();
    let region = MaterialRegion::<C>::oriented(
        TensorMaterialHandle::new(TensorMaterialFixture),
        Rotation::identity(),
    );
    let tensor_stack: TensorStack<C> = Stack::builder(region.clone(), region).finalise();
    let problem = DrivenProblem::new(tensor_stack, omega, [1e5, 2e5]).unwrap();
    assert_eq!(
        problem.stack().left_exterior().class(),
        lamina_core::ConstitutiveClass::Full
    );
}
