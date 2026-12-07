use lamina_core::{
    AnalyticalMaterialHandle, AnalyticalMaterialRegion, AnalyticalMaterialStack,
    AnalyticalTensorMaterialHandle, AnalyticalTensorStack, ComplexPlane, ComplexScalar,
    CoupledPoleError, CoupledPoleOrder, DerivativeOrder, DifferentiableMeromorphicTensorMaterial,
    DifferentiableTensorMaterial, MeromorphicTensorMaterial, ModeJet1, Rotation, Sampled, Stack,
    Tensor3, TensorConstitutiveLift, TensorMaterial, material::Constant,
};
use lamina_green::{
    AngularFrequency, Complex as C, GuidedBetaGreen, LayerPoint, Length, LocalAnalyticAssumption,
    ModalGreenError, PlanarBackend, Z0_OHM,
};
use ndarray::Ix0;
use std::time::Instant;

type J = ModeJet1<C, Ix0>;
const K0: f64 = 240.;
fn point(z: f64) -> LayerPoint {
    LayerPoint::new(0, Length::centimetres(z * 100.))
}
fn omega() -> AngularFrequency<f64> {
    AngularFrequency::radians_per_second(K0 * 299_792_458.)
}
fn iso() -> AnalyticalMaterialStack<C> {
    Stack::from_analytical_materials(Constant::vacuum(), Constant::vacuum())
        .analytical_layer(Constant::dielectric(4.), Length::centimetres(0.6))
        .finalise()
}

#[derive(Clone)]
struct Axes;
macro_rules! axes {
    ($trait:ident, $k:ty, {$($item:item)*} $($method:ident => $value:expr $(, $order:ident)?;)+) => {
        impl $trait for Axes {
            $($item)*
            $(fn $method<I, T>(&self, k:I $(, $order:DerivativeOrder)?) -> I::Mapped<Tensor3<T>>
                where T:ComplexScalar<RealField=f64>, I:Sampled<Elem=$k> {
                $(let _ = $order;)?
                k.map(|_| std::array::from_fn(|r| std::array::from_fn(|c| T::from_real(if r == c { ($value)[r] } else { 0. }))))
            })+
        }
    };
}
axes!(TensorMaterial, f64, { type Real=f64; const PRINCIPAL_AXES:bool=true; }
    relative_permittivity_tensor => [4.,5.,6.];
    relative_permeability_tensor => [1.,1.,1.];);
axes!(DifferentiableTensorMaterial, f64, {}
    relative_permittivity_tensor_derivative => [0.;3], order;
    relative_permeability_tensor_derivative => [0.;3], order;);
axes!(MeromorphicTensorMaterial, T, {}
    relative_permittivity_tensor_complex => [4.,5.,6.];
    relative_permeability_tensor_complex => [1.;3];);
axes!(DifferentiableMeromorphicTensorMaterial, T, {}
    relative_permittivity_tensor_complex_derivative => [0.;3], order;
    relative_permeability_tensor_complex_derivative => [0.;3], order;);
fn tensor() -> AnalyticalTensorStack<C> {
    let (sx, cx) = 0.45_f64.sin_cos();
    let (sz, cz) = 0.3_f64.sin_cos();
    let rotation = Rotation::from_matrix([
        [cz, -sz * cx, sz * sx],
        [sz, cz * cx, -cz * sx],
        [0., sx, cx],
    ])
    .unwrap();
    let film =
        AnalyticalMaterialRegion::oriented(AnalyticalTensorMaterialHandle::new(Axes), rotation);
    let vacuum = AnalyticalMaterialHandle::new(Constant::vacuum());
    Stack::builder(vacuum.clone().into(), vacuum.into())
        .layer(film, Length::centimetres(0.6))
        .finalise()
}
fn context<M: Clone>(stack: &Stack<M, f64>, beta: f64, backend: PlanarBackend) -> GuidedBetaGreen<M>
where
    J: TensorConstitutiveLift<ComplexPlane, M>,
{
    GuidedBetaGreen::compile(
        stack,
        omega(),
        beta,
        backend,
        LocalAnalyticAssumption::DeclaredLocallyAnalytic,
    )
    .unwrap()
}
fn norm(a: &[[C; 3]; 3]) -> f64 {
    a.iter().flatten().map(|v| v.norm_sqr()).sum::<f64>().sqrt()
}
fn compare(a: &[[C; 3]; 3], b: &[[C; 3]; 3], rtol: f64, atol: f64) {
    let scale = norm(b);
    for r in 0..3 {
        for c in 0..3 {
            let error = (a[r][c] - b[r][c]).norm();
            assert!(
                error <= atol + rtol * scale,
                "({r},{c}) actual {:?}, expected {:?}, error {error:e}, norm {scale:e}",
                a[r][c],
                b[r][c]
            );
        }
    }
}

#[test]
fn physical_modal_residues_match_independent_scalar_and_tensor_references() {
    // Each CSV row was generated without Lamina; check all9 entries, including
    // exact zero TE/TM cross channels with a separate absolute budget.
    for backend in [PlanarBackend::Transfer4, PlanarBackend::Scatter4] {
        for line in include_str!("fixtures/modal_slab.csv").lines().skip(1) {
            let v: Vec<_> = line.split(',').collect();
            let number = |i: usize| v[i].parse::<f64>().unwrap();
            let beta = C::from(number(2));
            let stack = iso();
            let ctx = context(&stack, beta.re, backend);
            let r = ctx
                .residue(
                    beta,
                    CoupledPoleOrder::Count(1),
                    point(number(4)),
                    point(number(5)),
                )
                .unwrap();
            let row = v[6].parse::<usize>().unwrap();
            let col = v[7].parse::<usize>().unwrap();
            let reference = C::new(number(8), number(9));
            assert!(
                (r.green_residue[row][col] - reference).norm() < 1e-10 + 1e-7 * reference.norm(),
                "{} ({row},{col}) {:?} != {reference:?}",
                v[0],
                r.green_residue[row][col]
            );
            assert!(
                (r.current_response_residue_ohm_per_m[row][col]
                    - C::i() * K0 * Z0_OHM * r.green_residue[row][col])
                    .norm()
                    < 1e-9
            );
            let neff = r.effective_index_green_residue_m();
            assert!((neff[row][col] * K0 - r.green_residue[row][col]).norm() < 1e-12);
        }
        for line in include_str!("fixtures/modal_tensor.csv").lines().skip(1) {
            let v: Vec<_> = line.split(',').map(|x| x.parse::<f64>().unwrap()).collect();
            let beta = C::new(v[1], v[2]);
            let stack = tensor();
            let ctx = context(&stack, beta.re, backend);
            let r = ctx
                .residue(beta, CoupledPoleOrder::Count(1), point(v[3]), point(v[4]))
                .unwrap();
            let reference = C::new(v[7], v[8]);
            assert!(
                (r.green_residue[v[5] as usize][v[6] as usize] - reference).norm()
                    < 1e-10 + 1e-7 * reference.norm()
            );
        }
    }
}

fn contours<M: Clone>(stack: &Stack<M, f64>, beta: C)
where
    J: TensorConstitutiveLift<ComplexPlane, M>,
{
    let started = Instant::now();
    let mut max_contour_error = 0_f64;
    let mut minimum_margin = 1_f64;
    for backend in [PlanarBackend::Transfer4, PlanarBackend::Scatter4] {
        let preparation = Instant::now();
        let ctx = context(stack, beta.re, backend);
        println!(
            "{backend:?}, beta={beta}, preparation_seconds={}",
            preparation.elapsed().as_secs_f64()
        );
        for observer in [0.0017, 0.0047] {
            let prediction = Instant::now();
            let residue = ctx
                .residue(
                    beta,
                    CoupledPoleOrder::Count(1),
                    point(0.0039),
                    point(observer),
                )
                .unwrap();
            println!(
                "{backend:?}, beta={beta}, residue_seconds={}",
                prediction.elapsed().as_secs_f64()
            );
            for radius in [0.2, 0.1] {
                for count in [32, 64] {
                    let mut integral = [[C::from(0.); 3]; 3];
                    for n in 0..count {
                        let unit = (C::i() * std::f64::consts::TAU * f64::from(n)
                            / f64::from(count))
                        .exp();
                        let g = ctx
                            .at(beta + radius * unit, point(0.0039), point(observer))
                            .unwrap();
                        minimum_margin = minimum_margin.min(g.minimum_matching_margin);
                        for (r, row) in integral.iter_mut().enumerate() {
                            for (c, v) in row.iter_mut().enumerate() {
                                *v += radius * unit * g.regular_m[r][c] / f64::from(count);
                            }
                        }
                    }
                    let error = std::array::from_fn(|r| {
                        std::array::from_fn(|c| integral[r][c] - residue.green_residue[r][c])
                    });
                    max_contour_error =
                        max_contour_error.max(norm(&error) / norm(&residue.green_residue));
                    compare(&integral, &residue.green_residue, 1e-6, 1e-10);
                }
            }
            let mut errors = Vec::new();
            for magnitude in [1e-2, 1e-3, 1e-4, 1e-5, 1e-6] {
                let offset = C::new(0.6, 0.8) * magnitude;
                let g = ctx
                    .at(beta + offset, point(0.0039), point(observer))
                    .unwrap();
                let scaled = g.regular_m.map(|row| row.map(|v| v * offset));
                let diff = std::array::from_fn(|r| {
                    std::array::from_fn(|c| scaled[r][c] - residue.green_residue[r][c])
                });
                errors.push(norm(&diff) / norm(&residue.green_residue));
            }
            assert!(
                errors.iter().copied().fold(f64::INFINITY, f64::min) < 1e-6,
                "{errors:?}"
            );
            println!(
                "{backend:?}, beta={beta}, observer={observer}, scaled limit errors={errors:?}"
            );
        }
    }
    println!(
        "beta={beta}, contour_max_scaled_error={max_contour_error:e}, minimum_contour_matching_margin={minimum_margin:e}, all contour/limit checks seconds={}",
        started.elapsed().as_secs_f64()
    );
}
#[test]
fn physical_modal_contours_and_limits_recover_all_nine_components() {
    contours(&iso(), C::from(390.8154005915595));
    contours(&iso(), C::from(304.7937680487596));
    contours(
        &tensor(),
        C::new(449.45071613062333, -9.256806682881686e-16),
    );
}

#[test]
fn physical_modal_reciprocity_uses_signed_beta_reversal_and_transpose() {
    let stack = tensor();
    let beta = C::from(449.45071613062333);
    let plus = context(&stack, beta.re, PlanarBackend::Scatter4);
    let minus = context(&stack, -beta.re, PlanarBackend::Scatter4);
    let a = plus
        .residue(
            beta,
            CoupledPoleOrder::Count(1),
            point(0.0039),
            point(0.0017),
        )
        .unwrap();
    let b = minus
        .residue(
            -beta,
            CoupledPoleOrder::Count(1),
            point(0.0017),
            point(0.0039),
        )
        .unwrap();
    let reversed = std::array::from_fn(|r| std::array::from_fn(|c| -b.green_residue[c][r]));
    compare(&a.green_residue, &reversed, 1e-8, 1e-12);
    // Omitting the residue-Jacobian minus sign must fail.
    assert!(
        norm(&std::array::from_fn(|r| std::array::from_fn(|c| a
            .green_residue[r][c]
            + reversed[r][c])))
            > norm(&a.green_residue)
    );
    let g = plus
        .at(beta + C::new(0.2, 0.1), point(0.0039), point(0.0017))
        .unwrap();
    let h = minus
        .at(-beta - C::new(0.2, 0.1), point(0.0017), point(0.0039))
        .unwrap();
    compare(
        &g.regular_m,
        &std::array::from_fn(|r| std::array::from_fn(|c| h.regular_m[c][r])),
        1e-8,
        1e-12,
    );
}

#[test]
fn physical_modal_failures_are_explicit_and_contact_has_no_beta_pole() {
    let stack = iso();
    let beta = C::from(390.8154005915595);
    let ctx = context(&stack, beta.re, PlanarBackend::Scatter4);
    for order in [
        CoupledPoleOrder::Unresolved,
        CoupledPoleOrder::Count(0),
        CoupledPoleOrder::Count(2),
    ] {
        assert!(matches!(
            ctx.residue(beta, order, point(0.0039), point(0.0017)),
            Err(ModalGreenError::Pole(CoupledPoleError::SpectralOrder(_)))
        ));
    }
    assert!(ctx.at(beta, point(0.0039), point(0.0039)).is_err());
    assert!(
        ctx.residue(
            beta,
            CoupledPoleOrder::Count(1),
            point(0.0039),
            point(0.0039)
        )
        .is_err()
    );
    assert!(ctx.at(beta, point(0.), point(0.0017)).is_err());
    assert!(
        ctx.at(C::new(f64::NAN, 0.), point(0.0039), point(0.0017))
            .is_err()
    );
    assert!(matches!(
        ctx.at(C::from(0.), point(0.0039), point(0.0017)),
        Err(ModalGreenError::AnalyticSheet { .. })
    ));
    assert!(
        ctx.residue(
            beta + C::from(1.),
            CoupledPoleOrder::Count(1),
            point(0.0039),
            point(0.0017)
        )
        .is_err()
    );
    let g = ctx
        .at(beta + C::new(0.1, 0.2), point(0.0039), point(0.0017))
        .unwrap();
    let h = ctx
        .at(beta + C::new(-0.2, 0.1), point(0.0039), point(0.0017))
        .unwrap();
    let expected = -1. / (K0 * K0 * 4.);
    assert!((g.contact_coefficient_m2[2][2] - expected).norm() < 1e-16);
    assert_eq!(g.contact_coefficient_m2, h.contact_coefficient_m2);
    assert!(
        GuidedBetaGreen::compile(
            &stack,
            omega(),
            K0,
            PlanarBackend::Scatter4,
            LocalAnalyticAssumption::DeclaredLocallyAnalytic
        )
        .is_err()
    );
    assert!(
        GuidedBetaGreen::compile(
            &stack,
            omega(),
            beta.re,
            PlanarBackend::Scatter2,
            LocalAnalyticAssumption::DeclaredLocallyAnalytic
        )
        .is_err()
    );
}

#[test]
fn physical_modal_si_scale_jacobian_and_complex_current_application() {
    let stack = iso();
    let beta = C::from(390.8154005915595);
    let ctx = context(&stack, beta.re, PlanarBackend::Scatter4);
    let original = ctx
        .residue(
            beta,
            CoupledPoleOrder::Count(1),
            point(0.0039),
            point(0.0017),
        )
        .unwrap();
    let scale = 1e-4;
    let small = Stack::from_analytical_materials(Constant::vacuum(), Constant::vacuum())
        .analytical_layer(Constant::dielectric(4.), Length::centimetres(0.6 * scale))
        .finalise();
    let optical = GuidedBetaGreen::compile(
        &small,
        AngularFrequency::radians_per_second(K0 / scale * 299_792_458.),
        beta.re / scale,
        PlanarBackend::Scatter4,
        LocalAnalyticAssumption::DeclaredLocallyAnalytic,
    )
    .unwrap();
    let scaled = optical
        .residue(
            beta / scale,
            CoupledPoleOrder::Count(1),
            point(0.0039 * scale),
            point(0.0017 * scale),
        )
        .unwrap();
    compare(&original.green_residue, &scaled.green_residue, 1e-8, 1e-12);
    let p = [C::new(0.3, 0.2), C::new(-0.7, 0.4), C::new(0.2, -0.6)];
    let q = p.map(|v| v.conj());
    let a = C::new(0.2, 0.5);
    let b = C::new(-0.3, 0.7);
    let sum = std::array::from_fn(|i| a * p[i] + b * q[i]);
    let left = original.electric_from_moment(sum).unwrap();
    let ep = original.electric_from_moment(p).unwrap();
    let eq = original.electric_from_moment(q).unwrap();
    for i in 0..3 {
        assert!((left[i] - a * ep[i] - b * eq[i]).norm() < 1e-9);
    }
    // Independent contour in n_eff validates the inverse coordinate Jacobian.
    let radius = 0.1 / K0;
    let center = beta / K0;
    let mut integral = [[C::from(0.); 3]; 3];
    for n in 0..64 {
        let unit = (C::i() * std::f64::consts::TAU * f64::from(n) / 64.).exp();
        let g = ctx
            .at(K0 * (center + radius * unit), point(0.0039), point(0.0017))
            .unwrap();
        for (r, row) in integral.iter_mut().enumerate() {
            for (c, value) in row.iter_mut().enumerate() {
                *value += radius * unit * g.regular_m[r][c] / 64.;
            }
        }
    }
    compare(
        &integral,
        &original.effective_index_green_residue_m(),
        1e-6,
        1e-12,
    );
}

#[test]
fn physical_analytic_response_uses_distinct_source_and_observer_materials() {
    use lamina_green::DrivenProblem;
    let reference = tensor();
    let stack = Stack::builder(
        reference.left_exterior().clone(),
        reference.right_exterior().clone(),
    )
    .layer(
        reference.layers_left_to_right()[0].material().clone(),
        Length::centimetres(0.3),
    )
    .layer(
        AnalyticalMaterialHandle::new(Constant::dielectric(3.2)).into(),
        Length::centimetres(0.3),
    )
    .finalise();
    let beta = 420.;
    for backend in [PlanarBackend::Transfer4, PlanarBackend::Scatter4] {
        let ctx = context(&stack, beta, backend);
        let problem = DrivenProblem::new(stack.clone(), omega(), [beta, 0.]).unwrap();
        let direct = problem.compile(backend).unwrap();
        let a = LayerPoint::new(0, Length::centimetres(0.17));
        let b = LayerPoint::new(1, Length::centimetres(0.17));
        for (source, observer, zs, zo) in [(a, b, 0.0017, 0.0047), (b, a, 0.0047, 0.0017)] {
            let analytic = ctx.at(C::from(beta), source, observer).unwrap();
            let value = direct
                .spectral_green()
                .at(
                    Length::centimetres(zs * 100.),
                    Length::centimetres(zo * 100.),
                )
                .unwrap();
            compare(&analytic.regular_m, &value.regular_m, 1e-8, 1e-13);
            compare(
                &analytic.contact_coefficient_m2,
                &value.contact_coefficient_m2,
                1e-10,
                1e-16,
            );
        }
    }
}

#[test]
fn physical_modal_geometric_degeneracy_is_refused_even_with_declared_count_one() {
    // epsilon=mu gives coincident independent TE/TM families: nullity2.
    let stack = Stack::from_analytical_materials(Constant::vacuum(), Constant::vacuum())
        .analytical_layer(
            Constant::magnetodielectric(4., 4.),
            Length::centimetres(0.6),
        )
        .finalise();
    let mut lo = 810.;
    let mut hi = 959.;
    for _ in 0..100 {
        let mid = (lo + hi) * 0.5;
        if mid == lo || mid == hi {
            break;
        }
        let q = (16. * K0 * K0 - mid * mid).sqrt();
        let alpha = (mid * mid - K0 * K0).sqrt();
        if q * (q * 0.003).tan() / 4. - alpha > 0. {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let beta = C::from((lo + hi) * 0.5);
    for backend in [PlanarBackend::Transfer4, PlanarBackend::Scatter4] {
        let ctx = context(&stack, beta.re, backend);
        assert!(matches!(
            ctx.residue(
                beta,
                CoupledPoleOrder::Count(1),
                point(0.0039),
                point(0.0017)
            ),
            Err(ModalGreenError::Pole(CoupledPoleError::Degenerate(_)))
        ));
    }
}

#[test]
fn optical_ulp_geometry_preserves_the_independent_physical_residue() {
    // Regression for the independently reproduced core0.2.4 left-null defect.
    // Keep this gate active; do not perturb width/round the root to avoid it.
    let beta = C::from(3908154.005915595);
    for bits in [
        (6e-7_f64).to_bits() - 1,
        (6e-7_f64).to_bits(),
        (6e-7_f64).to_bits() + 1,
    ] {
        let stack = Stack::from_analytical_materials(Constant::vacuum(), Constant::vacuum())
            .analytical_layer(
                Constant::dielectric(4.),
                Length::centimetres(f64::from_bits(bits) * 100.),
            )
            .finalise();
        let ctx = GuidedBetaGreen::compile(
            &stack,
            AngularFrequency::radians_per_second(2400000. * 299_792_458.),
            beta.re,
            PlanarBackend::Scatter4,
            LocalAnalyticAssumption::DeclaredLocallyAnalytic,
        )
        .unwrap();
        let r = ctx
            .residue(
                beta,
                CoupledPoleOrder::Count(1),
                point(3.9e-7),
                point(1.7e-7),
            )
            .unwrap();
        assert!((r.green_residue[1][1] - C::from(0.18565857778270825)).norm() < 1e-8);
    }
}
