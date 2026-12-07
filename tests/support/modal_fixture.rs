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
