//! Full-tensor source insertion and field reconstruction shared by all adapters.
//! Tensors are core Tensor3 values in the stack frame, not a second material API.
use crate::{Complex as C, DrivenError, FieldSample, Z0_OHM};
use lamina_core::Tensor3;
use nalgebra::{SMatrix, SVector};

pub type TangentialState = SVector<C, 4>;
pub type DirectionalBasis = SMatrix<C, 4, 2>;
pub type Reflection = SMatrix<C, 2, 2>;

/// Jump in (Ex,h_y,Ey,-h_x), and the separate electric delta coefficient.
#[derive(Clone, Debug)]
pub struct ElectricJump {
    pub tangential: TangentialState,
    pub contact_electric_v_m2: [C; 3],
}

fn check_tensor(t: &Tensor3<C>) -> Result<(), DrivenError> {
    if !t
        .iter()
        .flatten()
        .all(|v| v.re.is_finite() && v.im.is_finite())
    {
        return Err(DrivenError::InvalidInput("nonfinite stack-frame tensor"));
    }
    let scale = t.iter().flatten().map(|v| v.norm()).fold(0., f64::max);
    if t[2][2].norm() <= 64. * f64::EPSILON * scale {
        return Err(DrivenError::Unsupported(
            "unresolved longitudinal constitutive component",
        ));
    }
    Ok(())
}

/// Maxwell source jump, allowing arbitrary electric epsilon (no magnetoelectric
/// constitutive coupling). Magnetic source currents are not implemented here.
pub fn electric_jump(
    epsilon: &Tensor3<C>,
    k0_per_m: f64,
    k_parallel_per_m: [f64; 2],
    current_moment_a_m: [C; 3],
) -> Result<ElectricJump, DrivenError> {
    check_tensor(epsilon)?;
    if !k0_per_m.is_finite()
        || k0_per_m <= 0.
        || !k_parallel_per_m.into_iter().all(f64::is_finite)
        || !current_moment_a_m
            .into_iter()
            .all(|v| v.re.is_finite() && v.im.is_finite())
    {
        return Err(DrivenError::InvalidInput("source coordinates or moment"));
    }
    electric_jump_analytic(
        epsilon,
        k0_per_m,
        k_parallel_per_m.map(C::from),
        current_moment_a_m,
    )
}

// One Maxwell source formula shared by real direct and fixed-frequency analytic
// beta paths. This does not create a frequency continuation from frozen values.
pub(crate) fn electric_jump_analytic(
    epsilon: &Tensor3<C>,
    k0_per_m: f64,
    k_parallel_per_m: [C; 2],
    current_moment_a_m: [C; 3],
) -> Result<ElectricJump, DrivenError> {
    check_tensor(epsilon)?;
    if !k0_per_m.is_finite()
        || k0_per_m <= 0.
        || !k_parallel_per_m
            .into_iter()
            .all(|v| v.re.is_finite() && v.im.is_finite())
        || !current_moment_a_m
            .into_iter()
            .all(|v| v.re.is_finite() && v.im.is_finite())
    {
        return Err(DrivenError::InvalidInput("source coordinates or moment"));
    }
    let [kx, ky] = k_parallel_per_m;
    let [jx, jy, jz] = current_moment_a_m;
    let normal = jz / epsilon[2][2];
    Ok(ElectricJump {
        tangential: TangentialState::new(
            Z0_OHM * kx / k0_per_m * normal,
            -Z0_OHM * (jx - epsilon[0][2] * normal),
            Z0_OHM * ky / k0_per_m * normal,
            -Z0_OHM * (jy - epsilon[1][2] * normal),
        ),
        contact_electric_v_m2: [
            C::new(0., 0.),
            C::new(0., 0.),
            -C::i() * Z0_OHM / k0_per_m * normal,
        ],
    })
}

/// Reconstruct six regular fields from the four tangential components. The
/// observation region may have full epsilon and mu tensors; tensor rotations
/// and sampling stay owned by the existing core region/material implementation.
pub fn reconstruct(
    epsilon: &Tensor3<C>,
    mu: &Tensor3<C>,
    k0_per_m: f64,
    k: [f64; 2],
    state: &TangentialState,
) -> Result<FieldSample, DrivenError> {
    check_tensor(epsilon)?;
    check_tensor(mu)?;
    if !k0_per_m.is_finite() || k0_per_m <= 0. || !k.into_iter().all(f64::is_finite) {
        return Err(DrivenError::InvalidInput("reconstruction coordinates"));
    }
    reconstruct_analytic(epsilon, mu, k0_per_m, k.map(C::from), state)
}

pub(crate) fn reconstruct_analytic(
    epsilon: &Tensor3<C>,
    mu: &Tensor3<C>,
    k0_per_m: f64,
    k: [C; 2],
    state: &TangentialState,
) -> Result<FieldSample, DrivenError> {
    check_tensor(epsilon)?;
    check_tensor(mu)?;
    if !k0_per_m.is_finite()
        || k0_per_m <= 0.
        || !k.into_iter().all(|v| v.re.is_finite() && v.im.is_finite())
    {
        return Err(DrivenError::InvalidInput("reconstruction coordinates"));
    }
    let [kx, ky] = k;
    let [ex, hy, ey, minus_hx]: [C; 4] = (*state).into();
    let hx = -minus_hx;
    let ez =
        (-(kx * hy - ky * hx) / k0_per_m - epsilon[2][0] * ex - epsilon[2][1] * ey) / epsilon[2][2];
    let hz = ((kx * ey - ky * ex) / k0_per_m - mu[2][0] * hx - mu[2][1] * hy) / mu[2][2];
    let e = [ex, ey, ez];
    let h = [hx, hy, hz];
    if !e
        .into_iter()
        .chain(h)
        .all(|v| v.re.is_finite() && v.im.is_finite())
    {
        return Err(DrivenError::NonFiniteResult);
    }
    Ok(FieldSample {
        electric_fourier_v_m: e,
        magnetic_fourier_a_m: h.map(|v| v / Z0_OHM),
        attenuation_underflow_possible: false,
    })
}

/// Matching solve (U+D R_upper) a_up - (D+U R_lower) a_down = jump.
/// The adapter supplies its directional bases and reflection maps in those bases.
/// No TE/TM assumption or layer-composition algorithm appears in this solve.
pub fn solve_jump(
    up: &DirectionalBasis,
    down: &DirectionalBasis,
    lower: &Reflection,
    upper: &Reflection,
    jump: &TangentialState,
) -> Result<(SVector<C, 2>, SVector<C, 2>, f64), DrivenError> {
    let right = up + down * upper;
    let left = -(down + up * lower);
    let matrix = SMatrix::<C, 4, 4>::from_columns(&[
        right.column(0).into_owned(),
        right.column(1).into_owned(),
        left.column(0).into_owned(),
        left.column(1).into_owned(),
    ]);
    if !matrix
        .iter()
        .chain(jump.iter())
        .all(|v| v.re.is_finite() && v.im.is_finite())
    {
        return Err(DrivenError::NonFiniteResult);
    }
    let singular = matrix.svd(false, false).singular_values;
    let margin = singular.min() / singular.max();
    if !margin.is_finite() || margin <= 64. * f64::EPSILON {
        return Err(DrivenError::UnresolvedSystem { margin });
    }
    let solution = matrix
        .lu()
        .solve(jump)
        .ok_or(DrivenError::UnresolvedSystem { margin })?;
    if !solution
        .iter()
        .all(|v| v.re.is_finite() && v.im.is_finite())
    {
        return Err(DrivenError::NonFiniteResult);
    }
    Ok((
        solution.fixed_rows::<2>(0).into_owned(),
        solution.fixed_rows::<2>(2).into_owned(),
        margin,
    ))
}
