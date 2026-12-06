//! Continuous source-plane Maxwell response. Unpublished C01 candidate.
//!
//! Time convention exp(-i omega t); transverse forward Fourier transform
//! exp(-i k.rho), inverse measure d²k/(2 pi)². The stack normal is +z.
//! Source moments are vertical integrals of Fourier electric current, in A m.
//! Regular Fourier fields have units V m and A m. No simulation grid is used.

use lamina_core::{
    ComplexScalar, CoordinateInput, Coordinates, EvaluateMaterial, InPlaneCoordinate, IncidentSide,
    MaterialStack, Polarisation, RealAxisEvaluator, Scalar, Scatter2, SpectralCoordinate, Stack,
    Termination, Transfer2,
    material::{Material, Sampled},
};
pub use lamina_units::{AngularFrequency, Length};
use lamina_units::{InverseLengthUnit, SPEED_OF_LIGHT_CM_PER_SECOND};
use ndarray::arr0;
pub use num_complex::Complex64 as Complex;

/// Vacuum impedance in ohms, consistent with the existing field examples.
pub const Z0_OHM: f64 = 376.730_313_412;
const C_M_PER_S: f64 = SPEED_OF_LIGHT_CM_PER_SECOND * 0.01;

/// Numerical representation only; the source and field contract is shared.
#[derive(Clone, Copy, Debug)]
pub enum ScalarBackend {
    Scatter2,
    /// A cross-check in its numerically reliable transfer envelope.
    Transfer2,
}

/// A directed z limit, not an exterior radiation-channel identity.
#[derive(Clone, Copy, Debug)]
pub enum LimitSide {
    Below,
    Above,
}

#[derive(Debug, thiserror::Error)]
pub enum DrivenError {
    #[error("nonfinite or invalid physical input: {0}")]
    InvalidInput(&'static str),
    #[error("unsupported material or termination: {0}")]
    Unsupported(&'static str),
    #[error("interface limit required; interface-supported point sources are not qualified")]
    InterfaceLimitRequired,
    #[error("coincident point source requires an explicit one-sided regular limit")]
    SourceLimitRequired,
    #[error("region {region} is at or too close to a normal-wavevector threshold")]
    Threshold { region: usize },
    #[error(
        "unresolved matching system (not a physical pole classification); relative margin {margin:e}"
    )]
    UnresolvedSystem { margin: f64 },
    #[error("core response failed: {0}")]
    Core(String),
    #[error("nonfinite numerical result")]
    NonFiniteResult,
}

#[derive(Clone, Copy, Debug)]
struct FrozenMaterial(Complex);
impl Material for FrozenMaterial {
    type Real = f64;
    fn relative_permittivity<I, C>(&self, input: I) -> I::Mapped<C>
    where
        I: Sampled<Elem = f64>,
        C: ComplexScalar<RealField = f64>,
    {
        input.map(|_| C::from_real(self.0.re) + C::i() * C::from_real(self.0.im))
    }
}

#[derive(Clone, Copy, Debug)]
struct TwoPort {
    rl: Complex,
    tlr: Complex,
    trl: Complex,
    rr: Complex,
    underflow: bool,
}

/// Immutable scalar constitutive samples at one real spectral point.
#[derive(Clone, Debug)]
pub struct SpectralBackground {
    k0: f64,
    q: f64,
    p: [f64; 2],
    s: [f64; 2],
    eps: Vec<Complex>,
    kappa: Vec<Complex>,
    interfaces: Vec<f64>,
    backend: ScalarBackend,
}

fn finite(c: Complex) -> bool {
    c.re.is_finite() && c.im.is_finite()
}
fn metres(z: Length<f64>) -> f64 {
    z.as_centimetres() * 0.01
}
fn checked_denominator(a: Complex, b: Complex) -> Result<Complex, DrivenError> {
    let den = a - b;
    let margin = den.norm() / (a.norm() + b.norm());
    if !margin.is_finite() || margin <= 64. * f64::EPSILON {
        Err(DrivenError::UnresolvedSystem { margin })
    } else {
        Ok(den)
    }
}

impl SpectralBackground {
    /// Snapshot an existing open isotropic material stack; kx,ky are rad/m.
    pub fn new(
        stack: &MaterialStack<Complex>,
        omega: AngularFrequency<f64>,
        kx_per_m: f64,
        ky_per_m: f64,
        backend: ScalarBackend,
    ) -> Result<Self, DrivenError> {
        let omega = omega.as_radians_per_second();
        if !omega.is_finite() || omega <= 0. || !kx_per_m.is_finite() || !ky_per_m.is_finite() {
            return Err(DrivenError::InvalidInput("spectral coordinates"));
        }
        if !matches!(stack.left_termination(), Termination::Open)
            || !matches!(stack.right_termination(), Termination::Open)
        {
            return Err(DrivenError::Unsupported("only open exteriors"));
        }
        let k0 = omega / C_M_PER_S;
        let q = kx_per_m.hypot(ky_per_m);
        if !q.is_finite() || !k0.is_finite() {
            return Err(DrivenError::InvalidInput("spectral norm"));
        }
        let p = if q == 0. {
            [1., 0.]
        } else {
            [kx_per_m / q, ky_per_m / q]
        };
        let s = [-p[1], p[0]];
        let materials = std::iter::once(stack.left_exterior())
            .chain(stack.layers_left_to_right().iter().map(|l| l.material()))
            .chain(std::iter::once(stack.right_exterior()));
        let mut eps = Vec::new();
        let mut kappa = Vec::new();
        for (region, m) in materials.enumerate() {
            let e = m.evaluate_relative_permittivity(Scalar(k0 * 0.01));
            let u = m.evaluate_relative_permeability(Scalar(k0 * 0.01));
            if !finite(e) || !finite(u) {
                return Err(DrivenError::InvalidInput("constitutive sample"));
            }
            if u != Complex::new(1., 0.) {
                return Err(DrivenError::Unsupported("nonmagnetic media required"));
            }
            if e.im < 0. || e.norm() == 0. {
                return Err(DrivenError::Unsupported("passive nonzero epsilon required"));
            }
            let radicand = e * k0 * k0 - q * q;
            let kz = radicand.sqrt();
            // Cancellation uncertainty belongs to kappa², not to kappa.
            let scale = e.norm() * k0 * k0 + q * q;
            if !finite(kz) || radicand.norm() <= 64. * f64::EPSILON * scale {
                return Err(DrivenError::Threshold { region });
            }
            eps.push(e);
            kappa.push(kz);
        }
        for e in [eps[0], *eps.last().unwrap()] {
            if e.im != 0. || e.re <= 0. {
                return Err(DrivenError::Unsupported(
                    "lossless positive exterior epsilon required",
                ));
            }
        }
        let mut interfaces = vec![0.];
        for l in stack.layers_left_to_right() {
            let d = metres(l.thickness());
            let last = *interfaces.last().unwrap();
            if !d.is_finite() || d <= 0. || !(last + d).is_finite() || last + d == last {
                return Err(DrivenError::InvalidInput(
                    "positive resolved layer thickness",
                ));
            }
            interfaces.push(last + d);
        }
        Ok(Self {
            k0,
            q,
            p,
            s,
            eps,
            kappa,
            interfaces,
            backend,
        })
    }

    fn region(&self, z: f64, side: LimitSide) -> usize {
        self.interfaces.partition_point(|v| match side {
            LimitSide::Above => *v <= z,
            LimitSide::Below => *v < z,
        })
    }
    fn interface(&self, z: f64) -> bool {
        self.interfaces
            .iter()
            .enumerate()
            .any(|(i, v)| *v == z && self.eps[i] != self.eps[i + 1])
    }
    fn height(&self) -> f64 {
        *self.interfaces.last().unwrap()
    }
    fn directional_bases(
        &self,
        i: usize,
    ) -> (
        crate::source::DirectionalBasis,
        crate::source::DirectionalBasis,
    ) {
        let kz = self.kappa[i] / self.k0;
        let c = Complex::new;
        let up = crate::source::DirectionalBasis::from_columns(&[
            crate::source::TangentialState::new(
                c(self.s[0], 0.),
                -kz * self.p[1],
                c(self.s[1], 0.),
                kz * self.p[0],
            ),
            crate::source::TangentialState::new(
                kz / self.eps[i] * self.p[0],
                c(self.s[1], 0.),
                kz / self.eps[i] * self.p[1],
                c(-self.s[0], 0.),
            ),
        ]);
        let down = crate::source::DirectionalBasis::from_columns(&[
            crate::source::TangentialState::new(
                c(self.s[0], 0.),
                kz * self.p[1],
                c(self.s[1], 0.),
                -kz * self.p[0],
            ),
            crate::source::TangentialState::new(
                -kz / self.eps[i] * self.p[0],
                c(self.s[1], 0.),
                -kz / self.eps[i] * self.p[1],
                c(-self.s[0], 0.),
            ),
        ]);
        (up, down)
    }

    fn segment(
        &self,
        a: f64,
        b: f64,
        ia: usize,
        ib: usize,
        pol: usize,
    ) -> Result<TwoPort, DrivenError> {
        let mut cuts = vec![a];
        cuts.extend(self.interfaces.iter().copied().filter(|v| a < *v && *v < b));
        cuts.push(b);
        let mut builder =
            Stack::builder(FrozenMaterial(self.eps[ia]), FrozenMaterial(self.eps[ib]));
        let mut attenuation = 0.;
        for interval in cuts.windows(2) {
            let d = interval[1] - interval[0];
            if d > 0. {
                let i = self.region(interval[0] + d / 2., LimitSide::Above);
                builder.push_layer(FrozenMaterial(self.eps[i]), Length::centimetres(d * 100.));
                attenuation += self.kappa[i].im * d;
            }
        }
        let stack = builder.finalise();
        let system = Coordinates::new(
            SpectralCoordinate::VacuumAngularWavenumber(InverseLengthUnit::PerCentimetre),
            InPlaneCoordinate::ParallelAngularWavenumber(InverseLengthUnit::PerCentimetre),
        );
        let pol = if pol == 0 {
            Polarisation::TransverseElectric
        } else {
            Polarisation::TransverseMagnetic
        };
        macro_rules! run {
            ($backend:expr) => {{
                let input =
                    CoordinateInput::intrinsic(system, arr0(self.k0 * 0.01), arr0(self.q * 0.01))
                        .map_err(|e| DrivenError::Core(e.to_string()))?;
                let result = RealAxisEvaluator::new($backend)
                    .evaluate(input, &stack, pol)
                    .map_err(|e| DrivenError::Core(e.to_string()))?;
                let left = result
                    .amplitudes(IncidentSide::Left)
                    .map_err(|e| DrivenError::Core(e.to_string()))?;
                let right = result
                    .amplitudes(IncidentSide::Right)
                    .map_err(|e| DrivenError::Core(e.to_string()))?;
                TwoPort {
                    rl: left.reflection()[()],
                    tlr: left.transmission()[()],
                    rr: right.reflection()[()],
                    trl: right.transmission()[()],
                    underflow: attenuation > 700.,
                }
            }};
        }
        let result = match self.backend {
            ScalarBackend::Scatter2 => run!(Scatter2::new()),
            ScalarBackend::Transfer2 => run!(Transfer2::new()),
        };
        if [result.rl, result.rr, result.tlr, result.trl]
            .into_iter()
            .all(finite)
        {
            Ok(result)
        } else {
            Err(DrivenError::NonFiniteResult)
        }
    }

    /// Electric point-current moment, equal to -i omega p for a dipole p at rho=0.
    pub fn electric_point(
        &self,
        z: Length<f64>,
        current_moment_a_m: [Complex; 3],
    ) -> Result<DrivenPoint<'_>, DrivenError> {
        let z = metres(z);
        if !z.is_finite() || !current_moment_a_m.into_iter().all(finite) {
            return Err(DrivenError::InvalidInput("point source"));
        }
        if self.interface(z) {
            return Err(DrivenError::InterfaceLimitRequired);
        }
        let i = self.region(z, LimitSide::Above);
        let jump = crate::source::electric_jump(
            &isotropic_tensor(self.eps[i]),
            self.k0,
            [self.q * self.p[0], self.q * self.p[1]],
            current_moment_a_m,
        )?;
        let mut lower_reflection = crate::source::Reflection::zeros();
        let mut upper_reflection = crate::source::Reflection::zeros();
        let mut lower_transmission = [Complex::new(0., 0.); 2];
        let mut upper_transmission = lower_transmission;
        let mut underflow = false;
        let lo = z.min(0.);
        let hi = z.max(self.height());
        for pol in 0..2 {
            let l = self.segment(lo, z, 0, i, pol)?;
            let r = self.segment(z, hi, i, self.eps.len() - 1, pol)?;
            lower_reflection[(pol, pol)] = l.rr;
            upper_reflection[(pol, pol)] = r.rl;
            lower_transmission[pol] = l.trl;
            upper_transmission[pol] = r.tlr;
            underflow |= l.underflow || r.underflow;
        }
        let (u, d) = self.directional_bases(i);
        let (up, down, margin) = crate::source::solve_jump(
            &u,
            &d,
            &lower_reflection,
            &upper_reflection,
            &jump.tangential,
        )?;
        let up: [Complex; 2] = up.into();
        let down: [Complex; 2] = down.into();
        let upper = std::array::from_fn(|j| upper_transmission[j] * up[j]);
        let lower = std::array::from_fn(|j| lower_transmission[j] * down[j]);
        if !up
            .into_iter()
            .chain(down)
            .chain(upper)
            .chain(lower)
            .all(finite)
        {
            return Err(DrivenError::NonFiniteResult);
        }
        let contact = jump.contact_electric_v_m2;
        Ok(DrivenPoint {
            background: self,
            z,
            up,
            down,
            upper,
            lower,
            reference_planes_m: [lo, hi],
            contact_electric_v_m2: contact,
            feedback_margin: margin,
            attenuation_underflow_possible: underflow,
        })
    }
}

/// Regular Fourier fields. The distributional contact coefficient is separate.
#[derive(Clone, Debug)]
pub struct FieldSample {
    pub electric_fourier_v_m: [Complex; 3],
    pub magnetic_fourier_a_m: [Complex; 3],
    pub attenuation_underflow_possible: bool,
}

/// Electric point response, borrowing its immutable background.
#[derive(Debug)]
pub struct DrivenPoint<'a> {
    background: &'a SpectralBackground,
    z: f64,
    up: [Complex; 2],
    down: [Complex; 2],
    /// Primary amplitudes, ordered TE electric and TM impedance-scaled magnetic.
    pub upper: [Complex; 2],
    pub lower: [Complex; 2],
    pub reference_planes_m: [f64; 2],
    /// Multiplies delta(z-z_source), not a sampled regular electric field.
    pub contact_electric_v_m2: [Complex; 3],
    pub feedback_margin: f64,
    pub attenuation_underflow_possible: bool,
}

impl DrivenPoint<'_> {
    pub fn field_at(&self, z: Length<f64>) -> Result<FieldSample, DrivenError> {
        let z = metres(z);
        if z == self.z {
            return Err(DrivenError::SourceLimitRequired);
        }
        if self.background.interface(z) {
            return Err(DrivenError::InterfaceLimitRequired);
        }
        self.sample(z, LimitSide::Above)
    }
    /// One-sided regular limit at the source or at a material interface.
    pub fn field_limit(&self, z: Length<f64>, side: LimitSide) -> Result<FieldSample, DrivenError> {
        self.sample(metres(z), side)
    }
    fn sample(&self, z: f64, side: LimitSide) -> Result<FieldSample, DrivenError> {
        if !z.is_finite() {
            return Err(DrivenError::InvalidInput("observation"));
        }
        let bg = self.background;
        let i = bg.region(z, side);
        let src_i = bg.region(self.z, LimitSide::Above);
        let mut state = crate::source::TangentialState::zeros();
        let (basis_up, basis_down) = bg.directional_bases(i);
        let mut underflow = self.attenuation_underflow_possible;
        for pol in 0..2 {
            let (u, d) = if z > self.z || (z == self.z && matches!(side, LimitSide::Above)) {
                let middle = bg.segment(self.z, z, src_i, i, pol)?;
                let right = bg.segment(z, z.max(bg.height()), i, bg.eps.len() - 1, pol)?;
                let u = middle.tlr * self.up[pol]
                    / checked_denominator(Complex::new(1., 0.), middle.rr * right.rl)?;
                underflow |= middle.underflow || right.underflow;
                (u, right.rl * u)
            } else {
                let middle = bg.segment(z, self.z, i, src_i, pol)?;
                let left = bg.segment(z.min(0.), z, 0, i, pol)?;
                let d = middle.trl * self.down[pol]
                    / checked_denominator(Complex::new(1., 0.), middle.rl * left.rr)?;
                underflow |= middle.underflow || left.underflow;
                (left.rr * d, d)
            };
            state += basis_up.column(pol) * u + basis_down.column(pol) * d;
        }
        let mut result = crate::source::reconstruct(
            &isotropic_tensor(bg.eps[i]),
            &isotropic_tensor(Complex::new(1., 0.)),
            bg.k0,
            [bg.q * bg.p[0], bg.q * bg.p[1]],
            &state,
        )?;
        result.attenuation_underflow_possible = underflow;
        Ok(result)
    }
}

fn isotropic_tensor(value: Complex) -> lamina_core::Tensor3<Complex> {
    std::array::from_fn(|i| {
        std::array::from_fn(|j| if i == j { value } else { Complex::new(0., 0.) })
    })
}
