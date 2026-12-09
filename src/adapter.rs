//! Core adapters: snapshot existing stack-frame tensors and retain core's
//! directional gauges. No independent eigensolver or scattering cascade.
use crate::source::{
    DirectionalBasis, Reflection, TangentialState, electric_jump, reconstruct, solve_jump,
};
use crate::{
    AngularFrequency, Complex as C, DrivenError, DrivenProblem, FieldSample, Length, LimitSide,
};
use lamina_core::{
    AnalyticalMaterialHandle, AnalyticalMaterialRegion, Channel, ComplexScalar, ConstitutiveTensor,
    CoordinateInput, Coordinates, InPlaneCoordinate, IncidentSide, MaterialRegion, Polarisation,
    ProjectJonesAmplitudes, RealAxis, RealAxisEvaluator, Rotation, ScalarAlgebra, Scatter2,
    Scatter4, SpectralCoordinate, Stack, StackRegion, Tensor3, TensorConstitutiveLift,
    TensorMaterial, TensorMaterialHandle, Termination, Transfer2, Transfer4,
    material::{Constant, Material, MaterialHandle, Sampled},
};
use lamina_units::{InverseLengthUnit, SPEED_OF_LIGHT_CM_PER_SECOND};
use ndarray::{Ix0, arr0};

#[derive(Clone, Copy, Debug)]
pub enum PlanarBackend {
    Transfer2,
    Scatter2,
    Transfer4,
    Scatter4,
}

#[derive(Clone, Debug)]
struct Region {
    epsilon: Tensor3<C>,
    mu: Tensor3<C>,
    isotropic: bool,
}

#[derive(Clone)]
struct FrozenScalar {
    epsilon: C,
    mu: C,
}
impl Material for FrozenScalar {
    type Real = f64;
    fn relative_permittivity<I, T>(&self, k: I) -> I::Mapped<T>
    where
        I: Sampled<Elem = f64>,
        T: ComplexScalar<RealField = f64>,
    {
        k.map(|_| T::from_real(self.epsilon.re) + T::i() * T::from_real(self.epsilon.im))
    }
    fn relative_permeability<I, T>(&self, k: I) -> I::Mapped<T>
    where
        I: Sampled<Elem = f64>,
        T: ComplexScalar<RealField = f64>,
    {
        k.map(|_| T::from_real(self.mu.re) + T::i() * T::from_real(self.mu.im))
    }
}
impl TensorMaterial for Region {
    type Real = f64;
    fn relative_permittivity_tensor<I, T>(&self, k: I) -> I::Mapped<Tensor3<T>>
    where
        I: Sampled<Elem = f64>,
        T: ComplexScalar<RealField = f64>,
    {
        k.map(|_| {
            self.epsilon
                .map(|r| r.map(|v| T::from_real(v.re) + T::i() * T::from_real(v.im)))
        })
    }
    fn relative_permeability_tensor<I, T>(&self, k: I) -> I::Mapped<Tensor3<T>>
    where
        I: Sampled<Elem = f64>,
        T: ComplexScalar<RealField = f64>,
    {
        k.map(|_| {
            self.mu
                .map(|r| r.map(|v| T::from_real(v.re) + T::i() * T::from_real(v.im)))
        })
    }
}
impl Region {
    fn scalar(&self) -> FrozenScalar {
        FrozenScalar {
            epsilon: self.epsilon[0][0],
            mu: self.mu[0][0],
        }
    }
    fn tensor(&self) -> MaterialRegion<C> {
        if self.isotropic {
            MaterialHandle::new(self.scalar()).into()
        } else {
            MaterialRegion::oriented(
                TensorMaterialHandle::new(self.clone()),
                Rotation::identity(),
            )
        }
    }
}

pub(crate) fn value_tensor<A: ScalarAlgebra<Scalar = C, Dimension = Ix0>>(
    tensor: ConstitutiveTensor<A>,
) -> (Tensor3<C>, bool) {
    match tensor {
        ConstitutiveTensor::Isotropic(v) => (
            std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    if i == j {
                        v.value()[()]
                    } else {
                        C::new(0., 0.)
                    }
                })
            }),
            true,
        ),
        ConstitutiveTensor::Diagonal(v) => (
            std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    if i == j {
                        v[i].value()[()]
                    } else {
                        C::new(0., 0.)
                    }
                })
            }),
            false,
        ),
        ConstitutiveTensor::Full(v) => (v.map(|r| r.map(|v| v.value()[()])), false),
    }
}

fn input(k0: f64, q: f64) -> Result<CoordinateInput<f64, Ix0>, DrivenError> {
    let system = Coordinates::new(
        SpectralCoordinate::VacuumAngularWavenumber(InverseLengthUnit::PerCentimetre),
        InPlaneCoordinate::ParallelAngularWavenumber(InverseLengthUnit::PerCentimetre),
    );
    CoordinateInput::intrinsic(system, arr0(k0 * 0.01), arr0(q * 0.01))
        .map_err(|e| DrivenError::Core(format!("{e:?}")))
}

// Use a public coupled value response as the value-jet type witness. This
// samples TensorConstitutiveLift without naming core's private value-jet alias
// or requiring material derivatives. Existing rotations/validation stay in core.
macro_rules! compile_problem {
    ($material:ty) => {
        impl DrivenProblem<$material> {
            pub fn compile(
                &self,
                backend: PlanarBackend,
            ) -> Result<CompiledBackground, DrivenError> {
                self.prepare()?
                    .into_compiled(backend, self.transverse_wavevector_per_m())
            }
            /// Sample this existing stack once at its physical frequency.
            /// The value snapshot does not provide parameter/frequency derivatives.
            pub fn prepare(&self) -> Result<PreparedBackground, DrivenError> {
                if !matches!(self.stack().left_termination(), Termination::Open)
                    || !matches!(self.stack().right_termination(), Termination::Open)
                {
                    return Err(DrivenError::Unsupported("only open exteriors"));
                }
                let omega = self.angular_frequency();
                let k0 = omega.as_radians_per_second() / (SPEED_OF_LIGHT_CM_PER_SECOND * 0.01);
                let vacuum =
                    Stack::from_materials(Constant::vacuum(), Constant::vacuum()).finalise();
                let witness = RealAxisEvaluator::new(Transfer4::new())
                    .evaluate(input(k0, 0.)?, &vacuum, Channel::Coupled)
                    .map_err(|e| DrivenError::Core(format!("{e:?}")))?;
                let solution = witness.solution();
                let jones = solution
                    .entries()
                    .project_jones_amplitudes(solution.context(), IncidentSide::Left);
                let k0jet = jones
                    .reflection(0, 0)
                    .unwrap()
                    .constant(C::new(k0 * 0.01, 0.));
                let mut regions = Vec::new();
                for (index, material) in std::iter::once(self.stack().left_exterior())
                    .chain(
                        self.stack()
                            .layers_left_to_right()
                            .iter()
                            .map(|l| l.material()),
                    )
                    .chain(std::iter::once(self.stack().right_exterior()))
                    .enumerate()
                {
                    let region = if index == 0 {
                        StackRegion::LeftExterior
                    } else if index == self.stack().layers_left_to_right().len() + 1 {
                        StackRegion::RightExterior
                    } else {
                        StackRegion::Layer(lamina_core::FiniteLayerIndex::new(index - 1))
                    };
                    let [epsilon, mu] =
                        <_ as TensorConstitutiveLift<RealAxis, _>>::constitutive_tensors(
                            region, material, &k0jet,
                        )
                        .map_err(|e| DrivenError::Core(format!("{e:?}")))?;
                    let (epsilon, ei) = value_tensor(epsilon);
                    let (mu, mi) = value_tensor(mu);
                    regions.push(Region {
                        epsilon,
                        mu,
                        isotropic: ei && mi,
                    });
                }
                let mut interfaces = vec![0.];
                for l in self.stack().layers_left_to_right() {
                    let d = l.thickness().as_centimetres() * 0.01;
                    let previous = *interfaces.last().unwrap();
                    let next = previous + d;
                    if !d.is_finite() || d <= 0. || !next.is_finite() || next <= previous {
                        return Err(DrivenError::InvalidInput(
                            "positive resolved layer thickness",
                        ));
                    }
                    interfaces.push(next);
                }
                Ok(PreparedBackground {
                    regions,
                    interfaces,
                    omega,
                })
            }
        }
    };
}
compile_problem!(MaterialHandle<C>);
compile_problem!(AnalyticalMaterialHandle<C>);
compile_problem!(MaterialRegion<C>);
compile_problem!(AnalyticalMaterialRegion<C>);

/// Immutable fixed-frequency value snapshot of an existing core stack.
/// Core still owns sampling/rotation and every coordinate's directional solution.
#[derive(Clone, Debug)]
pub struct PreparedBackground {
    regions: Vec<Region>,
    interfaces: Vec<f64>,
    omega: AngularFrequency<f64>,
}
impl PreparedBackground {
    pub(crate) fn physical_regions(&self) -> Vec<(Tensor3<C>, Tensor3<C>)> {
        self.regions.iter().map(|r| (r.epsilon, r.mu)).collect()
    }
    pub(crate) fn physical_interfaces(&self) -> &[f64] {
        &self.interfaces
    }
    pub fn angular_frequency(&self) -> AngularFrequency<f64> {
        self.omega
    }
    pub fn compile(
        &self,
        backend: PlanarBackend,
        k_parallel_per_m: [f64; 2],
    ) -> Result<CompiledBackground, DrivenError> {
        self.clone().into_compiled(backend, k_parallel_per_m)
    }
    fn into_compiled(
        self,
        backend: PlanarBackend,
        k: [f64; 2],
    ) -> Result<CompiledBackground, DrivenError> {
        CompiledBackground::new(self.regions, self.interfaces, self.omega, k, backend)
    }
}

#[derive(Clone, Debug)]
struct Port {
    rl: Reflection,
    rr: Reflection,
    tlr: Reflection,
    trl: Reflection,
    underflow: bool,
}

/// Compiled real-spectral point. Constitutive values are frozen at compilation;
/// no frequency derivative of this snapshot is implied.
#[derive(Clone, Debug)]
pub struct CompiledBackground {
    regions: Vec<Region>,
    interfaces: Vec<f64>,
    k0: f64,
    q: f64,
    p: [f64; 2],
    bases: Vec<(DirectionalBasis, DirectionalBasis)>,
    backend: PlanarBackend,
}

impl CompiledBackground {
    pub(crate) fn channel_coordinates(&self) -> (f64, f64, [f64; 2], f64, usize) {
        (
            self.k0,
            self.q,
            self.p,
            self.height(),
            self.regions.len() - 1,
        )
    }
    pub(crate) fn isotropic_exteriors(&self) -> Result<[(C, C); 2], DrivenError> {
        let lower = &self.regions[0];
        let upper = self.regions.last().unwrap();
        if !lower.isotropic || !upper.isotropic {
            return Err(DrivenError::Unsupported(
                "TE/TM exterior channels require structurally isotropic exteriors",
            ));
        }
        Ok([
            (lower.epsilon[0][0], lower.mu[0][0]),
            (upper.epsilon[0][0], upper.mu[0][0]),
        ])
    }
    pub(crate) fn electric_green_prefactor(&self) -> C {
        C::i() * self.k0 * crate::Z0_OHM
    }
    fn new(
        mut regions: Vec<Region>,
        interfaces: Vec<f64>,
        omega: AngularFrequency<f64>,
        k: [f64; 2],
        backend: PlanarBackend,
    ) -> Result<Self, DrivenError> {
        let k0 = omega.as_radians_per_second() / (SPEED_OF_LIGHT_CM_PER_SECOND * 0.01);
        let q = k[0].hypot(k[1]);
        if !k0.is_finite() || k0 <= 0. || !q.is_finite() {
            return Err(DrivenError::InvalidInput("spectral norm"));
        }
        let p = if q == 0. {
            [1., 0.]
        } else {
            [k[0] / q, k[1] / q]
        };
        let rotation = Rotation::from_matrix([[p[0], p[1], 0.], [-p[1], p[0], 0.], [0., 0., 1.]])
            .map_err(|_| DrivenError::InvalidInput("transverse rotation"))?;
        for r in &mut regions {
            if matches!(backend, PlanarBackend::Transfer2 | PlanarBackend::Scatter2) && !r.isotropic
            {
                return Err(DrivenError::Unsupported(
                    "scalar adapter requires structurally isotropic regions; select Transfer4 or Scatter4 for tensors",
                ));
            }
            if !r.isotropic {
                r.epsilon = rotation.rotate(&r.epsilon);
                r.mu = rotation.rotate(&r.mu);
            }
            reconstruct(&r.epsilon, &r.mu, k0, [q, 0.], &TangentialState::zeros())?;
        }
        let mut result = Self {
            regions,
            interfaces,
            k0,
            q,
            p,
            bases: Vec::new(),
            backend,
        };
        for r in 0..result.regions.len() {
            result.bases.push(result.directional_bases(r)?);
        }
        Ok(result)
    }
    fn height(&self) -> f64 {
        *self.interfaces.last().unwrap()
    }
    fn region(&self, z: f64, side: LimitSide) -> usize {
        self.interfaces.partition_point(|v| match side {
            LimitSide::Above => *v <= z,
            LimitSide::Below => *v < z,
        })
    }
    pub(crate) fn interface(&self, z: f64) -> bool {
        self.interfaces.iter().enumerate().any(|(i, v)| {
            *v == z
                && (self.regions[i].epsilon != self.regions[i + 1].epsilon
                    || self.regions[i].mu != self.regions[i + 1].mu)
        })
    }
    pub(crate) fn interface_positions_m(&self) -> &[f64] {
        &self.interfaces
    }
    pub(crate) fn profile_contact_field(
        &self,
        z: f64,
        side: LimitSide,
        current: [C; 3],
    ) -> Result<[C; 3], DrivenError> {
        let index = self.region(z, side);
        Ok(electric_jump(
            &self.regions[index].epsilon,
            self.k0,
            [self.q, 0.],
            self.to_frame(current),
        )?
        .contact_electric_v_m2)
    }
    fn to_frame(&self, v: [C; 3]) -> [C; 3] {
        [
            self.p[0] * v[0] + self.p[1] * v[1],
            -self.p[1] * v[0] + self.p[0] * v[1],
            v[2],
        ]
    }
    fn to_lab(&self, v: [C; 3]) -> [C; 3] {
        [
            self.p[0] * v[0] - self.p[1] * v[1],
            self.p[1] * v[0] + self.p[0] * v[1],
            v[2],
        ]
    }

    fn directional_bases(
        &self,
        index: usize,
    ) -> Result<(DirectionalBasis, DirectionalBasis), DrivenError> {
        let r = &self.regions[index];
        if matches!(
            self.backend,
            PlanarBackend::Transfer2 | PlanarBackend::Scatter2
        ) {
            let e = r.epsilon[0][0];
            let m = r.mu[0][0];
            let radicand = e * m * self.k0 * self.k0 - self.q * self.q;
            let scale = (e * m).norm() * self.k0 * self.k0 + self.q * self.q;
            if radicand.norm() <= 64. * f64::EPSILON * scale {
                return Err(DrivenError::Threshold { region: index });
            }
            let a = radicand.sqrt() / self.k0;
            let z = C::new(0., 0.);
            let half = C::new(0.5, 0.);
            return Ok((
                DirectionalBasis::from_columns(&[
                    TangentialState::new(z, z, half, 0.5 * a / m),
                    TangentialState::new(0.5 * a / e, half, z, z),
                ]),
                DirectionalBasis::from_columns(&[
                    TangentialState::new(z, z, half, -0.5 * a / m),
                    TangentialState::new(-0.5 * a / e, half, z, z),
                ]),
            ));
        }
        let material = r.tensor();
        let stack = Stack::builder(material.clone(), material).finalise();
        macro_rules! basis {
            ($backend:expr) => {{
                let retained = RealAxisEvaluator::new($backend)
                    .retain(input(self.k0, self.q)?, &stack, Channel::Coupled)
                    .map_err(|e| DrivenError::Core(format!("{e:?}")))?;
                let solution = retained.solution();
                let jones = solution
                    .entries()
                    .project_jones_amplitudes(solution.context(), IncidentSide::Left);
                let zero = jones.reflection(0, 0).unwrap().constant(C::new(0., 0.));
                let mut up = DirectionalBasis::zeros();
                let mut down = up;
                for wave in 0..2 {
                    for (side, region, target) in [
                        (IncidentSide::Left, StackRegion::LeftExterior, &mut up),
                        (IncidentSide::Right, StackRegion::RightExterior, &mut down),
                    ] {
                        let f = retained
                            .workspace()
                            .fields(side, wave, region, &zero)
                            .ok_or(DrivenError::Unsupported(
                                "core retained directional fields unavailable",
                            ))?;
                        target.set_column(
                            wave,
                            &TangentialState::new(
                                f[0][0].value()[()],
                                f[1][1].value()[()],
                                f[0][1].value()[()],
                                -f[1][0].value()[()],
                            ),
                        );
                    }
                }
                (up, down)
            }};
        }
        let result = match self.backend {
            PlanarBackend::Transfer4 => basis!(Transfer4::new()),
            PlanarBackend::Scatter4 => basis!(Scatter4::new()),
            _ => unreachable!(),
        };
        solve_jump(
            &result.0,
            &result.1,
            &Reflection::zeros(),
            &Reflection::zeros(),
            &TangentialState::zeros(),
        )?;
        Ok(result)
    }

    fn segment(&self, a: f64, b: f64, ia: usize, ib: usize) -> Result<Port, DrivenError> {
        let mut cuts = vec![a];
        cuts.extend(self.interfaces.iter().copied().filter(|z| a < *z && *z < b));
        cuts.push(b);
        let pieces: Vec<_> = cuts
            .windows(2)
            .filter(|v| v[1] > v[0])
            .map(|v| {
                (
                    self.region(v[0] + (v[1] - v[0]) / 2., LimitSide::Above),
                    v[1] - v[0],
                )
            })
            .collect();
        let mut result = Port {
            rl: Reflection::zeros(),
            rr: Reflection::zeros(),
            tlr: Reflection::zeros(),
            trl: Reflection::zeros(),
            underflow: false,
        };
        if matches!(
            self.backend,
            PlanarBackend::Transfer2 | PlanarBackend::Scatter2
        ) {
            let mut builder = Stack::builder(self.regions[ia].scalar(), self.regions[ib].scalar());
            let mut attenuation = 0.;
            for &(i, d) in &pieces {
                builder.push_layer(self.regions[i].scalar(), Length::centimetres(100. * d));
                let r = &self.regions[i];
                attenuation += (r.epsilon[0][0] * r.mu[0][0] * self.k0 * self.k0 - self.q * self.q)
                    .sqrt()
                    .im
                    * d;
            }
            let stack = builder.finalise();
            for (wave, pol) in [
                Polarisation::TransverseElectric,
                Polarisation::TransverseMagnetic,
            ]
            .into_iter()
            .enumerate()
            {
                macro_rules! scalar {
                    ($backend:expr) => {{
                        let response = RealAxisEvaluator::new($backend)
                            .evaluate(input(self.k0, self.q)?, &stack, pol)
                            .map_err(|e| DrivenError::Core(format!("{e:?}")))?;
                        let left = response
                            .amplitudes(IncidentSide::Left)
                            .map_err(|e| DrivenError::Core(format!("{e:?}")))?;
                        let right = response
                            .amplitudes(IncidentSide::Right)
                            .map_err(|e| DrivenError::Core(format!("{e:?}")))?;
                        result.rl[(wave, wave)] = left.reflection()[()];
                        result.tlr[(wave, wave)] = left.transmission()[()];
                        result.rr[(wave, wave)] = right.reflection()[()];
                        result.trl[(wave, wave)] = right.transmission()[()];
                    }};
                }
                match self.backend {
                    PlanarBackend::Transfer2 => scalar!(Transfer2::new()),
                    _ => scalar!(Scatter2::new()),
                }
            }
            result.underflow = attenuation > 700.;
        } else {
            let mut builder = Stack::builder(self.regions[ia].tensor(), self.regions[ib].tensor());
            for &(i, d) in &pieces {
                builder.push_layer(self.regions[i].tensor(), Length::centimetres(100. * d));
            }
            let stack = builder.finalise();
            macro_rules! coupled {
                ($backend:expr) => {{
                    let response = RealAxisEvaluator::new($backend)
                        .evaluate(input(self.k0, self.q)?, &stack, Channel::Coupled)
                        .map_err(|e| DrivenError::Core(format!("{e:?}")))?;
                    let solution = response.solution();
                    for (side, r, t) in [
                        (IncidentSide::Left, &mut result.rl, &mut result.tlr),
                        (IncidentSide::Right, &mut result.rr, &mut result.trl),
                    ] {
                        let jones = solution
                            .entries()
                            .project_jones_amplitudes(solution.context(), side);
                        for row in 0..2 {
                            for col in 0..2 {
                                r[(row, col)] = jones.reflection(row, col).unwrap().value()[()];
                                t[(row, col)] = jones.transmission(row, col).unwrap().value()[()];
                            }
                        }
                    }
                }};
            }
            match self.backend {
                PlanarBackend::Transfer4 => coupled!(Transfer4::new()),
                _ => coupled!(Scatter4::new()),
            }
            result.underflow = result.tlr.norm() == 0. || result.trl.norm() == 0.;
        }
        if !result
            .rl
            .iter()
            .chain(result.rr.iter())
            .chain(result.tlr.iter())
            .chain(result.trl.iter())
            .all(|v| v.re.is_finite() && v.im.is_finite())
        {
            return Err(DrivenError::NonFiniteResult);
        }
        Ok(result)
    }

    pub fn electric_point(
        &self,
        z: Length<f64>,
        moment_a_m: [C; 3],
    ) -> Result<PointResponse<'_>, DrivenError> {
        let z = z.as_centimetres() * 0.01;
        if !z.is_finite() {
            return Err(DrivenError::InvalidInput("source coordinate"));
        }
        if self.interface(z) {
            return Err(DrivenError::InterfaceLimitRequired);
        }
        let index = self.region(z, LimitSide::Above);
        let jump = electric_jump(
            &self.regions[index].epsilon,
            self.k0,
            [self.q, 0.],
            self.to_frame(moment_a_m),
        )?;
        let lo = z.min(0.);
        let hi = z.max(self.height());
        let lower = self.segment(lo, z, 0, index)?;
        let upper = self.segment(z, hi, index, self.regions.len() - 1)?;
        let (up, down, margin) = solve_jump(
            &self.bases[index].0,
            &self.bases[index].1,
            &lower.rr,
            &upper.rl,
            &jump.tangential,
        )?;
        Ok(PointResponse {
            background: self,
            z,
            up,
            down,
            upper_coefficients: upper.tlr * up,
            lower_coefficients: lower.trl * down,
            reference_planes_m: [lo, hi],
            contact_electric_v_m2: jump.contact_electric_v_m2,
            matching_margin: margin,
            attenuation_underflow_possible: lower.underflow || upper.underflow,
        })
    }
}

/// Channel coefficients refer to core's directional bases, not unit-power waves.
/// Scalar and isotropic coupled bases use the projected reference gauge (half
/// primary field). Compare physical states, not unregistered coefficients.
#[derive(Debug)]
pub struct PointResponse<'a> {
    background: &'a CompiledBackground,
    z: f64,
    up: nalgebra::SVector<C, 2>,
    down: nalgebra::SVector<C, 2>,
    pub upper_coefficients: nalgebra::SVector<C, 2>,
    pub lower_coefficients: nalgebra::SVector<C, 2>,
    pub reference_planes_m: [f64; 2],
    pub contact_electric_v_m2: [C; 3],
    pub matching_margin: f64,
    pub attenuation_underflow_possible: bool,
}
impl PointResponse<'_> {
    pub fn field_at(&self, z: Length<f64>) -> Result<FieldSample, DrivenError> {
        let z = z.as_centimetres() * 0.01;
        if z == self.z {
            return Err(DrivenError::SourceLimitRequired);
        }
        if self.background.interface(z) {
            return Err(DrivenError::InterfaceLimitRequired);
        }
        self.sample(z, LimitSide::Above)
    }
    pub fn field_limit(&self, z: Length<f64>, side: LimitSide) -> Result<FieldSample, DrivenError> {
        self.sample(z.as_centimetres() * 0.01, side)
    }
    pub fn outgoing_bases(&self) -> (DirectionalBasis, DirectionalBasis) {
        let b = self.background;
        (b.bases[0].1, b.bases.last().unwrap().0)
    }
    fn sample(&self, z: f64, side: LimitSide) -> Result<FieldSample, DrivenError> {
        if !z.is_finite() {
            return Err(DrivenError::InvalidInput("observation coordinate"));
        }
        let b = self.background;
        let i = b.region(z, side);
        let source = b.region(self.z, LimitSide::Above);
        let mut underflow = self.attenuation_underflow_possible;
        let (up, down) = if z > self.z || (z == self.z && matches!(side, LimitSide::Above)) {
            let m = b.segment(self.z, z, source, i)?;
            let r = b.segment(z, z.max(b.height()), i, b.regions.len() - 1)?;
            let up = solve_feedback(m.rr * r.rl, m.tlr * self.up)?;
            underflow |= m.underflow || r.underflow;
            (up, r.rl * up)
        } else {
            let m = b.segment(z, self.z, i, source)?;
            let l = b.segment(z.min(0.), z, 0, i)?;
            let down = solve_feedback(m.rl * l.rr, m.trl * self.down)?;
            underflow |= m.underflow || l.underflow;
            (l.rr * down, down)
        };
        let state = b.bases[i].0 * up + b.bases[i].1 * down;
        let r = &b.regions[i];
        let mut f = reconstruct(&r.epsilon, &r.mu, b.k0, [b.q, 0.], &state)?;
        f.electric_fourier_v_m = b.to_lab(f.electric_fourier_v_m);
        f.magnetic_fourier_a_m = b.to_lab(f.magnetic_fourier_a_m);
        f.attenuation_underflow_possible = underflow;
        Ok(f)
    }
}
fn solve_feedback(
    product: Reflection,
    rhs: nalgebra::SVector<C, 2>,
) -> Result<nalgebra::SVector<C, 2>, DrivenError> {
    let matrix = Reflection::identity() - product;
    let singular = matrix.svd(false, false).singular_values;
    // Measure cancellation against the terms that formed I-product, not only
    // the condition number of a possibly tiny scalar multiple of I.
    let margin = singular.min() / (Reflection::identity().norm() + product.norm());
    if !margin.is_finite() || margin <= 64. * f64::EPSILON {
        return Err(DrivenError::UnresolvedSystem { margin });
    }
    matrix
        .lu()
        .solve(&rhs)
        .ok_or(DrivenError::UnresolvedSystem { margin })
}
