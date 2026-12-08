// Shared inputs only; the direct and factorised algorithms remain independent.
fn sources() -> SourceBasis {
    SourceBasis::new(
        vec![
            (
                [C::new(0.2, 0.3), C::new(1., -0.2), C::new(0., 0.4)],
                C::new(0.3, 0.2),
            ),
            (
                [C::new(1., -0.5), C::new(0., 0.3), C::new(0.7, 0.1)],
                C::new(-0.4, 0.1),
            ),
        ]
        .into_iter()
        .map(|(v, w)| {
            SourceProfile::new(
                [Length::centimetres(0.07), Length::centimetres(0.53)],
                vec![],
                move |z, _| Ok(v.map(|x| x * (1. + w * z.as_centimetres() / 0.6))),
            )
            .unwrap()
        })
        .collect(),
    )
    .unwrap()
}
fn observations() -> ObservationBasis {
    ObservationBasis::new(
        vec![
            (
                [C::new(1., 0.2), C::new(0.2, -0.1), C::new(0., 0.6)],
                C::new(0.2, -0.4),
            ),
            (
                [C::new(0., 0.4), C::new(1., 0.3), C::from(0.2)],
                C::new(-0.7, 0.2),
            ),
            (
                [C::from(0.3), C::new(0.4, 0.1), C::new(1., -0.2)],
                C::new(0.1, 0.3),
            ),
        ]
        .into_iter()
        .map(|(v, w)| {
            ObservationProfile::new(
                [Length::centimetres(0.07), Length::centimetres(0.53)],
                vec![],
                move |z, _| Ok(v.map(|x| x * (1. + w * z.as_centimetres() / 0.6))),
            )
            .unwrap()
        })
        .collect(),
    )
    .unwrap()
}
