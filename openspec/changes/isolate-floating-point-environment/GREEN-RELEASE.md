# Dependent Green boundary candidate

The Python boundary reuses the protected lamina-py0.5 helper. The direct Rust Green/radiation path remains independent of mode discovery. No new numerical formulation is included. Preserve defaultRust1.87 and optional modalRust1.94 requirements.

Source qualification:107 Python tests pass with the combined candidate mode wheel and the unchanged published alpha8 native Green binary; four FTZ/DAZ combinations include callback, direct native constructor, radiation array and error-restoration checks. This is not a packaged/public dependency gate.

Before merge/publication, complete the coordinated dependency sequence: accept and publish core0.2.7 and mode/Python0.5.0, prepare Green alpha9/a9 metadata, update core/optional-mode registry pins and lockfiles from real downloaded archives, then qualify Rust/archive/compiler and clean Python3.10/3.13 wheels using only published dependencies. Existing registry-only gates are retained; tests may be blocked on the new published Python dependency until that sequence reaches them. No premature alpha8 tag or replacement upload is allowed.
