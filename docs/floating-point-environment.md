# Floating-point environment

Python Green, radiation and continuous-profile operations use the native IEEE boundary supplied by the compatible `lamina-py` package. Operations save the calling thread's controls, evaluate with gradual underflow and round-to-nearest, and restore the saved controls on success or error. Supplied vertical-profile evaluators have a separate callback scope before array conversion. Callback authors remain responsible for computations performed inside their own evaluator.

No process-global floating-point or worker-pool policy is installed. Calls from external Python workers are scoped on each executing thread. Unrelated persistent third-party numerical workers are outside this contract.

Ordinary Rust Green callers must use Rust's default IEEE environment. A foreign interface must establish that environment before entering ordinary Rust and restore its caller's controls after returning. Default Green and optional modal compiler requirements are unchanged.

The boundary does not remove overflow, pole, branch, quadrature or conditioning limitations of the continuous operators, and does not promise bitwise identity across different builds or processors.
