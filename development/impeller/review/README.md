# Historical parametrization review

The reports, measurements and audit scripts here describe the original impeller implementation at commit `9550c992bec74047adb6ac19bbfb4fb70e1e07d0`, before the API speedup work. Their recorded data is retained as historical evidence.

Some scripts use the removed `preserve_le` mode or collision-check arguments and target that historical API. For current verification and timings, use the [API benchmark and frozen-reference workflow](../benchmark/README.md), which explicitly loads the archived implementations alongside the current code.
