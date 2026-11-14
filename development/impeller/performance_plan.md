# Impeller parametrization and GUI speedup plan

Based on Turbodash and the sibling nurbspy checkout, inspected 11 November 2026. The original plan is retained below with implementation status recorded separately.

The [14 November API and GUI audit](performance_20261114/README.md) records the current parametrization timings with and without splitters, the detected regressions and the exact preparation fixes. Its retained measurements describe the current app; the earlier plan below remains historical context.

**Implementation status:** the conservative API speedup pass is implemented and verified in the existing package; see the [benchmark and frozen references](benchmark/README.md). Shared preparation/caching and redundant-evaluation reductions are complete. Sampling, quadrature, JAX and Coons remain unchanged; the GUI performance steps below remain planned. Blade self-intersection and adjacent-blade checks, their API flags and diagnostic fields have been removed completely from the impeller evaluator. Unrelated disk-profile and export validation remain active.

## Agreed simplifications

- **Remove `preserve_le`**, its 257-span feasibility preparation and associated UI/configuration/tests. Retain arbitrary signed `rake.angle_deg`, including zero, through `trailing_edge` section rotations. Prescribed angle laws remain; leading-edge lean becomes an outcome.
- **Remove section/adjacent-blade collision checks completely from the impeller evaluator.** These detected a contour crossing itself or its one-pitch rotated copy. Remove their flags and diagnostic fields too. Retain cheap finite-value, positive-radius and noncollapsed-map guards, together with unrelated disk-profile and export validation.

## Geometry representation: what to retain

Current walls are custom `WallCurve`/`SplineWallCurve` objects using SciPy/PCHIP; only the editor converts them to `nurbspy.numpy`. Their exact degree-six B-spline control nets can feed `nurbspy.jax`.

The meridional map is ruled: $C(s,v)=(1-v)H(s)+vS(s)$, using independently normalized wall arc lengths. **The Cartesian blades generally are not ruled**: mapping, turning, stacking and thickness are nonlinear in span. Two input section laws define the default family; two sampled XYZ sections cannot reproduce it exactly.

Coons with these arc-length boundaries and straight end connectors reduces to the same map. Directly passing native-parameter walls to `NurbsSurfaceCoons`/`NurbsSurfaceRuled` changes correspondence and blade geometry. **Retain the composed map initially.** Those generators and `get_isocurve_v(v0)` exist in nurbspy/JAX, but batched evaluation avoids temporary isocurve objects.

## Parametrization plan, in priority order

1. **Remove the agreed costs and reprofile** blade construction, channel preparation, integration and meshes separately. Collision checks consumed approximately 46% of the profiled default build; integration alone was not dominant.

2. **Share/cache preparation.** Evaluate hub/shroud positions and derivatives once on common grids; combine across spans. Prepare control arrays and LE control radii once. Reuse immutable maps across blade-only edits; invalidate for changed walls, footprint or integration settings. Avoid unused derivatives.

3. **Compile stable JAX array kernels.** Reuse `prepare_curve(...).get_value/get_derivative(P,W)` and, for actual spline surfaces, `prepare_surface(..., grid=True)`. Fix degrees, topology and array sizes; keep design values/control points dynamic. Fixed node locations additionally permit basis reuse; changed knots/nodes require new tables. Use float64; measure compilation separately from warm execution. Local nurbspy/JAX selects CPU.

4. **Benchmark cheaper integration.** Current wall maps use 4097-point cumulative Simpson integration; section physical/conformal and angle-wrap tables default to 2001 points. PCHIP supplies forward/inverse section maps and angle-wrap evaluation. Compare smaller Simpson tables with fixed-panel Gauss quadrature; batch spans and share evaluations for $dm$ and $dm/r$.
   - Reuse `prepare_arclength(...).value(P,W)` for prepared Gauss wall lengths; `get_arclength_quad_fixed()` offers fixed Clenshaw-Curtis quadrature.
   - Add a JAX adapter for weighted/cumulative integrals, including $\int dm/r$, angle wrapping and consistent interpolation/inversion. Nurbspy lacks a public general cumulative weighted-integral or PCHIP/Hermite API.
   - Use adaptive quadrature as a reference. `reparametrize_by_arclength()` builds adaptive quadrature/ODE maps: benchmark rebuild plus queries. Do not substitute `reparametrize_by_coordinate()`: it introduces Newton queries.

5. **Bound sampling independently of quadrature.** Replace cross-span edge-grid unions: a small LE-rounding change expanded 210 chord points to 594. Use fixed-count, edge-clustered preview grids. Refine outside JIT using chordal/normal error at hub, shroud and intermediate spans; one section is insufficient. Freeze topology during editing/optimization stages or select among precompiled resolutions. Adaptivity and JIT are compatible when separated this way. Keep export accuracy independent of preview resolution.

## GUI plan, in priority order

1. **Fix callback fanout first.** Remove six broad `ALL` output declarations covering 360 control properties. Retain the synchronous draft/revision transaction; target the edited number/slider pair. Bulk-sync only on load/reset; update disabled controls on mode changes. Returning `no_update` alone leaves the broad graph. Approximately 89% of sampled pre-request CPU time was Dash dependency processing.
2. **Refresh walls only for wall changes**, using a wall-specific identity key. Unrelated edits must preserve unapplied drags. Explicit Reset/Clear still refreshes.
3. **Build/reuse one bounded preview disk.** Separate display from blade-root/export sampling: the current disk expands to 497 hub samples and 87,200 triangles. Reuse connectivity checks while topology is unchanged; retain coordinate-dependent guards.
4. **Reduce duplicate mesh state.** Keep small config/revision/fingerprint stores and one viewer packet; reuse connectivity/reference meshes. Consider typed-array/direct transport after the callback fix. Preserve float64 kernel/export data and camera/state behavior.

## Completion checks

Verify signed/zero rake, inlet angles, thickness, inverses, slopes and curvature. Measure cold/warm API and edit-to-all-views time. Require one evaluation per edit, latest-revision acceptance, precise paired controls and no unrelated wall remounts.

Source context: [current channel](../../turbodash/geometry/impeller/meridional/channel.py), [maps/integration](../../turbodash/geometry/impeller/mapping.py), [browser CPU diagnosis](review/cpu_profile_findings.md), [sampling measurements](review/sampling_timing.json), [nurbspy prepared evaluators](../../../nurbspy/src/nurbspy/jax/prepared.py), [nurbspy arc-length implementation](../../../nurbspy/src/nurbspy/jax/arclength.py), and [nurbspy arc-length theory/API](../../../nurbspy/docs/source/theory/curve_arclength.md).
