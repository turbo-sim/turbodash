# Impeller parametrization review

Reviewed 11 November 2026. Scope: geometry construction and its output, without aerodynamic-performance assessment. Production geometry and app code were not changed. The local Casey, Casey/Robinson and Romei references were consulted; paper context and source locations are in the detailed audits.

The default has no detected macroscopic slope kinks in the audited sections and joins. It is **not globally curvature continuous**, and the permitted design space includes inputs that produce substantial corners and creases.

## Strengths

- **Rake works on the actual rounded TE seam**, including spans between output stations and positive/negative targets. Independent Cartesian errors were below 5e-9 degrees for the straight-edge cases, and below 3.9e-7 degrees for the swept/bowed case.
- **The default inlet distribution is consistent with its source assumptions.** Interpolating tangent of angle against actual LE radius recovers -47.28 degrees at the RMS radius. Linear angle-versus-span interpolation would miss it by 1.87835 degrees. This is a geometric/kinematic check under constant meridional speed and no preswirl; it does not establish incidence quality for other flow distributions.
- **The default analytic wall and thickness laws are well chosen for continuity.** Polynomial walls have controlled slopes and zero endpoint curvature; body exponent 2 and rounded-shoulder exponent 3 avoid their respective analytic joins. Paired 3D thickness residual is only 0.483 micrometres (0.00843%).

## Weaknesses

- **Numerical curvature steps already exist in the default.** At one near-TE table knot, camber curvature changes by 0.03660 /m, about 3% locally. The same integrated-angle knot produces side-surface normal-curvature steps of 0.02627 /m and 0.03735 /m. Tiny LE/TE seam-normal mismatches are around 1e-5 degrees. PCHIP tables and inconsistent position/derivative evaluation prevent an exact C2 claim.
- **Extra span controls can create real creases.** A supported 2 mm midspan thickness bump produces a converged 2.8653 degree surface-normal jump because scalar span interpolation is piecewise linear.
- **Allowed scalar controls can create poor continuity.** Body exponent 1 produces a 1.5201 degree peak corner; exponents between 1 and 2 produce unbounded peak curvature. Rounding exponent 2 gives a shoulder curvature step. All three demonstrated configurations pass the ordinary build and intersection checks without warnings.
- **Assembly joins and output accuracy need separate treatment.** Wall edits can remove endpoint curvature matching. The disk nose joins tangentially but has a curvature step; root/tip closures have no fillets. The output is triangulated without an error tolerance: tested cell-midpoint facet sag reached 59.5 micrometres. Existing checks are sampled/local, without a continuous global 3D validity guarantee.
- **Rake and inlet controls have necessary qualifications.** Default TE stacking changes LE lean; preserving LE stacking instead changes interior turning. Positive rake uses the hub-to-shroud convention, opposite Casey's positive-axial convention at this outlet. Independent inlet edits and additional span controls do not automatically preserve a specified flow-angle law.

## Measured timing

| Operation | Measured time |
| --- | ---: |
| Default warm `build_impeller(config)`, full checks | 0.385-0.407 s, two independent batch medians, 20 builds each |
| Free-rake build | 0.382 s median, 20 builds |
| Preserve-LE build | 1.307 s median, 20 builds |
| New Python process through YAML load and design build | 3.312 s median, 3 processes; cached filesystem |
| App packet generation, Python only | 0.709 s median, 20 evaluations |
| Committed edit through all plots, 3D and wall-editor completion | 4.642-7.310 s, range of case medians; 7 repeats per case |
| Fresh browser with 3D visible, inlet edit | 7.308 s median, 3 repeats |

The design API starts with an in-memory configuration and excludes disk/export/report generation. The web measurement uses isolated headless Edge with software WebGL, loopback HTTP and actual Plotly/Three.js completion events; it never controls the user's browser. It excludes typing time and includes two presentation-proxy animation frames. Results apply to this machine and sampling; the sequential cases cannot rank input types by intrinsic cost.

The default build spends about 91% of the separate coarse attribution pass in section construction; intersection checks are its largest individual profiled cost. Preserve-LE additionally screens 257 spans. In the browser, the main observed delay is **before request dispatch**: approximately 3.6-5.7 seconds. The visible-3D confirmation isolates a 0.9 ms edit function followed by approximately 5.5 seconds of Dash/browser propagation, corroborated by long tasks. Server evaluation requests take approximately 0.85-1.32 seconds and return about 5.80 MB of JSON. A JavaScript CPU trace is needed to identify the precise pre-request cause.

## Next priorities

1. Smooth span interpolation; enforce a curvature-safe parameter domain and edited-wall endpoint curvature constraints.
2. Use consistent differentiable positions/derivatives; add curvature/normal-jump checks and adaptive surface sampling.
3. Profile the browser main thread after edits; then optimize section intersection tests, duplicated disk work and large preview packets while retaining validation.

The [HTML report](impeller_review_timing.html) contains function breakdowns, interactive profile filtering, distributions, methodology and all reproduction commands. Detailed evidence: [surface review](surface_findings.md), [rake/inlet review](rake_inlet_findings.md), and [app timing review](app_timing_findings.md).

Validation: 234 focused existing tests passed. The initial run passed 230; four export tests hit Windows temporary-directory permission errors and passed on a permitted rerun. Independent geometry audits and 31 measured browser edits completed successfully. Offline report checks cover profile filtering/sorting, anchors, desktop/mobile overflow, and absence of external requests.
