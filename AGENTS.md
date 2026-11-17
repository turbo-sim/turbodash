# Repository instructions

## Geometry exploration

The user explicitly prefers unrestricted geometry exploration over feasibility screening.

- Do not add or reintroduce geometric feasibility checks or rejection gates for editable geometry, including the meridional channel, hub, shroud, nose, and blade shaping.
- Bulging, folded, self-intersecting, overlapping, or physically poor shapes must remain visible and editable without rejection, including during dragging and after release.
- Do not restrict control-point travel or parameter ranges merely to enforce feasible, non-intersecting, positive-width, or positive-Jacobian geometry. Do not introduce warnings or approval steps for those conditions.
- Retain only basic numerical and mathematical-domain handling needed to evaluate the selected parametrization and prevent crashes. Do not turn that handling into geometric feasibility screening.
- During dragging, preview the edited plot and synchronize its input values. Rebuild the remaining geometry after editing finishes.
- Add geometric feasibility screening only if the user explicitly requests it.

## Markdown math

Use $content$ for inline LaTeX and $$content$$ for display math. Do not use backslash-parenthesis or backslash-bracket math delimiters.

## Impeller documentation

Keep the authoritative standalone geometry notes in `development/impeller/docs/`: hub/shroud/nose parametrization, angle distributions, thickness parametrizations, 3D blade construction, and disk backface parametrization. Link them from the documentation index and app. Derivations must describe the current Python implementation; historical development material remains separate. Generate engineering SVG figures from the actual geometry code, with reproducible scripts and numerical inputs in the impeller development directory.

## Geometry workbench controls

- Use descriptive user-facing parameter names. Spell out leading edge and trailing edge; do not use mathematical symbols as the primary variable labels.
- Keep main blade count and optional splitter controls together in their own geometry menu, alongside the other group selectors; put no geometry parameters above these selectors. One splitter sits halfway between each main-blade pair. Its length fraction refers to the local physical meridional length, preserving downstream main camber and forming a new leading edge with the inherited thickness law. Meshing follows these authoritative splitter settings, without duplicate switches in the mesher tab.
- Preserve the trailing-edge blade total when the user toggles splitters: enable with main count $\lceil N/2\rceil$, disable with twice the current main count. Enabling splitters rounds odd exit totals up by one. Loading or restoring a saved configuration must retain its stored main count and splitter setting without applying this toggle conversion.
- The user has resumed splitter mesher integration. Follow `development/impeller/splitter_meshing_handoff.md`, using normalized physical meridional correspondence and the maintained deformation-method library. Expose the methods with global thin-plate RBF as the recommended default after the rounded-edge integration check, and explain their tradeoffs in hover tooltips. Use `blade` and `splitter` as the public physical wall names. Shared 2D-reference caching and the initial rounded-edge refinement/export study are implemented in `development/meshing_controls/industrial_validation/`; broader geometry qualification, target-solver studies and further performance work remain subsequent phases.
- Keep disk-backface shaping compact: rim thickness, total central backface depth and transition radius define a derived smooth profile. Use separate scalar plot handles, preview the grey meridional body in Python during dragging, and rebuild 3D only on release. The backface is a geometry model inspired by Casey and Robinson's hub-disc discussion, not a stress-optimized solution.
- Offer exactly two angle families: Turning location and concentration (default), and five-point Bezier. Its interior points use left-drag for angle and right-drag for horizontal location, with both arrow directions visible; the endpoint horizontal coordinates remain fixed at zero and one.
- Offer exactly two thickness families: Modified NACA (default) and Modified Denton. NACA has a shared cut-off or rounded trailing-edge finish; the app startup/reset example defaults to rounded. Preserve the finish in loaded designs, including the legacy cut-off interpretation of an omitted NACA edge shape. Keep four basic NACA numerical inputs and put its original trailing-edge wedge angle in advanced controls. Use the original TurboDash circular trailing cap in the conformal plane; zero wedge gives a semicircle. Rounded trailing thickness refers to the body/cap connection, where its handle belongs. Group Denton's body exponent with its other parameters rather than an isolated shaping accordion.
- Convert old Simple impeller inputs directly to NACA without a notice. Do not retain a third thickness law for backward compatibility.
- Use one shared angle family and one shared thickness family for every span control, while keeping all hub/shroud numerical values independent. Do not offer an advanced option for different hub/shroud families. When loading older mixed-family designs into the app, use the hub's family throughout. Hub/shroud selectors still choose the numerical controls being edited.
- Thickness inputs support physical millimetres or dimensionless ratios to the section's meridional blade length.
- Left-dragging a thickness peak changes maximum thickness. Right-dragging, or Alt-left-dragging, changes maximum location.
- Keep relevant Denton thickness handles visible. An overall body-exponent handle is not required.
- Use Three.js for the geometry editing views, with Python authoritative for shape evaluation and handle-to-parameter calculations.
- Use the shared `turbodash.meshing.controls.resolve_controls` policy for the impeller reference mesh. Its primary inputs are target core size, first inflation height and maximum growth; derive blade spacing and inflation extent together, with separate spanwise controls.
- Use the shared Three.js engineering renderer for both impeller 2D mesh views. Render saved cell perimeter edges in batches and use pure kernel geometry data; do not restore Plotly figures or per-cell browser objects. Viewing controls must not regenerate the mesh, and progress polls must not resend unchanged topology.
- Completed impeller jobs must include `impeller.cgns` in their download ZIP, using the shared audited CGNS 3.4/ADF exporter, physical metre coordinates, separate `blade`/`splitter` wall names and reciprocal rotational periodic metadata. Keep native diagnostic artifacts and the export audit. The 2D reference chart is not a physical CFD domain. Do not claim target-solver import or convergence from internal format checks alone.
- Endwall inflation uses physical first-layer heights at hub and shroud, linked by default, maximum growth ratios and a minimum total cell-layer count. Resolve local span coordinates in Python, retain conforming topology and report achieved physical spacing. Do not label a global span-fraction stretch as a prescribed physical wall-normal height. Show the saved physical grid when mapping completes; stale outline packets must not replace it.

## Plot appearance and gestures

- Follow `turbodash.visualization.matplotlib_style.set_plot_options`: black, readable sans-serif axis labels and ticks (Segoe UI, Arial, sans-serif); a complete axes box; inward ticks; white control markers with colored outlines.
- Show directional arrows for editable handles and distinguish primary left-drag from alternate right-drag. Split two-dimensional controls into one degree of freedom per mouse button; Alt-left-drag remains the alternate accessible gesture.
- Do not add small grey informational captions or instructions around the geometry views. Use native hover titles and accessible names for gesture guidance.
- Keep plot actions and view selectors in one compact control bar. Displayed blade count is a slider from one to the row's total blade count.
- Show the actual disk and hub metal as grey fill in the meridional plot.
- Omit hub/shroud legends from the upper meridional and blade-section plots. The blade view uses a continuous spanwise-location slider from zero (hub) to one (shroud), independent of the section selected in the sidebar. Show only that section, including when repeating blades or changing Cartesian projections.

Keep visible control markers and arrow glyphs compact. Do not draw mouse-button icons on the plots; explain gestures through native hover titles and accessible names.
