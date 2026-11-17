# ScaMesh integration for the 2D reference mesh

TurboDash owns CAD, periodic boundaries, inflation construction, Gmsh node
identities and exports. The [thin native adapter](../../../turbodash/meshing/kernel/meshing/assisted.py)
calls the separately developed ScaMesh numerical policy and optimizer.

The current local backend is `scamesh_roberto.hybrid`, supplied by the isolated
ScaMesh development package. For adjacent source checkouts, install it with:

```powershell
python -m pip install -e ../scalable_meshing/development_roberto
```

ScaMesh production `src/` is not modified by TurboDash. The selected policy is
`controlled_potential`; `meshing_policy: native` is the explicit native opt-out.
The adapter preserves boundary/collar coordinates and mesh connectivity during
core improvement, and records effective generation settings and optimizer cost.
No operating-point flow solution is implied by its potential guide.

Research on 2D generation, alignment and quality optimization belongs in
ScaMesh. The superseded TurboDash optimizer-comparison artifacts were removed.
The [spanwise benchmark](../../meshing_controls/spanwise_benchmark/README.md)
uses frozen good 2D inputs and studies only their meridional-based deformation.
