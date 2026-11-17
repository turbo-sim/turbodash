"""Small numerical contracts for the retained benchmark, not old trial tests."""
import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from methods import Extension,LABELS
from run_benchmark import pack_blocks
from metrics import volume_neighbor_measurements
from turbodash.meshing.meridional import landmark_transport


def grid():
    x,y=np.meshgrid(np.arange(5.),np.arange(5.));q=np.column_stack((x.ravel(),y.ravel()))
    quads=np.array([[5*j+i,5*j+i+1,5*(j+1)+i+1,5*(j+1)+i] for j in range(4) for i in range(4)])
    left=np.array([[5*j,5*(j+1)] for j in range(4)])
    right=left+4
    return dict(xy=q,cells={3:quads},master=np.arange(0,25,5),slave=np.arange(4,25,5),
        boundaries=dict(periodic_left=left,periodic_right=right,inlet=np.array([[i,i+1] for i in range(4)]),
                        outlet=np.array([[20+i,21+i] for i in range(4)])))


@pytest.mark.parametrize("method",list(LABELS))
def test_all_extensions_reproduce_translation_and_exact_boundary(method):
    section=grid();op=Extension(method,section,np.arange(5),4.)
    background=np.repeat(section["xy"][None],3,axis=0)
    target=background+np.array([.7,-.4])
    output=op.solve(background,target)
    np.testing.assert_allclose(output,target,atol=1e-9,rtol=0)
    np.testing.assert_array_equal(output[:,op.fixed],target[:,op.fixed])


@pytest.mark.parametrize("method",["rbf_tps","rbf_wendland"])
def test_rbf_affine_polynomial_tail(method):
    section=grid();op=Extension(method,section,np.arange(5),4.)
    q=section["xy"];background=q[None]
    target=(q+q@np.array([[.1,.2],[-.05,.08]])+[.3,.1])[None]
    np.testing.assert_allclose(op.solve(background,target),target,atol=1e-9,rtol=0)


def test_mixed_native_volume_blocks_pack_in_reference_order():
    section={"cells":{2:np.zeros((1,3),int),3:np.zeros((2,4),int)}}
    packed=pack_blocks(np.array([10,11,20,21,30,40]),section,2)
    np.testing.assert_array_equal(packed,[[30,10,11],[40,20,21]])


def test_real_neighbor_ratios_include_span_and_periodic_faces():
    section=grid();v=np.ones((2,16));v[1]=1.4;v[:,0]*=2
    measured=volume_neighbor_measurements(section,v)
    assert measured["all_shared_and_periodic_faces"]["max"]==2
    np.testing.assert_allclose(measured["span_direction_faces"]["max"],1.4)
    assert measured["periodic_faces"]["max"]==2


def test_meridional_splitter_fraction_and_cap_landmarks():
    moved,_=landmark_transport(np.array([-2.,0.,3.,10.,15.]),[-2.,0.,10.,15.],[-3.,0.,20.,26.])
    np.testing.assert_allclose(moved,[-3.,0.,6.,20.,26.])


def test_native_meridional_baseline_matches_the_measured_benchmark():
    from cases import load_case,HERE
    from turbodash.meshing.meridional import ElasticMeridionalDeformation
    saved_mesh = HERE/"results/impeller_splitter/elastic/mesh.npz"
    if not saved_mesh.is_file():
        pytest.skip("Generate the spanwise benchmark results for the recorded-mesh comparison")
    design,section,numerics,_=load_case("impeller_splitter")
    mapper=ElasticMeridionalDeformation(design,section,numerics)
    with np.load(saved_mesh,allow_pickle=False) as saved:
        hub=saved["xy_sections"][0].copy()
    np.testing.assert_allclose(mapper.deform(0.),hub,atol=1e-9,rtol=0)
    np.testing.assert_array_equal(mapper.deform(.5),section["xy"])
