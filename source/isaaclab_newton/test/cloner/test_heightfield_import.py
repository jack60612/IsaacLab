# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Heightfield conversion retains authored scene behavior across native clones."""

import newton
import numpy as np
import pytest
import warp as wp
from isaaclab_newton.cloner.newton_clone_utils import build_source_builders
from isaaclab_newton.physics.newton_builder import inject_terrain_heightfields
from newton.solvers import SolverMuJoCo
from newton.usd import SchemaResolverMjc, SchemaResolverNewton, SchemaResolverPhysx
from PIL import Image

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt


def test_tagged_terrain_keeps_usd_materials_masks_filters_and_worlds(tmp_path):
    texture_path = tmp_path / "soil.png"
    Image.fromarray(np.full((2, 2, 3), (80, 120, 40), dtype=np.uint8)).save(texture_path)
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = "/World/envs/env_0"
    UsdGeom.Xform.Define(stage, root)
    mesh = UsdGeom.Mesh.Define(stage, root + "/ground")
    mesh.CreatePointsAttr([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3, 3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3])
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(
        Vt.Vec2fArray([(0, 0), (1, 0), (1, 1), (0, 1)])
    )
    prim = mesh.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")
    prim.CreateAttribute("newton:heightfield:resolution", Sdf.ValueTypeNames.Float).Set(1.0)
    for name, value in (("mjc:contype", 8), ("mjc:conaffinity", 7)):
        prim.CreateAttribute(name, Sdf.ValueTypeNames.Int, custom=True).Set(value)
    looks = UsdShade.Material.Define(stage, "/Looks/Soil")
    surface = UsdShade.Shader.Define(stage, "/Looks/Soil/Surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    image = UsdShade.Shader.Define(stage, "/Looks/Soil/Texture")
    image.CreateIdAttr("UsdUVTexture")
    image.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(texture_path))
    reader = UsdShade.Shader.Define(stage, "/Looks/Soil/Reader")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    image.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(image.ConnectableAPI(), "rgb")
    looks.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    physical = UsdShade.Material.Define(stage, "/Looks/Physics")
    UsdPhysics.MaterialAPI.Apply(physical.GetPrim()).CreateDynamicFrictionAttr(0.71)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(looks)
    UsdShade.MaterialBindingAPI(prim).Bind(physical, materialPurpose="physics")
    for name, x in (("root", -0.25), ("fruit", 0.25)):
        body = UsdGeom.Xform.Define(stage, root + "/" + name)
        body.AddTranslateOp().Set(Gf.Vec3d(x, 0, 0.1))
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        sphere = UsdGeom.Sphere.Define(stage, root + "/" + name + "/shape")
        sphere.CreateRadiusAttr(0.1)
        UsdPhysics.CollisionAPI.Apply(sphere.GetPrim())
        for attr, value in (("mjc:contype", 1), ("mjc:conaffinity", 8)):
            sphere.GetPrim().CreateAttribute(attr, Sdf.ValueTypeNames.Int, custom=True).Set(value)
    UsdPhysics.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel().AddTarget(Sdf.Path(root + "/root/shape"))

    def factory():
        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        return builder

    resolver = [SchemaResolverNewton(), SchemaResolverPhysx(), SchemaResolverMjc()]
    builder = build_source_builders(stage, [root], factory, resolver)[root]
    ground = builder.shape_label.index(root + "/ground")
    filtered = builder.shape_label.index(root + "/root/shape")
    fruit = builder.shape_label.index(root + "/fruit/shape")
    original_mu = builder.shape_material_mu[ground]
    original_filters = set(builder.shape_collision_filter_pairs)
    masks = tuple(builder.custom_attributes[name].values[ground] for name in ("mujoco:contype", "mujoco:conaffinity"))
    assert masks == (8, 7)
    assert tuple(sorted((ground, filtered))) in original_filters
    assert abs(original_mu - 0.71) < 1e-5
    assert inject_terrain_heightfields(stage, builder, root_paths=(root,)) == [root + "/ground"]
    assert builder.shape_type[ground] == newton.GeoType.HFIELD
    assert builder.shape_flags[ground] & newton.ShapeFlags.COLLIDE_SHAPES
    assert builder.shape_flags[ground] & newton.ShapeFlags.VISIBLE
    assert builder.shape_material_mu[ground] == original_mu
    assert set(builder.shape_collision_filter_pairs) == original_filters
    field = builder.shape_source[ground]
    assert field.visual_texture
    np.testing.assert_allclose(field.visual_uvs[4], (0.5, 0.5), atol=1e-5)
    clones = factory()
    clones.add_world(builder)
    clones.add_world(builder)
    model = clones.finalize("cpu")
    np.testing.assert_array_equal(model.shape_world.numpy(), [0, 0, 0, 1, 1, 1])
    pairs = set(map(tuple, model.shape_contact_pairs.numpy()))
    for world in range(2):
        offset = world * builder.shape_count
        assert tuple(sorted((ground + offset, filtered + offset))) not in pairs
        assert tuple(sorted((ground + offset, fruit + offset))) in pairs


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
def test_cloned_usd_heightfields_stop_dropped_apples():
    """Actual MuJoCo-Warp contacts and rays agree on each world's nonplanar terrain."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = "/World/envs/env_0"
    UsdGeom.Xform.Define(stage, root)
    mesh = UsdGeom.Mesh.Define(stage, root + "/ground")
    mesh.CreatePointsAttr([(-1, -1, 0), (1, -1, 0), (1, 1, 0.2), (-1, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3, 3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3])
    prim = mesh.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")
    prim.CreateAttribute("newton:heightfield:resolution", Sdf.ValueTypeNames.Float).Set(0.5)
    for name, value in (("mjc:contype", 8), ("mjc:conaffinity", 4)):
        prim.CreateAttribute(name, Sdf.ValueTypeNames.Int, custom=True).Set(value)
    body = UsdGeom.Xform.Define(stage, root + "/apple")
    body.AddTranslateOp().Set(Gf.Vec3d(-0.75, -0.75, 0.5))
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    sphere = UsdGeom.Sphere.Define(stage, root + "/apple/shape")
    sphere.CreateRadiusAttr(0.1)
    UsdPhysics.CollisionAPI.Apply(sphere.GetPrim())
    for name, value in (("mjc:contype", 4), ("mjc:conaffinity", 8)):
        sphere.GetPrim().CreateAttribute(name, Sdf.ValueTypeNames.Int, custom=True).Set(value)

    source = newton.ModelBuilder()
    SolverMuJoCo.register_custom_attributes(source)
    source.add_usd(stage, root_path=root)
    inject_terrain_heightfields(stage, source, root_paths=(root,), device="cuda:0")
    worlds = newton.ModelBuilder()
    SolverMuJoCo.register_custom_attributes(worlds)
    worlds.add_world(source)
    worlds.add_world(source)
    model = worlds.finalize("cuda:0")
    solver = SolverMuJoCo(model, use_mujoco_contacts=True)
    before, after, control = model.state(), model.state(), model.control()
    for _ in range(500):
        solver.step(before, after, control, None, 0.002)
        before, after = after, before
    positions = before.body_q.numpy()[:, :3]
    # Along each facet, increasing the larger coordinate keeps height unchanged.
    # Cast there so the sphere can slide naturally without obscuring the terrain.
    ray_origins = np.column_stack((positions[:, :2].copy(), np.ones(2, dtype=np.float32)))
    for index, (x, y, _) in enumerate(positions):
        ray_origins[index, 1 if x <= y else 0] += 0.15
    model.bvh_refit_shapes(before)
    origins = wp.array(ray_origins, dtype=wp.vec3, device="cuda:0")
    directions = wp.array([(0.0, 0.0, -1.0)] * 2, dtype=wp.vec3, device="cuda:0")
    distances = wp.empty(2, dtype=wp.float32, device="cuda:0")
    shapes = wp.empty(2, dtype=wp.int32, device="cuda:0")
    newton.intersect_ray(
        model,
        ray_origins=origins,
        ray_directions=directions,
        ray_worlds=wp.array([0, 1], dtype=wp.int32, device="cuda:0"),
        out_dist=distances,
        out_shape_id=shapes,
    )
    terrain_height = 0.1 * (np.minimum(positions[:, 0], positions[:, 1]) + 1.0)
    np.testing.assert_allclose(1.0 - distances.numpy(), terrain_height, atol=1e-4)
    shape_types = model.shape_type.numpy()
    assert all(shape_types[shape] == newton.GeoType.HFIELD for shape in shapes.numpy())
    np.testing.assert_allclose(positions[:, 2], terrain_height + 0.1, atol=0.005)
