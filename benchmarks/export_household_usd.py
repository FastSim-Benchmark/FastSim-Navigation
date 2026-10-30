"""Export household scenes and playback of the tested G2 collision geometry.

Playback is kinematic visualization, not a physics/controller validation.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from pxr import Gf, Usd, UsdGeom, Vt

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--footprint", required=True, type=Path)
parser.add_argument("--results", required=True, type=Path)
parser.add_argument("--output", required=True, type=Path)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
asset = json.loads(args.footprint.read_text())
parts = np.load(args.footprint.with_suffix(".npz"))
robot_file = args.output/"g2_navigation_collision.usdc"
stage = Usd.Stage.CreateNew(str(robot_file))
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.)
root = UsdGeom.Xform.Define(stage, "/G2")
stage.SetDefaultPrim(root.GetPrim())
root.GetPrim().SetCustomDataByKey("source", str(args.footprint.resolve()))
root.GetPrim().SetCustomDataByKey("scope", "All 57 real URDF collision parts at authored navigation posture; fixed articulation")
for i, part in enumerate(asset["parts"]):
    mesh = UsdGeom.Mesh.Define(stage, f"/G2/part_{i:02d}")
    vertices, faces = parts[f"vertices_{i}"], parts[f"faces_{i}"]
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr([3]*len(faces))
    mesh.CreateFaceVertexIndicesAttr(faces.ravel().tolist())
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateDisplayColorAttr([Gf.Vec3f(.15, .44, .66) if i else Gf.Vec3f(.2, .24, .3)])
    mesh.GetPrim().SetCustomDataByKey("urdf_link", part["link"])
stage.GetRootLayer().Save()

rows = json.loads(args.results.read_text())["rows"]
for name in dict.fromkeys(row["name"] for row in rows):
    row = next(row for row in rows if row["name"] == name)
    stage = Usd.Stage.CreateNew(str(args.output/(name+".usda")))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    world.GetPrim().SetCustomDataByKey("scope", "Static household collision benchmark; trajectory playback only, not physics simulation")
    def cube(path, center, size, color):
        shape = UsdGeom.Cube.Define(stage, path)
        shape.CreateSizeAttr(1.)
        transform = UsdGeom.XformCommonAPI(shape)
        transform.SetTranslate(Gf.Vec3d(*center))
        transform.SetScale(Gf.Vec3f(*size))
        shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    cube("/World/Floor", (6, 5, -.08), (12, 10, .16), (.78, .75, .68))
    for i, (x0, y0, x1, y1) in enumerate(row["boxes"]):
        wall = min(x1-x0, y1-y0) < .31
        height = 2.4 if wall else .8
        cube(f"/World/Obstacle_{i}", ((x0+x1)/2, (y0+y1)/2, height/2), (x1-x0, y1-y0, height), (.72, .75, .8) if wall else (.46, .29, .17))
    robot = UsdGeom.Xform.Define(stage, "/World/G2")
    robot.GetPrim().GetReferences().AddReference("./g2_navigation_collision.usdc")
    transform = UsdGeom.XformCommonAPI(robot)
    transform.SetTranslate(Gf.Vec3d(*row["start"][:2], .045))
    transform.SetRotate(Gf.Vec3f(0, 0, np.rad2deg(row["start"][2])))
    if row["status"] == "SUCCESS":
        poses = np.array(row["poses"])
        yaws = np.unwrap(poses[:, 2])
        dt = np.maximum(np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1)/.5, np.abs(np.diff(yaws)))
        times = np.r_[0, np.cumsum(np.maximum(dt, 1e-5))]*24
        for pose, yaw, time in zip(poses, yaws, times):
            transform.SetTranslate(Gf.Vec3d(float(pose[0]), float(pose[1]), .045), Usd.TimeCode(float(time)))
            transform.SetRotate(Gf.Vec3f(0, 0, float(np.rad2deg(yaw))), time=Usd.TimeCode(float(time)))
        stage.SetStartTimeCode(0)
        stage.SetEndTimeCode(float(times[-1]))
        stage.SetTimeCodesPerSecond(24)
        curve = UsdGeom.BasisCurves.Define(stage, "/World/ValidatedRoute")
        curve.CreateTypeAttr("linear")
        curve.CreateCurveVertexCountsAttr([len(poses)])
        curve.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.c_[poses[:, :2], np.full(len(poses), .03)].astype(np.float32)))
        curve.CreateWidthsAttr([.04])
        curve.CreateDisplayColorAttr([Gf.Vec3f(.1, .7, .4)])
    stage.GetRootLayer().Save()
    reopened = Usd.Stage.Open(str(args.output/(name+".usda")))
    assert reopened.GetPrimAtPath("/World/G2/part_00").IsValid()
print(f"Exported {len(set(row['name'] for row in rows))} scenes and the real G2 collision mesh assembly")
