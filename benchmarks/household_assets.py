"""Freeze real URDF collision geometry at an authored navigation posture."""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import trimesh
import yaml


def transform(element: ET.Element | None) -> np.ndarray:
    matrix = np.eye(4)
    if element is not None:
        matrix[:3, 3] = np.fromstring(element.get("xyz", "0 0 0"), sep=" ")
        matrix[:3, :3] = Rotation.from_euler(
            "xyz", np.fromstring(element.get("rpy", "0 0 0"), sep=" ")
        ).as_matrix()
    return matrix


def extract(urdf: Path, posture: Path, output: Path) -> dict:
    """Use all collision parts; primitives are conservatively circumscribed."""
    root = ET.parse(urdf).getroot()
    positions = yaml.safe_load(posture.read_text())["init_joint_position"]
    poses = {"base_link": np.eye(4)}
    pending = list(root.findall("joint"))
    while pending:
        progress = False
        for joint in list(pending):
            parent = joint.find("parent").get("link")
            if parent not in poses:
                continue
            value = float(positions.get(joint.get("name"), 0.0))
            mimic = joint.find("mimic")
            if mimic is not None:
                value = float(positions.get(mimic.get("joint"), 0.0)) * float(mimic.get("multiplier", 1)) + float(mimic.get("offset", 0))
            motion = np.eye(4)
            axis_element = joint.find("axis")
            axis = np.fromstring(axis_element.get("xyz", "1 0 0") if axis_element is not None else "1 0 0", sep=" ")
            if joint.get("type") in ("revolute", "continuous"):
                motion[:3, :3] = Rotation.from_rotvec(axis * value).as_matrix()
            elif joint.get("type") == "prismatic":
                motion[:3, 3] = axis * value
            poses[joint.find("child").get("link")] = poses[parent] @ transform(joint.find("origin")) @ motion
            pending.remove(joint)
            progress = True
        if not progress:
            raise ValueError("Disconnected URDF joint tree")
    base_inverse = np.linalg.inv(poses["mobile_base_link"])
    provenance = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in (urdf, posture)}
    polygons, parts, clouds = [], [], []
    components = {}
    for link in root.findall("link"):
        for collision in link.findall("collision"):
            geometry = collision.find("geometry")
            shape = list(geometry)[0]
            if shape.tag == "mesh":
                mesh_path = (urdf.parent / shape.get("filename")).resolve()
                mesh = trimesh.load(mesh_path, force="mesh", process=False)
                vertices = np.asarray(mesh.vertices) * np.fromstring(shape.get("scale", "1 1 1"), sep=" ")
                provenance[str(mesh_path)] = hashlib.sha256(mesh_path.read_bytes()).hexdigest()
            elif shape.tag == "box":
                vertices = np.asarray(list(itertools.product((-0.5, 0.5), repeat=3))) * np.fromstring(shape.get("size"), sep=" ")
            elif shape.tag == "cylinder":
                angles = np.arange(32) * 2 * np.pi / 32
                radius = float(shape.get("radius")) / np.cos(np.pi / 32)
                vertices = np.array([[radius*np.cos(a), radius*np.sin(a), z] for a in angles for z in (-float(shape.get("length"))/2, float(shape.get("length"))/2)])
            else:
                raise ValueError(f"Unsupported collision primitive: {shape.tag}")
            faces = np.asarray(mesh.faces) if shape.tag == "mesh" else ConvexHull(vertices).simplices
            matrix = base_inverse @ poses[link.get("name")] @ transform(collision.find("origin"))
            vertices = vertices @ matrix[:3, :3].T + matrix[:3, 3]
            xy = vertices[:, :2]
            hull = xy[ConvexHull(xy).vertices]
            # Match the navigation world's 5 mm L-infinity motion margin.
            padded = np.concatenate([hull + offset for offset in itertools.product((-0.005, 0.005), repeat=2)])
            polygons.append(padded[ConvexHull(padded).vertices].tolist())
            parts.append({"link": link.get("name"), "collision": collision.get("name"), "z_min": float(vertices[:, 2].min()), "z_max": float(vertices[:, 2].max())})
            index = len(clouds)
            components[f"vertices_{index}"] = vertices
            components[f"faces_{index}"] = faces
            clouds.append(vertices)
    points = np.concatenate(clouds)
    result = {"robot": root.get("name"), "reference_link": "mobile_base_link", "posture": str(posture), "source_hashes": provenance,
              "polygons": polygons, "parts": parts, "bounds": [points.min(axis=0).tolist(), points.max(axis=0).tolist()],
              "scope": "Static authored navigation posture, every URDF collision part, conservative XY hulls; no dynamics simulation."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(output.with_suffix(".npz"), points=points, **components)
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--posture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = extract(args.urdf, args.posture, args.output)
    print(json.dumps({k: result[k] for k in ("robot", "bounds", "scope")}))
    print("collision parts", len(result["polygons"]))
