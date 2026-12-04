"""Compile tabletop grasp contacts using the paired SO-101 jaw geometry."""

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco


def compile_tabletop(scene):
    spec = mujoco.MjSpec.from_file(str(scene))
    source = Path(__file__).resolve().parents[1] / "scene" / "assets"
    robot = ET.parse(source / "robot.xml").getroot()
    meshes = {Path(mesh.attrib["file"]).stem: mesh.attrib["file"]
              for mesh in robot.findall("asset/mesh")}
    for name, broad_mesh in (("gripper", "wrist_roll_follower_so101_v1"),
                            ("moving_jaw_so101_v1", "moving_jaw_so101_v1")):
        body = spec.body(name)
        for geom in body.geoms:
            if geom.meshname == broad_mesh and geom.contype:
                geom.contype = geom.conaffinity = 0
        template = robot.find(f".//body[@name='{name}']")
        for contact in template.findall("geom"):
            attributes = contact.attrib
            if attributes.get("class") not in {"collision_gripper", "collision_gripper_mesh"}:
                continue
            options = dict(contype=1, conaffinity=1, group=3, condim=6, friction=[1., .005, .0005],
                           solref=[.01, 1.], priority=1, mass=0.)
            for field in ("pos", "size", "quat", "euler"):
                if field in attributes:
                    options[field] = [float(value) for value in attributes[field].split()]
            if "size" in options:
                options["size"] = (options["size"] + [0., 0.])[:3]
            if "mesh" in attributes:
                mesh = attributes["mesh"]
                spec.add_mesh(name=mesh, file=(source / meshes[mesh]).as_posix(), maxhullvert=64)
                options["meshname"] = mesh
            body.add_geom(type=getattr(mujoco.mjtGeom, f'mjGEOM_{attributes["type"].upper()}'), **options)
    return spec.compile()
