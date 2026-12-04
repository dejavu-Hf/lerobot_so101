# Third-party sources

## Robot
SO-101 from The Robot Studio / MuJoCo Menagerie, commit f3b6013629c7b94f8ee93fd977b161fa8350f9bc. Apache 2.0, retained in assets/so101/LICENSE. Full original visual meshes and the original joints, actuation, collision shapes, masses and inertias are retained. Plastic material appearance is adjusted.

## NVIDIA assets
NVIDIA [SimReady assets](https://huggingface.co/datasets/nvidia/simready-assets), commit 524747d9b5e1f21b5b18b56041788c01d745f1a1. CC BY 4.0; individual license texts retained in assets/nvidia/. All four assets retain original scale and proportions.

- paint_container_bottle_green_a03: green bottle target, approximately 51 mm diameter and 92 mm tall.
- box_cube_a01: approximately 105 mm cardboard carton distractor.
- dishware_plastic_tray_a01: approximately 256 × 270 × 21 mm, with all five compartments.
- table_packing_heavyduty_c01: approximately 1.87 × 1.22 × 0.99 m packing bench.

USD transforms, material subsets, face-varying UVs and albedo maps are retained in converted OBJ visuals. Texture resolution is limited to 1024 pixels. MuJoCo uses approximate scalar specular/shininess values. MDL, normal and ORM shading are not reproduced. This is a conversion of USD assets for MuJoCo's raster renderer.

Tray collisions use 64 convex pieces derived from its original mesh with CoACD 1.0.7. The bottle uses a convex mesh and the carton an authored box. The tray and bench remain fixed during each episode; bottle and carton are free bodies. These contact approximations, 70 g bottle mass, 80 g carton mass, and friction are teaching-scene assumptions, not measured physical properties. Conversion settings and source attribution are in assets/nvidia/. Offline conversion requires usd-core, Pillow, trimesh and CoACD; the Space runs without those conversion tools.

## Workshop additions
The floor, wall, lighting, pickup tape, compartment label, fasteners and cable are authored additions under Apache 2.0. No source asset implies real-robot validation.

## Branding
The Hugging Face logo is from [Hugging Face brand assets](https://huggingface.co/brand). The LeRobot logo is the unchanged transparent full logo from [the official LeRobot branding Space](https://huggingface.co/spaces/lerobot/LeRobot-branding), source revision b86bad97891f8ecd6a2bd30f6441dfea1a72ad86. Brand marks remain their owners' marks. The workflow and ACT control-loop SVGs are authored workshop diagrams under Apache 2.0.

## Five-object kitting preview

Five native-scale object types: paint_container_bottle_green_a03, handTool_socket_1_2in_a01, handTool_screwdriver_slotted_4mm_a01, misc_tape_refill_a01 and hardware_bracket_smallCorner_a01. The receiver is kitchenware_tray_a01 at native scale, rotated 90 degrees about vertical and fitted with an authored removable liner. storage_toolbox_carry_hardCase_b01 provides background context. New source metadata and individual CC BY 4.0 licenses are in assets/nvidia/kitting-attribution.json and assets/nvidia/*-LICENSE.txt.

The tape uses sixteen authored ring segments retaining its central opening; the bracket uses ten CoACD pieces; socket and screwdriver contacts use clean convex source-material meshes. These are collision approximations. Item masses are authored (bottle 70 g, socket 55 g, screwdriver 80 g, tape 20 g, bracket 8 g), with assumed contact friction. The liner and mats are authored workshop additions. Preview inspection camera follows the object for human review and is not a planned ACT input. No trained policy is loaded.
