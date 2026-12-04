"""Scene paths and task labels shared by the tabletop launchers."""

from pathlib import Path

ASSETS = Path(__file__).resolve().parents[3] / "asset" / "so101"
SCENE = ASSETS / "tabletop_pick.xml"
ORIGINAL_SCENE = ASSETS / "tabletop_pick_original.xml"
HOUSEHOLD = {
    "sponge": ("橙色洗碗海绵", "orange kitchen sponge"),
    "eraser": ("红色橡皮擦", "red eraser"),
    "soap_case": ("蓝色便携肥皂盒", "blue travel soap case"),
    "tissue_pack": ("黄色便携纸巾包", "yellow pocket tissue pack"),
}
ORIGINAL = {
    "mug": ("橙色杯子", "orange mug"),
    "cube": ("红色方块", "red cube"),
    "bottle": ("蓝色瓶子", "blue bottle"),
    "block": ("黄色长方块", "yellow block"),
}


def task_for(target):
    labels = HOUSEHOLD if target in HOUSEHOLD else ORIGINAL
    return f"Pick up the {labels[target][1]} and put it on the plate."
