"""Choose reproducible offscreen rendering before importing MuJoCo."""
import os,sys
def configure():
    if sys.platform.startswith("linux"):
        os.environ.setdefault("MUJOCO_GL","egl")
        mesa="/usr/share/glvnd/egl_vendor.d/50_mesa.json"
        if os.path.isfile(mesa):
            os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES",mesa)
    elif sys.platform=="darwin":
        os.environ.setdefault("MUJOCO_GL","cgl")
    else:
        os.environ.setdefault("MUJOCO_GL","glfw")
    os.environ.setdefault("LP_NUM_THREADS","2")
    os.environ.setdefault("OMP_NUM_THREADS","2")
configure()
