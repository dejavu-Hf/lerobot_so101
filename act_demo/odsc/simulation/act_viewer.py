"""Render the MuJoCo scene and handle mouse picking and tabletop dragging."""

import glfw
import mujoco
import numpy as np


class ACTViewer:
    def __init__(self, model, data, key_callback, *, title="SO-101 ACT", repeat_keys=True,
                 previews=(), enabled_previews=None):
        if not glfw.init():
            raise RuntimeError("GLFW initialization failed")
        self.window = glfw.create_window(1160, 800, title, None, None)
        if not self.window:
            raise RuntimeError("Could not open the SO-101 ACT window")
        self.model, self.data = model, data
        glfw.make_context_current(self.window)
        glfw.swap_interval(0)
        self.context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
        self.scene = mujoco.MjvScene(model, maxgeom=4000)
        self.observation_scene = mujoco.MjvScene(model, maxgeom=4000)
        self.option = mujoco.MjvOption()
        self.option.geomgroup[3:5] = 0
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self.previews = previews
        self.enabled_previews = set(name for name, _ in previews) if enabled_previews is None else set(enabled_previews)
        self.preview_camera = mujoco.MjvCamera()
        self.preview_camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self.preview_tiles = []
        self.preview_controls = []
        self.main_rect = None
        self.preview_pressed = False
        self.mouse = []
        key_actions = (glfw.PRESS, glfw.REPEAT) if repeat_keys else (glfw.PRESS,)
        glfw.set_key_callback(self.window, lambda _w, key, _scan, action, _mods:
                              key_callback(key) if action in key_actions else None)
        glfw.set_mouse_button_callback(self.window, self._button)
        glfw.set_cursor_pos_callback(self.window, self._motion)

    def _button(self, window, button, action, _mods):
        if button != glfw.MOUSE_BUTTON_LEFT:
            return
        x, y = glfw.get_cursor_pos(window)
        if action == glfw.PRESS:
            toggle = self.view_at(self.preview_controls, x, y)
            if toggle is not None:
                self.preview_pressed = True
                if toggle in self.enabled_previews:
                    self.enabled_previews.remove(toggle)
                else:
                    self.enabled_previews.add(toggle)
                return
            name = self.preview_at(x, y)
            self.preview_pressed = name is not None
            if name is not None:
                self.set_camera(name)
                return
        elif self.preview_pressed:
            self.preview_pressed = False
            return
        self.mouse.append((action, x, y))

    def _motion(self, window, x, y):
        if not self.preview_pressed and glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS:
            self.mouse.append((None, x, y))

    def set_camera(self, name):
        self.camera.fixedcamid = self.model.camera(name).id

    def _framebuffer_point(self, x, y):
        width, height = glfw.get_window_size(self.window)
        fb_width, fb_height = glfw.get_framebuffer_size(self.window)
        if min(width, height, fb_width, fb_height) <= 0:
            return None
        return x * fb_width / width, (1 - y / height) * fb_height

    def preview_at(self, x, y):
        return self.view_at(self.preview_tiles, x, y)

    def view_at(self, rects, x, y):
        point = self._framebuffer_point(x, y)
        if point is not None:
            px, py = point
            for name, _, tile in rects:
                if tile.left <= px < tile.left + tile.width and tile.bottom <= py < tile.bottom + tile.height:
                    return name
        return None

    def _screen_coordinates(self, x, y):
        point = self._framebuffer_point(x, y)
        rect = self.main_rect
        if point is None or rect is None:
            return None
        relx = (point[0] - rect.left) / rect.width
        rely = (point[1] - rect.bottom) / rect.height
        if not (0 <= relx <= 1 and 0 <= rely <= 1):
            return None
        return relx, rely, rect.width / rect.height

    def pick(self, x, y):
        coords = self._screen_coordinates(x, y)
        if coords is None:
            return -1, None
        relx, rely, aspect = coords
        point = np.zeros(3)
        ids = [np.zeros(1, dtype=np.int32) for _ in range(3)]
        body = mujoco.mjv_select(self.model, self.data, self.option, aspect, relx, rely,
                                 self.scene, point, *ids)
        return body, point

    def cursor_at_height(self, x, y, height):
        coords = self._screen_coordinates(x, y)
        if coords is None:
            return None
        relx, rely, aspect = coords
        origin, forward, up = (np.zeros(3) for _ in range(3))
        mujoco.mjv_cameraInModel(origin, forward, up, self.scene)
        camera = self.scene.camera[0]
        frustum_height = camera.frustum_top - camera.frustum_bottom
        right = np.cross(forward, up)
        ray = (forward * camera.frustum_near
               + right * (camera.frustum_center + (relx - 0.5) * frustum_height * aspect)
               + up * (camera.frustum_bottom + rely * frustum_height))
        if abs(ray[2]) < 1e-8:
            return None
        distance = (height - origin[2]) / ray[2]
        return (origin + distance * ray)[:2] if distance > 0 else None

    def draw(self, status):
        width, height = glfw.get_framebuffer_size(self.window)
        if width <= 0 or height <= 0:
            return
        glfw.make_context_current(self.window)
        self.preview_tiles = []
        self.preview_controls = []
        rect = mujoco.MjrRect(0, 0, width, height)
        overlay_rect = rect
        if self.previews and width >= 300 and height >= 200:
            gap = 8
            tile_width = min(240, width // 4)
            tile_height = min(144, height // 4, tile_width * 9 // 16)
            controls_width = min(88, (width - 2 * (gap + tile_width)) // len(self.previews))
            left = (width - controls_width * len(self.previews)) // 2
            for index, (name, label) in enumerate(self.previews):
                control = mujoco.MjrRect(left + index * controls_width, height - 32, controls_width - 2, 24)
                self.preview_controls.append((name, label, control))
                if name in self.enabled_previews:
                    x = gap if index % 2 == 0 else width - gap - tile_width
                    y = height - gap - tile_height if index < 2 else gap
                    self.preview_tiles.append((name, label, mujoco.MjrRect(x, y, tile_width, tile_height)))
            overlay_rect = mujoco.MjrRect(gap + tile_width + 4, 0, width - 2 * (gap + tile_width + 4), height - 38)
        self.main_rect = rect
        mujoco.mjv_updateScene(self.model, self.data, self.option, None, self.camera,
                               mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        mujoco.mjr_render(rect, self.scene, self.context)
        mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                           overlay_rect, status, "", self.context)
        if self.preview_tiles:
            self.draw_previews()
        for name, label, control in self.preview_controls:
            enabled = name in self.enabled_previews
            color = (0.08, 0.34, 0.28) if enabled else (0.22, 0.23, 0.27)
            mujoco.mjr_rectangle(control, *color, 1.0)
            short_name = "View" if name == "overview" else label
            title = f"{short_name} {'ON' if enabled else 'OFF'}" if control.width >= 70 else short_name
            mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                               control, title, "", self.context)
        glfw.swap_buffers(self.window)

    def draw_previews(self):
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.context)
        try:
            for name, _, tile in self.preview_tiles:
                source = mujoco.MjrRect(0, 0, tile.width, tile.height)
                self.preview_camera.fixedcamid = self.model.camera(name).id
                mujoco.mjv_updateScene(self.model, self.data, self.option, None, self.preview_camera,
                                       mujoco.mjtCatBit.mjCAT_ALL, self.observation_scene)
                mujoco.mjr_render(source, self.observation_scene, self.context)
                mujoco.mjr_blitBuffer(source, tile, 1, 0, self.context)
        finally:
            mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_WINDOW, self.context)
        for name, label, tile in self.preview_tiles:
            header = mujoco.MjrRect(tile.left, tile.bottom + tile.height - 23, tile.width, 23)
            active = self.model.camera(name).id == self.camera.fixedcamid
            color = (0.08, 0.34, 0.28) if active else (0.10, 0.12, 0.16)
            mujoco.mjr_rectangle(header, *color, 1.0)
            mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                               tile, label, "", self.context)

    def observation(self, size=384, *, views=(("top", "top"), ("wrist", "wrist_cam")), state=None):
        """Render policy cameras using the window's existing OpenGL context."""
        glfw.make_context_current(self.window)
        rect = mujoco.MjrRect(0, 0, size, size)
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
        result = {"observation.state": self.data.qpos[:6].astype(np.float32) if state is None else state}
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.context)
        try:
            for feature, name in views:
                camera.fixedcamid = self.model.camera(name).id
                mujoco.mjv_updateScene(self.model, self.data, self.option, None, camera,
                                       mujoco.mjtCatBit.mjCAT_ALL, self.observation_scene)
                pixels = np.empty((size, size, 3), dtype=np.uint8)
                mujoco.mjr_render(rect, self.observation_scene, self.context)
                mujoco.mjr_readPixels(pixels, None, rect, self.context)
                result[f"observation.images.{feature}"] = pixels[::-1].copy()
        finally:
            mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_WINDOW, self.context)
        return result

    def close(self):
        glfw.make_context_current(self.window)
        self.context.free()
        glfw.destroy_window(self.window)
