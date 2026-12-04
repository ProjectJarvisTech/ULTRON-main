"""Reference-led Ultron skull with cached CPU relief shading and a mechanical rig.

Geometry is authored in a 240 x 288 frontal camera plane. QPainter rasterizes
anatomical armour contours; NumPy/OpenCV bake curved surface normals, physical
bevels, brushed reflections and contact shadows. Only gaze, optical apertures,
piston linkages and the separate mandible are rendered live. No image files,
OpenGL context, widget, QApplication or audio stream is created by this module.
The owning HUD calls step() and paint() on its existing Qt GUI thread.
"""
from __future__ import annotations

import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QRadialGradient, QTransform

from gui.style import with_alpha
from gui.theme import C

_WIDTH, _HEIGHT, _CENTER = 240, 288, 120.0


def _clamp(value, lo=0.0, hi=1.0):
    value = float(value)
    return max(lo, min(hi, value)) if math.isfinite(value) else lo


def _rate(dt, tau):
    return -math.expm1(-max(0.0, dt) / tau)


def _mix(a, b, k):
    a, b, k = QColor(a), QColor(b), _clamp(k)
    return QColor(*(round(x + (y - x) * k) for x, y in zip(
        (a.red(), a.green(), a.blue()), (b.red(), b.green(), b.blue()))))


def _smoothstep(value):
    value = _clamp(value)
    return value * value * (3.0 - 2.0 * value)


def _path(*commands):
    p = QPainterPath()
    for op, *v in commands:
        if op == 'M':
            p.moveTo(*v)
        elif op == 'L':
            p.lineTo(*v)
        elif op == 'C':
            p.cubicTo(*v)
        elif op == 'Q':
            p.quadTo(*v)
        elif op == 'Z':
            p.closeSubpath()
        else:
            raise ValueError(op)
    return p


def _mirror(path):
    return QTransform(-1, 0, 0, 1, _CENTER * 2, 0).map(path)


def _stroke(p, path, color, width):
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(QColor(color), width, Qt.PenStyle.SolidLine,
                  Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    p.drawPath(path)


def _image(width, height):
    image = QImage(width, height, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    return image


def _rgba(array):
    array = np.ascontiguousarray(array, dtype=np.uint8)
    h, w = array.shape[:2]
    return QImage(array.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()


class _Relief:
    """Bake silver from curved normals and a restrained studio environment.

    Reflection positions depend on the surface normal, not repeated gradient
    stripes. The distance field supplies an actual sloped edge bevel and a
    narrow occluded lip. Small local buffers bound startup and resize costs.
    """

    def __init__(self, painter, scale):
        self.p, self.scale = painter, scale
        col = QColor(C.STEEL_H)
        self.tint = np.array((col.red(), col.green(), col.blue()), np.float32) / 255

    def plate(self, shape, relief=3.0, tilt=(0.0, 0.0), polish=.7, dark=False,
              bevel=.8, shadow=1.0, facet=0.0):
        p, scale = self.p, self.scale
        b = shape.boundingRect().adjusted(-2, -2, 2, 2)
        x0, y0 = math.floor(b.left()), math.floor(b.top())
        w, h = max(3, math.ceil(b.right()) - x0), max(3, math.ceil(b.bottom()) - y0)
        mask_image = _image(w * scale, h * scale)
        mp = QPainter(mask_image)
        try:
            mp.setRenderHint(QPainter.RenderHint.Antialiasing)
            mp.scale(scale, scale)
            mp.translate(-x0, -y0)
            mp.fillPath(shape, Qt.GlobalColor.white)
        finally:
            mp.end()
        data = mask_image.constBits()
        data.setsize(mask_image.sizeInBytes())
        alpha = np.frombuffer(data, np.uint8).reshape(h * scale, w * scale, 4)[:, :, 3].copy()
        distance = cv2.distanceTransform((alpha > 127).astype(np.uint8), cv2.DIST_L2, 5) / scale
        distance = cv2.GaussianBlur(distance, (0, 0), .32 * scale)
        yy, xx = np.mgrid[:h * scale, :w * scale].astype(np.float32)
        xx, yy = x0 + (xx + .5) / scale, y0 + (yy + .5) / scale
        bounds = shape.boundingRect()
        u = (xx - bounds.center().x()) / max(2, bounds.width() * .58)
        v = (yy - bounds.center().y()) / max(2, bounds.height() * .64)
        rim = np.clip(distance / max(.2, bevel), 0, 1)
        rim = rim * rim * (3 - 2 * rim)
        height = relief * (1 - .66 * u*u - .42 * v*v)
        height += facet * relief * np.abs(u + .35 * v - .15)
        height += tilt[0] * (xx - _CENTER) + tilt[1] * (yy - 140)
        height += bevel * .78 * rim
        # Shared cranial curvature keeps adjacent plates on one skull instead
        # of lighting every patch as an unrelated flat object.
        height -= .0012 * (xx - _CENTER)**2 + .00022 * (yy - 140)**2
        rng = np.random.default_rng(271 + x0 * 7 + y0 * 13)
        # Microscopic rolled-metal undulation breaks up perfectly synthetic
        # reflections without adding arbitrary engraved lines to the anatomy.
        rolled = cv2.GaussianBlur(rng.normal(0, 1, xx.shape).astype(np.float32),
                                  (0, 0), 1.8 * scale)
        rolled *= .035 / max(float(rolled.std()), 1e-6)
        height += rolled
        dy, dx = np.gradient(height, 1 / scale)
        # Very shallow directional machining changes roughness, not anatomy.
        grain = rng.normal(0, .002, xx.shape).astype(np.float32)
        nx, ny = -dx + grain, -dy
        norm = np.sqrt(nx*nx + ny*ny + 1)
        nx, ny, nz = nx / norm, ny / norm, 1 / norm
        rx, ry = 2 * nx * nz, 2 * ny * nz
        key = np.maximum(0, -.48 * nx - .56 * ny + .67 * nz)
        fill = np.maximum(0, .6 * nx + .2 * ny + .65 * nz)
        rough = .10 + (1 - polish) * .16
        # Large off-camera softbox and two narrow silver rim sources.
        studio = 2.4 * np.exp(-((rx + .58) / (rough + .04))**2 - ((ry + .32) / .78)**2)
        studio += 1.4 * np.exp(-((rx - .76) / (rough * .65))**2 - ((ry + .1) / .95)**2)
        studio += .9 * np.exp(-((ry + .79) / (rough + .05))**2 - (rx / .9)**2)
        studio += .25 * np.exp(-((rx + .1) / .8)**2 - ((ry - .65) / .28)**2)
        studio += .18 * np.exp(-((rx + .28) / .58)**2 - ((ry + .2) / .60)**2)
        ao = .64 + .36 * np.clip(distance / 2.0, 0, 1)
        linear = (.009 + .035 * key + .012 * fill + studio * (.85 if not dark else .20)) * ao
        if dark:
            linear *= .32
        # Silver stays neutral; the eye spill is a separate animated light pass.
        rgb = linear[:, :, None] * self.tint[None, None, :]
        rgb = np.sqrt(rgb / (1 + rgb)) * 255
        brushing = rng.normal(0, .45, (rgb.shape[0], 1, 1)).astype(np.float32)
        rgb += brushing + rng.normal(0, .3, rgb.shape[:2])[:, :, None]
        out = np.empty((*alpha.shape, 4), np.uint8)
        out[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
        out[:, :, 3] = alpha
        p.save()
        try:
            p.translate(.45 * shadow, .85 * shadow)
            _stroke(p, shape, with_alpha(C.STEEL_D, .35), 2.2 * shadow)
            p.fillPath(shape, with_alpha(C.STEEL_D, .6))
        finally:
            p.restore()
        p.drawImage(QRectF(x0, y0, w, h), _rgba(out))

    def seam(self, shape, width=.45):
        _stroke(self.p, shape, with_alpha(C.STEEL_D, .9), width)

    def tube(self, shape, width=2.0):
        for color, size in ((C.STEEL_D, width + 1.3), (C.STEEL_L, width),
                            (C.GUN, width * .58), (C.STEEL_H, width * .16)):
            _stroke(self.p, shape, color, size)


# Entirely new anatomy measured against the supplied frontal reference.
# Mirrored construction keeps the skull symmetric without duplicating controls.
_SKULL = _path(('M', 120, 14), ('C', 94, 10, 68, 24, 52, 51),
               ('C', 37, 78, 31, 105, 36, 136),
               ('C', 41, 170, 62, 207, 82, 231),
               ('L', 103, 236), ('L', 120, 233), ('L', 137, 236), ('L', 158, 231),
               ('C', 178, 207, 199, 170, 204, 136),
               ('C', 209, 105, 203, 78, 188, 51),
               ('C', 172, 24, 146, 10, 120, 14), ('Z',))
_FIN = _path(('M', 37, 18), ('C', 16, 55, 6, 99, 13, 141),
             ('C', 18, 185, 34, 225, 53, 247),
             ('C', 37, 206, 28, 160, 27, 123),
             ('C', 24, 81, 29, 44, 37, 18), ('Z',))
_SCALP = _path(('M', 104, 17), ('C', 78, 15, 52, 36, 43, 70),
               ('L', 48, 105), ('L', 68, 129), ('L', 95, 145),
               ('L', 109, 164), ('L', 117, 152), ('L', 110, 120),
               ('L', 99, 100), ('C', 74, 87, 62, 65, 71, 43),
               ('L', 86, 25), ('Z',))
_ARCH = _path(('M', 102, 18), ('C', 80, 21, 68, 34, 66, 54),
              ('C', 63, 76, 79, 91, 99, 103),
              ('L', 112, 135), ('L', 119, 146), ('L', 112, 108),
              ('L', 103, 91), ('C', 82, 79, 75, 64, 81, 43),
              ('C', 84, 31, 92, 23, 102, 18), ('Z',))
_INNER_CROWN = _path(('M', 104, 20), ('L', 112, 22), ('L', 112, 62),
                     ('L', 107, 84), ('L', 101, 87), ('L', 88, 76),
                     ('L', 82, 60), ('L', 88, 41), ('L', 98, 25), ('Z',))
_CREST = _path(('M', 114, 9), ('L', 119, 8), ('L', 119, 142),
               ('L', 115, 134), ('L', 110, 103), ('L', 114, 90),
               ('L', 110, 82), ('L', 110, 45), ('Z',))
_TEMPLE = _path(('M', 47, 55), ('C', 37, 77, 34, 99, 36, 119),
                ('L', 44, 138), ('L', 57, 131), ('L', 65, 130),
                ('L', 48, 103), ('Z',))
_BROW = _path(('M', 44, 128), ('C', 63, 131, 86, 148, 103, 155),
              ('L', 100, 158), ('C', 82, 148, 61, 136, 48, 136), ('Z',))
_SOCKET = _path(('M', 46, 133), ('C', 62, 132, 82, 147, 99, 157),
                ('C', 89, 167, 72, 164, 59, 153), ('Q', 50, 145, 46, 133), ('Z',))
_LENS = _path(('M', 56, 140), ('C', 67, 139, 83, 149, 92, 156),
              ('C', 80, 158, 64, 152, 56, 140), ('Z',))
_ORBIT = _path(('M', 45, 149), ('C', 60, 165, 79, 173, 98, 162),
               ('L', 97, 165), ('C', 76, 179, 55, 166, 45, 152), ('Z',))
_MALAR = _path(('M', 43, 153), ('C', 57, 163, 73, 174, 86, 179),
               ('L', 101, 210), ('L', 105, 221), ('L', 96, 219),
               ('L', 82, 194), ('L', 61, 177), ('L', 48, 172), ('Z',))
_CHEEK_WELL = _path(('M', 48, 174), ('C', 60, 179, 69, 192, 75, 207),
                    ('L', 92, 230), ('L', 83, 236),
                    ('C', 65, 223, 52, 201, 48, 174), ('Z',))
_MANDIBLE_SIDE = _path(('M', 46, 171), ('L', 57, 181),
                       ('C', 62, 202, 78, 222, 94, 231),
                       ('L', 100, 241), ('L', 88, 238),
                       ('C', 65, 223, 52, 199, 46, 171), ('Z',))
_NOSE_FLANK = _path(('M', 104, 162), ('L', 112, 160), ('L', 114, 183),
                    ('L', 108, 213), ('L', 105, 223), ('L', 100, 219),
                    ('L', 94, 197), ('L', 88, 182), ('Z',))
_BRIDGE = _path(('M', 116, 155), ('L', 120, 150), ('L', 124, 155),
                ('L', 125, 184), ('L', 131, 220), ('L', 120, 223),
                ('L', 109, 220), ('L', 115, 184), ('Z',))
_LIP = _path(('M', 103, 223), ('L', 112, 226), ('L', 128, 226),
             ('L', 137, 223), ('L', 135, 228), ('L', 123, 231),
             ('L', 117, 231), ('L', 105, 228), ('Z',))
_JAW = _path(('M', 101, 230), ('Q', 120, 235, 139, 230),
             ('L', 142, 259), ('L', 133, 272), ('L', 120, 270),
             ('L', 107, 272), ('L', 98, 259), ('Z',))
_JAW_WING = _path(('M', 97, 229), ('L', 106, 234), ('L', 104, 250),
                  ('L', 110, 266), ('L', 103, 270), ('L', 95, 257), ('Z',))
_CHIN = _path(('M', 112, 235), ('L', 128, 235), ('L', 132, 258),
              ('L', 120, 272), ('L', 108, 258), ('Z',))
_EYES = ((74.0, 148.0, _SOCKET, _LENS, 25.0),
         (166.0, 148.0, _mirror(_SOCKET), _mirror(_LENS), -25.0))


class UltronAvatar:
    """CPU cinematic mask preserving the HUD and HoloAvatar animation contract."""

    SPAN = 2.90

    def __init__(self):
        self._t = self._open = self._lvl = 0.0
        self._wide = 0.0
        self._eye, self._aperture = .74, 1.0
        self._gx = self._gy = self._gtx = self._gty = 0.0
        self._glance_until = 0.0
        self._mode = 'idle'
        self._muted = self._speaking = False
        self._glow_level = self._speaking_mix = 0.0
        self._breath_phase = -math.pi / 2
        self._glow_layers = ()
        self._emission_image = QImage()
        self._eyes_overlay = self._body_overlay = QImage()
        self._mouth_frames = ()
        self._mouth_frame_rect = QRectF()
        self._mouth_mix = 0.0
        self._power_progress = 0.0
        self._flare = 0.0
        self._manual_jaw, self._manual_until = 0.0, -1.0
        self._voice_peak = .18
        self._gaze_at = 1.8
        self._idle_gaze = (0.0, 0.0)
        self._rng = random.Random(0xA17)
        self._cache_key = None
        self._layers = {}
        self._resolution = 0
        asset_dir = Path(__file__).resolve().parents[1] / 'public' / 'assets' / 'ultron'
        self._rest_image = QImage(str(asset_dir / 'ultron_resting.png'))
        self._active_image = QImage(str(asset_dir / 'ultron_powered.png'))
        mouth_images = [
            self._active_image,
            QImage(str(asset_dir / 'ultron_mouth_25.png')),
            QImage(str(asset_dir / 'ultron_mouth_50.png')),
            QImage(str(asset_dir / 'ultron_mouth_75.png')),
            QImage(str(asset_dir / 'ultron_speaking.png')),
        ]
        self._reference_image = self._rest_image
        if not self._rest_image.isNull() and not self._active_image.isNull():
            self._glow_layers, self._emission_image = self._make_emission_layers(
                self._active_image)
            self._eyes_overlay, self._body_overlay = self._make_transition_layers(
                self._active_image)
            self._reference_target = self._reference_rect(self._reference_image)
            if all(not frame.isNull() for frame in mouth_images):
                # The intermediate PNGs are pre-masked, tightly cropped jaw
                # patches. The live 0% and supplied 100% images are cropped
                # into matching jaw patches at startup.
                self._mouth_frames = (self._make_mouth_layer(mouth_images[0]),
                                      *mouth_images[1:4],
                                      self._make_mouth_layer(mouth_images[4]))
                self._mouth_frame_rect = QRectF(
                    self._reference_target.x() + self._reference_target.width() * .36,
                    self._reference_target.y() + self._reference_target.height() * .70,
                    self._reference_target.width() * .28,
                    self._reference_target.height() * .29,
                )
        else:
            self._reference_target = QRectF()

    @staticmethod
    def _alpha_bounds(image):
        rgba_image = image.convertToFormat(QImage.Format.Format_RGBA8888)
        bits = rgba_image.constBits()
        bits.setsize(rgba_image.sizeInBytes())
        pixels = np.frombuffer(bits, np.uint8).reshape(
            rgba_image.height(), rgba_image.bytesPerLine())
        alpha = pixels[:, :rgba_image.width() * 4].reshape(
            rgba_image.height(), rgba_image.width(), 4)[:, :, 3]
        ys, xs = np.where(alpha > 24)
        if not len(xs):
            return 0, 0, image.width(), image.height()
        return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1

    @classmethod
    def _reference_rect(cls, image):
        left, top, right, bottom = cls._alpha_bounds(image)
        fit = min(225.0 / (right - left), 288.0 / (bottom - top))
        width, height = image.width() * fit, image.height() * fit
        x = 120.0 - ((left + right) / 2) * fit
        y = 144.0 - ((top + bottom) / 2) * fit
        return QRectF(x, y, width, height)

    @staticmethod
    def _make_emission_layers(image):
        """Bake light from the source image's red details, not its silhouette."""
        rgba_image = image.convertToFormat(QImage.Format.Format_RGBA8888)
        bits = rgba_image.constBits()
        bits.setsize(rgba_image.sizeInBytes())
        pixels = np.frombuffer(bits, np.uint8).reshape(
            rgba_image.height(), rgba_image.bytesPerLine())
        source = pixels[:, :rgba_image.width() * 4].reshape(
            rgba_image.height(), rgba_image.width(), 4)
        rgb = source[:, :, :3].astype(np.float32)
        alpha = source[:, :, 3].astype(np.float32) / 255.0
        red, green, blue = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        red_excess = np.maximum(0, red - np.maximum(green, blue) - 10) / 110.0
        red_strength = np.clip((red - 65) / 190.0, 0, 1)
        emission = np.clip(red_excess, 0, 1) * red_strength * alpha

        # A sharp additive pass lifts existing red channels without tinting the
        # silver plates. The source image itself is never rewritten.
        overlay = np.empty_like(source)
        overlay[:, :, 0] = 255
        overlay[:, :, 1] = np.clip(green * 1.12 + 8, 0, 155).astype(np.uint8)
        overlay[:, :, 2] = np.clip(blue * .72 + 4, 0, 72).astype(np.uint8)
        overlay[:, :, 3] = np.clip(emission * 220, 0, 220).astype(np.uint8)
        emission_image = _rgba(overlay)

        left, top, right, bottom = UltronAvatar._alpha_bounds(image)
        fit = min(225.0 / (right - left), 288.0 / (bottom - top))
        full_w, full_h = image.width() * fit, image.height() * fit
        image_left = 120.0 - ((left + right) / 2) * fit
        image_top = 144.0 - ((top + bottom) / 2) * fit

        # The raster is twice the logical resolution and has room for soft falloff.
        pad, density = 56, 2
        canvas_w, canvas_h = (_WIDTH + pad * 2) * density, (_HEIGHT + pad * 2) * density
        mask = np.zeros((canvas_h, canvas_w), np.uint8)
        resized = cv2.resize(np.clip(emission * 255, 0, 255).astype(np.uint8),
                             (max(1, round(full_w * density)),
                              max(1, round(full_h * density))),
                             interpolation=cv2.INTER_AREA)
        x0 = round((image_left + pad) * density)
        y0 = round((image_top + pad) * density)
        x1, y1 = min(canvas_w, x0 + resized.shape[1]), min(canvas_h, y0 + resized.shape[0])
        sx0, sy0 = max(0, -x0), max(0, -y0)
        if x1 > max(0, x0) and y1 > max(0, y0):
            mask[max(0, y0):y1, max(0, x0):x1] = resized[sy0:sy0 + y1 - max(0, y0),
                                                         sx0:sx0 + x1 - max(0, x0)]

        layers = []
        for sigma in (2.5, 7.5, 18.0):
            # Red seams, optics, and the forehead filament each scatter light;
            # the helmet silhouette itself never becomes a glowing border.
            blurred = cv2.GaussianBlur(mask, (0, 0), sigma * density)
            rgba = np.empty((canvas_h, canvas_w, 4), np.uint8)
            rgba[:, :, 0], rgba[:, :, 1], rgba[:, :, 2] = 255, 24, 9
            rgba[:, :, 3] = blurred
            layers.append(_rgba(rgba))
        return tuple(layers), emission_image

    @staticmethod
    def _make_transition_layers(image):
        """Split the powered image into eye-first and remaining color passes."""
        rgba_image = image.convertToFormat(QImage.Format.Format_RGBA8888)
        bits = rgba_image.constBits()
        bits.setsize(rgba_image.sizeInBytes())
        pixels = np.frombuffer(bits, np.uint8).reshape(
            rgba_image.height(), rgba_image.bytesPerLine())
        active = pixels[:, :rgba_image.width() * 4].reshape(
            rgba_image.height(), rgba_image.width(), 4).copy()
        h, w = active.shape[:2]
        eye_mask = np.zeros((h, w), np.uint8)
        # These two feathered regions cover the opened optics and their immediate
        # red socket detail while leaving the central forehead for the later pass.
        for x in (.394, .596):
            cv2.ellipse(eye_mask, (round(x * w), round(.46 * h)),
                        (round(.085 * w), round(.050 * h)), 0, 0, 360,
                        255, -1, cv2.LINE_AA)
        eye_mask = cv2.GaussianBlur(eye_mask, (0, 0), 12).astype(np.float32) / 255.0
        original_alpha = active[:, :, 3].astype(np.float32)
        eyes = active.copy()
        body = active.copy()
        eyes[:, :, 3] = np.clip(original_alpha * eye_mask, 0, 255).astype(np.uint8)
        body[:, :, 3] = np.clip(original_alpha * (1.0 - eye_mask), 0, 255).astype(np.uint8)
        return _rgba(eyes), _rgba(body)

    @staticmethod
    def _make_mouth_layer(image):
        """Feather the opened-jaw reference into a localized lower-face overlay."""
        rgba_image = image.convertToFormat(QImage.Format.Format_RGBA8888)
        bits = rgba_image.constBits()
        bits.setsize(rgba_image.sizeInBytes())
        pixels = np.frombuffer(bits, np.uint8).reshape(
            rgba_image.height(), rgba_image.bytesPerLine())
        mouth = pixels[:, :rgba_image.width() * 4].reshape(
            rgba_image.height(), rgba_image.width(), 4).copy()
        h, w = mouth.shape[:2]
        region = np.zeros((h, w), np.uint8)
        points = np.array((
            (.386 * w, .735 * h), (.614 * w, .735 * h),
            (.618 * w, .865 * h), (.598 * w, .975 * h),
            (.402 * w, .975 * h), (.382 * w, .865 * h),
        ), np.int32)
        cv2.fillPoly(region, [points], 255, lineType=cv2.LINE_AA)
        region = cv2.GaussianBlur(region, (0, 0), 6).astype(np.float32) / 255.0
        mouth[:, :, 3] = np.clip(mouth[:, :, 3].astype(np.float32) * region,
                                 0, 255).astype(np.uint8)
        left, right = int(.36 * w), int(.64 * w)
        top, bottom = int(.70 * h), int(.99 * h)
        return _rgba(mouth[top:bottom, left:right])

    def glance(self, dx: float, dy: float, hold: float = 1.1) -> None:
        self._gtx, self._gty = _clamp(dx, -1, 1), _clamp(dy, -1, 1)
        self._glance_until = time.monotonic() + max(.1, float(hold))

    def flare(self, strength: float = 1.0) -> None:
        self._flare = max(self._flare, _clamp(strength))

    def articulate(self, amount: float = .65, hold: float = .35) -> None:
        self._manual_jaw = _clamp(amount)
        self._manual_until = self._t + _clamp(hold, 0, 5)

    def _mouth_step(self, dt, amp, live, shape, level, wide):
        """Consume one audible schedule frame, including consonant closures."""
        shape = _clamp(shape) if shape is not None else 1.0
        if level is not None:
            level = _clamp(level)
            self._voice_peak = max(level, self._voice_peak - dt * .55)
            ref = max(.18, self._voice_peak)
            strength = _clamp((level - .10 * ref) / (.90 * ref)) ** .85
        else:
            strength = _clamp((amp - .10) / .90) ** .65
        target = strength * shape ** .8 if live else 0.0
        if self._t < self._manual_until and self._mode not in ('muted', 'sleep'):
            target = self._manual_jaw
        tau = .022 if target > self._open else (.012 if live else .055)
        self._open += (target - self._open) * _rate(dt, tau)
        if self._open < .001:
            self._open = 0.0
        width = _clamp(wide, -1, 1) if live else 0.0
        self._wide += (width - self._wide) * _rate(dt, .035)

    def step(self, dt, amp, speaking=False, muted=False, state='', v_open=None,
             v_wide=0.0, v_level=None, v_seq=None, v_hop=.02, **_ignored):
        dt, amp = _clamp(dt or 0, 0, .1), _clamp(amp or 0)
        self._t += dt
        self._muted, self._speaking = bool(muted), bool(speaking)
        st = str(state or '').upper()
        previous = self._mode
        # Microphone mute is an input control, not a power state. Keep the
        # character online when the HUD reports MUTED; only explicit sleep/offline
        # states should retract its power and illumination.
        if st.startswith('ERR') or st in ('FAULT', 'FAILED'):
            mode = 'error'
        elif st in ('SLEEPING', 'STANDBY', 'OFFLINE', 'INITIALISING', 'INITIALIZING'):
            mode = 'sleep'
        elif speaking:
            mode = 'speaking'
        elif st in ('THINKING', 'PROCESSING'):
            mode = 'thinking'
        else:
            mode = 'listening' if st == 'LISTENING' else 'idle'
        self._mode = mode
        if mode in ('listening', 'idle', 'thinking'):
            # Start a fresh inhale as soon as speech ends or is interrupted,
            # rather than inheriting a phase that can look momentarily still.
            if previous == 'speaking' or previous in ('sleep', 'error'):
                self._breath_phase = -math.pi / 2
            self._breath_phase += dt * (2 * math.pi / 3.0)
        online_target = 0.0 if mode in ('sleep', 'muted', 'error') else 1.0
        if online_target > self._power_progress:
            self._power_progress = min(1.0, self._power_progress + dt / 1.05)
        elif online_target < self._power_progress:
            self._power_progress = max(0.0, self._power_progress - dt / .62)
        # Keep a low breathing halo while powered and waiting. Listening and
        # speaking retain their stronger glow; explicit sleep/offline stays dark.
        glow_target = (1.0 if mode in ('listening', 'speaking') else
                       .60 if mode in ('idle', 'thinking') else 0.0)
        glow_tau = .27 if glow_target > self._glow_level else .23
        self._glow_level += (glow_target - self._glow_level) * _rate(dt, glow_tau)
        speaking_target = 1.0 if mode == 'speaking' else 0.0
        speaking_tau = .105 if speaking_target > self._speaking_mix else .19
        self._speaking_mix += (speaking_target - self._speaking_mix) * _rate(dt, speaking_tau)
        live = speaking and mode not in ('muted', 'sleep')
        # None means no schedule; [] means this 20 ms audio frame was already
        # consumed. Replaying it would make articulation depend on render FPS.
        if self._t < self._manual_until and mode not in ('muted', 'sleep'):
            self._mouth_step(dt, amp, live, v_open, v_level, v_wide)
        elif not live:
            self._mouth_step(dt, amp, False, 0, 0, 0)
        elif v_seq is not None:
            hop = _clamp(v_hop, .001, .1)
            for level, openness, width in v_seq:
                self._mouth_step(hop, amp, live, openness, level, width)
        else:
            self._mouth_step(dt, amp, live, v_open, v_level, v_wide)
        level = _clamp(v_level) if v_level is not None else amp
        level_target = level if live else 0.0
        level_tau = .065 if level_target > self._lvl else .18
        self._lvl += (level_target - self._lvl) * _rate(dt, level_tau)
        mouth_tau = .025 if self._open > self._mouth_mix else .035
        self._mouth_mix += (self._open - self._mouth_mix) * _rate(dt, mouth_tau)
        if mode != previous and mode in ('listening', 'speaking', 'thinking', 'error'):
            self.flare(.20 if mode != 'error' else .5)
        self._flare *= math.exp(-dt / .16)
        target_eye = {'muted': .025, 'sleep': .06, 'idle': .72,
                      'listening': .86, 'speaking': .82 + .13 * self._lvl,
                      'thinking': .68, 'error': .83}[mode]
        if mode == 'thinking':
            target_eye += .025 * math.sin(self._t * 3.2)
        elif mode == 'error':
            target_eye += .08 * math.sin(self._t * 23) * math.sin(self._t * 11)
        else:
            target_eye += .008 * math.sin(self._t * 1.3)
        self._eye += (target_eye - self._eye) * _rate(dt, .12)
        aperture = {'sleep': .45, 'muted': .65, 'thinking': .89,
                    'error': .85, 'listening': 1.03, 'speaking': 1.01}.get(mode, 1.0)
        self._aperture += (aperture - self._aperture) * _rate(dt, .18)
        if self._t >= self._gaze_at:
            reach = .10 if mode != 'thinking' else .30
            self._idle_gaze = (self._rng.uniform(-reach, reach), self._rng.uniform(-.05, .05))
            self._gaze_at = self._t + self._rng.uniform(2.5, 5.0)
        deliberate = time.monotonic() < self._glance_until
        gx, gy = (self._gtx, self._gty) if deliberate else self._idle_gaze
        if mode in ('sleep', 'muted'):
            gx = gy = 0.0
        self._gx += (gx - self._gx) * _rate(dt, .11 if deliberate else .40)
        self._gy += (gy - self._gy) * _rate(dt, .11 if deliberate else .40)

    def _bake(self, scale):
        layers = {}
        for name, draw in (('skull', self._skull), ('jaw', self._jaw),
                           ('brow', self._brow), ('light', self._light)):
            image = _image(_WIDTH * scale, _HEIGHT * scale)
            p = QPainter(image)
            try:
                p.setRenderHint(QPainter.RenderHint.Antialiasing)
                p.scale(scale, scale)
                draw(p, _Relief(p, scale))
            finally:
                p.end()
            layers[name] = image
        return layers

    @staticmethod
    def _skull(p, m):
        for side in (-1, 1):
            flip = (lambda s: s) if side == -1 else _mirror
            m.plate(flip(_FIN), 1.5, (-side * .18, -.05), .95, bevel=.65)
        m.plate(_SKULL, 9, (0, -.04), .35, dark=True, bevel=1.1)
        # A few structural surfaces carry the likeness; no decorative scratches.
        for side in (-1, 1):
            flip = (lambda s: s) if side == -1 else _mirror
            m.plate(flip(_TEMPLE), 3.2, (-side * .25, -.08), .8)
            m.plate(flip(_SCALP), 7.2, (-side * .12, -.08), .76, bevel=1.05, facet=.65)
            m.plate(flip(_INNER_CROWN), 4.2, (-side * .16, -.15), .87, bevel=.6, facet=.45)
            m.plate(flip(_ARCH), 2.0, (-side * .16, -.20), .95, bevel=.6)
            m.plate(flip(_CREST), .9, (-side * .10, -.06), .82, bevel=.45)
            # Deep orbital and masseter wells remain almost black.
            p.fillPath(flip(_SOCKET), _mix(C.STEEL_D, C.BG, .75))
            m.plate(flip(_CHEEK_WELL), 3.5, (-side * .2, .1), .4, dark=True, bevel=.5)
            m.tube(flip(_path(('M', 55, 183),
                              ('C', 59, 202, 71, 222, 86, 230))), 1.7)
            m.plate(flip(_MANDIBLE_SIDE), 2.4, (-side * .26, .08), .85, bevel=.7)
            m.plate(flip(_MALAR), 2.7, (-side * .36, -.08), .93, bevel=.65, facet=.5)
            m.plate(flip(_ORBIT), .8, (-side * .18, .12), .75, bevel=.45)
            m.plate(flip(_NOSE_FLANK), 1.8, (-side * .30, .03), .7, dark=True, bevel=.45, facet=.3)
            # The underlying hinge is static; its piston attaches to the live jaw.
            x = 84 if side == -1 else 156
            g = QRadialGradient(QPointF(x - 1, 212), 5)
            g.setColorAt(0, QColor(C.STEEL_L))
            g.setColorAt(.4, QColor(C.GUN))
            g.setColorAt(1, QColor(C.STEEL_D))
            p.setPen(QPen(QColor(C.STEEL_D), .6))
            p.setBrush(g)
            p.drawEllipse(QPointF(x, 214), 2.2, 2.2)
        m.plate(_BRIDGE, 2.4, (-.06, -.04), .82, bevel=.45, facet=.25)
        m.seam(_path(('M', 120, 160), ('L', 120, 214)), .28)
        backing = _path(('M', 97, 224), ('L', 143, 224), ('L', 146, 269),
                        ('Q', 120, 278, 94, 269), ('Z',))
        p.fillPath(backing, QColor(C.STEEL_D))
        m.plate(_LIP, .9, (0, -.26), .7, bevel=.45)

    @staticmethod
    def _jaw(p, m):
        m.plate(_JAW, 2.7, (0, .03), .7, dark=True, bevel=.75)
        for side in (-1, 1):
            flip = (lambda s: s) if side == -1 else _mirror
            m.plate(flip(_JAW_WING), .8, (-side * .30, -.02), .83, bevel=.5)
        m.plate(_CHIN, 1.9, (-.05, .16), .8, bevel=.6)
        # Mechanical mouth interlocks follow the lip line, never human teeth.
        m.seam(_path(('M', 106, 234), ('Q', 120, 238, 134, 234)), .65)
        m.seam(_path(('M', 110, 254), ('L', 120, 258), ('L', 130, 254)), .4)
        m.seam(_path(('M', 120, 238), ('L', 120, 267)), .35)

    @staticmethod
    def _brow(p, m):
        for side in (-1, 1):
            flip = (lambda s: s) if side == -1 else _mirror
            m.plate(flip(_BROW), 1.2, (-side * .25, -.20), .7, dark=True, bevel=.4, shadow=1.0)
            p.save()
            p.setClipPath(flip(_SOCKET))
            shadow = flip(_path(('M', 47, 135), ('C', 62, 137, 82, 149, 98, 157)))
            for width, alpha in ((5, .12), (2.5, .3), (1, .65)):
                _stroke(p, shadow, with_alpha(C.STEEL_D, alpha), width)
            p.restore()

    @staticmethod
    def _light(p, m):
        red = QColor(C.PRI)
        for x, y, socket, lens, angle in _EYES:
            p.save()
            p.setClipPath(socket)
            g = QRadialGradient(QPointF(x, y), 22)
            g.setColorAt(0, with_alpha(red, .68))
            g.setColorAt(.35, with_alpha(red, .24))
            g.setColorAt(1, with_alpha(red, 0))
            p.fillRect(socket.boundingRect(), g)
            p.restore()
            spill = QRadialGradient(QPointF(x, y + 10), 15)
            spill.setColorAt(0, with_alpha(red, .10))
            spill.setColorAt(1, with_alpha(red, 0))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(spill)
            p.drawEllipse(QPointF(x, y + 10), 15, 6)
        # Reference's central fissure is a filament, not a large red light bar.
        center = _path(('M', 120, 10), ('L', 120, 83), ('L', 120, 94))
        _stroke(p, center, with_alpha(red, .16), 1.1)
        _stroke(p, center, with_alpha(red, .32), .3)

    def _eyes(self, p):
        base_opacity = p.opacity()
        intensity = _clamp(self._eye + self._flare * .20)
        p.save()
        try:
            p.setOpacity(base_opacity * intensity)
            p.drawImage(QRectF(0, 0, _WIDTH, _HEIGHT), self._layers['light'])
        finally:
            p.restore()
        for x, y, socket, lens, angle in _EYES:
            p.save()
            try:
                p.setClipPath(socket, Qt.ClipOperation.IntersectClip)
                p.setClipPath(lens, Qt.ClipOperation.IntersectClip)
                p.translate(x + self._gx * 1.65, y + self._gy * .7)
                p.rotate(angle)
                p.scale(1, self._aperture)
                red = QColor(C.PRI)
                p.setOpacity(base_opacity * intensity)
                g = QRadialGradient(QPointF(0, 0), 16)
                g.setColorAt(0, with_alpha(red, .8))
                g.setColorAt(.4, with_alpha(red, .28))
                g.setColorAt(1, with_alpha(red, 0))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(g)
                p.drawEllipse(QPointF(0, 0), 18, 7)
                slit = QPainterPath()
                slit.addEllipse(QRectF(-14, -3.25, 28, 6.5))
                p.fillPath(slit, red)
                core = QLinearGradient(0, -2.5, 0, 2.5)
                core.setColorAt(0, _mix(red, C.WHITE, .55))
                core.setColorAt(.5, _mix(red, C.WHITE, .93))
                core.setColorAt(1, red)
                p.setBrush(core)
                p.drawEllipse(QPointF(0, 0), 11.8, 2.2)
                # Small lens assembly sits inside a narrow emissive blade.
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(_mix(red, C.WHITE, .7), .45))
                p.drawEllipse(QPointF(0, 0), 3, 3)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(with_alpha(C.STEEL_D, .65))
                p.drawEllipse(QPointF(0, 0), .9, 1.3)
                if self._flare > .02 and self._mode not in ('muted', 'sleep'):
                    p.setOpacity(base_opacity * self._flare * .38)
                    _stroke(p, _path(('M', -20, 0), ('L', 20, 0)),
                            _mix(red, C.WHITE, .55), .45)
            finally:
                p.restore()

    def _linkages(self, p, drop):
        for side in (-1, 1):
            fixed = QPointF(120 + side * 36, 214)
            moving = QPointF(120 + side * (18 + self._wide * .35), 251 + drop)
            g = QLinearGradient(fixed, moving)
            g.setColorAt(0, QColor(C.GUN))
            g.setColorAt(.25, QColor(C.STEEL_H))
            g.setColorAt(.48, QColor(C.STEEL))
            g.setColorAt(1, QColor(C.STEEL_D))
            p.setPen(QPen(QColor(C.STEEL_D), 2.5))
            p.drawLine(fixed, moving)
            p.setPen(QPen(g, 1.4))
            p.drawLine(fixed, moving)
            joint = fixed + (moving - fixed) * .48
            p.setPen(QPen(QColor(C.GUN), 2.2))
            p.drawLine(fixed, joint)

    def _paint_atmospheric_glow(self, p: QPainter) -> None:
        """Scatter the powered image's red emitters into a layered soft halo."""
        if not self._glow_layers or self._glow_level < .002:
            return
        breath = .5 + .5 * math.sin(self._breath_phase)
        listen_radius = .93 + .14 * breath
        listen_intensity = .72 + .56 * breath
        voice_drive = .25 + .75 * (_clamp(self._lvl) ** .72)
        # Speaking follows the broad, bright crimson aura in the supplied
        # recording; the amplitude still shapes both its size and strength.
        speak_radius = 1.02 + .14 * voice_drive
        speak_intensity = 1.30 + .70 * voice_drive
        blend = _clamp(self._speaking_mix)
        radius = listen_radius + (speak_radius - listen_radius) * blend
        intensity = listen_intensity + (speak_intensity - listen_intensity) * blend
        # Only the glow layers are enlarged. The helmet itself is drawn afterward
        # at a fixed rect, so no character scaling or motion is introduced.
        base_opacity = p.opacity()
        p.save()
        try:
            p.translate(120, 144)
            p.scale(radius, radius)
            p.translate(-120, -144)
            # A broad, soft atmospheric halo makes the quiet-state breath
            # visible beyond the helmet silhouette. Its radius and opacity
            # follow the same inhale/exhale cycle; the existing emitter masks
            # below keep the red spill tied to the armor details.
            quiet_mix = 1.0 - .82 * blend
            halo_alpha = int((10 + 20 * breath) * self._glow_level * quiet_mix)
            halo = QRadialGradient(QPointF(120, 144), 174)
            halo.setColorAt(0.0, QColor(255, 12, 5, int(halo_alpha * .18)))
            halo.setColorAt(.48, QColor(255, 16, 7, int(halo_alpha * .60)))
            halo.setColorAt(.76, QColor(255, 12, 5, halo_alpha))
            halo.setColorAt(1.0, QColor(255, 8, 3, 0))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(halo)
            p.drawEllipse(QPointF(120, 144), 164, 190)
            p.setOpacity(base_opacity * self._glow_level)
            # Broad atmospheric haze first, followed by the closer concentrated spill.
            listening_alpha = (.055, .11, .19)
            speaking_alpha = (.09 + .15 * voice_drive,
                              .07 + .12 * voice_drive,
                              .05 + .09 * voice_drive)
            boot = _smoothstep(self._power_progress)
            radius *= .92 + .08 * boot
            p.setOpacity(base_opacity * self._glow_level * boot)
            for layer, listen_alpha, speak_alpha in zip(
                    reversed(self._glow_layers), listening_alpha, speaking_alpha):
                alpha = listen_alpha + (speak_alpha - listen_alpha) * blend
                p.setOpacity(base_opacity * self._glow_level * boot * alpha * intensity)
                p.drawImage(QRectF(-56, -56, 352, 400), layer)
        finally:
            p.restore()

    def _paint_emission(self, p: QPainter) -> None:
        """Lift only the image's existing red/orange emitters during activity."""
        if self._emission_image.isNull():
            return
        drive = _clamp(self._lvl) ** .72
        breath = .75 + .50 * (.5 + .5 * math.sin(self._breath_phase))
        resting_energy = .16 * self._glow_level * breath
        strength = self._power_progress * (
            resting_energy + self._speaking_mix * (.32 + .58 * drive))
        if strength < .002:
            return
        p.save()
        try:
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Screen)
            p.setOpacity(p.opacity() * strength)
            p.drawImage(self._reference_target, self._emission_image)
        finally:
            p.restore()

    def _paint_eye_energy(self, p: QPainter) -> None:
        """Add a synchronized fire-red bloom to the existing eye lenses."""
        if self._reference_image.isNull() or self._glow_level < .01:
            return
        breath = .5 + .5 * math.sin(self._breath_phase)
        quiet = self._glow_level * (.22 + .55 * breath)
        voice = self._speaking_mix * (.34 + .66 * _clamp(self._lvl) ** .72)
        strength = _clamp(max(quiet, voice))
        if strength < .01:
            return

        rect = self._reference_target
        eye_y = rect.y() + rect.height() * .46
        eye_rx = rect.width() * .115
        # The source eyes are narrow, so compress the radial bloom vertically
        # to follow the lens shape without painting over the surrounding brow.
        base_opacity = p.opacity()
        p.save()
        try:
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Screen)
            for fraction in (.394, .606):
                x = rect.x() + rect.width() * fraction
                p.save()
                try:
                    p.translate(x, eye_y)
                    p.scale(1.0, .56)
                    glow = QRadialGradient(QPointF(0, 0), eye_rx)
                    glow.setColorAt(0.0, QColor(255, 130, 42, int(74 * strength)))
                    glow.setColorAt(.30, QColor(255, 54, 12, int(92 * strength)))
                    glow.setColorAt(.68, QColor(255, 24, 5, int(48 * strength)))
                    glow.setColorAt(1.0, QColor(255, 12, 2, 0))
                    p.setOpacity(base_opacity)
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(glow)
                    p.drawEllipse(QPointF(0, 0), eye_rx, eye_rx)
                finally:
                    p.restore()
        finally:
            p.restore()

    def paint(self, p: QPainter, cx: float, cy: float, r: float,
              main, acc, bg) -> None:
        r = float(r)
        if not math.isfinite(r) or r < 8:
            return
        if not self._reference_image.isNull():
            image = self._reference_image
            p.save()
            try:
                p.setRenderHint(QPainter.RenderHint.Antialiasing)
                p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
                p.translate(float(cx), float(cy) - r)
                p.scale(r / 100, r / 100)
                # Match the procedural avatar's centered camera plane. The
                # image and its halos are authored around local x=120.
                p.translate(-_CENTER, 0)
                self._paint_atmospheric_glow(p)
                p.drawImage(self._reference_target, image)
                eye_progress = _smoothstep(self._power_progress / .23)
                body_progress = _smoothstep((self._power_progress - .055) / .945)
                if body_progress > .001:
                    p.save()
                    try:
                        p.setOpacity(body_progress)
                        p.drawImage(self._reference_target, self._body_overlay)
                    finally:
                        p.restore()
                if eye_progress > .001:
                    p.save()
                    try:
                        p.setOpacity(eye_progress)
                        p.drawImage(self._reference_target, self._eyes_overlay)
                    finally:
                        p.restore()
                self._paint_emission(p)
                self._paint_eye_energy(p)
                mouth_progress = _smoothstep(self._power_progress)
                if len(self._mouth_frames) >= 2 and mouth_progress > .002:
                    # The amplitude signal selects among registered articulation
                    # poses. Cross-fading only adjacent, localized jaw frames
                    # avoids the broad double-image ghost from blending 0% and
                    # 100% mouth artwork over the whole lower face.
                    frame_position = _clamp(self._mouth_mix) * (len(self._mouth_frames) - 1)
                    frame_index = min(int(frame_position), len(self._mouth_frames) - 2)
                    frame_mix = _smoothstep(frame_position - frame_index)
                    p.save()
                    try:
                        for frame, weight in (
                                (self._mouth_frames[frame_index], 1.0 - frame_mix),
                                (self._mouth_frames[frame_index + 1], frame_mix)):
                            if weight <= .002:
                                continue
                            p.setOpacity(mouth_progress * weight)
                            p.drawImage(self._mouth_frame_rect, frame)
                    finally:
                        p.restore()
            finally:
                p.restore()
            return
        t = p.deviceTransform()
        physical = max(math.hypot(t.m11(), t.m12()), math.hypot(t.m21(), t.m22()))
        scale = max(2, min(5, math.ceil(r / 100 * physical * 1.25)))
        palette = tuple(QColor(getattr(C, k)).rgba() for k in
                        ('STEEL_D', 'GUN', 'STEEL', 'STEEL_L', 'STEEL_H', 'WHITE', 'PRI', 'BG'))
        key = (scale, palette)
        if key != self._cache_key:
            layers = self._bake(scale)
            self._layers, self._cache_key = layers, key
        p.save()
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            p.translate(float(cx), float(cy) - r)
            p.scale(r / 100, r / 100)
            p.translate(-_CENTER + self._gx * .30, self._gy * .12)
            rect = QRectF(0, 0, _WIDTH, _HEIGHT)
            p.drawImage(rect, self._layers['skull'])
            angle = self._open * math.radians(13)
            drop = math.sin(angle) * 28
            self._linkages(p, drop)
            p.save()
            try:
                p.translate(120, 230 + drop)
                p.scale(1 + self._wide * .008, math.cos(angle))
                p.translate(-120, -230)
                p.drawImage(rect, self._layers['jaw'])
            finally:
                p.restore()
            self._eyes(p)
            p.drawImage(rect, self._layers['brow'])
        finally:
            p.restore()
