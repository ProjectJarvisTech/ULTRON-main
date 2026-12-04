
"""Parametric, component-based Ultron armor and CPU triangle renderer.

All geometry is authored in a symmetric head-local coordinate system. Parts are
independent meshes with pivots and local rotations; the CPU rasterizer uses a
per-pixel z-buffer, interpolated normals, directional studio lights, metallic
specular response, and emissive bloom. No reference artwork is loaded.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import cv2
import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import (QColor, QImage, QLinearGradient, QPainterPath, QPen,
                         QRadialGradient)


@dataclass(frozen=True)
class Material:
    color: tuple[float, float, float]
    metal: float = 0.82
    roughness: float = 0.26
    emission: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass
class Mesh:
    vertices: np.ndarray
    triangles: np.ndarray
    normals: np.ndarray


@dataclass
class Part:
    name: str
    mesh: Mesh
    material: Material
    pivot: np.ndarray = field(default_factory=lambda: np.zeros(3, np.float32))
    translation: np.ndarray = field(default_factory=lambda: np.zeros(3, np.float32))
    rotation: np.ndarray = field(default_factory=lambda: np.zeros(3, np.float32))


GUN = Material((0.075, 0.090, 0.115), .88, .30)
DARK = Material((0.025, 0.032, 0.045), .74, .34)
STEEL = Material((0.43, 0.49, 0.55), .91, .23)
CHROME = Material((0.70, 0.76, 0.81), .96, .15)
EDGE = Material((0.22, 0.28, 0.34), .92, .19)
RED = Material((0.94, 0.075, 0.018), .40, .19, (1.0, .025, .004))
HOT = Material((1.0, .44, .16), .22, .16, (1.0, .18, .035))
WHITE_HOT = Material((1.0, .80, .58), .12, .12, (1.0, .52, .22))


def _mesh(vertices, triangles) -> Mesh:
    v = np.asarray(vertices, dtype=np.float32)
    f = np.asarray(triangles, dtype=np.int32)
    n = np.zeros_like(v, dtype=np.float32)
    if len(f):
        cross = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        for k in range(3):
            np.add.at(n, f[:, k], cross)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)
    return Mesh(v, f, n)


def _plate(points, z, depth=.10, dome=.10) -> Mesh:
    """A closed, beveled convex armor plate with a shallow crowned face."""
    p = np.asarray(points, dtype=np.float32)
    area2 = float(np.sum(p[:,0] * np.roll(p[:,1], -1)
                         - np.roll(p[:,0], -1) * p[:,1]))
    if area2 < 0:
        p = p[::-1].copy()
    center = p.mean(axis=0)
    count = len(p)
    verts = []
    # The crown is raised toward its center; separate rings make bevels real
    # geometry and keep each armor component independently replaceable.
    rings = ((1.0, z), (.94, z + dome * .35), (.66, z + dome * .82))
    for scale, rz in rings:
        for x, y in p:
            q = center + (np.array([x, y], np.float32) - center) * scale
            verts.append((q[0], q[1], rz))
    front_center = len(verts)
    verts.append((center[0], center[1], z + dome))
    back_start = len(verts)
    verts.extend((x, y, z - depth) for x, y in p)
    back_center = len(verts)
    verts.append((center[0], center[1], z - depth))

    faces = []
    for ring in range(2):
        a0, a1 = ring * count, (ring + 1) * count
        for i in range(count):
            j = (i + 1) % count
            faces.extend(((a0+i, a0+j, a1+j), (a0+i, a1+j, a1+i)))
    last = 2 * count
    for i in range(count):
        faces.append((last+i, last+(i+1) % count, front_center))
        # front bevel to back wall
        faces.extend(((i, back_start+i, back_start+(i+1) % count),
                      (i, back_start+(i+1) % count, (i+1) % count)))
        faces.append((back_start+i, back_center, back_start+(i+1) % count))
    return _mesh(verts, faces)


def _tube(points, radius=.035, sides=10) -> Mesh:
    """Swept, rounded metal rail following a curved 3D path."""
    path = np.asarray(points, dtype=np.float32)
    verts = []
    for i, point in enumerate(path):
        tangent = path[min(i + 1, len(path)-1)] - path[max(i - 1, 0)]
        tangent /= max(float(np.linalg.norm(tangent)), 1e-8)
        across = np.array([-tangent[1], tangent[0], 0.0], np.float32)
        across /= max(float(np.linalg.norm(across)), 1e-8)
        up = np.cross(tangent, across)
        up /= max(float(np.linalg.norm(up)), 1e-8)
        for j in range(sides):
            a = 2 * math.pi * j / sides
            v = point + radius * (math.cos(a) * across + math.sin(a) * up)
            verts.append(v)
    faces = []
    for i in range(len(path) - 1):
        for j in range(sides):
            a, b = i*sides+j, i*sides+(j+1) % sides
            c, d = (i+1)*sides+(j+1) % sides, (i+1)*sides+j
            faces.extend(((a, b, c), (a, c, d)))
    return _mesh(verts, faces)


def _mirror(points):
    return [(-x, y) for x, y in reversed(points)]


def _rotation(rx, ry, rz):
    sx, cx = math.sin(rx), math.cos(rx)
    sy, cy = math.sin(ry), math.cos(ry)
    sz, cz = math.sin(rz), math.cos(rz)
    mx = np.array(((1, 0, 0), (0, cx, -sx), (0, sx, cx)), np.float32)
    my = np.array(((cy, 0, sy), (0, 1, 0), (-sy, 0, cy)), np.float32)
    mz = np.array(((cz, -sz, 0), (sz, cz, 0), (0, 0, 1)), np.float32)
    return mz @ my @ mx


class UltronModel:
    """Symmetric mechanical head assembled from separately posed mesh parts."""

    SPAN = 2.90
    JAW_PIVOT = (0.0, -0.66, 0.18)

    def __init__(self):
        self.parts: list[Part] = []
        self._cache_key = None
        self._cache_image = None
        self._build()
        self._base_materials = {part.name: part.material for part in self.parts}

    def _add_plate(self, name, points, z, material, depth=.10, dome=.10,
                   pivot=None):
        mesh = _plate(points, z, depth, dome)
        if pivot is None:
            pivot = mesh.vertices.mean(axis=0)
        self.parts.append(Part(name, mesh, material, np.asarray(pivot, np.float32)))

    def _add_symmetric(self, name, points, z, material, depth=.10, dome=.10,
                       pivot=(0, 0, 0)):
        self._add_plate(name + "_L", points, z, material, depth, dome, pivot)
        self._add_plate(name + "_R", _mirror(points), z, material, depth, dome,
                        (-pivot[0], pivot[1], pivot[2]))

    def _add_tube(self, name, points, radius, material, sides=10, pivot=None):
        mesh = _tube(points, radius, sides)
        if pivot is None:
            pivot = mesh.vertices.mean(axis=0)
        self.parts.append(Part(name, mesh, material, np.asarray(pivot, np.float32)))

    def set_jaw_angle(self, angle: float):
        """Pose the lower mandible and its attached chin details about the hinge."""
        for part in self.parts:
            if part.name in {"lower_jaw", "pointed_chin", "chin_keel", "jaw_seam"}:
                part.rotation[0] = float(angle)
        self._cache_key = None

    def _build(self):
        # Deep central chassis gives the plates a continuous shadowed backing.
        shell = [(-.52,1.30),(-.78,1.12),(-.96,.73),(-1.02,.24),
                 (-.94,-.38),(-.73,-.88),(-.45,-1.20),(0,-1.34),
                 (.45,-1.20),(.73,-.88),(.94,-.38),(1.02,.24),
                 (.96,.73),(.78,1.12),(.52,1.30)]
        self._add_plate("cranial_chassis", shell, -.10, GUN, .28, .14)

        # Swept curved side fins and inner temple rails.
        rail = [(.78,1.20,-.02),(.94,1.02,.02),(1.04,.70,.06),
                (1.07,.30,.10),(1.02,-.18,.14),(.90,-.60,.17),
                (.72,-.94,.14)]
        self._add_tube("side_extension_L", rail, .080, CHROME, 12)
        self._add_tube("side_extension_R", [(-x,y,z) for x,y,z in rail[::-1]], .080, CHROME, 12)
        inner_rail = [(.71,1.04,.07),(.84,.73,.12),(.86,.36,.16),
                      (.76,.03,.21),(.68,-.30,.22)]
        self._add_tube("temple_rail_L", inner_rail, .027, EDGE, 10)
        self._add_tube("temple_rail_R", [(-x,y,z) for x,y,z in inner_rail[::-1]], .027, EDGE, 10)

        # Crown plates: angular swept surfaces, mirrored around the forehead.
        crown = [(.075,1.31),(.42,1.29),(.70,1.08),(.80,.79),
                 (.68,.60),(.50,.77),(.32,.99),(.11,1.10)]
        self._add_symmetric("crown_shell", crown, .12, CHROME, .12, .13)
        brow_arch = [(.12,.99),(.34,.98),(.58,.80),(.69,.57),
                     (.57,.46),(.43,.65),(.25,.80),(.11,.84)]
        self._add_symmetric("brow_arch", brow_arch, .27, STEEL, .10, .10)
        temple = [(.67,.94),(.83,.73),(.88,.34),(.75,.13),
                  (.64,.38),(.70,.63)]
        self._add_symmetric("temple_armor", temple, .16, EDGE, .12, .09)

        # The vertical forehead emitter is mounted in a raised metallic channel.
        self._add_plate("forehead_channel", [(-.105,1.32),(.105,1.32),
                          (.095,.76),(0,.60),(-.095,.76)], .34, DARK, .13, .05)
        self._add_plate("forehead_red_emitter", [(-.043,1.29),(.043,1.29),
                          (.038,.82),(0,.70),(-.038,.82)], .49, RED, .04, .025)
        self._add_plate("forehead_hot_core", [(-.014,1.26),(.014,1.26),
                          (.014,.91),(0,.84),(-.014,.91)], .54, WHITE_HOT, .025, .012)

        # Deep eye sockets, raised angular brows, and narrow incandescent lenses.
        socket = [(.14,.47),(.30,.57),(.51,.53),(.78,.35),
                  (.62,.19),(.39,.17),(.19,.28)]
        self._add_symmetric("eye_socket", socket, .36, DARK, .12, .035,
                            pivot=(-.45,.36,.36))
        eye_rim = [(.20,.39),(.35,.49),(.53,.46),(.70,.34),
                   (.57,.27),(.38,.26)]
        self._add_symmetric("eye_bezel", eye_rim, .49, EDGE, .06, .025,
                            pivot=(-.45,.36,.49))
        lens = [(.235,.365),(.37,.445),(.52,.420),(.665,.345),
                (.555,.318),(.40,.317)]
        self._add_symmetric("eye_emitter", lens, .565, RED, .035, .016,
                            pivot=(-.45,.36,.565))
        core = [(.31,.36),(.405,.407),(.51,.397),(.595,.35),
                (.505,.345),(.40,.344)]
        self._add_symmetric("eye_hot_core", core, .605, HOT, .025, .010,
                            pivot=(-.45,.36,.605))

        # Central nose bridge and sharp cheek armor, layered above the chassis.
        bridge = [(0,.72),(.13,.53),(.12,.10),(.20,-.22),
                  (.12,-.39),(0,-.32),(-.12,-.39),(-.20,-.22),
                  (-.12,.10),(-.13,.53)]
        self._add_plate("nose_bridge", bridge, .39, CHROME, .13, .13)
        flank = [(.13,.31),(.28,.47),(.46,.43),(.66,.24),
                 (.57,-.13),(.39,-.38),(.23,-.53),(.15,-.23)]
        self._add_symmetric("nose_flank", flank, .31, STEEL, .13, .09)
        cheek = [(.53,.20),(.78,.35),(.88,.08),(.79,-.39),
                 (.58,-.70),(.38,-.52),(.25,-.24)]
        self._add_symmetric("cheek_plate", cheek, .32, CHROME, .14, .18)
        cheek_inset = [(.54,.02),(.70,.09),(.71,-.25),(.56,-.48),
                       (.43,-.40),(.37,-.21)]
        self._add_symmetric("cheek_inset", cheek_inset, .43, STEEL, .08, .12)
        jaw_hinge_trim = [(.69,-.31),(.82,-.21),(.79,-.52),(.60,-.75),
                          (.52,-.62)]
        self._add_symmetric("jaw_hinge_trim", jaw_hinge_trim, .36, STEEL, .09, .08)

        # Mouth aperture remains a static mechanical seam in this idle phase.
        aperture = [(-.30,-.62),(.30,-.62),(.24,-.68),(0,-.71),(-.24,-.68)]
        muzzle = [(-.42,-.51),(-.23,-.56),(0,-.59),(.23,-.56),
                  (.42,-.51),(.32,-.75),(0,-.80),(-.32,-.75)]
        self._add_plate("upper_muzzle", muzzle, .40, STEEL, .12, .075)
        self._add_plate("mouth_aperture", aperture, .48, DARK, .08, .012)

        # Lower mandible is one independent mesh component on a real hinge pivot.
        jaw = [(-.60,-.62),(-.36,-.70),(-.27,-.78),(0,-.84),
               (.27,-.78),(.36,-.70),(.60,-.62),(.48,-1.02),
               (.28,-1.26),(0,-1.39),(-.28,-1.26),(-.48,-1.02)]
        self._add_plate("lower_jaw", jaw, .30, STEEL, .15, .12,
                        pivot=self.JAW_PIVOT)
        chin = [(-.27,-1.17),(0,-1.40),(.27,-1.17),(.20,-.97),
                (0,-1.02),(-.20,-.97)]
        self._add_plate("pointed_chin", chin, .47, CHROME, .11, .10,
                        pivot=self.JAW_PIVOT)
        chin_keel = [(0,-1.32),(.055,-1.12),(0,-.99),(-.055,-1.12)]
        self._add_plate("chin_keel", chin_keel, .59, EDGE, .04, .045,
                        pivot=self.JAW_PIVOT)
        jaw_seam = [(-.34,-.80),(-.22,-.84),(0,-.87),(.22,-.84),(.34,-.80)]
        self._add_plate("jaw_seam", jaw_seam, .53, DARK, .035, .012,
                        pivot=self.JAW_PIVOT)

        # Small silver cheek fasteners are shallow cylinders in their own meshes.
        for side in (-1, 1):
            x = side * .72
            self._add_plate(f"hinge_boss_{side}", [(x-.06,-.57),(x,-.52),
                              (x+.06,-.57),(x,-.64)], .53, CHROME, .05, .035)

    def set_rotation(self, name: str, x=0.0, y=0.0, z=0.0):
        """Set a named component's local Euler rotation in radians."""
        for part in self.parts:
            if part.name == name:
                part.rotation[:] = (x, y, z)
                self._cache_key = None
                return
        raise KeyError(name)

    def set_emissive_intensity(self, name: str, intensity: float):
        """Dim or brighten one eye/forehead emitter independently."""
        from dataclasses import replace
        intensity = max(0.0, min(4.0, float(intensity)))
        for part in self.parts:
            if part.name == name:
                base = self._base_materials[name]
                part.material = replace(
                    base, emission=tuple(c*intensity for c in base.emission))
                self._cache_key = None
                return
        raise KeyError(name)

    def set_translation(self, name: str, x=0.0, y=0.0, z=0.0):
        """Set a named component's local translation."""
        for part in self.parts:
            if part.name == name:
                part.translation[:] = (x, y, z)
                self._cache_key = None
                return
        raise KeyError(name)

    def _background(self, w, h):
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx = (xx - (w-1)*.5) / max(1, w*.5)
        ny = (yy - (h-1)*.5) / max(1, h*.5)
        vignette = np.clip(1.0 - .76*(nx*nx + ny*ny), .06, 1.0)
        red_wash = np.exp(-((nx/.72)**2 + (ny/.68)**2)) * .045
        out = np.empty((h, w, 3), np.float32)
        out[:] = np.array((.018, .014, .017), np.float32)
        out *= vignette[:, :, None]
        out[:, :, 0] += red_wash
        out[:, :, 2] += red_wash * .20

        # Fine, deterministic electrical filaments in the negative space around
        # the mask. They are part of the rendered scene, never a bitmap asset.
        for side in (-1, 1):
            for i in range(4):
                x = int(w * (0.10 + i * .035))
                y = int(h * (.18 + i * .19))
                if side > 0:
                    x = w - 1 - x
                dx = max(2, int(w * (.018 + (i % 2) * .008)))
                dy = max(3, int(h * (.025 + (i % 3) * .009)))
                color = (0.15 + .025 * (i % 2), .012, .010)
                cv2.line(out, (x, y), (x + side * dx, y - dy), color, 1,
                         cv2.LINE_AA)
                if i in (0, 3):
                    cv2.circle(out, (x, y), 1, (0.28, .028, .018), -1,
                               cv2.LINE_AA)
        return out, np.zeros((h, w, 3), np.float32), np.full((h, w), np.inf, np.float32)

    @staticmethod
    def _shade_image(background, normals, albedos, metals, roughness, emission):
        """Vectorized metallic shading from the final, depth-tested G-buffer."""
        norm = np.linalg.norm(normals, axis=2, keepdims=True)
        geometry = norm[:, :, 0] > 1e-6
        n = normals / np.maximum(norm, 1e-6)
        view = np.array((0.0, 0.0, 1.0), np.float32)
        lights = (
            (np.array((-.50,.66,.56),np.float32), np.array((1.0,.92,.82),np.float32), 1.15),
            (np.array((.62,.23,.75),np.float32), np.array((.70,.82,1.0),np.float32), .75),
            (np.array((-.78,-.12,.48),np.float32), np.array((1.0,.18,.10),np.float32), .46),
            (np.array((.06,-.78,.62),np.float32), np.array((.72,.78,.86),np.float32), .34),
        )
        albedo_lin = np.power(np.clip(albedos, 0, 1), 2.2)
        metal = metals[:, :, None]
        rough = roughness[:, :, None]
        diffuse = np.zeros_like(normals)
        sharp_spec = np.zeros_like(normals)
        broad_spec = np.zeros_like(normals)
        f0 = .045*(1-metal) + albedo_lin*metal
        sharp_power = 24.0 + (1.0-rough)**2 * 190.0
        broad_power = 7.0 + (1.0-rough)**2 * 34.0
        for direction, light_color, strength in lights:
            direction /= np.linalg.norm(direction)
            ndl = np.maximum(0.0, np.sum(n*direction, axis=2, keepdims=True))
            half = direction + view
            half /= np.linalg.norm(half)
            ndh = np.maximum(0.0, np.sum(n*half, axis=2, keepdims=True))
            diffuse += ndl * light_color * strength
            sharp_spec += (ndh ** sharp_power) * light_color * strength
            broad_spec += (ndh ** broad_power) * light_color * strength

        ambient = .065 + .035*np.maximum(n[:, :, 1:2], 0.0)
        environment = .16 + .34*np.maximum(n[:, :, 2:3], 0.0)
        # A simple studio-strip environment response gives the chrome long,
        # readable reflections instead of a flat diffuse silver finish.
        nx, ny = n[:, :, 0:1], n[:, :, 1:2]
        left_strip = np.exp(-((nx + .48) / .12) ** 2) * (0.46 + .34*np.maximum(ny, 0))
        right_strip = np.exp(-((nx - .52) / .10) ** 2) * (0.36 + .24*np.maximum(-ny, 0))
        crown_strip = np.exp(-((ny - .82) / .16) ** 2) * .40
        environment += metal * (left_strip + right_strip + crown_strip)
        lit = albedo_lin * (ambient + diffuse*(.08 + .12*(1-metal)))
        lit += f0 * (environment + broad_spec*.42 + sharp_spec*1.30)
        lit += emission
        lit = np.power(np.clip(lit, 0.0, 1.0), 1/2.2)
        return np.where(geometry[:, :, None], lit, background)

    def _raster_triangle(self, albedos, metals, roughness, normalbuf,
                         emission, zbuf, pts, norms, material):
        h, w = zbuf.shape
        x0, y0 = pts[0, :2]
        x1, y1 = pts[1, :2]
        x2, y2 = pts[2, :2]
        minx = max(0, int(math.floor(min(x0,x1,x2))))
        maxx = min(w-1, int(math.ceil(max(x0,x1,x2))))
        miny = max(0, int(math.floor(min(y0,y1,y2))))
        maxy = min(h-1, int(math.ceil(max(y0,y1,y2))))
        if minx > maxx or miny > maxy:
            return
        den = (y1-y2)*(x0-x2) + (x2-x1)*(y0-y2)
        if abs(float(den)) < 1e-7:
            return
        yy, xx = np.mgrid[miny:maxy+1, minx:maxx+1].astype(np.float32)
        a = ((y1-y2)*(xx-x2) + (x2-x1)*(yy-y2)) / den
        b = ((y2-y0)*(xx-x2) + (x0-x2)*(yy-y2)) / den
        c = 1.0 - a - b
        inside = (a >= -1e-4) & (b >= -1e-4) & (c >= -1e-4)
        if not inside.any():
            return
        z = a*pts[0,2] + b*pts[1,2] + c*pts[2,2]
        zs = zbuf[miny:maxy+1, minx:maxx+1]
        visible = inside & (z < zs)
        if not visible.any():
            return
        normal = (a[:,:,None]*norms[0] + b[:,:,None]*norms[1]
                  + c[:,:,None]*norms[2])
        normal /= np.maximum(np.linalg.norm(normal, axis=2, keepdims=True), 1e-6)
        nr = normalbuf[miny:maxy+1, minx:maxx+1]
        ar = albedos[miny:maxy+1, minx:maxx+1]
        mr = metals[miny:maxy+1, minx:maxx+1]
        rr = roughness[miny:maxy+1, minx:maxx+1]
        er = emission[miny:maxy+1, minx:maxx+1]
        nr[visible] = normal[visible]
        ar[visible] = material.color
        mr[visible] = material.metal
        rr[visible] = material.roughness
        er[visible] = material.emission
        zs[visible] = z[visible]

    def render(self, width: int, height: int, yaw=0.0, pitch=0.0) -> QImage:
        width, height = max(64, int(width)), max(64, int(height))
        key = (width, height, round(yaw,4), round(pitch,4),
               tuple((p.name, tuple(np.round(p.rotation,4)),
                      tuple(np.round(p.translation,4)), p.material)
                     for p in self.parts))
        if key == self._cache_key and self._cache_image is not None:
            return self._cache_image
        background, emission, zbuf = self._background(width, height)
        normalbuf = np.zeros((height,width,3), np.float32)
        albedos = np.zeros((height,width,3), np.float32)
        metals = np.zeros((height,width), np.float32)
        roughness = np.ones((height,width), np.float32)
        cam = 5.2
        focal = 5.2
        scale = min(width / 2.55, height / 3.30)
        cx, cy = (width-1)*.5, (height-1)*.5
        camera_rot = _rotation(pitch, yaw, 0.0)

        for part in self.parts:
            local_rot = _rotation(*part.rotation)
            v = (part.mesh.vertices - part.pivot) @ local_rot.T + part.pivot + part.translation
            n = part.mesh.normals @ local_rot.T
            v = v @ camera_rot.T
            n = n @ camera_rot.T
            depth = cam - v[:,2]
            valid = depth > .1
            if not valid.all():
                continue
            factor = focal / depth
            screen = np.column_stack((cx + v[:,0]*factor*scale*1.06,
                                      cy - v[:,1]*factor*scale,
                                      depth)).astype(np.float32)
            for tri in part.mesh.triangles:
                points = screen[tri]
                face = np.cross(v[tri[1]]-v[tri[0]], v[tri[2]]-v[tri[0]])
                # Discard back faces; this also prevents rear plate surfaces
                # from adding light through the visible front.
                if float(face[2]) <= 0:
                    continue
                self._raster_triangle(albedos, metals, roughness, normalbuf,
                                      emission, zbuf, points, n[tri], part.material)

        color = self._shade_image(background, normalbuf, albedos, metals,
                                  roughness, emission)
        # Red lenses tint the adjacent chrome as well as the air around them.
        spill = cv2.GaussianBlur(emission[:, :, 0], (0, 0),
                                 max(1.0, width * .032))
        color[:, :, 0] = np.clip(color[:, :, 0] + spill * .38, 0, 1)
        color[:, :, 1] = np.clip(color[:, :, 1] + spill * .018, 0, 1)
        # Bloom is derived only from visible emissive geometry. The source
        # emitters remain sharp; a broad, restrained red spill supplies glow.
        bloom = cv2.GaussianBlur(emission, (0,0), max(1.2, width*.022))
        color = np.clip(color + bloom*.62, 0.0, 1.0)
        rgba = np.empty((height,width,4), np.uint8)
        rgba[:,:,:3] = (np.clip(color,0,1)*255).astype(np.uint8)
        rgba[:,:,3] = 255
        qimg = QImage(rgba.data, width, height, width*4,
                      QImage.Format.Format_RGBA8888).copy()
        self._cache_key, self._cache_image = key, qimg
        return qimg

    def paint(self, painter, cx: float, cy: float, r: float, *, mode='idle',
              phase=0.0, eye_intensity=.72, voice=0.0, jaw_open=0.0,
              flare=0.0, gaze=(0.0, 0.0)):
        """Paint the cached 3D render and inexpensive, state-driven light passes.

        Geometry is rendered only when the model or output size changes. The
        ongoing eye/forehead energy and subtle head motion use QPainter so the
        existing 16 ms HUD timer does not force a full CPU rerasterization.
        """
        device = painter.device()
        dpr = float(device.devicePixelRatioF()) if device is not None else 1.0
        out_w = min(480, max(220, int(2.4*r*dpr)))
        out_h = int(round(out_w * 1.2))
        image = self.render(out_w, out_h)
        target = QRectF(-1.2*r, -1.44*r, 2.4*r, 2.88*r)
        head_cy = cy + .44*r
        phase = float(phase)
        eye_intensity = max(0.0, min(1.4, float(eye_intensity)))
        voice = max(0.0, min(1.0, float(voice)))
        jaw_open = max(0.0, min(1.0, float(jaw_open)))
        flare = max(0.0, min(1.0, float(flare)))
        sway_x = math.sin(phase * .47) * r * .004
        sway_y = math.sin(phase * .71 + .6) * r * .003
        breath = 1.0 + math.sin(phase * .82) * .0018
        roll = math.sin(phase * .36) * .16
        painter.save()
        try:
            painter.setRenderHint(painter.RenderHint.SmoothPixmapTransform)
            painter.translate(cx + sway_x, head_cy + sway_y)
            painter.rotate(roll)
            painter.scale(breath, breath)
            painter.drawImage(target, image)

            # The base chrome render contains the idle-hot emitters. Shade only
            # their narrow lens cores when the real assistant state requests a
            # lower intensity (sleep/mute), leaving the sockets and armor intact.
            dim = max(0.0, min(1.0, (.72 - eye_intensity) / .72))
            if dim > .01:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(8, 4, 6, int(190 * dim)))
                for side in (-1, 1):
                    painter.drawEllipse(QPointF(side * .47*r, -.38*r),
                                        .22*r, .057*r)
                painter.drawRoundedRect(QRectF(-.035*r, -.99*r, .07*r, .34*r),
                                        .025*r, .025*r)

            # The model's lenses remain real emissive mesh parts. These soft
            # highlights add a restrained, live energy response to those same
            # lenses without redrawing the full software geometry each frame.
            active = mode in ('activation', 'listening', 'thinking', 'speaking', 'error')
            pulse = .5 + .5 * math.sin(phase * (4.0 if mode == 'thinking' else 1.7))
            live = .08 + .12 * eye_intensity + (.10 * pulse if active else .015 * pulse)
            if mode == 'activation':
                live *= .45
            live += .10 * voice if mode == 'speaking' else 0.0
            live = min(.46, live + flare * .12)
            for side in (-1, 1):
                gx = side * (.47*r + float(gaze[0]) * .035*r)
                gy = -.38*r + float(gaze[1]) * .025*r
                painter.save()
                painter.translate(gx, gy)
                painter.scale(1.0, .55)
                glow = QRadialGradient(QPointF(0, 0), .30*r)
                glow.setColorAt(0.0, QColor(255, 34, 12, int(150 * live)))
                glow.setColorAt(.34, QColor(255, 35, 10, int(84 * live)))
                glow.setColorAt(1.0, QColor(255, 18, 5, 0))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(glow)
                painter.drawEllipse(QPointF(0, 0), .30*r, .30*r)
                painter.restore()

            # The forehead filament breathes with the optics. Its glow is
            # painted over the matching narrow emissive mesh strip.
            forehead = QRadialGradient(QPointF(0, -.83*r), .19*r)
            forehead.setColorAt(0.0, QColor(255, 58, 18, int(75 * live)))
            forehead.setColorAt(1.0, QColor(255, 24, 6, 0))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(forehead)
            painter.drawEllipse(QPointF(0, -.83*r), .105*r, .30*r)

            # Speech articulation is driven by HudCanvas's real audio/viseme
            # schedule. A narrow mechanical cavity opens inside the 3D jaw seam
            # while the separate mandible mesh remains rigged at its hinge.
            if mode == 'speaking' and jaw_open > .025:
                opening = .15*r*jaw_open
                mouth = QPainterPath()
                mouth.moveTo(-.235*r, .52*r)
                mouth.lineTo(.235*r, .52*r)
                mouth.lineTo(.17*r, .52*r + opening)
                mouth.quadTo(0, .55*r + opening * 1.08, -.17*r, .52*r + opening)
                mouth.closeSubpath()
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(8, 5, 7, int(210 * jaw_open)))
                painter.drawPath(mouth)
                painter.setPen(QPen(QColor(255, 38, 16, int(80 * voice)),
                                    max(.55, r * .008)))
                painter.drawLine(QPointF(-.11*r, .54*r + opening * .72),
                                 QPointF(.11*r, .54*r + opening * .72))
        finally:
            painter.restore()
