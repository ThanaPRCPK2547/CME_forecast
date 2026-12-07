
from pathlib import Path as _Path
import sys as _sys
_PROJECT_ROOT = str(_Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in _sys.path:
    _sys.path.insert(0, _PROJECT_ROOT)


import numpy as np
from numpy import pi, sin, cos, tan, arcsin, sqrt
from numpy.linalg import norm
from scipy.spatial.transform import Rotation
import cv2

# =====================================================================
# Exact GCS Mathematical Functions from johan12345/gcs_python
# =====================================================================
def skeleton(alpha, distjunc, straight_vertices, front_vertices, k):
    gamma = arcsin(k)

    # Straight conical legs
    pslR = np.outer(np.linspace(0, distjunc, straight_vertices), np.array([0, sin(alpha), cos(alpha)]))
    pslL = np.outer(np.linspace(0, distjunc, straight_vertices), np.array([0, -sin(alpha), cos(alpha)]))
    rsl = tan(gamma) * norm(pslR, axis=1)
    casl = np.full(straight_vertices, -alpha)

    # Circular toroidal front part
    beta = np.linspace(-alpha, pi / 2.0, front_vertices)
    hf = distjunc
    h = hf / cos(alpha)
    rho = hf * tan(alpha)

    X0 = (rho + h * (k ** 2) * sin(beta)) / (1.0 - k ** 2)
    rc = sqrt(np.maximum(0.0, (h ** 2 * k ** 2 - rho ** 2) / (1.0 - k ** 2) + X0 ** 2))
    cac = beta

    pcR = np.array([np.zeros(beta.shape), X0 * cos(beta), h + X0 * sin(beta)]).T
    pcL = np.array([np.zeros(beta.shape), -X0 * cos(beta), h + X0 * sin(beta)]).T

    r = np.concatenate((rsl, rc[1:], np.flipud(rc)[1:], np.flipud(rsl)[1:]))
    ca = np.concatenate((casl, cac[1:], pi - np.flipud(cac)[1:], pi - np.flipud(casl)[1:]))
    p = np.concatenate((pslR, pcR[1:], np.flipud(pcL)[1:], np.flipud(pslL)[1:]))

    return p, r, ca


def gcs_mesh(alpha, height, straight_vertices, front_vertices, circle_vertices, k):
    k = np.clip(k, 0.01, 0.95)
    alpha = np.clip(alpha, np.radians(2.0), np.radians(88.0))
    height = max(1.1, height)

    # Height of skeleton depending on height of leading edge
    distjunc = height * (1.0 - k) * cos(alpha) / (1.0 + sin(alpha))
    p, r, ca = skeleton(alpha, distjunc, straight_vertices, front_vertices, k)

    theta = np.linspace(0, 2 * pi, circle_vertices)
    pspace = np.arange(0, (front_vertices + straight_vertices) * 2 - 3)
    u, v = np.meshgrid(theta, pspace)
    u, v = u.flatten(), v.flatten()

    mesh = r[v, np.newaxis] * np.array([cos(u), sin(u) * cos(ca[v]), sin(u) * sin(ca[v])]).T + p[v]
    return mesh, p, len(pspace), circle_vertices


def rotate_mesh(mesh, neang):
    return Rotation.from_euler('zyx', [neang[2], neang[1], neang[0]]).apply(mesh)


# =====================================================================
# GCS Model Class (with Stonyhurst & Observer Projection)
# =====================================================================
class GCSModel:
    def __init__(self, lon=0.0, lat=0.0, tilt=0.0, half_angle=25.0, aspect_ratio=0.3, height=6.0):
        self.lon = float(lon)
        self.lat = float(lat)
        self.tilt = float(tilt)
        self.half_angle = float(half_angle)
        self.aspect_ratio = float(aspect_ratio)
        self.height = float(height)

    def set_parameters(self, lon, lat, tilt, half_angle, aspect_ratio, height):
        self.lon = float(lon)
        self.lat = float(lat)
        self.tilt = float(tilt)
        self.half_angle = float(half_angle)
        self.aspect_ratio = float(aspect_ratio)
        self.height = float(height)

    def generate_mesh(self, straight_vertices=10, front_vertices=10, circle_vertices=20):
        alpha_rad = np.radians(self.half_angle)
        lat_rad = np.radians(self.lat)
        lon_rad = np.radians(self.lon)
        tilt_rad = np.radians(self.tilt)
        k = self.aspect_ratio
        h = self.height

        mesh, spine_pts, num_rings, pts_per_ring = gcs_mesh(
            alpha_rad, h, straight_vertices, front_vertices, circle_vertices, k
        )

        # Rotate mesh and spine using exact gcs_python Euler angles [lon, lat, tilt]
        mesh_rot = rotate_mesh(mesh, [lon_rad, lat_rad, tilt_rad])
        spine_rot = rotate_mesh(spine_pts, [lon_rad, lat_rad, tilt_rad])

        # Convert to Heliographic Stonyhurst Cartesian coordinates (gcs_python mapping):
        # m = mesh.T[[2, 1, 0], :]; m[1, :] *= -1
        stony_mesh = mesh_rot[:, [2, 1, 0]]
        stony_mesh[:, 1] *= -1.0

        stony_spine = spine_rot[:, [2, 1, 0]]
        stony_spine[:, 1] *= -1.0

        # Reshape into list of rings
        rings = [stony_mesh[i * pts_per_ring : (i + 1) * pts_per_ring] for i in range(num_rings)]
        return rings, stony_spine

    def transform_to_observer(self, pts_stony, obs_lon=0.0, obs_lat=0.0):
        phi = np.radians(obs_lon)
        theta = np.radians(obs_lat)

        # Observer line of sight unit vector in Stonyhurst
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        cos_p, sin_p = np.cos(phi), np.sin(phi)

        Z_obs = np.array([cos_t * cos_p, cos_t * sin_p, sin_t])

        # Solar North vector projected onto POS gives Y_obs
        Y_ref = np.array([0.0, 0.0, 1.0])
        Y_obs = Y_ref - np.dot(Y_ref, Z_obs) * Z_obs
        norm_y = np.linalg.norm(Y_obs)
        if norm_y > 1e-6:
            Y_obs /= norm_y
        else:
            Y_obs = np.array([0.0, 1.0, 0.0])

        # Solar West vector (X_obs = Y_obs x Z_obs)
        X_obs = np.cross(Y_obs, Z_obs)
        X_obs /= np.linalg.norm(X_obs)

        # Transformation matrix: maps Stonyhurst -> Observer frame
        R = np.vstack([X_obs, Y_obs, Z_obs])
        return pts_stony @ R.T

    def project_to_image(self, pts_obs, center=(128, 128), r_sun_pixels=22.5):
        cx, cy = center
        # X_pos is Solar West (+x in image)
        # Y_pos is Solar North (-y in image)
        u = cx + pts_obs[:, 0] * r_sun_pixels
        v = cy - pts_obs[:, 1] * r_sun_pixels
        return np.column_stack([u, v])

    def generate_projected_wireframe(self, obs_lon=0.0, obs_lat=0.0, center=(128, 128), r_sun_pixels=22.5):
        rings_3d, spine_3d = self.generate_mesh()
        
        rings_2d = []
        for r3 in rings_3d:
            r_obs = self.transform_to_observer(r3, obs_lon, obs_lat)
            r_2d = self.project_to_image(r_obs, center, r_sun_pixels)
            rings_2d.append(r_2d)

        spine_obs = self.transform_to_observer(spine_3d, obs_lon, obs_lat)
        spine_2d = self.project_to_image(spine_obs, center, r_sun_pixels)

        return rings_2d, spine_2d

    def generate_synthetic_mask(self, img_shape=(512, 512), obs_lon=0.0, obs_lat=0.0, center=(256, 256), r_sun_pixels=45.0):
        mask = np.zeros(img_shape, dtype=np.uint8)
        rings_2d, _ = self.generate_projected_wireframe(obs_lon, obs_lat, center, r_sun_pixels)

        num_rings = len(rings_2d)
        for i in range(num_rings - 1):
            r1 = rings_2d[i]
            r2 = rings_2d[i + 1]
            num_pts = len(r1)
            for j in range(num_pts):
                quad = np.array([
                    r1[j],
                    r1[(j + 1) % num_pts],
                    r2[(j + 1) % num_pts],
                    r2[j]
                ], dtype=np.int32)
                cv2.fillConvexPoly(mask, quad, 1)

        for r in rings_2d:
            cv2.fillPoly(mask, [np.int32(r)], 1)

        return mask

    def render_wireframe_on_image(self, image_rgb, obs_lon=0.0, obs_lat=0.0, center=(256, 256),
                                  r_sun_pixels=45.0, color=(0, 255, 0), thickness=2):
        img = image_rgb.copy()
        rings_2d, spine_2d = self.generate_projected_wireframe(obs_lon, obs_lat, center, r_sun_pixels)

        # Draw wireframe rings
        for ring in rings_2d:
            pts = np.int32(ring).reshape((-1, 1, 2))
            cv2.polylines(img, [pts], isClosed=True, color=color, thickness=thickness, lineType=cv2.LINE_AA)

        # Draw 4 longitudinal meridians
        if len(rings_2d) > 1:
            num_pts = len(rings_2d[0])
            for idx in [0, num_pts // 4, num_pts // 2, 3 * num_pts // 4]:
                meridian = np.array([r[idx] for r in rings_2d], dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(img, [meridian], isClosed=False, color=color, thickness=thickness, lineType=cv2.LINE_AA)

        # Draw Central Spine (in neon cyan)
        if len(spine_2d) > 1:
            pts_spine = np.int32(spine_2d).reshape((-1, 1, 2))
            cv2.polylines(img, [pts_spine], isClosed=False, color=(0, 255, 255), thickness=thickness + 1, lineType=cv2.LINE_AA)

        return img
