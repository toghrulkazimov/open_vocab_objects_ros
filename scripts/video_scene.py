"""Coloured point clouds and a small point renderer for the video. Uses the GPU if there is one."""
import cv2
import numpy as np
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BACKGROUND = (18, 21, 28)


def cloud(rec, images, voxel=0.012, ceiling=None, far=5.0):
    """One coloured cloud of all keyframes: points, colours (RGB), normals and first keyframe index."""
    K = np.array(rec.K) / rec.stride
    out, seen = [], None
    for n, (s, z, T) in enumerate(zip(rec.stamps, rec.depths, rec.poses)):
        rgb = cv2.resize(images[s], (z.shape[1], z.shape[0]), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        v, u = np.mgrid[: z.shape[0], : z.shape[1]]
        p = np.stack([(u - K[2]) / K[0] * z, (v - K[3]) / K[1] * z, z], -1)
        normal = np.cross(np.roll(p, -1, 1) - np.roll(p, 1, 1), np.roll(p, -1, 0) - np.roll(p, 1, 0))
        length = np.linalg.norm(normal, axis=-1)
        jump = np.maximum(np.abs(z - np.roll(z, 1, 0)), np.abs(z - np.roll(z, 1, 1)))
        ok = (z > 0.3) & (z < far) & (length > 1e-9) & (jump < 0.05 * z)
        ok[[0, -1]] = ok[:, [0, -1]] = False
        W = rec.T_apartment_world @ T
        q, m = p[ok], normal[ok] / length[ok][:, None]
        m *= -np.sign((m * q).sum(1))[:, None]  # towards the camera
        q, m = q @ W[:3, :3].T + W[:3, 3], m @ W[:3, :3].T
        c = rgb[ok]
        if ceiling is not None:
            low = q[:, 2] < ceiling
            q, m, c = q[low], m[low], c[low]
        out.append(np.column_stack([q, c, m, np.full(len(q), n)]).astype(np.float32))
        if len(out) >= 25 or n == len(rec.stamps) - 1:
            a = np.concatenate(([seen] if seen is not None else []) + out)
            key = np.floor(a[:, :3] / voxel).astype(np.int64) @ (1, 1 << 20, 1 << 40)
            _, first = np.unique(key, return_index=True)
            seen, out = a[np.sort(first)], []
    return seen


class Scene:
    def __init__(self, table, voxel=0.012, gain=1.0):
        t = torch.as_tensor(table, device=DEVICE)
        self.p, self.n, self.first, self.voxel = t[:, :3], t[:, 6:9], t[:, 9], voxel
        c = (t[:, 3:6] / 255).clamp(0, 1) ** 0.62 * gain
        light = torch.tensor([0.35, 0.25, 0.9], device=DEVICE)
        self.c = c * (0.72 + 0.28 * (self.n @ (light / light.norm())).abs())[:, None]

    def render(self, cam, upto=None, dim=1.0, gray=0.0, cull=True):
        """RGB image as float (H, W, 3) in 0..255."""
        W, H, f = cam.size[0], cam.size[1], cam.f
        R, eye = torch.as_tensor(cam.R, device=DEVICE, dtype=torch.float32), torch.as_tensor(cam.eye, device=DEVICE, dtype=torch.float32)
        d = self.p - eye
        keep = torch.ones(len(d), dtype=torch.bool, device=DEVICE) if upto is None else self.first <= upto
        if cull:  # look into the rooms through the backs of the walls (points without a normal always show)
            keep &= (d * self.n).sum(1) <= 0
        q = d[keep] @ R.T
        c = self.c[keep]
        x, y = q[:, 0] / q[:, 2] * f + W / 2, q[:, 1] / q[:, 2] * f + H / 2
        ok = (q[:, 2] > 0.1) & (x > -4) & (x < W + 4) & (y > -4) & (y < H + 4)
        x, y, z, c = x[ok], y[ok], q[ok, 2], c[ok]
        size = (1.5 * self.voxel * f / z).ceil().clamp(1, 9).long()
        buffer = torch.full((H * W,), 1 << 62, dtype=torch.int64, device=DEVICE)
        key = ((z * 4000).long() << 32) | torch.arange(len(z), device=DEVICE)
        for s in range(1, 10):
            i = torch.nonzero(size == s)[:, 0]
            if len(i) == 0:
                continue
            left, top = (x[i] - (s - 1) / 2).round().long(), (y[i] - (s - 1) / 2).round().long()
            for a in range(s):
                for b in range(s):
                    u, v = left + a, top + b
                    good = (u >= 0) & (u < W) & (v >= 0) & (v < H)
                    buffer.scatter_reduce_(0, (v * W + u)[good], key[i][good], "amin")
        hit = buffer < (1 << 62)
        image = torch.tensor(BACKGROUND, device=DEVICE, dtype=torch.float32).repeat(H * W, 1)
        color = c[buffer[hit] & 0xFFFFFFFF] * 255
        if gray:
            color = color * (1 - gray) + gray * color.mean(1, keepdim=True)
        image[hit] = color * dim + image[hit] * (1 - dim)
        return image.view(H, W, 3).cpu().numpy()


class Camera:
    """A pinhole camera looking at a target. The world has z up."""

    def __init__(self, target, yaw, pitch, distance, fov=45, size=(1920, 1080), shift=(0, 0)):
        yaw, pitch = np.radians(yaw), np.radians(pitch)
        self.eye = np.asarray(target, float) + distance * np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)])
        z = np.asarray(target, float) - self.eye
        z /= np.linalg.norm(z)
        x = np.cross(z, [0, 0, 1.0])
        x /= np.linalg.norm(x)
        self.R, self.size, self.f = np.stack([x, np.cross(z, x), z]), size, size[1] / 2 / np.tan(np.radians(fov) / 2)
        self.eye = self.eye - (self.R.T @ np.array([shift[0], shift[1], 0.0])) * distance / self.f

    def project(self, points):
        q = (np.atleast_2d(points) - self.eye) @ self.R.T
        z = np.maximum(q[:, 2], 1e-3)
        return np.column_stack([q[:, 0] / z * self.f + self.size[0] / 2, q[:, 1] / z * self.f + self.size[1] / 2]), q[:, 2]
