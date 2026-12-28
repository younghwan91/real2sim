"""A small software renderer for looking at shapes: exact triangles, z-buffer, smooth normals, three lamps. Not a module."""

import numpy as np
from PIL import Image


class View:
    def __init__(s, eye, at, fov=30, size=(900, 700), up=(0, 0, 1), ortho=None, over=2):
        s.size = (size[0] * over, size[1] * over)
        s.over = over
        s.eye = np.array(eye, float)
        f = np.array(at, float) - s.eye
        f /= np.linalg.norm(f)
        r = np.cross(f, up)
        r /= np.linalg.norm(r)
        s.R = np.stack([r, np.cross(f, r), f])
        s.f = s.size[1] / 2 / np.tan(np.radians(fov) / 2)
        s.ortho = ortho
        s.col = np.zeros((s.size[1] * s.size[0], 3), np.float32)
        s.col[:] = (0.93, 0.94, 0.96)
        s.z = np.full(s.size[1] * s.size[0], np.inf, np.float32)

    def project(s, x):
        c = (x - s.eye) @ s.R.T
        z = c[:, 2]
        k = s.size[1] / s.ortho if s.ortho else s.f / np.maximum(z, 1e-6)
        return np.stack([c[:, 0] * k + s.size[0] / 2, c[:, 1] * k + s.size[1] / 2], 1), z

    def add(s, x, faces, color, shine=0.15, smooth=True, alpha=1.0, normals=None, two=True):
        faces = np.asarray(faces)
        tri = faces if faces.shape[1] == 3 else np.concatenate([faces[:, :3], faces[:, [0, 2, 3]]])
        tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 2] != tri[:, 0])]
        color = (
            np.broadcast_to(np.asarray(color, np.float32), (len(x), 3))
            if np.ndim(color) < 2 or len(color) != len(x)
            else np.asarray(color, np.float32)
        )
        x = np.asarray(x, float)
        n = np.cross(x[tri[:, 1]] - x[tri[:, 0]], x[tri[:, 2]] - x[tri[:, 0]])
        if smooth:
            vn = np.zeros_like(x)
            for k in range(3):
                np.add.at(vn, tri[:, k], n)
            vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
            N = vn[tri]
        else:
            n = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
            N = np.repeat(n[:, None], 3, 1)
        P, C = x[tri], color[tri]
        # cut until every triangle is small on the picture
        for _ in range(12):
            uv, z = s.project(P.reshape(-1, 3))
            uv = uv.reshape(-1, 3, 2)
            ok = (z.reshape(-1, 3) > 0.02).all(1) & (uv.max(1) > -2).all(1) & (uv.min(1) < np.array(s.size) + 2).all(1)
            P, N, C, uv = P[ok], N[ok], C[ok], uv[ok]
            big = np.ptp(uv, axis=1).max(1) > 14
            if not big.any() or len(P) > 6e6:
                break
            keep = (P[~big], N[~big], C[~big])
            out = [[], [], []]
            for q, a in enumerate((P[big], N[big], C[big])):
                m = [(a[:, i] + a[:, (i + 1) % 3]) / 2 for i in range(3)]
                out[q] = np.concatenate(
                    [
                        keep[q],
                        np.stack([a[:, 0], m[0], m[2]], 1),
                        np.stack([m[0], a[:, 1], m[1]], 1),
                        np.stack([m[2], m[1], a[:, 2]], 1),
                        np.stack([m[0], m[1], m[2]], 1),
                    ]
                )
            P, N, C = out
        if not len(P):
            return s
        uv, z = s.project(P.reshape(-1, 3))
        uv, z = uv.reshape(-1, 3, 2), z.reshape(-1, 3)
        lo = np.floor(uv.min(1)).astype(int)
        a, b, c = uv[:, 0], uv[:, 1], uv[:, 2]
        area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        good = np.abs(area) > 1e-9
        inv = np.where(good, 1 / np.where(good, area, 1), 0)
        hi = np.ceil(uv.max(1)).astype(int)
        ext = hi - lo
        frag = []
        lo = lo.astype(np.int32)
        a, b, c, inv = (np.asarray(v, np.float32) for v in (a, b, c, inv))
        for i in range(int(ext[:, 0].max()) + 1):
            col = np.flatnonzero(good & (ext[:, 0] >= i))
            for j in range(int(ext[:, 1].max()) + 1):
                m = col[ext[col, 1] >= j]
                if not len(m):
                    break
                px = lo[m] + (i, j)
                q = px + np.float32(0.5)
                A, B, D, I = a[m], b[m], c[m], inv[m]
                w0 = ((B[:, 0] - q[:, 0]) * (D[:, 1] - q[:, 1]) - (B[:, 1] - q[:, 1]) * (D[:, 0] - q[:, 0])) * I
                w1 = ((D[:, 0] - q[:, 0]) * (A[:, 1] - q[:, 1]) - (D[:, 1] - q[:, 1]) * (A[:, 0] - q[:, 0])) * I
                w2 = 1 - w0 - w1
                h = np.flatnonzero(
                    (w0 >= -1e-4)
                    & (w1 >= -1e-4)
                    & (w2 >= -1e-4)
                    & (px[:, 0] >= 0)
                    & (px[:, 1] >= 0)
                    & (px[:, 0] < s.size[0])
                    & (px[:, 1] < s.size[1])
                )
                if len(h):
                    frag.append(
                        (px[h, 1].astype(np.int64) * s.size[0] + px[h, 0], m[h], np.stack([w0[h], w1[h], w2[h]], 1))
                    )
        if not frag:
            return s
        pix = np.concatenate([f[0] for f in frag])
        k = np.concatenate([f[1] for f in frag])
        w = np.concatenate([f[2] for f in frag])
        zz = (z[k] * w).sum(1).astype(np.float32)
        o = np.lexsort((zz, pix))
        first = np.r_[True, pix[o][1:] != pix[o][:-1]]
        o = o[first]
        pix, k, w, zz = pix[o], k[o], w[o], zz[o]
        v = zz < s.z[pix]
        pix, k, w, zz = pix[v], k[v], w[v], zz[v]
        n = (N[k] * w[..., None]).sum(1)
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        p = (P[k] * w[..., None]).sum(1)
        e = (s.eye - p) if not s.ortho else np.broadcast_to(-s.R[2], p.shape)
        e = e / np.linalg.norm(e, axis=1, keepdims=True)
        if two:
            n = np.where(((n * e).sum(1) < 0)[:, None], -n, n)
        base = (C[k] * w[..., None]).sum(1)
        light = 0.32 + 0.18 * n[:, 2:3]
        spec = 0
        for d, i in (((0.35, -0.75, 0.9), 0.55), ((-0.6, -0.5, 0.5), 0.25), ((0.3, 0.9, 0.6), 0.3)):
            d = np.array(d) / np.linalg.norm(d)
            light = light + i * np.clip(n @ d, 0, None)[:, None]
            hh = e + d
            hh /= np.linalg.norm(hh, axis=1, keepdims=True)
            spec = spec + i * np.clip((n * hh).sum(1), 0, None)[:, None] ** 40
        out = np.clip(base * light + shine * spec * 1.5, 0, 1)
        s.col[pix] = out if alpha == 1 else (1 - alpha) * s.col[pix] + alpha * out
        if alpha == 1:
            s.z[pix] = zz
        return s

    def image(s):
        a = s.col.reshape(s.size[1], s.size[0], 3) ** (1 / 1.25)
        im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
        return im.resize((s.size[0] // s.over, s.size[1] // s.over), Image.LANCZOS)

    def save(s, f):
        s.image().save(f, quality=92)
        print(f, s.size)
