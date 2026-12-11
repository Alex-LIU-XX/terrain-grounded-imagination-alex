"""A 2.5D terrain bank in the spirit of the base G1 environments (flat, stairs, stepping stones, gaps, pits, rough, blocks).

The same height image is used for (a) the MuJoCo height field the robot walks on and (b) the ``HeightMap`` the MDP,
rewards and terminations query, so the terrain the world model reads is the terrain the simulator simulates.
"""

from __future__ import annotations

import numpy as np

from tgi.env.terrains import stone_rects

FAMILIES = ("flat", "stairs", "stairs_inv", "stones", "gaps", "pit", "rough", "blocks")


class TerrainBank:
    def __init__(self, rows: int = 4, cols: int = 8, tile: float = 8.0, res: float = 0.04, seed: int = 0,
                 families=FAMILIES):
        assert len(families) == cols
        self.rows, self.cols, self.tile, self.res = rows, cols, tile, res
        self.npx = int(round(tile / res))
        self.nx, self.ny = cols * self.npx + 1, rows * self.npx + 1
        self.x = np.arange(self.nx) * res
        self.y = np.arange(self.ny) * res
        self.h = np.zeros((self.nx, self.ny), np.float32)
        self.lava = np.zeros_like(self.h)
        self.spawn = np.zeros((rows, cols, 2), np.float32)  # local spawn (x, y) inside the tile
        self.families = tuple(families)
        self.rng = np.random.default_rng(seed)
        self._family_of = {f: i for i, f in enumerate(self.families)}
        for r in range(rows):
            for c, fam in enumerate(self.families):
                d = (r + 0.5) / rows  # difficulty of this level, as in the base env's curriculum grid
                self._generate_tile(r, c, fam, d)

    # ------------------------------------------------------------------ geometry helpers
    def tile_xy(self, r: int, c: int) -> tuple[float, float]:
        return c * self.tile, r * self.tile

    def tile_slice(self, r: int, c: int) -> tuple[slice, slice]:
        i0, j0 = c * self.npx, r * self.npx
        return slice(i0, i0 + self.npx + 1), slice(j0, j0 + self.npx + 1)

    def world_spawn(self, r: int, c: int) -> np.ndarray:
        x0, y0 = self.tile_xy(r, c)
        return self.spawn[r, c] + np.array([x0, y0], np.float32)

    def height_at(self, x, y) -> np.ndarray:
        """Bilinear height at world (x, y); the same interpolation as ``tgi.mdp.heightmap.HeightMap``."""
        x, y = np.asarray(x, np.float32), np.asarray(y, np.float32)
        u = np.clip(x / self.res, 0, self.nx - 1.001)
        v = np.clip(y / self.res, 0, self.ny - 1.001)
        i0, j0 = u.astype(np.int32), v.astype(np.int32)
        fu, fv = u - i0, v - j0
        h = self.h
        return ((h[i0, j0] * (1 - fu) + h[i0 + 1, j0] * fu) * (1 - fv)
                + (h[i0, j0 + 1] * (1 - fu) + h[i0 + 1, j0 + 1] * fu) * fv)

    def cell_top(self, r: int, c: int) -> float:
        """Nominal top of a tile (the level the robot spawns on)."""
        sl = self.tile_slice(r, c)
        return float(np.median(np.sort(self.h[sl][self.h[sl] > -0.2])[:50])) if (self.h[sl] > -0.2).any() else 0.0

    # ------------------------------------------------------------------ tile generators
    def _generate_tile(self, r: int, c: int, fam: str, d: float):
        x0, y0 = self.tile_xy(r, c)
        xs = self.x[c * self.npx:(c + 1) * self.npx + 1] - x0  # local x of the nodes
        ys = self.y[r * self.npx:(r + 1) * self.npx + 1] - y0
        X, Y = np.meshgrid(xs, ys, indexing="ij")  # (npx+1, npx+1)
        h = np.zeros_like(X)
        spawn = np.array([1.2, self.tile / 2])
        if fam == "flat":
            h[:] = 0.0
            spawn = np.array([1.2, self.tile / 2])
        elif fam in ("stairs", "stairs_inv"):
            rise = 0.06 + 0.10 * d
            run = 0.35
            x_start, n_steps, plateau = 0.8, 4, 2.0
            prof = np.zeros_like(xs)
            for k in range(n_steps):  # up
                prof[(xs >= x_start + k * run) & (xs < x_start + (k + 1) * run)] = (k + 1) * rise
            x_plateau0 = x_start + n_steps * run
            prof[(xs >= x_plateau0) & (xs < x_plateau0 + plateau)] = n_steps * rise
            x_down = x_plateau0 + plateau
            for k in range(n_steps):  # down
                prof[(xs >= x_down + k * run) & (xs < x_down + (k + 1) * run)] = (n_steps - k - 1) * rise
            h[:] = prof[:, None] * (-1.0 if fam == "stairs_inv" else 1.0)
            spawn = np.array([0.45, self.tile / 2])
        elif fam == "stones":
            depth = 0.30 + 0.20 * d
            h[:] = -depth
            rects = stone_rects(d, (self.tile, self.tile), self.rng, width_range=(0.6, 0.2),
                                gap_range=(0.02, 0.25), height_limit=(-0.05, 0.05), res=0.1,
                                width_jitter=0.05, gap_jitter=0.03)
            a = 1.0  # half of the 2 m central platform, as in the base env
            for xa, xb, ya, yb, top in rects:
                m = (X >= xa) & (X <= xb) & (Y >= ya) & (Y <= yb)
                h[m] = top
            h[(np.abs(X - self.tile / 2) <= a) & (np.abs(Y - self.tile / 2) <= a)] = 0.0
            lava = (h < -0.10).astype(np.float32)
            spawn = np.array([self.tile / 2, self.tile / 2])
        elif fam == "gaps":
            w = 0.12 + 0.12 * d
            depth = -0.35
            h[:] = 0.0
            for k in range(3):
                xa = 1.2 + k * (w + 0.8)
                h[(X >= xa) & (X <= xa + w)] = depth
            spawn = np.array([0.6, self.tile / 2])
        elif fam == "pit":
            depth = 0.10 + 0.15 * d
            h[(np.abs(X - self.tile / 2) < 1.0) & (np.abs(Y - self.tile / 2) < 1.0)] = -depth
            spawn = np.array([self.tile / 2 - 0.5, self.tile / 2])
        elif fam == "rough":
            amp = 0.02 + 0.05 * d
            cell = 0.1
            gi = np.floor(X / cell).astype(int)
            gj = np.floor(Y / cell).astype(int)
            key = (gi * 73856093) ^ (gj * 19349663) ^ (r * 83492791) ^ (c * 2654435761)
            rnd = (key % 1000) / 1000.0
            h[:] = np.round(rnd * amp / 0.02) * 0.02
            spawn = np.array([1.0, self.tile / 2])
        elif fam == "blocks":
            hmax = 0.04 + 0.06 * d
            for _ in range(7):
                cx, cy = self.rng.uniform(1.2, 7.0), self.rng.uniform(1.0, 7.0)
                sx, sy = self.rng.uniform(0.25, 0.6), self.rng.uniform(0.25, 0.6)
                hz = self.rng.uniform(0.25, 1.0) * hmax
                h[(np.abs(X - cx) < sx / 2) & (np.abs(Y - cy) < sy / 2)] = hz
            spawn = np.array([0.8, self.tile / 2])
        else:
            raise ValueError(fam)
        sl = self.tile_slice(r, c)
        self.h[sl] = h
        if fam == "stones":
            self.lava[sl] = lava
        self.spawn[r, c] = spawn

    # ------------------------------------------------------------------ model support
    def hfield(self):
        """(data, nrow, ncol, size, pos) for a MuJoCo height field covering the bank.

        MuJoCo height fields are indexed ``data[row * ncol + col]`` with rows along y and columns along x, and their
        elevation is ``pos.z + data * size.z``.  The data are normalised to [0, 1] here.
        """
        hmin, hmax = float(self.h.min()), float(self.h.max())
        rng = max(hmax - hmin, 1e-6)
        data = ((self.h - hmin) / rng).astype(np.float32)
        sx, sy = (self.nx - 1) * self.res / 2, (self.ny - 1) * self.res / 2
        return data.T.ravel(), self.ny, self.nx, (sx, sy, rng, 0.1), (sx, sy, hmin)

    def lava_mask_like(self, hm) -> np.ndarray:
        """Lava map on a ``HeightMap`` grid (the stepping-stone pit floors)."""
        if hm.nx != self.nx or hm.ny != self.ny:
            raise ValueError("heightmap grid does not match the bank")
        return self.lava.copy()


def build_bank_from_xml_path(path: str, **kw) -> TerrainBank:
    """Load a bank saved as an (nx, ny) ``.npy`` height array; convenience for evaluation."""
    bank = TerrainBank(**kw)
    bank.h = np.load(path).astype(np.float32)
    return bank
