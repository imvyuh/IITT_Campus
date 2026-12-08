"""
In-reach analyses (RGB / B02-B04 + existing NDVI):
1) Brightness / tone classes (built · vegetation · dark/bare)
2) Edge / structure
3) True-color change vs previous clear scene
"""

from pathlib import Path
import json
from datetime import datetime, timezone

import geopandas as gpd
import numpy as np
import planetary_computer
import pystac_client
import rasterio
from rasterio.mask import mask
from rasterio.warp import reproject, Resampling
from PIL import Image
from shapely.ops import transform


ROOT = Path(__file__).resolve().parent
SENT = ROOT / "sentinel_latest"
ASSETS = ROOT / "dashboard" / "assets"
AOI = ROOT / "IITT.geojson"
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"


def load_aoi():
    gdf = gpd.read_file(AOI)
    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=4326)
    elif gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)
    geom = gdf.geometry.union_all()
    if getattr(geom, "has_z", False):
        geom = transform(lambda x, y, z=None: (x, y), geom)
    return geom, list(geom.bounds)


def read_band(path):
    with rasterio.open(path) as src:
        return src.read(1).astype(np.float32), src.profile


def save_png(rgb, path):
    ASSETS.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path)
    print("wrote", path)


def brightness_and_tone(b02, b03, b04, ndvi):
    valid = (b02 > 0) | (b03 > 0) | (b04 > 0)
    bright = np.zeros_like(b02, dtype=np.float32)
    bright[valid] = (b02[valid] + b03[valid] + b04[valid]) / 3.0

    # Tone classes: 1 vegetation, 2 bright built/bare, 3 dark/shadow
    tone = np.zeros(b02.shape, dtype=np.uint8)
    veg = valid & np.isfinite(ndvi) & (ndvi >= 0.35)
    built = valid & (~veg) & (bright >= np.nanpercentile(bright[valid], 60))
    dark = valid & (~veg) & (~built)
    tone[veg] = 1
    tone[built] = 2
    tone[dark] = 3

    # Brightness preview (percentile stretch)
    br_rgb = np.zeros(b02.shape + (3,), dtype=np.uint8)
    if valid.any():
        lo, hi = np.percentile(bright[valid], (2, 98))
        x = np.clip((bright - lo) / max(hi - lo, 1e-6), 0, 1)
        v = (x * 255).astype(np.uint8)
        br_rgb[..., 0] = np.where(valid, v, 0)
        br_rgb[..., 1] = np.where(valid, v, 0)
        br_rgb[..., 2] = np.where(valid, v, 0)

    # Tone map colors: veg green, built orange, dark blue-gray
    tone_rgb = np.zeros(b02.shape + (3,), dtype=np.uint8)
    tone_rgb[tone == 1] = (46, 160, 67)      # vegetation
    tone_rgb[tone == 2] = (210, 140, 50)     # bright built / bare
    tone_rgb[tone == 3] = (70, 90, 110)      # dark / shadow

    counts = {
        "vegetation": int((tone == 1).sum()),
        "bright_built": int((tone == 2).sum()),
        "dark_bare": int((tone == 3).sum()),
        "nodata": int((tone == 0).sum()),
    }
    return bright, tone, br_rgb, tone_rgb, counts


def edge_structure(bright, valid):
    # Sobel magnitude (lightweight, no extra deps beyond numpy)
    g = bright.copy()
    g[~valid] = 0
    # simple gradients
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    mag = np.sqrt(gx * gx + gy * gy)
    edge_rgb = np.zeros(g.shape + (3,), dtype=np.uint8)
    if valid.any() and mag[valid].max() > 0:
        lo, hi = np.percentile(mag[valid], (60, 99))
        x = np.clip((mag - lo) / max(hi - lo, 1e-6), 0, 1)
        v = (x * 255).astype(np.uint8)
        # cyan edges on dark bg
        edge_rgb[..., 0] = np.where(valid, (v * 0.2).astype(np.uint8), 0)
        edge_rgb[..., 1] = np.where(valid, v, 0)
        edge_rgb[..., 2] = np.where(valid, v, 0)
    return mag, edge_rgb


def clip_rgb_item(item, geom, ref_profile, out_stem: Path):
    """Clip B04/B03/B02 from a signed item onto ref grid; return stacked float RGB."""
    ref_h, ref_w = ref_profile["height"], ref_profile["width"]
    ref_transform = ref_profile["transform"]
    ref_crs = ref_profile["crs"]
    bands = []
    for name in ("B04", "B03", "B02"):
        href = item.assets[name].href
        with rasterio.open(href) as src:
            aoi = [
                json.loads(
                    gpd.GeoSeries([geom], crs="EPSG:4326").to_crs(src.crs).to_json()
                )["features"][0]["geometry"]
            ]
            data, transform_ = mask(src, aoi, crop=True, filled=True)
            dest = np.zeros((ref_h, ref_w), dtype=np.float32)
            reproject(
                source=data[0].astype(np.float32),
                destination=dest,
                src_transform=transform_,
                src_crs=src.crs,
                dst_transform=ref_transform,
                dst_crs=ref_crs,
                resampling=Resampling.bilinear,
            )
            bands.append(dest)
            # save band
            meta = ref_profile.copy()
            meta.update(dtype="float32", count=1, compress="lzw")
            tif = out_stem.parent / f"{out_stem.name}_{name}.tif"
            with rasterio.open(tif, "w", **meta) as dst:
                dst.write(dest, 1)
    return np.stack(bands, axis=0)  # R,G,B


def rgb_preview(stack, path):
    rgb = np.zeros(stack.shape[1:] + (3,), dtype=np.uint8)
    valid = stack[0] > 0
    for i in range(3):
        ch = stack[i]
        if not valid.any():
            continue
        lo, hi = np.percentile(ch[valid], (2, 98))
        x = np.clip((ch - lo) / max(hi - lo, 1e-6), 0, 1)
        rgb[..., i] = np.where(valid, (x * 255).astype(np.uint8), 0)
    save_png(rgb, path)
    return rgb


def truecolor_change(geom, bbox, current_id, ref_profile, current_rgb_stack):
    catalog = pystac_client.Client.open(
        STAC, modifier=planetary_computer.sign_inplace
    )
    # scene date from id-ish: load meta
    meta = json.loads(next(SENT.glob("*.json")).read_text())
    dt = meta["properties"]["datetime"]
    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime=f"2024-01-01/{dt}",
        query={"eo:cloud_cover": {"lt": 20}},
        sortby=[{"field": "datetime", "direction": "desc"}],
        max_items=30,
    )
    older = None
    for it in search.items():
        if it.id == current_id:
            continue
        older = planetary_computer.sign(it)
        break
    if older is None:
        print("No older clear scene found for change layer")
        return None

    print("Older scene:", older.id, older.datetime, older.properties.get("eo:cloud_cover"))
    out_dir = SENT / "change"
    out_dir.mkdir(exist_ok=True)
    stem = out_dir / older.id
    old_stack = clip_rgb_item(older, geom, ref_profile, stem)
    rgb_preview(old_stack, ASSETS / "rgb_older.png")

    # Absolute mean difference (normalized)
    valid = (current_rgb_stack[0] > 0) & (old_stack[0] > 0)
    diff = np.zeros(current_rgb_stack.shape[1:], dtype=np.float32)
    for i in range(3):
        diff += np.abs(current_rgb_stack[i] - old_stack[i])
    diff /= 3.0
    change_rgb = np.zeros(diff.shape + (3,), dtype=np.uint8)
    if valid.any():
        lo, hi = np.percentile(diff[valid], (5, 95))
        x = np.clip((diff - lo) / max(hi - lo, 1e-6), 0, 1)
        # dark = stable, yellow/red = changed
        change_rgb[..., 0] = np.where(valid, (x * 255).astype(np.uint8), 0)
        change_rgb[..., 1] = np.where(valid, (x * 160).astype(np.uint8), 0)
        change_rgb[..., 2] = np.where(valid, (40 * (1 - x)).astype(np.uint8), 0)
    save_png(change_rgb, ASSETS / "change.png")

    info = {
        "older_id": older.id,
        "older_datetime": older.datetime.isoformat() if older.datetime else None,
        "older_cloud": older.properties.get("eo:cloud_cover"),
        "current_id": current_id,
        "mean_abs_diff": round(float(diff[valid].mean()), 1) if valid.any() else None,
    }
    (ASSETS / "change_meta.json").write_text(json.dumps(info, indent=2))
    print("change meta", info)
    return info


def patch_analytics(tone, bright):
    path = ASSETS / "region_analytics.json"
    data = json.loads(path.read_text())
    segs = np.array(data["labels"], dtype=int).reshape(data["height"], data["width"])
    valid = bright > 0
    for sid, entry in data["stats"].items():
        mask = segs == int(sid)
        vmask = mask & valid
        if not vmask.any():
            entry["tone"] = None
            entry["brightness_mean"] = None
            continue
        vals = bright[vmask]
        entry["brightness_mean"] = round(float(vals.mean()), 1)
        # majority tone class
        tvals = tone[vmask]
        if tvals.size:
            counts = np.bincount(tvals, minlength=4)
            maj = int(np.argmax(counts[1:]) + 1) if counts[1:].sum() else 0
            label = {0: None, 1: "vegetation", 2: "bright_built", 3: "dark_bare"}[maj]
            entry["tone"] = label
    analysis = set(data.get("analysis", []))
    analysis.update(["ndvi", "brightness_tone", "edge", "truecolor_change", "region_profile"])
    data["analysis"] = sorted(analysis)
    path.write_text(json.dumps(data, separators=(",", ":")))
    print("patched analytics", path)


def main():
    geom, bbox = load_aoi()
    b02, profile = read_band(next(SENT.glob("*_B02.tif")))
    b03, _ = read_band(next(SENT.glob("*_B03.tif")))
    b04, _ = read_band(next(SENT.glob("*_B04.tif")))

    ndvi_path = next(SENT.glob("*_NDVI.tif"), None)
    if ndvi_path:
        with rasterio.open(ndvi_path) as src:
            ndvi = src.read(1).astype(np.float32)
            ndvi[ndvi < -1] = np.nan
    else:
        ndvi = np.full_like(b02, np.nan)

    print("1) brightness / tone…")
    bright, tone, br_rgb, tone_rgb, counts = brightness_and_tone(b02, b03, b04, ndvi)
    save_png(br_rgb, ASSETS / "brightness.png")
    save_png(tone_rgb, ASSETS / "tone.png")
    (ASSETS / "tone_counts.json").write_text(json.dumps(counts, indent=2))
    print("tone counts", counts)

    print("2) edge / structure…")
    valid = bright > 0
    _, edge_rgb = edge_structure(bright, valid)
    save_png(edge_rgb, ASSETS / "edges.png")

    print("3) true-color change…")
    meta = json.loads(next(SENT.glob("*.json")).read_text())
    current_stack = np.stack([b04, b03, b02], axis=0)
    truecolor_change(geom, bbox, meta["id"], profile, current_stack)

    print("patch region analytics…")
    patch_analytics(tone, bright)
    print("done")


if __name__ == "__main__":
    main()
