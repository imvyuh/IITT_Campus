"""
Campus monitoring (Sentinel-2 capable):
- Vegetation fraction over time (2 dates)
- Impervious / roof proxy from NDBI
- Shadow / illumination check
- Cloud screening summary
- NDVI & NDBI difference maps
- Zone summary (per SLIC region)

Higher-res / thermal / DSM left as future flags in monitoring_summary.json.
"""

from pathlib import Path
import json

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
SLIC = ROOT / "slic_out"
ASSETS = ROOT / "dashboard" / "assets"
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"


def load_aoi():
    gdf = gpd.read_file(ROOT / "IITT.geojson")
    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=4326)
    elif gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)
    geom = gdf.geometry.union_all()
    if getattr(geom, "has_z", False):
        geom = transform(lambda x, y, z=None: (x, y), geom)
    return geom, list(geom.bounds)


def ref_profile():
    with rasterio.open(next(SENT.glob("*_B04.tif"))) as src:
        return src.profile.copy(), src.read(1).astype(np.float32)


def clip_to_ref(href, geom, profile):
    h, w = profile["height"], profile["width"]
    with rasterio.open(href) as src:
        aoi = [
            json.loads(
                gpd.GeoSeries([geom], crs="EPSG:4326").to_crs(src.crs).to_json()
            )["features"][0]["geometry"]
        ]
        data, transform_ = mask(src, aoi, crop=True, filled=True)
        dest = np.zeros((h, w), dtype=np.float32)
        reproject(
            source=data[0].astype(np.float32),
            destination=dest,
            src_transform=transform_,
            src_crs=src.crs,
            dst_transform=profile["transform"],
            dst_crs=profile["crs"],
            resampling=Resampling.bilinear,
        )
    return dest


def get_signed_item(item_id):
    catalog = pystac_client.Client.open(STAC, modifier=planetary_computer.sign_inplace)
    item = catalog.get_collection("sentinel-2-l2a").get_item(item_id)
    if item is None:
        item = next(catalog.search(collections=["sentinel-2-l2a"], ids=[item_id]).items())
    return planetary_computer.sign(item)


def index_pair(a, b):
    out = np.full(a.shape, np.nan, dtype=np.float32)
    valid = (a > 0) & (b > 0)
    out[valid] = (a[valid] - b[valid]) / (a[valid] + b[valid] + 1e-6)
    return out


def save_index_png(arr, path, low=-0.2, high=0.6, mode="veg"):
    valid = np.isfinite(arr)
    vis = np.clip((arr - low) / max(high - low, 1e-6), 0, 1)
    rgb = np.zeros(arr.shape + (3,), dtype=np.uint8)
    if mode == "veg":
        rgb[..., 0] = np.where(valid, ((1 - vis) * 180 + 40), 0).astype(np.uint8)
        rgb[..., 1] = np.where(valid, (vis * 200 + 40), 0).astype(np.uint8)
        rgb[..., 2] = np.where(valid, 30, 0).astype(np.uint8)
    elif mode == "built":
        # blue low → magenta high built-up
        rgb[..., 0] = np.where(valid, (vis * 220 + 20), 0).astype(np.uint8)
        rgb[..., 1] = np.where(valid, ((1 - vis) * 80), 0).astype(np.uint8)
        rgb[..., 2] = np.where(valid, (vis * 180 + 40), 0).astype(np.uint8)
    else:  # divergence change: blue decrease, red increase
        mid = 0.0
        pos = np.clip((arr - mid) / 0.35, 0, 1)
        neg = np.clip((mid - arr) / 0.35, 0, 1)
        rgb[..., 0] = np.where(valid, (pos * 220).astype(np.uint8), 0)
        rgb[..., 1] = np.where(valid, ((1 - pos - neg).clip(0, 1) * 40).astype(np.uint8), 0)
        rgb[..., 2] = np.where(valid, (neg * 220).astype(np.uint8), 0)
    ASSETS.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path)
    print("wrote", path)


def save_mask_png(mask, path, color=(46, 160, 67)):
    rgb = np.zeros(mask.shape + (3,), dtype=np.uint8)
    rgb[mask] = color
    # faint background for context
    rgb[~mask & (mask == mask)] = (25, 28, 32)
    Image.fromarray(rgb).save(path)
    print("wrote", path)


def fraction(mask, valid):
    n = int(valid.sum())
    if n == 0:
        return None
    return round(100.0 * float(mask.sum()) / n, 2)


def main():
    geom, _ = load_aoi()
    profile, b04_cur = ref_profile()
    change_meta = json.loads((ASSETS / "change_meta.json").read_text())
    cur_id = change_meta["current_id"]
    old_id = change_meta["older_id"]

    print("signing items…")
    cur = get_signed_item(cur_id)
    old = get_signed_item(old_id)

    # Current bands
    b08_cur_path = next(SENT.glob("*_B08.tif"), None)
    if b08_cur_path:
        with rasterio.open(b08_cur_path) as src:
            b08_cur = src.read(1).astype(np.float32)
    else:
        b08_cur = clip_to_ref(cur.assets["B08"].href, geom, profile)

    print("clip B11 current…")
    b11_cur = clip_to_ref(cur.assets["B11"].href, geom, profile)
    meta = profile.copy()
    meta.update(dtype="float32", count=1, compress="lzw")
    with rasterio.open(SENT / f"{cur_id}_B11.tif", "w", **meta) as dst:
        dst.write(b11_cur, 1)

    ndvi_cur_path = next(SENT.glob("*_NDVI.tif"))
    with rasterio.open(ndvi_cur_path) as src:
        ndvi_cur = src.read(1).astype(np.float32)
        ndvi_cur[ndvi_cur < -1] = np.nan

    ndbi_cur = index_pair(b11_cur, b08_cur)
    with rasterio.open(SENT / f"{cur_id}_NDBI.tif", "w", **meta) as dst:
        arr = np.where(np.isfinite(ndbi_cur), ndbi_cur, -9999).astype(np.float32)
        dst.write(arr, 1)

    # Older NIR/Red/SWIR
    print("clip older B04/B08/B11…")
    b04_old = clip_to_ref(old.assets["B04"].href, geom, profile)
    b08_old = clip_to_ref(old.assets["B08"].href, geom, profile)
    b11_old = clip_to_ref(old.assets["B11"].href, geom, profile)
    b02_old = clip_to_ref(old.assets["B02"].href, geom, profile)
    b03_old = clip_to_ref(old.assets["B03"].href, geom, profile)

    ndvi_old = index_pair(b08_old, b04_old)
    ndbi_old = index_pair(b11_old, b08_old)

    valid_cur = b04_cur > 0
    valid_old = b04_old > 0
    valid_both = valid_cur & valid_old

    veg_cur = valid_cur & np.isfinite(ndvi_cur) & (ndvi_cur >= 0.35)
    veg_old = valid_old & np.isfinite(ndvi_old) & (ndvi_old >= 0.35)
    imperv_cur = valid_cur & np.isfinite(ndbi_cur) & (ndbi_cur >= 0.05)
    imperv_old = valid_old & np.isfinite(ndbi_old) & (ndbi_old >= 0.05)

    # Illumination / shadow proxy: mean brightness
    bright_cur = np.zeros_like(b04_cur)
    bright_old = np.zeros_like(b04_old)
    # need B02/B03 current
    with rasterio.open(next(SENT.glob("*_B02.tif"))) as src:
        b02_cur = src.read(1).astype(np.float32)
    with rasterio.open(next(SENT.glob("*_B03.tif"))) as src:
        b03_cur = src.read(1).astype(np.float32)
    bright_cur[valid_cur] = (b02_cur[valid_cur] + b03_cur[valid_cur] + b04_cur[valid_cur]) / 3
    bright_old[valid_old] = (b02_old[valid_old] + b03_old[valid_old] + b04_old[valid_old]) / 3
    mean_b_cur = float(bright_cur[valid_cur].mean()) if valid_cur.any() else None
    mean_b_old = float(bright_old[valid_old].mean()) if valid_old.any() else None
    illum_ratio = round(mean_b_cur / mean_b_old, 3) if mean_b_cur and mean_b_old else None
    # dark fraction as shadow proxy
    shadow_cur = valid_cur & (bright_cur <= np.percentile(bright_cur[valid_cur], 15))
    shadow_old = valid_old & (bright_old <= np.percentile(bright_old[valid_old], 15))

    ndvi_diff = np.full_like(ndvi_cur, np.nan)
    ndbi_diff = np.full_like(ndbi_cur, np.nan)
    ndvi_diff[valid_both] = ndvi_cur[valid_both] - ndvi_old[valid_both]
    ndbi_diff[valid_both] = ndbi_cur[valid_both] - ndbi_old[valid_both]

    # Previews
    save_index_png(ndbi_cur, ASSETS / "ndbi.png", low=-0.3, high=0.3, mode="built")
    save_index_png(ndvi_diff, ASSETS / "ndvi_change.png", low=-0.35, high=0.35, mode="diff")
    save_index_png(ndbi_diff, ASSETS / "ndbi_change.png", low=-0.35, high=0.35, mode="diff")
    save_mask_png(veg_cur, ASSETS / "veg_mask.png", color=(46, 160, 67))
    save_mask_png(imperv_cur, ASSETS / "impervious_mask.png", color=(210, 90, 60))
    save_mask_png(shadow_cur, ASSETS / "shadow_mask.png", color=(80, 100, 140))

    # Simple rule-based land-cover sketch (not ML)
    lc = np.zeros(b04_cur.shape, dtype=np.uint8)
    # 1 tree/dense veg, 2 grass/sparse, 3 building/impervious, 4 bare/bright, 5 dark/shadow
    lc[valid_cur & np.isfinite(ndvi_cur) & (ndvi_cur >= 0.5)] = 1
    lc[valid_cur & np.isfinite(ndvi_cur) & (ndvi_cur >= 0.35) & (ndvi_cur < 0.5)] = 2
    lc[valid_cur & (lc == 0) & np.isfinite(ndbi_cur) & (ndbi_cur >= 0.05)] = 3
    lc[valid_cur & (lc == 0) & (bright_cur >= np.percentile(bright_cur[valid_cur], 70))] = 4
    lc[valid_cur & (lc == 0)] = 5
    lc_rgb = np.zeros(b04_cur.shape + (3,), dtype=np.uint8)
    palette = {
        1: (20, 120, 40),
        2: (120, 180, 60),
        3: (180, 70, 50),
        4: (200, 180, 120),
        5: (70, 80, 100),
    }
    for k, col in palette.items():
        lc_rgb[lc == k] = col
    Image.fromarray(lc_rgb).save(ASSETS / "landcover_sketch.png")
    print("wrote", ASSETS / "landcover_sketch.png")

    summary = {
        "cloud_screening": {
            "current_cloud_pct": json.loads(next(SENT.glob("*.json")).read_text())["properties"].get("eo:cloud_cover"),
            "older_cloud_pct": change_meta.get("older_cloud"),
            "filter_threshold_pct": 30,
            "note": "STAC eo:cloud_cover filter already applied when selecting scenes",
        },
        "vegetation_fraction_pct": {
            "current_2026_11_20": fraction(veg_cur, valid_cur),
            "older_2026_10_04": fraction(veg_old, valid_old),
            "delta_pp": round(
                fraction(veg_cur, valid_cur) - fraction(veg_old, valid_old), 2
            )
            if fraction(veg_cur, valid_cur) is not None and fraction(veg_old, valid_old) is not None
            else None,
            "rule": "NDVI >= 0.35",
        },
        "impervious_fraction_pct": {
            "current": fraction(imperv_cur, valid_cur),
            "older": fraction(imperv_old, valid_old),
            "delta_pp": round(
                fraction(imperv_cur, valid_cur) - fraction(imperv_old, valid_old), 2
            )
            if fraction(imperv_cur, valid_cur) is not None and fraction(imperv_old, valid_old) is not None
            else None,
            "rule": "NDBI >= 0.05 (roof/impervious proxy)",
        },
        "illumination_check": {
            "mean_brightness_current": round(mean_b_cur, 1) if mean_b_cur else None,
            "mean_brightness_older": round(mean_b_old, 1) if mean_b_old else None,
            "brightness_ratio_cur_over_old": illum_ratio,
            "shadow_fraction_pct_current": fraction(shadow_cur, valid_cur),
            "shadow_fraction_pct_older": fraction(shadow_old, valid_old),
            "ok_for_compare": bool(illum_ratio and 0.85 <= illum_ratio <= 1.15),
            "note": "If ratio far from 1, interpret change maps cautiously",
        },
        "change_detection": {
            "ndvi_diff_mean": round(float(np.nanmean(ndvi_diff)), 3) if valid_both.any() else None,
            "ndbi_diff_mean": round(float(np.nanmean(ndbi_diff)), 3) if valid_both.any() else None,
            "dates": ["2026-10-04", "2026-11-20"],
        },
        "future_needs_other_imagery": [
            {"name": "Object detection (buildings/vehicles)", "needs": "0.5–3 m imagery"},
            {"name": "DSM / height", "needs": "stereo or LiDAR"},
            {"name": "Thermal comfort / LST", "needs": "Landsat TIR"},
            {"name": "Detailed land-cover ML", "needs": "labels + optional higher res"},
        ],
        "landcover_sketch": {
            "classes": ["dense_veg", "grass_sparse", "impervious", "bare_bright", "dark_shadow"],
            "note": "Rule-based sketch from NDVI/NDBI/brightness — not a trained classifier",
        },
    }
    (ASSETS / "monitoring_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    # Zone summary into region analytics
    segs = np.load(next(SLIC.glob("*_segments.npy")))
    data = json.loads((ASSETS / "region_analytics.json").read_text())
    for sid, entry in data["stats"].items():
        mask = segs == int(sid)
        vmask = mask & valid_cur
        if not vmask.any():
            entry["ndbi"] = None
            entry["zone"] = None
            continue
        if np.isfinite(ndbi_cur[vmask]).any():
            vals = ndbi_cur[vmask]
            vals = vals[np.isfinite(vals)]
            entry["ndbi"] = {
                "mean": round(float(vals.mean()), 3),
                "median": round(float(np.median(vals)), 3),
                "std": round(float(vals.std()), 3),
                "min": round(float(vals.min()), 3),
                "max": round(float(vals.max()), 3),
            }
        else:
            entry["ndbi"] = None
        # majority landcover sketch class
        maj = int(np.bincount(lc[vmask], minlength=6).argmax())
        entry["zone"] = {
            0: None,
            1: "dense_veg",
            2: "grass_sparse",
            3: "impervious",
            4: "bare_bright",
            5: "dark_shadow",
        }[maj]
        if valid_both[mask].any():
            d = ndvi_diff[mask & valid_both]
            d = d[np.isfinite(d)]
            entry["ndvi_delta"] = round(float(d.mean()), 3) if d.size else None
            db = ndbi_diff[mask & valid_both]
            db = db[np.isfinite(db)]
            entry["ndbi_delta"] = round(float(db.mean()), 3) if db.size else None
        else:
            entry["ndvi_delta"] = None
            entry["ndbi_delta"] = None

    analysis = set(data.get("analysis", []))
    analysis.update([
        "ndbi",
        "veg_fraction",
        "impervious",
        "illumination",
        "ndvi_change",
        "ndbi_change",
        "zone_summary",
        "landcover_sketch",
    ])
    data["analysis"] = sorted(analysis)
    data["monitoring"] = {
        "veg_fraction_pct": summary["vegetation_fraction_pct"]["current_2026_11_20"],
        "impervious_fraction_pct": summary["impervious_fraction_pct"]["current"],
        "illum_ok": summary["illumination_check"]["ok_for_compare"],
    }
    (ASSETS / "region_analytics.json").write_text(json.dumps(data, separators=(",", ":")))
    print("updated region analytics + monitoring summary")


if __name__ == "__main__":
    main()
