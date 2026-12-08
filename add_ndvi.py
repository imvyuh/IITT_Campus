"""Step 1 analysis: clip B08, compute NDVI, refresh region analytics + preview."""

from pathlib import Path
import json

import geopandas as gpd
import numpy as np
import planetary_computer
import rasterio
from rasterio.mask import mask
from PIL import Image
from shapely.ops import transform


ROOT = Path(__file__).resolve().parent
SENT = ROOT / "sentinel_latest"
SLIC = ROOT / "slic_out"
ASSETS = ROOT / "dashboard" / "assets"
AOI = ROOT / "IITT.geojson"


def load_aoi():
    gdf = gpd.read_file(AOI)
    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=4326)
    elif gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)
    geom = gdf.geometry.union_all()
    if getattr(geom, "has_z", False):
        geom = transform(lambda x, y, z=None: (x, y), geom)
    return geom


def clip_href(href: str, geom, out_path: Path, ref_path: Path):
    """Clip band to AOI, aligned to an existing clipped band grid."""
    with rasterio.open(ref_path) as ref:
        dst_crs = ref.crs
        dst_transform = ref.transform
        dst_shape = (ref.height, ref.width)

    with rasterio.open(href) as src:
        aoi = [
            json.loads(
                gpd.GeoSeries([geom], crs="EPSG:4326").to_crs(src.crs).to_json()
            )["features"][0]["geometry"]
        ]
        data, transform_ = mask(src, aoi, crop=True, filled=True)
        meta = src.meta.copy()
        meta.update(
            {
                "height": data.shape[1],
                "width": data.shape[2],
                "transform": transform_,
                "compress": "lzw",
            }
        )

        # Resample to match RGB clip grid if shapes differ
        if (data.shape[1], data.shape[2]) != dst_shape or src.crs != dst_crs:
            from rasterio.warp import reproject, Resampling

            dest = np.zeros(dst_shape, dtype=data.dtype)
            reproject(
                source=data[0],
                destination=dest,
                src_transform=transform_,
                src_crs=src.crs,
                dst_transform=dst_transform,
                dst_crs=dst_crs,
                resampling=Resampling.bilinear,
            )
            data = dest[np.newaxis, ...]
            meta.update(
                {
                    "height": dst_shape[0],
                    "width": dst_shape[1],
                    "transform": dst_transform,
                    "crs": dst_crs,
                }
            )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(out_path, "w", **meta) as dst:
            dst.write(data)
    return out_path


def ndvi_preview(nir: np.ndarray, red: np.ndarray, out_png: Path):
    valid = (nir > 0) & (red > 0)
    ndvi = np.full(nir.shape, np.nan, dtype=np.float32)
    ndvi[valid] = (nir[valid] - red[valid]) / (nir[valid] + red[valid] + 1e-6)

    # Map NDVI [-0.2, 0.8] → green-brown palette for a tiny PNG
    vis = np.clip((ndvi + 0.2) / 1.0, 0, 1)
    rgb = np.zeros(nir.shape + (3,), dtype=np.uint8)
    # brown → yellow → green
    rgb[..., 0] = (np.where(valid, (1 - vis) * 180 + 40, 0)).astype(np.uint8)
    rgb[..., 1] = (np.where(valid, vis * 200 + 40, 0)).astype(np.uint8)
    rgb[..., 2] = (np.where(valid, 30, 0)).astype(np.uint8)
    Image.fromarray(rgb).save(out_png)
    return ndvi


def refresh_analytics(ndvi: np.ndarray):
    segs = np.load(
        next(SLIC.glob("*_segments.npy"))
    )
    bands = {}
    for name in ("B02", "B03", "B04", "B08"):
        p = next(SENT.glob(f"*_{name}.tif"))
        with rasterio.open(p) as src:
            bands[name] = src.read(1).astype(np.float32)

    valid = bands["B04"] > 0
    stats = {}
    for sid in range(1, int(segs.max()) + 1):
        mask = segs == sid
        vmask = mask & valid & np.isfinite(ndvi)
        nv = int(vmask.sum())
        entry = {"n": int(mask.sum()), "valid": nv}
        for name, arr in bands.items():
            vals = arr[vmask]
            if vals.size == 0:
                entry[name] = None
            else:
                entry[name] = {
                    "mean": round(float(vals.mean()), 1),
                    "median": round(float(np.median(vals)), 1),
                    "std": round(float(vals.std()), 1),
                    "min": round(float(vals.min()), 1),
                    "max": round(float(vals.max()), 1),
                }
        if nv > 0:
            vals = ndvi[vmask]
            entry["ndvi"] = {
                "mean": round(float(vals.mean()), 3),
                "median": round(float(np.median(vals)), 3),
                "std": round(float(vals.std()), 3),
                "min": round(float(vals.min()), 3),
                "max": round(float(vals.max()), 3),
            }
            r, g, b = bands["B04"][vmask], bands["B03"][vmask], bands["B02"][vmask]
            entry["brightness"] = round(float(((r + g + b) / 3).mean()), 1)
            entry["rg_ratio"] = round(float((r.mean() + 1e-6) / (g.mean() + 1e-6)), 3)
        else:
            entry["ndvi"] = None
        stats[str(sid)] = entry

    payload = {
        "width": int(segs.shape[1]),
        "height": int(segs.shape[0]),
        "n_segments": int(segs.max()),
        "analysis": ["ndvi"],
        "labels": segs.astype(int).reshape(-1).tolist(),
        "stats": stats,
        "aoi_ndvi": {
            "mean": round(float(ndvi[np.isfinite(ndvi)].mean()), 3),
            "median": round(float(np.nanmedian(ndvi)), 3),
        },
    }
    out = ASSETS / "region_analytics.json"
    out.write_text(json.dumps(payload, separators=(",", ":")))
    print("analytics ->", out, "bytes", out.stat().st_size)
    print("AOI NDVI", payload["aoi_ndvi"])


def main():
    import pystac
    import pystac_client

    geom = load_aoi()
    raw = json.loads(next(SENT.glob("*.json")).read_text())
    item_id = raw["id"]
    ref = next(SENT.glob("*_B04.tif"))

    # Re-fetch + sign item (saved hrefs expire)
    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )
    item = catalog.get_collection("sentinel-2-l2a").get_item(item_id)
    if item is None:
        # fallback: search by id
        item = next(catalog.search(collections=["sentinel-2-l2a"], ids=[item_id]).items())
    item = planetary_computer.sign(item)

    b08_path = SENT / f"{item_id}_B08.tif"
    href = item.assets["B08"].href
    print("clipping B08…")
    clip_href(href, geom, b08_path, ref)

    with rasterio.open(ref) as src:
        red = src.read(1).astype(np.float32)
    with rasterio.open(b08_path) as src:
        nir = src.read(1).astype(np.float32)

    ASSETS.mkdir(parents=True, exist_ok=True)
    ndvi = ndvi_preview(nir, red, ASSETS / "ndvi.png")
    # also save float geotiff for later steps
    with rasterio.open(ref) as src:
        meta = src.meta.copy()
        meta.update(dtype="float32", count=1, compress="lzw", nodata=-9999)
        out_tif = SENT / f"{item_id}_NDVI.tif"
        arr = np.where(np.isfinite(ndvi), ndvi, -9999).astype(np.float32)
        with rasterio.open(out_tif, "w", **meta) as dst:
            dst.write(arr, 1)
        print("NDVI tif ->", out_tif)

    refresh_analytics(ndvi)
    print("NDVI preview ->", ASSETS / "ndvi.png")


if __name__ == "__main__":
    main()
