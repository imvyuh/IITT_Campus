"""
Fetch the latest Sentinel-2 image for an AOI using the STAC API
(Microsoft Planetary Computer).
"""

from pathlib import Path
import json

import geopandas as gpd
import planetary_computer
import pystac_client
import rasterio
from rasterio.mask import mask
from rasterio.enums import Resampling
from PIL import Image
import numpy as np


STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "sentinel-2-l2a"
MAX_CLOUD = 30  # percent


def load_aoi(geojson_path: str | Path):
    gdf = gpd.read_file(geojson_path)
    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=4326)
    elif gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)

    # Drop Z if present; STAC expects 2D coords
    geom = gdf.geometry.union_all()
    if geom.has_z:
        from shapely.ops import transform

        geom = transform(lambda x, y, z=None: (x, y), geom)

    return geom, list(geom.bounds)  # [minx, miny, maxx, maxy]


def search_latest(bbox, max_cloud: float = MAX_CLOUD):
    catalog = pystac_client.Client.open(
        STAC_URL,
        modifier=planetary_computer.sign_inplace,
    )

    search = catalog.search(
        collections=[COLLECTION],
        bbox=bbox,
        query={"eo:cloud_cover": {"lt": max_cloud}},
        sortby=[{"field": "datetime", "direction": "desc"}],
        max_items=20,
    )

    items = list(search.items())
    if not items:
        raise RuntimeError("No Sentinel-2 scenes found for this AOI / cloud filter.")

    latest = items[0]
    print(f"Latest scene : {latest.id}")
    print(f"Datetime     : {latest.datetime}")
    print(f"Cloud cover  : {latest.properties.get('eo:cloud_cover')}%")
    return latest


def clip_band(href: str, geom, out_path: Path):
    """Download and clip one band to the AOI."""
    with rasterio.open(href) as src:
        aoi = [json.loads(gpd.GeoSeries([geom], crs="EPSG:4326").to_crs(src.crs).to_json())["features"][0]["geometry"]]
        data, transform = mask(src, aoi, crop=True, filled=True)
        meta = src.meta.copy()
        meta.update(
            {
                "height": data.shape[1],
                "width": data.shape[2],
                "transform": transform,
                "compress": "lzw",
            }
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(out_path, "w", **meta) as dst:
            dst.write(data)
    return out_path


def make_rgb_preview(item, geom, out_dir: Path) -> Path:
    """Clip B04/B03/B02 and write a simple RGB PNG preview."""
    out_dir.mkdir(parents=True, exist_ok=True)

    bands = {}
    for name in ("B04", "B03", "B02"):  # R, G, B
        href = item.assets[name].href
        tif = out_dir / f"{item.id}_{name}.tif"
        clip_band(href, geom, tif)
        with rasterio.open(tif) as src:
            bands[name] = src.read(1).astype("float32")

    # Align to smallest shape (safety) and stretch for display
    h = min(a.shape[0] for a in bands.values())
    w = min(a.shape[1] for a in bands.values())
    rgb = np.stack([bands["B04"][:h, :w], bands["B03"][:h, :w], bands["B02"][:h, :w]], axis=-1)

    # Percentile stretch (ignore zeros / nodata)
    valid = rgb > 0
    out = np.zeros_like(rgb, dtype=np.uint8)
    for i in range(3):
        ch = rgb[..., i]
        m = valid[..., i]
        if not m.any():
            continue
        lo, hi = np.percentile(ch[m], (2, 98))
        stretched = np.clip((ch - lo) / max(hi - lo, 1e-6), 0, 1)
        out[..., i] = (stretched * 255).astype(np.uint8)

    png = out_dir / f"{item.id}_rgb.png"
    Image.fromarray(out).save(png)
    return png


def main():
    aoi_path = Path("IITT.geojson")
    out_dir = Path("sentinel_latest")

    geom, bbox = load_aoi(aoi_path)
    print(f"AOI bbox: {bbox}")

    item = search_latest(bbox)

    # Save STAC item metadata
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / f"{item.id}.json"
    meta_path.write_text(json.dumps(item.to_dict(), indent=2, default=str))
    print(f"Saved item metadata -> {meta_path}")

    # Visual + clipped RGB bands
    png = make_rgb_preview(item, geom, out_dir)
    print(f"Saved RGB preview   -> {png}")
    print(f"Clipped TIFFs       -> {out_dir}")


if __name__ == "__main__":
    main()
