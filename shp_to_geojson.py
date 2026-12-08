"""Convert a shapefile ZIP to GeoJSON."""

from pathlib import Path
import zipfile
import tempfile

import geopandas as gpd


def find_shp(folder: Path) -> Path:
    shp_files = list(folder.rglob("*.shp"))
    if not shp_files:
        raise FileNotFoundError(f"No .shp found inside {folder}")
    return shp_files[0]


def shp_zip_to_geojson(zip_path: str | Path, out_path: str | Path | None = None) -> Path:
    zip_path = Path(zip_path)
    if not zip_path.exists():
        raise FileNotFoundError(f"ZIP not found: {zip_path}")

    out_path = Path(out_path) if out_path else zip_path.with_suffix(".geojson")

    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp)

        shp = find_shp(Path(tmp))
        gdf = gpd.read_file(shp)

        # GeoJSON expects WGS84 (EPSG:4326)
        if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
            gdf = gdf.to_crs(epsg=4326)

        gdf.to_file(out_path, driver="GeoJSON")

    print(f"Wrote {out_path} ({len(gdf)} features)")
    return out_path


if __name__ == "__main__":
    shp_zip_to_geojson("IITT.zip", "IITT.geojson")
