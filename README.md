# IITT_Campus

Superpixel segmentation analysis for the IITT campus AOI.

## Pipeline

1. Shapefile → GeoJSON (`shp_to_geojson.py`)
2. Latest Sentinel-2 via STAC (`sentinel_stac_latest.py`)
3. SLIC segmentation (`slic_segmentation.py`)

## Dashboard

GitHub Pages hosts the work summary:

**https://imvyuh.github.io/IITT_Campus/**

## Local run

```bash
python shp_to_geojson.py
python sentinel_stac_latest.py
python slic_segmentation.py
```
