# IITT Campus Watch

**iittnif-deeptech** · [github.com/iittnif](https://github.com/iittnif)

Lightweight campus view from Sentinel-2: plants, roofs & roads, change.

**Live:** https://imvyuh.github.io/IITT_Campus/

## What you see
- Plant cover and roofs/roads scores
- Before vs now photos
- Click patches for local scores
- Built change / plant change maps

## Local scripts

```bash
python shp_to_geojson.py
python sentinel_stac_latest.py
python slic_segmentation.py
python add_ndvi.py
python add_inreach_analysis.py
python add_campus_monitoring.py
```
