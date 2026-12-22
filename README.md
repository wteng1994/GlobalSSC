# Global coastal suspended sediment concentration

Use Python 3.13 and Git LFS. Each script runs independently and writes to [figures](figures/).

```sh
git lfs pull
python -m pip install -r requirements.txt
python 08_ssc_change_ww_sla.py
```

## Data

- [long_term_ssc.csv](data/long_term_ssc.csv) — Long-term mean SSC (2000–2020) and coastal characteristics.
- [ssc_change.csv](data/ssc_change.csv) — Quarterly SSC (2000–2019) and trends in SSC and environmental variables.
- [environment.nc](data/environment.nc) — ERA5 fields, sea-level data and map layers.

## Scripts

### Long-term SSC

- [01_ssc_map.py](01_ssc_map.py) — Fig. 1c
- [02_ssc_distribution.py](02_ssc_distribution.py) — Fig. 1d
- [03_ssc_slope.py](03_ssc_slope.py) — Fig. 2
- [04_ssc_ecdf_by_class.py](04_ssc_ecdf_by_class.py) — Extended Data Fig. 2
- [05_ssc_environment.py](05_ssc_environment.py) — Extended Data Figs. 5–6
- [06_ssc_driver_model.py](06_ssc_driver_model.py) — Extended Data Fig. 7

### SSC change

- [07_ssc_change_distribution.py](07_ssc_change_distribution.py) — Extended Data Fig. 8
- [08_ssc_change_ww_sla.py](08_ssc_change_ww_sla.py) — Fig. 3 and Extended Data Figs. 10–12
- [09_ssc_change_environment.py](09_ssc_change_environment.py) — Extended Data Fig. 9
- [10_ssc_change_driver_model.py](10_ssc_change_driver_model.py) — Extended Data Fig. 13

### Other analyses

- [11_era5_maps.py](11_era5_maps.py) — Extended Data Fig. 3
- [12_river_influence.py](12_river_influence.py) — Extended Data Fig. 4
