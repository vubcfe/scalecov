# Offline example

Reproduces the BARC coverage tables of the paper's Supplementary material from residuals stored in this folder, without network access or model fitting (about 10 s).

```bash
python examples/offline/run.py --out offline_out      # writes coverage_corn.csv and coverage_soybean.csv
python examples/offline/check.py offline_out          # compares them with reference/ (relative tolerance 1e-9)
```

`data/barc_farm_s0.csv.gz` holds, for every 10 m pixel of the BARC yield example (`examples/barc`, seed 0, five folds of whole farms): crop, farm, section, year, harvest record, fold, UTM coordinates (EPSG:32618), the out-of-fold residual `error` (observed minus predicted yield, t/ha) and the nested calibration residuals `error_cal_<k>`. For a pixel of fold j, `error_cal_<k>` is its residual from a model trained on the folds other than j and k; it is missing for the pixels of fold k. The BARC Gridded Yield Data Archive (doi:10.15482/usda.adc/28950746) is in the U.S. public domain.

Farms are the sampling units. With four (corn) or five (soybean) calibration farms per fold, intervals of the pixel quantile and of the direct constructions are infinite at 90 % and above; they are counted in `n_infinite` and excluded from coverage, width and interval score.

Continuous integration runs both scripts on Linux, macOS and Windows, with the oldest and the newest supported versions of Python and of the dependencies.
