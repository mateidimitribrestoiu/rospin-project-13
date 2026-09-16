# DACIA5 2021 Romanian transfer case study

This is the current Romanian case study. It replaces the earlier unlabeled Bărăgan single-point experiment, retained only under `stretch_goal/archive/baragan_unlabeled/` for provenance.

## Location and data

- Public dataset: AI4AGRI DACIA5, 2021.
- Area: near Ghimbav, Brașov Metropolitan Area, Brașov County, Romania.
- Labels: official DACIA5 parcel polygons and crop labels.
- Romanian parcels were never used for model training or fusion-weight tuning.
- Sentinel-2 follows the trained 13-band ordering and scaling.
- Sentinel-1 uses VV, VH and VH−VV in dB and 14 dates with unambiguous ascending-orbit catalog matches.

## Supported-crop subset

The presentation result is restricted to crop definitions represented by the French training taxonomy: corn, common winter wheat and winter rapeseed. This gives 15 parcels. Spring wheat and Romanian grassland subclasses are excluded from the headline because their definitions and training support do not align cleanly enough for a fair transfer claim.

| Model | Correct | Accuracy |
|---|---:|---:|
| Sentinel-2 temporal Transformer | 14/15 | **93.3%** |
| Sentinel-2 LSTM | 11/15 | 73.3% |
| Frozen temporal S2/S1 blend | 14/15 | **93.3%** |

The fusion comparison applies the French-development weight `p = 0.48 × p(S2) + 0.52 × p(S1)` unchanged. It is distinct from the final French logistic stacker, whose S2 branch is the LSTM.

Radar preserves the temporal Transformer's strong result while supplying a cloud-independent sensing channel. This does not prove that fusion must outperform optical imagery under Romanian cloud cover; that requires a dedicated optical-degradation experiment.

Files include machine-readable metrics, all supported parcel decisions, the S1 orbit audit and the two approved presentation figures. This is a small cross-country transfer case study, not a Romania-wide accuracy estimate.
