# Historical early-season evaluation on FRH03

This experiment measures the initial Random Forest and Transformer after
retaining increasing fractions of each FRH03 parcel's valid Sentinel-2
observations. It does not include the LSTM or any final-refit model.

The CSV files contain overall and per-class measurements. The PNG files plot
accuracy, macro F1, and weighted F1 as the available season increases.
