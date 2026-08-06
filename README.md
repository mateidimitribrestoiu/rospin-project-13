# Rospin---Crop-type-classification-from-satellite-time-series
This repository contains the source code for Project 13, focused on crop type classification using Sentinel-2 satellite time-series data from the BreizhCrops dataset.

The project is modularly structured to support both classic Machine Learning experiments and Deep Learning architectures.

Project Structure:

data/: The core data pipeline. Contains dataset_loader.py for downloading, processing, and formatting Sentinel-2 data. (Local raw data is ignored via .gitignore).

models/: Model architectures. This is where classical Machine Learning models (e.g., Random Forest, XGBoost) and Deep Learning models (e.g., TempCNN, LSTM) will be implemented.

utils/: Reusable helper functions (metrics, evaluation plots, custom loss functions).

stretch_goal/: Advanced project features (spatial cross-validation, map visualizations, etc.).

eda.py: Script dedicated to Exploratory Data Analysis (class distributions, parcel counts, visualizations).

requirements.txt: List of dependencies required to run the project.
