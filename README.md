## **From Pixels to Pitches: AI-Learning for NDVI estimation and Football Pitch Detection in Zurich**

In this project you will train a GeoAI U-Net model to predict NDVI values across 26 different grass football pitches in the city of Zurich for the year 2022. By analysing high resolution Vexcel imagery (RGB and NIR), calulating NDVI values, and training a regression model you can uncover how well RGB images can estimate NDVI values. 

## Research questions answered in this project:

How accurately can high-resolution Vexcel RGB imagery be used to predict NDVI values within Zurich football pitches, and how well does the model generalize to pitches it was not trained on?


## Data Sources
Dataset: Vexcel aerial imagery of selected football pitches in Zurich (full list can be found in "TrainingPitches.xlsx")

Provider: Vexcel Data Program; accessed through the university course notebook

Data type: High resolution aerial orthophotos with RGB and NIR bands

Study area fit: Covers the selected pitches across Zurich’s twelve districts

Time period fit: 2022 imagery, represents a single time period

Resolution: 7.5 cm per pixel

Format: Multiband GeoTIFF, coordinate system EPSG:2056

Access route: Vexcel account and access token, using the university-provided notebook

Licence: University academic agreement, limits image upload and publication

Main use in project: RGB bands were model inputs for NDVI regression, red and NIR bands were used to calculate reference NDVI targets

Main limitation: Restricted access and licensing limit reproducibility and sharing, the imagery also covers a limited area and time period

Decision: Retained because its fine spatial resolution and RGB/NIR bands suit the project’s NDVI prediction task.


## Software and Libraries needed for the project:
%pip install -U leafmap "localtileserver>=0.10.6,<1"

%pip install lxml

import geopandas as gpd 

import pandas as pd

import matplotlib.pyplot as plt

import contextily as ctx

import rasterio

import numpy as np

import os

import shapely

import requests

import geoai

import re

import json

import fiona

import leafmap.foliumap as leafmap

import pystac_client

from pathlib import Path

from rasterio.enums import Resampling

from pyproj import Transformer

from collections import defaultdict

from urllib.parse import urljoin, urlparse

from rasterio.merge import merge

from PIL import Image

from sklearn.metrics import mean_squared_error, r2_score

from shapely.geometry import box

from geoai.timm_regress import train_pixel_regressor

from rasterio.features import rasterize

from rasterio.warp import reproject, Resampling

from geoai.timm_regress import predict_raster

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


## Reproducing the Environment
This project requires a specific spatial software stack. To recreate the environment:
1. Ensure you have Conda installed.
2. Run: `conda env create -f environment.yml`
3. Activate: `conda activate FootballpitchProject`

Execution Order: 
Run the `vexcel_dowload.ipynb` notebook first and copy in your API access Token (link to access can be found in section 3: Log in)
Run the `FootballPitchNDVI.ipynb` notebook from top to bottom