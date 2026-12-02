# syntax=docker/dockerfile:1
# check=skip=FromPlatformFlagConstDisallowed
#
# Platform-independent environment for the figure pipeline (./reproduce_figures.sh).
# Useful on Intel macOS (or any machine) where installing the GDAL stack natively
# is difficult. The image is built for linux/amd64; it was tested with Docker Desktop
# on an Apple-silicon Mac (amd64 emulation). Any Docker host that runs linux/amd64
# images (x86-64 Linux, Intel Macs, Windows) should work, but was not tested.
#
# Build (from the repository root):
#   docker build --platform linux/amd64 -t wildfire-drone-routing .
#
# Run (Figures 2-5 use only committed data; Fig 6 needs the large raw inputs from
# HuggingFace, mounted read-only at the paths the scripts expect, see README):
#   docker run --rm --platform linux/amd64 \
#     -v "$PWD/fig6_inputs/data:/opt/wildfire_drone_routing/code/dataset_creation/nature_dataset_creation/data:ro" \
#     -v "$PWD/fig6_inputs/California2020Dataset_Day1:/opt/wildfire_drone_routing/California2020Dataset_Day1:ro" \
#     -v "$PWD/figures_out:/opt/wildfire_drone_routing/paper/Nature_Wildfires/Figures" \
#     wildfire-drone-routing
#
# The container runs ./reproduce_figures.sh and writes PDFs to figures_out/pdf/ and
# PNGs to figures_out/. Gurobi/Julia (benchmark Step 1) are not included: the
# figures are regenerated from the committed benchmark outputs.

FROM --platform=linux/amd64 condaforge/miniforge3:26.7.2-0

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# Same pinned environment as the native install (conda-forge only).
COPY environment_macos.yml /tmp/environment.yml
RUN conda env create -n wf -f /tmp/environment.yml \
 && conda clean --all --yes \
 && rm -f /tmp/environment.yml

# Latin Modern Roman, the serif font the figure scripts look for (Figs 3, 5, 6).
# Debian/Ubuntu install it under /usr/share/texmf; the scripts also search
# ~/texmf/fonts/opentype/public/lm/, so link it there. Without it, matplotlib
# falls back to DejaVu Serif (same content, different typography).
RUN apt-get update \
 && apt-get install -y --no-install-recommends fonts-lmodern \
 && rm -rf /var/lib/apt/lists/* \
 && mkdir -p /root/texmf/fonts/opentype/public \
 && ln -s /usr/share/texmf/fonts/opentype/public/lm /root/texmf/fonts/opentype/public/lm \
 && test -f /root/texmf/fonts/opentype/public/lm/lmroman10-regular.otf

ENV PATH=/opt/conda/envs/wf/bin:$PATH \
    PYTHON=/opt/conda/envs/wf/bin/python \
    MPLBACKEND=Agg \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /opt/wildfire_drone_routing
COPY . .

# Fail early if the geospatial stack is broken.
RUN python -c "import geopandas, pyogrio, rasterio, pyproj, shapely; from osgeo import gdal; \
print('GDAL', gdal.__version__, '| rasterio', rasterio.__version__, '| geopandas', geopandas.__version__)"

CMD ["./reproduce_figures.sh"]
