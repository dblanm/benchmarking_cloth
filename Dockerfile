# Headless CPU image for "Benchmarking the Sim-to-Real Gap in Cloth Manipulation"
# (RA-L 2024): MuJoCo, PyBullet and SOFA. SoftGym/Flex needs CUDA and is not included.
#
#   docker build -t benchmarking_cloth .
#
# Demo: MuJoCo, chequered rag, dynamic task (downloads one point cloud sequence):
#   docker run --rm --cpus=2 benchmarking_cloth
#
# Every engine, cloth and task against the full dataset (Zenodo 13823986, unzipped):
#   docker run --rm --cpus=2 -v <dataset folder>:/data:ro -v <output folder>:/out \
#     -e DATA_PATH=/data -e OUT_DIR=/out benchmarking_cloth \
#     python docker/run_benchmark.py --engines mujoco3 bullet sofa --cloths all --tasks all
FROM mambaorg/micromamba:1.5.10-jammy

USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git unzip libgl1 libglu1-mesa libglew2.2 libgomp1 libx11-6 \
        libegl1 libosmesa6 libopengl0 libxkbcommon0 libdbus-1-3 libfontconfig1 \
    && rm -rf /var/lib/apt/lists/*

# Python 3.8: the SofaPython3 bindings of the official SOFA v23.06 binaries need it.
# pytorch3d comes from conda-forge (CPU build).
RUN micromamba create -y -n bcm -c conda-forge --override-channels \
        python=3.8 pip "numpy=1.21" "pytorch3d=0.7.*=cpu*" "matplotlib-base=3.5.3" \
    && micromamba clean -ay
ENV PATH=/opt/conda/envs/bcm/bin:$PATH

# Versions of bcm.yml (the parameter search extras gpyopt and wandb are left out).
RUN pip install --no-cache-dir \
        imageio==2.21.2 pandas==2.0.3 gym==0.26.1 mujoco==3.1.0 pybullet==3.2.5 \
        scipy==1.7.3 opencv-python-headless==4.10.0.84 hydra-core==1.3.2 \
        hydra-optuna-sweeper==1.2.0 kornia==0.7.1 point_cloud_utils==0.30.4 \
        open3d-cpu==0.17.0 \
    && pip install --no-cache-dir --no-deps \
        "git+https://github.com/Barbany/sim_utils.git@6e423f059628ca8b4575e49c39aecce5d0baef17"

# SOFA v23.06 (the version of the paper), official binaries with SofaPython3.
RUN curl -fsSL --retry 5 -o /tmp/sofa.zip \
        https://github.com/sofa-framework/sofa/releases/download/v23.06.00/SOFA_v23.06.00_Linux.zip \
    && unzip -q /tmp/sofa.zip -d /opt && mv /opt/SOFA_v23.06.00_Linux /opt/sofa \
    && rm -rf /tmp/sofa.zip /opt/sofa/include /opt/sofa/share/sofa/examples
ENV SOFA_ROOT=/opt/sofa
# SofaPython3 links to libpython3.8.so.1.0, which here belongs to the conda environment.
RUN ln -s /opt/conda/envs/bcm/lib/libpython3.8.so.1.0 /opt/sofa/lib/

# bcm rewrites its MuJoCo XML and writes results/ inside the repository folder,
# so the user of the container owns the copy.
RUN useradd -m -s /bin/bash bench && mkdir -p /opt/bcm /data /out \
    && chown bench:bench /opt/bcm /data /out
WORKDIR /opt/bcm
COPY --chown=bench:bench setup.py README.md ./
COPY --chown=bench:bench bcm ./bcm
COPY --chown=bench:bench hydra_plugins ./hydra_plugins
COPY --chown=bench:bench docker ./docker

ENV MPLBACKEND=Agg PYTHONUNBUFFERED=1 OUT_DIR=/out OMP_NUM_THREADS=2
USER bench
CMD ["python", "docker/run_benchmark.py"]
