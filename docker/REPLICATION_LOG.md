---
venue: RAL
year: 2024
repo: dblanm__benchmarking_cloth
url: https://github.com/dblanm/benchmarking_cloth
commit: 178a9b9
paper: Benchmarking the Sim-to-Real Gap in Cloth Manipulation
languages: Python
ros: none
upstream_docker: "SOFA and Flex Dockerfiles, not built; bcm_sp3_Dockerfile adds bcm_requirements.txt, which is not in the repository"
replication_files: Dockerfile, docker/run_benchmark.py, docker/fetch_clouds.py
base_image: mambaorg/micromamba:1.5.10-jammy
gpu_required: "no (MuJoCo, PyBullet, SOFA); SoftGym/Flex needs CUDA and was left out"
data: "downloaded, the authors' dataset on Zenodo 13823986 (3.76 GB zip, 18 point cloud sequences); the default demo fetches one sequence (147 MB)"
demo: "simulates a rag held by two corners with the released fitted parameters and compares the vertices with the real point clouds (Chamfer and Hausdorff distance, Table III)"
run_command: docker build -t osrr/dblanm__benchmarking_cloth:demo . && docker run --rm --cpus=2 --memory=24g -e NVIDIA_VISIBLE_DEVICES=void osrr/dblanm__benchmarking_cloth:demo
result: partial
result_detail: "54 runs on the full public dataset: 25 of 36 cells of Table III for MuJoCo, Bullet and SOFA within 20% (dynamic 16/18, all of MuJoCo and SOFA, e.g. MuJoCo CD 0.081/0.066/0.077 vs 0.079/0.067/0.071; quasi-static 9/18, MuJoCo and SOFA CD 26-41% lower than the paper); fixed criterion FAIL; Flex not run"
fixes: "conda-forge only instead of the default channel; sim_utils over https; Python 3.8 for the official SOFA v23.06 binaries, libpython linked into SOFA; envs.render_mode=None so MuJoCo needs no OpenGL; primitive is quasi_static, not quasi-static as in the README"
image_size: 4.44 GB
build_minutes: 5
work_minutes: 110
date: "2026-12-27"
---

## Summary

The paper measures how far four cloth simulators are from real recordings of a rag that is flung (dynamic) or
dragged over a table (quasi-static). I ran the authors' code with their released fitted parameters in MuJoCo,
PyBullet and SOFA, for all three cloths, both tasks and all three recordings, on their public dataset, on the CPU.

The dynamic half of Table III is reproduced: all 12 MuJoCo and SOFA cells are within 20 % of the paper, and 4 of 6
for Bullet. In the quasi-static half, only 9 of 18 cells are: MuJoCo and SOFA come out clearly *closer* to the real
cloth than the paper says. The criterion fixed beforehand therefore fails, and Flex was not run, so the result is
**partial**.

## Repository

- `python -m bcm` (Hydra) builds the trajectory, runs one simulator and writes per-frame errors.
- Fitted parameters are in `bcm/conf/envs/{mujoco3,bullet,sofa,softgym}.yaml`.
- The code has no link to the dataset. The project website links it: https://doi.org/10.5281/zenodo.13823986
  (CC-BY 4.0, md5 checked).
- One branch. Two closed issues: an old repository name, and the MuJoCo elasticity plugin, which later MuJoCo
  versions removed (so MuJoCo must stay at 3.1.x).

## Steps

1. **Target and criterion.** Table III (read as text and as page image). `CRITERION.txt` was written before any
   simulation: a cell agrees within 20 % of the paper's mean; an engine passes with at least 5 of 6 CD cells and
   5 of 6 HD cells; MuJoCo and SOFA must have a lower dynamic CD than Bullet for every cloth; my own evaluator must
   agree with the authors' values within 1 %. It was not changed.
2. **Image.** Packages at the versions of `bcm.yml` from conda-forge and pip, CPU PyTorch3D from conda-forge. `bcm.yml`
   asks for Python 3.9; I used 3.8 because the official SOFA v23.06 binaries (the paper's version) are built for it.
   No SOFA compilation was needed.
3. **SOFA** first failed with `ImportError: libpython3.8.so.1.0: cannot open shared object file`; a link to the conda
   library solved it.
4. **MuJoCo** renders an image at every step by default. `envs.render_mode=None`, an option left as a comment in the
   authors' configuration, avoids the need for a display.
5. **Default demo**: the first attempt stopped with HTTP 504 from Zenodo. The downloader now waits and retries on
   server errors; the next run passed.
6. **Full benchmark**: 3 engines x 3 cloths x 2 tasks x 3 recordings = 54 runs, seed 123, all finished.
7. **Own evaluator**: separate PLY reader, SciPy k-d trees, own frame matching. It agrees with the authors' values in
   all 54 runs (largest gap 0.00 %).
8. **Extras, not judged**: seeds, MuJoCo 3.1.1, repeatability, and the quasi-static difference (below).

Containers ran with `--cpus=2 --memory=24g` and no GPU, one at a time. The build does not compile anything.

## Result

Mean +- standard deviation over all frames of the three recordings, in metres; paper's Table III in brackets;
`*` = further than 20 % from the paper. "Towel" is `cotton_rag` in the code.

| Task | Cloth | Metric | MuJoCo | Bullet | SOFA |
| --- | --- | --- | --- | --- | --- |
| Dynamic | Towel | CD | 0.081+-0.033 (0.079+-0.031) | 0.129+-0.052 (0.155+-0.093) | 0.078+-0.030 (0.078+-0.029) |
| | | HD | 0.167+-0.038 (0.167+-0.037) | 0.217+-0.060 (0.206+-0.083) | 0.181+-0.061 (0.194+-0.074) |
| | Chequered | CD | 0.066+-0.025 (0.067+-0.026) | 0.151+-0.098 (0.119+-0.060) * | 0.072+-0.027 (0.068+-0.024) |
| | | HD | 0.154+-0.036 (0.154+-0.035) | 0.276+-0.106 (0.242+-0.063) | 0.180+-0.065 (0.178+-0.051) |
| | Linen | CD | 0.077+-0.037 (0.071+-0.031) | 0.141+-0.099 (0.116+-0.054) * | 0.070+-0.030 (0.061+-0.024) |
| | | HD | 0.160+-0.040 (0.154+-0.033) | 0.257+-0.115 (0.235+-0.076) | 0.179+-0.089 (0.150+-0.064) |
| Quasi-static | Towel | CD | 0.056+-0.020 (0.079+-0.027) * | 0.093+-0.019 (0.097+-0.045) | 0.062+-0.007 (0.089+-0.022) * |
| | | HD | 0.151+-0.024 (0.182+-0.040) | 0.204+-0.042 (0.243+-0.078) | 0.135+-0.012 (0.174+-0.032) * |
| | Chequered | CD | 0.046+-0.009 (0.076+-0.025) * | 0.107+-0.022 (0.094+-0.034) | 0.060+-0.015 (0.102+-0.034) * |
| | | HD | 0.153+-0.040 (0.186+-0.055) | 0.244+-0.069 (0.243+-0.070) | 0.157+-0.023 (0.198+-0.020) * |
| | Linen | CD | 0.060+-0.023 (0.083+-0.037) * | 0.071+-0.034 (0.078+-0.023) | 0.054+-0.013 (0.073+-0.021) * |
| | | HD | 0.160+-0.051 (0.177+-0.068) | 0.139+-0.054 (0.182+-0.024) * | 0.128+-0.039 (0.137+-0.038) |

```
[check] mujoco3: CD 3/6, HD 6/6 cells within 20% (need 5): NOT ok
[check] bullet: CD 4/6, HD 5/6 cells within 20% (need 5): NOT ok
[check] sofa: CD 3/6, HD 4/6 cells within 20% (need 5): NOT ok
[check] dynamic CD of mujoco3 below bullet for every cloth: True
[check] dynamic CD of sofa below bullet for every cloth: True
[check] own evaluator against the authors' values, largest gap: 0.00%
[demo] RESULT: FAIL
```

The paper's conclusion on the dynamic task holds for these three engines: Bullet's CD is 1.6 to 2.3 times that of
MuJoCo and SOFA (the paper says about two times). Its other statement, that all engines perform similarly in the
quasi-static task, is weaker here: Bullet's CD is 1.2 to 2.3 times MuJoCo's.

The default demo (MuJoCo, chequered rag 0, dynamic) is a smaller check with its own criterion, also fixed beforehand:

```
[run] mujoco3_dynamic_chequered_rag_0_s123: 95 frames (own 95), CD 0.0649 (own 0.0649), HD 0.1547 (own 0.1547, L1 0.2174), 3.7 ms/step, 18 s
mujoco3  dynamic       chequered_rag  0.065+-0.023 (0.067)  0.155+-0.037 (0.154)
[demo] RESULT: PASS
```

### Extras (not judged)

- **Quasi-static difference.** Not explained. Our per-frame values for the towel agree with the paper's own Fig. 4 at
  t = 1, 4, 8, 14 s: MuJoCo CD 0.051, 0.049, 0.081, 0.043 (figure: 0.051, 0.049, 0.082, 0.044); SOFA CD 0.064, 0.066,
  0.066, 0.068 (figure: 0.066, 0.067, 0.062, 0.067). So the simulation looks the same, and the difference is in the
  mean of Table III. If each simulated frame is compared with the cloud 30 frames (1 s) *later*, MuJoCo gives CD
  0.079, 0.071, 0.083 and HD 0.181, 0.180, 0.178 (paper: 0.079, 0.076, 0.083 and 0.182, 0.186, 0.177), and SOFA gets
  closer in CD too (0.094, 0.089, 0.083; paper 0.089, 0.102, 0.073); Bullet does not. The value 30 was picked after
  looking at seven shifts, so this is only a question for the authors: were the quasi-static clouds of Table III cut
  at a different start than the published ones? More checks are in "Test of this branch".
- **Table II** (distances between the real clouds), a rough check with recording 0 of each cloth and every 7th frame:
  the quasi-static CD of the four pairs with the chequered rag is 0.038-0.042 (paper 0.022-0.024), towel/linen
  0.025-0.029 (0.018-0.022). This also hints at a different quasi-static cut, but the paper does not say how it pairs
  the recordings.
- **MuJoCo version.** `bcm.yml` pins 3.1.0, the paper says 3.1.1. With 3.1.1, towel recording 0 gives dynamic CD 0.085
  (0.085 with 3.1.0) and quasi-static CD 0.051 (0.056): it does not explain the difference.
- **Seeds.** The paper uses 20 seeds. In the released code the seed changes nothing where I tried it (MuJoCo towel 0
  dynamic, seeds 1 and 2; Bullet chequered 0 dynamic, seed 1): it only sets PyTorch's generator. Runs with identical
  parameters gave identical vertices, so one seed was used.
- **Bullet is sensitive to rounding.** The fitted mass of `linen_rag_1` (dynamic) differs from the other two only in the
  last digit (0.346671624570242 / 0.3466716245702429), and the vertices of the two runs differ by up to 0.59 m. This
  may be why two dynamic Bullet cells miss; the paper also calls Bullet unstable here.
- **HD definition.** Eq. 3 of the paper writes HD with the L1 norm; the code uses `point_cloud_utils`, which is
  Euclidean. The Euclidean values match the table (MuJoCo towel dynamic 0.167, paper 0.167; with L1 it would be 0.22).
- **Step times** (shared host, 2 CPUs, indicative): MuJoCo 4-13 ms, Bullet 51-240 ms (with camera images), SOFA 4-9 ms;
  the authors' notebook has 6.0, 67.3 and 1.8 ms.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/dblanm__benchmarking_cloth.git
cd dblanm__benchmarking_cloth
docker build -t osrr/dblanm__benchmarking_cloth:demo .
# default demo, fetches 147 MB
docker run --rm --cpus=2 --memory=24g -e NVIDIA_VISIBLE_DEVICES=void osrr/dblanm__benchmarking_cloth:demo
```

Whole table (about 1.5 h with the engines in two parallel lanes, about 2.2 h one after another): download and unzip
`Benchmarking_cloth.zip` from https://doi.org/10.5281/zenodo.13823986 into `<data>`, make an `<out>` folder that every
user can write, then

```
docker run --rm --cpus=2 --memory=24g -e NVIDIA_VISIBLE_DEVICES=void \
  -v <data>/Benchmarking_cloth:/data:ro -v <out>:/out -e DATA_PATH=/data \
  osrr/dblanm__benchmarking_cloth:demo \
  python docker/run_benchmark.py --engines mujoco3 bullet sofa --cloths all --tasks all --reuse
```

## Limitations / notes

- SoftGym/Flex, one of the four engines, was not run: it needs CUDA and an old GPU stack, and the README reports
  problems on RTX 3xxx cards.
- The parameters were not optimised again, and the frequency study (Fig. 5) was not repeated. The optimiser extras
  (GPyOpt, pymoo, wandb) are not in the image.
- The authors' Dockerfiles were read, not built. `bcm_sp3_Dockerfile` adds `bcm_requirements.txt`, which is missing.
- The README writes `primitive=quasi-static`; the code only accepts `quasi_static`.

## Test of this branch

Later checks, on the same computer, with 3 CPU cores and no GPU. The 54 runs were not repeated.

- **Default demo** from a fresh clone of this branch: image built (unchanged layers came from the build cache),
  sequence downloaded, CD 0.0649, HD 0.1547, `RESULT: PASS`, the same values as above.
- **Shift scan (not judged, made after the results were known).** All 54 stored runs, every 6th cloud, 22 shifts from
  -45 to +60 frames in steps of 5; positive = the simulated frame is compared with a later cloud. Mean relative
  distance to the six values of Table III (CD and HD of three cloths):

  | Task | Engine | shift 0 | shift 25 | shift 30 | shift 35 | best shift |
  | --- | --- | --- | --- | --- | --- | --- |
  | Quasi-static | MuJoCo | 23 % | 6 % | 2 % | 4 % | 30 |
  | Quasi-static | SOFA | 25 % | 7 % | 8 % | 12 % | 25 |
  | Quasi-static | Bullet | 11 % | 12 % | 14 % | 16 % | 10 to 15 (9 %) |
  | Dynamic | MuJoCo | 3 % | > 200 % | > 200 % | > 200 % | 0 |
  | Dynamic | SOFA | 7 % | > 200 % | > 200 % | > 200 % | 0 |

- **No cause found in the released code or data.** The code compares frame i with cloud i, from the first cloud, for
  both tasks, and the quasi-static limit is 420 frames, which is every cloud. The dataset has one Zenodo version
  (September 2024, after the paper) and no notes about the cut. arXiv v1 has no quasi-static task. The first second of
  the quasi-static trajectory is the way down and the next second is a pause, so an offset of 1 s has the length of one
  phase; this is only an observation. Two leftovers show that other offsets were used at some time: `skip_frames = 8`
  in the SOFA environment and "Real, t=0 timestep=11" in `scripts/generate_plots.ipynb` (dynamic).
- **Stored optimisation values.** `scripts/get_results.ipynb` keeps the CD of the parameter search, which used recording
  0, for the parameters that were released. Quasi-static, towel / chequered / linen: MuJoCo 0.070 / 0.053 / 0.069 (here
  0.056 / 0.039 / 0.060), SOFA 0.081 / 0.069 / 0.071 (here 0.061 / 0.056 / 0.054). They are also higher than ours. But
  the dynamic values differ too (MuJoCo 0.071 / 0.055 / 0.076, here 0.085 / 0.065 / 0.088), and no single shift explains
  all of them, so this does not settle the question.
- **Seeds, in the source.** `cfg.seed` goes to PyTorch's generator (and to the parameter search). `env.reset()` is called
  without it. The MuJoCo and SOFA environments use no random numbers, and the generator of the Bullet environment is
  created only if a seed is given, and never used. The Flex environment adds up to 1 mm of random NumPy jitter, which
  the seed does not control.
- **Installation.** `primitive=quasi-static` stops with a missing key `params_quasi-static_chequered_rag_0`;
  `quasi_static` runs. `setup.py` gets `sim_utils` by SSH, which was refused without a GitHub key; with
  `git+https://github.com/Barbany/sim_utils.git`, as in `bcm.yml`, `pip install -e .` works. `bcm.yml` itself and the
  authors' Dockerfiles were not built. Python 3.9 in `bcm.yml` fits the build of SOFA from source described in the
  README; only the official v23.06 binaries need Python 3.8.

## Reviewer note (2026-12-27)

- Table recomputed from the per-frame files with separate code: 25 of 36 cells within 20 %, all means as above. Distances of six frames (MuJoCo linen 0 dynamic, SOFA towel 1
  quasi-static) computed again from the point clouds with a separate PLY reader and k-d tree: equal, within 0.001 m. Table III was read again in the paper.
- The criterion was written at 17:28, before the first simulation (17:35), and was not changed.
- With each simulated quasi-static frame compared with the cloud 1 s later, MuJoCo meets the paper in all three cloths, in CD and HD. The shift was found afterwards,
  so it is a question for the authors and does not change the result: **partial**.
