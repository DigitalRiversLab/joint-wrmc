# Joint-WRMC for Confluence

`joint_wrmc` cleans SWOT river observations before the discharge algorithms use them. In a
[Confluence](https://github.com/SWOT-Confluence) run it takes the place of `prediagnostics`.

Prediagnostics filters each reach on its own. Joint-WRMC fits water surface elevation (WSE) and width together
across all connected reaches of a basin, so a bad value is judged against its neighbours and other passes, and is
corrected where the data allow it.

- One task is one basin, an entry of `input/basin.json`.
- It **overwrites** `input/swot/<reach_id>_SWOT.nc`, keeping the file layout and time steps.
- It writes `<reach_id>_prediagnostics.nc` with the flag groups prediagnostics writes, plus a `/wrmc` group.

> **Run it once per download.** A second run would treat its own output as observations. To repeat it, start again
> from freshly downloaded SWOT files or a copy. `--dry-run` fits everything and writes nothing.

## Use it in run-confluence-locally

This needs a version of [run-confluence-locally](https://github.com/SWOT-Confluence/run-confluence-locally) that
includes the `joint_wrmc` module. In the run's config, put `joint_wrmc` where `prediagnostics` was (not both), and add
its template:

```yaml
modules_to_run:
  - "expanded_setfinder"
  - "expanded_combine_data"
  - "input"
  - "non_expanded_setfinder"
  - "non_expanded_combine_data"
  - "joint_wrmc"            # instead of prediagnostics
  - "metroman"
  # ... the rest as usual

repo_branches:
  joint_wrmc: "OWNER:main"  # the GitHub account that hosts this repository

module_templates:
  joint_wrmc:
    time: "01:00:00"
    mem: "8G"
    reach_chunks: 1         # one basin per array task
    j2_file: "modules/joint_wrmc.sh.j2"
```

To use a local copy instead of GitHub, replace the `repo_branches` line with
`local_repo_dirs: {joint_wrmc: "/path/to/joint-wrmc"}`. Either way the runner builds the image from
`Singularity.local.def`; no published image is needed.

On a run with 280 basins of up to 377 reaches, a task took 9 seconds at the median and 106 seconds at most, and used
up to 1.7 GB.

Optional `module_args`:

| Argument | Meaning |
|---|---|
| `config_file` | Absolute path of a YAML or JSON file with settings to change (see [Settings](#settings)) |
| `w_coupling_gain` | How much width influences the WSE fit; `0.0` (default) means not at all |
| `extra_args` | Other command-line flags, e.g. `"--gap-diagnostics"` |

## What it does

1. **Filter.** Observations that fail the quality flags, are flagged as ice, or lie more than 50 m from the reach's
   median or SWORD elevation are left out of the fit.
2. **Fit reaches.** Along each chain of connected reaches, WSE is described by a few time patterns that all reaches
   share, weighted by SWOT's uncertainty and robust to outliers. Errors common to a whole pass are removed. Log width
   follows the same patterns.
3. **Fit nodes.** Within each reach, node WSE and width are fitted the same way, guided by the reach result. Bad nodes
   and passes on which the whole reach is off are dropped.
4. **Update reaches.** The cleaned nodes give the final reach WSE and width.
5. **Make them consistent.** WSE is made to fall downstream, with breaks at dams, lakes, reaches of SWORD type 5 and
   places where the observed profile rises by more than 1 m. `slope`, `slope2` and `d_x_area` are recalculated.

**Slope** is the fall in WSE between neighbouring reaches divided by their distance. Two kinds of reach have no such
fall to measure: those cut off from their neighbours by one of these breaks, and those on a dam-free stretch where fewer
than two reaches were observed. They keep SWOT's own slope, smoothed in time, or SWORD's slope if SWOT has fewer than
three positive values.

**Fill values** are written for ice, for passes that fail the filters, and for reaches with fewer than five usable WSE
observations.

## Settings

The defaults are in [`joint_wrmc/strict.yml`](joint_wrmc/strict.yml), and every setting is described in
[`joint_wrmc/config.py`](joint_wrmc/config.py). To change some, list only those in a YAML or JSON file and pass it with
`--config` (in the runner, `config_file`). Unknown names are an error. For example:

```yaml
dark_max: 0.4            # drop observations with more than 40% dark water (default 0.6)
exclude_narrow_reaches: true   # write fill for reaches under 60 m wide
output_policy: observed  # also write re-estimated values for flagged observations
```

| Setting | Default | Meaning |
|---|---|---|
| `output_policy` | `valid` | Passes that get values. `valid`: those that pass the filters. `observed`: all with a SWOT value. `all`: every ice-free time step, including those with no SWOT value |
| `prefilter_*` | on | Quality flags used as filters: `reach_q`, `reach_q_b`, cross-track distance, dark water, observed fraction, crossover calibration |
| `min_usable_obs` | `5` | Reaches with fewer usable WSE observations are written as fill |
| `lam_t_shared` | `3.5` | Smoothing in time; higher is smoother |
| `slope_source` | `corridor` | `corridor`: as described above. `measured`: SWOT's own slope. `node`: a line through the cleaned nodes |
| `node_method` | `wrmc` | `wrmc`: fit the nodes. `pass_bias`: only filter them and remove pass errors |

`--profile legacy` starts from the settings of the first version instead: no quality filters, values on every ice-free
time step, and no node fit. In Python, `JointWRMCModuleConfig()` also has those settings;
`JointWRMCModuleConfig.strict()` matches the command line.

## Diagnostics

`<reach_id>_prediagnostics.nc` has the prediagnostics flag variables in `/reach` and `/node`. The `/wrmc` group adds:

- the values before and after (`wse_raw`, `wse_denoised`, `width_raw`, `width_denoised`, ...), the fitted uncertainty
  and the pass errors removed
- `wqi`, a quality index from 0 to 1, with its class in the `wqi_class` attribute: high from 0.5, medium from 0.3, low
  below that, and unknown where there is too little data. It says how clear and self-consistent the reach's signal is.
  It is not an error estimate.

The module version and all settings are stored as file attributes.

`--gap-diagnostics` adds `/wrmc/gaps`: experimental estimates of missing WSE and width with 90% bounds. The bounds
describe the difference from quality-filtered SWOT values, not from the true river or in discharge. No discharge
algorithm reads them.

## Run it by hand

Python 3.11 or newer:

```bash
python -m pip install '.[test]'
python -m tests.basin demo      # makes a small synthetic basin in demo/
joint-wrmc --input-dir demo/input --output-dir demo/output -i 0 --dry-run
joint-wrmc --input-dir demo/input --output-dir demo/output -i 0
```

The input directory holds `basin.json`, `sword/` and `swot/`. `-i` takes an index into `basin.json`, a range such as
`0-4`, or `-256` to read `AWS_BATCH_JOB_ARRAY_INDEX`. The exit code is 1 if any basin failed. `joint-wrmc --help` lists
all flags.

With a container:

```bash
docker build -t joint_wrmc .
docker run --rm -v "$PWD/demo/input:/mnt/data/input" -v "$PWD/demo/output:/mnt/data/output" joint_wrmc -i 0

apptainer build joint_wrmc.sif Singularity.local.def
apptainer run --bind demo/input:/mnt/data/input --bind demo/output:/mnt/data/output joint_wrmc.sif -i 0
```

## Development

```bash
ruff check .
python -m pytest -q
```

One test uses a real basin and is skipped unless `CONFLUENCE_TEST_MNT` points to the `<run_name>_mnt` directory of a
Confluence run. It works on a copy.

`confluence_patches/joint_wrmc.sh.j2` is a copy of the runner's template for this module. It is here so that the tests
can check the command line it produces.

GitHub runs the tests and a container check on every pull request and on every push to `main`. To publish a version, set
`__version__` in `joint_wrmc/__init__.py`, then start these two workflows by hand from the Actions tab with that
version: **Build Docker image (ghcr.io)** and **Create a release**.
