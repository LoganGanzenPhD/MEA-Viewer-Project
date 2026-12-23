# MEA Layout Viewer

An interactive Jupyter viewer for multi-electrode array (MEA) recordings from Multi Channel Systems (MCS) 60-electrode
arrays. It is built for triggered recordings made of concatenated sweeps that each contain one electrical stimulus
at 100 ms (for example, 10 sweeps of 1 s).

For every file the viewer:

- finds the stimulus artifact near 100 ms in each sweep and aligns the sweeps on it, to the sample;
- optionally removes the artifact tail (blanks the pulse and subtracts a fitted two-exponential tail);
- draws each channel's waveform on the 8×8 electrode layout, with a shared y-axis;
- detects the first negative spike after the stimulus on every channel and sweep, and shows the stimulus-to-peak
  delay as a mean ± SD **delay map** on the layout;
- compares several files side by side (per-channel delays, changes between files, and dot plots);
- saves figures (PNG) and spike tables (CSV).

![MEA layout view of a sample recording with detected spikes](docs/mea_layout_spikes.png)

*MEA layout view of `sample_data/Epoch_4us_80V_50khz_ps_warm_green1.mcd`: each panel is one electrode in its position
on the array, showing all 10 sweeps (gray) and their mean (green) from 99 to 110 ms with the artifact tail removed
(purple bands: blanked pulse and fitted tail). ▼ marks each channel's first negative spike after the stimulus.
Electrodes 37 and 77 are noisy channels that the spike detection flags as broken.*

## Files

| File | What it is |
|---|---|
| `mea_layout_viewer_100ms_module.ipynb` | The notebook: settings, a cell that loads the code, and the viewer. Start here. |
| `mea_viewer_lib.py` | All the code: file readers, signal helpers, artifact search and cleanup, spike detection, and the `MEALayoutViewer` GUI. |
| `mea_viewer_prefs.json` | Viewer preferences (file colors, compared files and their order). The viewer updates it as you use it. |
| `sample_data/` | Six example recordings (`.mcd`), listed below. |
| `requirements.txt` | Python packages. |

## Setup

1. **Python packages** (Python 3.10 or newer):

   ```bash
   pip install -r requirements.txt
   ```

   `ipympl` makes the plots interactive (clickable panels, draggable cursors). Without it the viewer still works but
   shows static figures.

2. **Neuroshare library, for `.mcd` files (Windows only).** MC_Rack `.mcd` files are read through the MCS Neuroshare
   library (`nsMCDLibrary64.dll` for 64-bit Python). It is not included in this repository: download it from the
   Multi Channel Systems website (the *Neuroshare MCD library*), then either

   - put the unzipped folder anywhere inside this repository folder (it is found automatically, and `.gitignore`
     keeps it out of git), or
   - set `NEUROSHARE_DLL` in the notebook's Settings cell to the `.dll` or the folder that contains it.

   With `NEUROSHARE_DLL = ""` the viewer searches this folder and its subfolders, `~/Downloads` and the Multi Channel
   Systems install folders.

   MCS HDF5 exports (`.h5`, from Multi Channel DataManager) need `h5py` instead of the DLL. An empty file name (`""`)
   opens a synthetic 60-channel demo recording, so the notebook can be tried without any data or DLL.

## Usage

1. Open `mea_layout_viewer_100ms_module.ipynb` in Jupyter or VS Code and select a kernel that has the packages above.
2. Edit the **Settings** cell: `DATA_FILES` (the files the viewer can switch between), the time window, y range,
   artifact search and spike detection settings. It opens the sample data by default.
3. Run all cells. The viewer appears in the last cell.
4. After editing `mea_viewer_lib.py` or the Settings cell, re-run **Load the code** and the viewer cell. There's no need
   to restart the kernel.

The notebook's markdown cells describe every control (views, cursors, detection methods, compare mode, saving).
Saved PNGs and CSVs go to `mea_results/` (`OUT_DIR`), which is not tracked by git.

## Sample data

`sample_data/` holds six MC_Rack recordings, 60 channels at 50 kHz, each with 10 sweeps of 1 s and a 4 µs stimulus
pulse at 100 ms in every sweep. The file names give the pulse amplitude and the recording condition:

| File | Pulse | Condition (from the file name) |
|---|---|---|
| `Epoch_4us_80V_50khz_ps_warm_green1.mcd` | 80 V | warm, green 1 |
| `Epoch_4us_80V_50khz_ps_warm_green2.mcd` | 80 V | warm, green 2 |
| `Epoch_4us_80V_50khz_ps_warm_ambient0002.mcd` | 80 V | warm, ambient |
| `Epoch_4us_80V_50khz_ps_warm_uv1.mcd` | 80 V | warm, UV 1 |
| `Epoch_4us_80V_50khz_ps_cold0002.mcd` | 80 V | cold |
| `Epoch_4us_50V_50khz_ps_cold.mcd` | 50 V | cold |

Each file is about 60 MB.
