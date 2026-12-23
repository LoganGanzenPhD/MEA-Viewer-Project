"""MEA layout viewer — artifacts at 100 ms: all the code behind mea_layout_viewer_100ms_module.ipynb.

Sections: readers (.mcd via the MCS Neuroshare DLL, MCS .h5, synthetic demo) · signal helpers · sweeps aligned on the
stimulus artifact · artifact-tail removal · spike detection · colors and preferences · the MEALayoutViewer GUI.

Settings: the notebook puts its Settings-cell values into this module *before* running it (see `load_module` in the
notebook), so every default below is only a fallback for using the module on its own. To change a setting, edit the
notebook's Settings cell and re-run the "Load the code" cell.
"""
import contextlib
import ctypes
import datetime
import io
import json
import os
import sys
import time
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.collections
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from scipy import signal
import ipywidgets as W
from IPython.display import display

# ============================================================================ settings (fallbacks)
_DEFAULTS = dict(
    DATA_FILES=[],
    NEUROSHARE_DLL="",
    STREAM="filt",
    H5_STREAM=None,
    OUT_DIR=Path("mea_results"),
    VIEWER_PREFS_FILE=Path("mea_viewer_prefs.json"),
    WINDOW_MS=(99.0, 110.0),
    Y_LIM_UV=(-200.0, 200.0),
    ARTIFACT_MS=100.0,
    ARTIFACT_SEARCH_MS=5.0,
    ARTIFACT_THRESHOLD_UV=None,
    EXPECTED_SWEEPS=10,
    SPIKE_SEARCH_MS=(101.3, 110.0),
    SPIKE_BASELINE_MS=(50.0, 99.0),
    SPIKE_THRESHOLD_SD=5.0,
    SPIKE_THRESHOLD_UV=None,
    SPIKE_MIN_FRACTION=0.5,
    BROKEN_NOISE_FACTOR=4.0,
    BROKEN_CHANNELS=[],
    SPIKE_METHOD="template",
    SPIKE_TEMPLATE_PICK="first",
    SPIKE_TEMPLATE_TOL_MS=0.3,
    SPIKE_CONFIRM_SD=3.0,
    ARTIFACT_CLEANUP=True,
    BLANK_MS=(99.98, 100.45),
    TAIL_FIT_MS=(100.45, 101.3),
    TAIL_TAU_MS=(0.794, 0.143),
    TRACE_COLOR="#3b3b3b",
    SEL_COLOR="#e66100",
    DETAIL_COLOR="#1a1a1a",
    SPIKE_COLOR="#1a9850",
    CURSOR_COLORS=("#d62728", "#1f5fbf"),
)
for _k, _v in _DEFAULTS.items():
    globals().setdefault(_k, _v)       # values put in by the notebook win
DATA_FILE = globals().get("DATA_FILE", DATA_FILES[0] if DATA_FILES else "")


# ============================================================================ readers
_UNIT_TO_UV = {"V": 1e6, "mV": 1e3, "uV": 1.0, "µV": 1.0, "μV": 1.0}
MCS60_LABELS = [f"{c}{r}" for c in range(1, 9) for r in range(1, 9)
                if (c, r) not in {(1, 1), (1, 8), (8, 1), (8, 8)}]


class Recording:
    """Common reader interface. Values in µV, time in s."""
    name = ""
    stream = ""
    sweeps = None          # DataFrame of continuous pieces (triggered recordings), else None
    is_spikes = False      # True for a spike-cutout stream drawn on a 0 µV baseline
    labels: list
    fs: float
    n_samples: int

    @property
    def n_channels(self):
        return len(self.labels)

    @property
    def duration(self):
        return self.n_samples / self.fs

    def list_streams(self):
        """Names of the data streams in this file that open_stream() accepts."""
        return [self.stream]

    def open_stream(self, name):
        """Another stream of the same file, as a Recording."""
        return self

    def read(self, ch, i0, i1):
        """Samples [i0, i1) of channel index ch, float64 µV."""
        raise NotImplementedError

    def read_time(self, ch, t0, t1):
        """Returns (first sample index, data) for the time span [t0, t1)."""
        i0 = int(np.clip(round(t0 * self.fs), 0, self.n_samples))
        i1 = int(np.clip(round(t1 * self.fs), i0, self.n_samples))
        return i0, self.read(ch, i0, i1)

    def close(self):
        pass

    def __repr__(self):
        s = f" [{self.stream}]" if self.stream else ""
        sw = f", {len(self.sweeps)} sweeps" if self.sweeps is not None and len(self.sweeps) > 1 else ""
        return (f"{type(self).__name__}('{self.name}'{s}: {self.n_channels} channels, "
                f"{self.fs / 1000:g} kHz, {self.duration:.2f} s{sw})")


# ---------------------------------------------------------------- .mcd ----
def _ns_struct(name, fields, pack):
    attrs = {"_fields_": fields}
    if pack:
        attrs["_pack_"] = pack
        if sys.version_info >= (3, 14):
            attrs["_layout_"] = "ms"
    return type(name, (ctypes.Structure,), attrs)


_u32, _f64, _ch = ctypes.c_uint32, ctypes.c_double, ctypes.c_char
_FILEINFO = [("szFileType", _ch * 32), ("dwEntityCount", _u32), ("dTimeStampResolution", _f64),
             ("dTimeSpan", _f64), ("szAppName", _ch * 64), ("dwTime_Year", _u32), ("dwTime_Month", _u32),
             ("dwTime_DayofWeek", _u32), ("dwTime_Day", _u32), ("dwTime_Hour", _u32), ("dwTime_Min", _u32),
             ("dwTime_Sec", _u32), ("dwTime_MilliSec", _u32), ("szFileComment", _ch * 256)]
_ENTITYINFO = [("szEntityLabel", _ch * 32), ("dwEntityType", _u32), ("dwItemCount", _u32)]
_ANALOGINFO = [("dSampleRate", _f64), ("dMinVal", _f64), ("dMaxVal", _f64), ("szUnits", _ch * 16),
               ("dResolution", _f64), ("dLocationX", _f64), ("dLocationY", _f64), ("dLocationZ", _f64),
               ("dLocationUser", _f64), ("dHighFreqCorner", _f64), ("dwHighFreqOrder", _u32),
               ("szHighFilterType", _ch * 16), ("dLowFreqCorner", _f64), ("dwLowFreqOrder", _u32),
               ("szLowFilterType", _ch * 16), ("szProbeInfo", _ch * 128)]
_SEGMENTINFO = [("dwSourceCount", _u32), ("dwMinSampleCount", _u32), ("dwMaxSampleCount", _u32),
                ("dSampleRate", _f64), ("szUnits", _ch * 32)]
_NS_ANALOG, _NS_SEGMENT = 2, 3


def find_neuroshare_dll(hint=""):
    """nsMCDLibrary DLL: `hint` may be the .dll itself or any folder that contains it (searched recursively).
    With no hint, this folder, ~/Downloads and the Multi Channel Systems install folders are searched."""
    want64 = sys.maxsize > 2 ** 32

    def pick(paths):     # prefer the build matching this Python (64-bit -> nsMCDLibrary64.dll)
        paths = sorted(set(paths), key=lambda p: (("64" in p.name) != want64, len(str(p))))
        return paths[0] if paths else None

    if str(hint).strip():
        h = Path(hint)
        return h if h.is_file() else pick(h.rglob("nsMCDLibrary*.dll")) if h.is_dir() else None
    hits = list(Path.cwd().rglob("nsMCDLibrary*.dll"))
    for root in (Path.home() / "Downloads",
                 Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Multi Channel Systems",
                 Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Multi Channel Systems"):
        if root.is_dir():
            for depth in range(6):
                hits += root.glob("*/" * depth + "nsMCDLibrary*.dll")
    return pick(hits)


class NeuroshareMCD(Recording):
    """One stream of an MC_Rack .mcd file, read through the Neuroshare API (nsMCDLibrary.dll).

    * Analog streams ('elec', 'filt', 'anlg', ...) are read as recorded. In triggered recordings MC_Rack stores
      the sweeps back to back; `sweeps` lists where each one starts (sample index and real time).
    * The spike-cutout stream ('spks') is shown as a continuous line: every cutout is placed at its timestamp on
      the analog stream's timeline, on a flat 0 µV baseline.
    """

    def __init__(self, path, dll_path, stream="elec", _share=None):
        self.path = Path(path)
        self.name = self.path.name
        if _share is None:
            lib = self._lib = ctypes.CDLL(str(dll_path))
            u32p, f64p = ctypes.POINTER(_u32), ctypes.POINTER(_f64)
            lib.ns_GetAnalogData.argtypes = [_u32, _u32, _u32, _u32, u32p, f64p]
            lib.ns_GetTimeByIndex.argtypes = [_u32, _u32, _u32, f64p]
            lib.ns_GetSegmentData.argtypes = [_u32, _u32, _u32, f64p, f64p, _u32, u32p, u32p]
            for fn in ("ns_GetAnalogData", "ns_GetTimeByIndex", "ns_GetSegmentData"):
                getattr(lib, fn).restype = ctypes.c_int32
            self._h = _u32()
            fname = str(self.path).encode("mbcs" if sys.platform == "win32" else "utf-8")
            self._check(lib.ns_OpenFile(fname, ctypes.byref(self._h)), "ns_OpenFile")
            self.file_info = self._query(lib.ns_GetFileInfo, "FileInfo", _FILEINFO, (),
                                         lambda s: 0 < s.dTimeStampResolution < 1)
            ents = []
            for eid in range(self.file_info.dwEntityCount):
                e = _ns_struct("EntityInfo", _ENTITYINFO, None)()
                if lib.ns_GetEntityInfo(self._h, eid, ctypes.byref(e), ctypes.sizeof(e)) == 0:
                    ents.append((eid, e.szEntityLabel.decode("latin-1").strip(), e.dwEntityType, e.dwItemCount))
            self.entities = pd.DataFrame(ents, columns=["entity_id", "label", "type", "items"])
            self._owner, self._dll, self._open = True, dll_path, {}
        else:                                      # another stream of an already opened file
            for k in ("_lib", "_h", "file_info", "entities", "_dll", "_open"):
                setattr(self, k, getattr(_share, k))
            self._owner = False

        if stream not in self.list_streams():
            fallback = next((s for s in ("elec", "filt") if s in self.list_streams()), None)
            if fallback is None:
                raise ValueError(f"Stream '{stream}' is not in this file. Available: {self.list_streams()}")
            print(f"Stream '{stream}' is not in this file; using '{fallback}'. Available: {self.list_streams()}")
            stream = fallback
        self.stream = stream
        self._open[stream] = self
        if stream in self._analog_streams():
            self._init_analog(stream)
        else:
            self._init_spikes(stream)

    # ------------------------------------------------------------ streams --
    def _analog_streams(self):
        e = self.entities
        return list(dict.fromkeys(e.label[e.type == _NS_ANALOG].str[:4]))

    def list_streams(self):
        e = self.entities
        seg_only = [p for p in dict.fromkeys(e.label[e.type == _NS_SEGMENT].str[:4])
                    if p not in self._analog_streams()]
        return self._analog_streams() + seg_only

    def open_stream(self, name):
        if name not in self._open:
            NeuroshareMCD(self.path, self._dll, name, _share=self)
        return self._open[name]

    def _select(self, prefix, etype):
        rows = self.entities[(self.entities.type == etype) & self.entities.label.str.startswith(prefix)]
        raw = list(rows.label)
        short = [lab.split()[-1] for lab in raw]
        names = short if len(set(short)) == len(short) else raw
        # same channel order in every stream: sorted by electrode label (12, 13, ... 87)
        order = sorted(range(len(names)), key=lambda k: (not names[k].isdigit(), int(names[k]) if names[k].isdigit() else 0,
                                                         names[k]))
        pick = lambda xs: [xs[k] for k in order]
        return pick(list(rows.entity_id)), pick(list(rows["items"])), pick(raw), pick(names)

    # ------------------------------------------------------------- analog --
    def _init_analog(self, stream):
        self._ids, items, self.raw_labels, self.labels = self._select(stream, _NS_ANALOG)
        self.n_samples = int(min(items))
        ai = self._query(self._lib.ns_GetAnalogInfo, "AnalogInfo", _ANALOGINFO, (self._ids[0],),
                         lambda s: 0 < s.dSampleRate < 1e7)
        self.analog_info = ai
        self.fs = float(ai.dSampleRate)
        self.units = ai.szUnits.decode("latin-1").strip() or "V"
        self._scale = _UNIT_TO_UV.get(self.units, 1e6)
        self.sweeps = self._find_sweeps(self._ids[0])

    def _time_of(self, eid, idx):
        t = _f64()
        self._check(self._lib.ns_GetTimeByIndex(self._h, eid, int(idx), ctypes.byref(t)), "ns_GetTimeByIndex")
        return t.value

    def _find_sweeps(self, eid):
        """Continuous pieces of the stream: wherever real time jumps by more than one sample period."""
        n, fs = self.n_samples, self.fs
        T = lambda i: self._time_of(eid, i)
        gap = lambda a, b: T(b) - T(a) > (b - a + 0.5) / fs
        starts = [0]

        def split(lo, hi):
            if hi - lo == 1:
                starts.append(hi)
                return
            mid = (lo + hi) // 2
            if gap(lo, mid):
                split(lo, mid)
            if gap(mid, hi):
                split(mid, hi)

        for lo in range(0, max(n - 1, 0), 1_000_000):
            hi = min(lo + 1_000_000, n - 1)
            if gap(lo, hi):
                split(lo, hi)
        starts = np.array(sorted(starts))
        return pd.DataFrame({"start_index": starts, "start_s": [T(s) for s in starts],
                             "n_samples": np.diff(np.r_[starts, n])})

    # ------------------------------------------------------------- spikes --
    def _init_spikes(self, stream):
        self.is_spikes = True
        self._ids, self._items, self.raw_labels, self.labels = self._select(stream, _NS_SEGMENT)
        si = self._query(self._lib.ns_GetSegmentInfo, "SegmentInfo", _SEGMENTINFO, (self._ids[0],),
                         lambda s: 0 < s.dSampleRate < 1e7)
        self.units = si.szUnits.decode("latin-1").strip() or "V"
        self._scale = _UNIT_TO_UV.get(self.units, 1e6)
        self._seg_max = max(int(si.dwMaxSampleCount), 1)
        self._seg_cache, self.pretrigger = {}, None     # pretrigger: samples between cutout start and timestamp
        ref = next((s for s in ("elec", "filt") if s in self._analog_streams()), None) or \
            next(iter(self._analog_streams()), None)
        if ref is not None:                        # share the timeline of the analog data
            r = self.open_stream(ref)
            self.fs, self.n_samples, self.sweeps = r.fs, r.n_samples, r.sweeps
        else:
            self.fs = float(si.dSampleRate)
            self.n_samples = int(round(self.file_info.dTimeSpan * self.fs))
            self.sweeps = pd.DataFrame({"start_index": [0], "start_s": [0.0], "n_samples": [self.n_samples]})
        sw = self.sweeps
        self._sw_i, self._sw_t = sw.start_index.values, sw.start_s.values
        self._sw_end = self._sw_i + sw.n_samples.values

    def _to_index(self, t):
        """Real time (s) -> sample index on the (sweep-concatenated) timeline; None if between sweeps."""
        k = int(np.searchsorted(self._sw_t, t + 0.5 / self.fs, side="right")) - 1
        if k < 0:
            return None
        i = int(self._sw_i[k] + round((t - self._sw_t[k]) * self.fs))
        return i if i < self._sw_end[k] else None

    def _segments(self, ch):
        if ch not in self._seg_cache:
            buf = (_f64 * self._seg_max)()
            ts, cnt, unit = _f64(), _u32(), _u32()
            starts, waves = [], []
            for k in range(self._items[ch]):
                self._check(self._lib.ns_GetSegmentData(self._h, self._ids[ch], k, ctypes.byref(ts), buf,
                                                        ctypes.sizeof(buf), ctypes.byref(cnt), ctypes.byref(unit)),
                            "ns_GetSegmentData")
                i = self._to_index(ts.value)
                if i is not None:
                    starts.append(i)
                    waves.append(np.ctypeslib.as_array(buf)[:cnt.value] * self._scale)
            order = np.argsort(starts, kind="stable")
            starts, waves = np.asarray(starts, dtype=np.int64)[order], [waves[j] for j in order]
            if self.pretrigger is None and len(starts):
                self.pretrigger = self._find_pretrigger(ch, starts, waves)
            self._seg_cache[ch] = (np.maximum(starts - (self.pretrigger or 0), 0), waves)
        return self._seg_cache[ch]

    def _find_pretrigger(self, ch, stamps, waves):
        """MC_Rack stamps each cutout with its detection time; the cutout itself starts a pre-trigger window
        earlier. Find that offset by matching a few cutouts against the analog data they were cut from."""
        lab = self.labels[ch]
        for name in self._analog_streams():
            r = self.open_stream(name)
            if lab not in r.labels or r.fs != self.fs:
                continue
            rch, votes = r.labels.index(lab), {}
            for s, w in list(zip(stamps, waves))[:5]:
                lo, hi = max(int(s) - 2 * self._seg_max, 0), min(int(s) + 2 * self._seg_max, r.n_samples)
                a = r.read(rch, lo, hi)
                for pre in range(0, int(s) - lo + 1):
                    j = int(s) - pre - lo
                    if j + len(w) <= len(a) and np.allclose(a[j:j + len(w)], w, atol=1e-3):
                        votes[pre] = votes.get(pre, 0) + 1
                        break
            if votes:
                return max(votes, key=votes.get)
        return 0

    def spike_times(self, ch):
        """Detection time (s, viewer timeline) of every spike cutout on channel ch."""
        return (self._segments(ch)[0] + (self.pretrigger or 0)) / self.fs

    # --------------------------------------------------------------- read --
    def read(self, ch, i0, i1, fill=0.0):
        """Samples [i0, i1) in µV. For the spike stream, `fill` is the value between cutouts (NaN for overlays)."""
        i0, i1 = int(i0), int(i1)
        n = max(i1 - i0, 0)
        if self.is_spikes:
            out = np.full(n, fill, dtype=np.float64)
            starts, waves = self._segments(ch)
            lo = np.searchsorted(starts, i0 - self._seg_max)
            for j in range(lo, np.searchsorted(starts, i1)):
                s, w = int(starts[j]), waves[j]
                a, b = max(s, i0), min(s + len(w), i1)
                if a < b:
                    out[a - i0:b - i0] = w[a - s:b - s]
            return out
        out = np.empty(n, np.float64)
        cont = _u32()
        pos = 0
        while pos < n:
            m = min(n - pos, 4_000_000)
            buf = out[pos:pos + m]
            self._check(self._lib.ns_GetAnalogData(self._h, self._ids[ch], i0 + pos, m, ctypes.byref(cont),
                                                   buf.ctypes.data_as(ctypes.POINTER(_f64))), "ns_GetAnalogData")
            pos += m
        out *= self._scale
        return out

    # ------------------------------------------------------------ helpers --
    def _query(self, fn, name, fields, args, plausible):
        last = None
        for pack in (4, None, 8):          # ns.h declares #pragma pack(4); others are fallbacks
            s = _ns_struct(name, fields, pack)()
            res = fn(self._h, *args, ctypes.byref(s), ctypes.sizeof(s))
            if res == 0:
                last = s
                if plausible(s):
                    return s
        if last is None:
            raise RuntimeError(f"Neuroshare {name} query failed")
        return last

    @staticmethod
    def _check(res, what):
        if res != 0:
            raise RuntimeError(f"{what} failed (Neuroshare error {res})")

    def close(self):
        if self._owner and self._h.value:
            self._lib.ns_CloseFile(self._h)
            self._h.value = 0


# ----------------------------------------------------------------- .h5 ----
class MCSH5(Recording):
    """Multi Channel Systems HDF5 (Multi Channel DataManager export)."""

    def __init__(self, path, stream=None):
        import h5py
        self.path = Path(path)
        self.name = self.path.name
        self._f = h5py.File(self.path, "r")
        grp = self._f["Data/Recording_0/AnalogStream"]
        keys = sorted(grp.keys(), key=lambda k: int(k.split("_")[-1]))
        self._stream_names = [f"{k.split('_')[-1]}: {grp[k].attrs.get('Label', k)}" for k in keys]
        if isinstance(stream, str):
            stream = int(stream.split(":")[0])
        if stream is None:
            key = max(keys, key=lambda k: len(grp[k]["InfoChannel"]))
        else:
            key = f"Stream_{stream}"
        s = grp[key]
        self.stream = self._stream_names[keys.index(key)]
        self.stream_label = s.attrs.get("Label", key)
        info = s["InfoChannel"][()]
        names = info.dtype.names
        self._data = s["ChannelData"]
        n_ch = len(info)
        self._transposed = self._data.shape[0] != n_ch and self._data.shape[1] == n_ch
        self._rows = (info["RowIndex"] if "RowIndex" in names else np.arange(n_ch)).astype(int)
        self.labels = [l.decode() if isinstance(l, bytes) else str(l) for l in info["Label"]]
        self.fs = 1e6 / float(info["Tick"][0])       # Tick is the sample period in µs
        self.n_samples = int(self._data.shape[0 if self._transposed else 1])
        unit = info["Unit"][0] if "Unit" in names else b"V"
        self.units = unit.decode() if isinstance(unit, bytes) else str(unit)
        exp = info["Exponent"].astype(float) if "Exponent" in names else np.zeros(n_ch)
        self._gain = info["ConversionFactor"].astype(float) * 10.0 ** exp * _UNIT_TO_UV.get(self.units, 1e6)
        self._adzero = info["ADZero"].astype(float) if "ADZero" in names else np.zeros(n_ch)

    def list_streams(self):
        return list(self._stream_names)

    def open_stream(self, name):
        return self if name == self.stream else MCSH5(self.path, name)

    def read(self, ch, i0, i1):
        r = self._rows[ch]
        raw = self._data[i0:i1, r] if self._transposed else self._data[r, i0:i1]
        return (raw.astype(np.float64) - self._adzero[ch]) * self._gain[ch]

    def close(self):
        self._f.close()


# ----------------------------------------------------------- synthetic ----
class SyntheticMEA(Recording):
    """60-channel fake recording with noise, LFP, spikes and network bursts."""

    def __init__(self, duration=20.0, fs=25_000.0, seed=1):
        rng = np.random.default_rng(seed)
        n = int(duration * fs)
        t = np.arange(n) / fs
        self.name, self.labels, self.fs, self.n_samples = "synthetic demo", MCS60_LABELS, fs, n
        self.stream, self.units = "synthetic", "µV"
        tw = np.arange(-0.5e-3, 1.5e-3, 1 / fs)
        net = np.sort(rng.uniform(1, duration - 1, max(int(duration / 4), 1)))
        self._x = np.empty((len(self.labels), n), np.float32)
        for i in range(len(self.labels)):
            x = rng.normal(0, rng.uniform(4, 7), n)
            x += rng.uniform(5, 20) * np.sin(2 * np.pi * rng.uniform(1, 4) * t + rng.uniform(0, 2 * np.pi))
            rate = rng.choice([0, 0.5, 2, 8], p=[0.25, 0.25, 0.3, 0.2])
            amp = rng.uniform(30, 90)
            spk = list(rng.uniform(0, duration, rng.poisson(rate * duration)))
            if rate > 0:
                for b in net:
                    spk += list(b + np.cumsum(rng.exponential(0.008, rng.integers(4, 10))))
            wave = -amp * np.exp(-(tw / 0.15e-3) ** 2) + 0.35 * amp * np.exp(-((tw - 0.5e-3) / 0.3e-3) ** 2)
            for s in spk:
                j = int(s * fs) - int(0.5e-3 * fs)
                if 0 <= j and j + len(wave) <= n:
                    x[j:j + len(wave)] += wave
            self._x[i] = x

    def read(self, ch, i0, i1):
        return self._x[ch, i0:i1].astype(np.float64)


def open_recording(path="", dll="", stream="elec", h5_stream=None):
    if not str(path).strip():
        return SyntheticMEA()
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    ext = p.suffix.lower()
    if ext == ".mcd":
        dll_path = find_neuroshare_dll(dll)
        if dll_path is None:
            where = f" at or under '{dll}'" if str(dll).strip() else ""
            raise FileNotFoundError(
                f"No nsMCDLibrary*.dll found{where}. Download the Neuroshare library from multichannelsystems.com "
                "and set NEUROSHARE_DLL to the .dll or its folder (or convert the .mcd to .h5 with "
                "Multi Channel DataManager).")
        return NeuroshareMCD(p, dll_path, stream)
    if ext in (".h5", ".hdf5"):
        return MCSH5(p, h5_stream)
    raise ValueError(f"Unsupported file type: {ext}")


# ---------------------------------------------------------------------------- open files once, keep them open
_open_recs = {}


def load_recording(path):
    """Open a data file once and keep it open, so switching back to it in the viewer is instant."""
    path = str(path)
    if path not in _open_recs:
        _open_recs[path] = open_recording(path, NEUROSHARE_DLL, STREAM, H5_STREAM)
    return _open_recs[path]


def close_all():
    """Close every file opened by load_recording."""
    for r in _open_recs.values():
        try:
            r.close()
        except Exception:
            pass
    _open_recs.clear()


# ============================================================================ signal helpers
FILTERS = {                       # name -> (low, high) Hz band-pass, None = raw
    "Raw": None,
    "Spike band 300–3000 Hz": (300.0, 3000.0),
    "LFP 1–300 Hz": (1.0, 300.0),
}
SPIKE_MODE = "Spike band 300–3000 Hz"


@lru_cache(maxsize=32)
def _sos(lo, hi, fs, order=2):
    return signal.butter(order, [lo, min(hi, 0.45 * fs)], btype="bandpass", fs=fs, output="sos")


def read_filtered(rec, ch, t0, t1, mode="Raw"):
    """(first sample index, µV data) for [t0, t1), zero-phase filtered. Reads padding so edges are clean."""
    band = FILTERS[mode]
    if band is None:
        return rec.read_time(ch, t0, t1)
    pad = max(3.0 / band[0], 0.02)
    i0, y = rec.read_time(ch, t0 - pad, t1 + pad)
    j0 = int(np.clip(round(t0 * rec.fs), 0, rec.n_samples))
    j1 = int(np.clip(round(t1 * rec.fs), j0, rec.n_samples))
    if len(y) < 4:
        return j0, y[j0 - i0:j1 - i0]
    sos = _sos(band[0], band[1], rec.fs)
    y = signal.sosfiltfilt(sos, y, padlen=min(len(y) - 1, 3 * (2 * len(sos) + 1)))
    return j0, y[j0 - i0:j1 - i0]


def minmax_decimate(t, y, n_bins):
    """Min/max envelope per bin, so peaks survive downsampling for display."""
    if len(y) <= 2 * n_bins:
        return t, y
    k = -(-len(y) // n_bins)                     # samples per bin (ceil)
    nb = -(-len(y) // k)
    yy = np.pad(y, (0, nb * k - len(y)), mode="edge").reshape(nb, k)
    return np.repeat(t[::k], 2), np.column_stack([yy.min(1), yy.max(1)]).ravel()


def mad_sigma(x):
    return float(np.median(np.abs(x - np.median(x))) / 0.6745) if len(x) else np.nan


def mea_positions(labels):
    """{channel index: (row, col)} — MCS 8×8 layout for two-digit 'CR' labels, else a plain grid."""
    pos = {}
    for i, lab in enumerate(labels):
        s = str(lab).strip()
        if not (len(s) == 2 and s[0] in "12345678" and s[1] in "12345678"):
            break
        pos[i] = (int(s[1]) - 1, int(s[0]) - 1)
    else:
        return pos, (8, 8)
    nc = int(np.ceil(np.sqrt(len(labels))))
    nr = int(np.ceil(len(labels) / nc))
    return {i: divmod(i, nc) for i in range(len(labels))}, (nr, nc)


def cursor_stats(y, i_start, fs, c1, c2, spike_times=None):
    """Measurements between cursors c1 and c2 (s) on trace y, whose first sample is i_start."""
    n = len(y)
    if n == 0:
        return {}
    j1 = int(np.clip(round(c1 * fs) - i_start, 0, n - 1))
    j2 = int(np.clip(round(c2 * fs) - i_start, 0, n - 1))
    a, b = sorted((j1, j2))
    seg = y[a:b + 1]
    kmin, kmax = int(np.argmin(seg)), int(np.argmax(seg))
    dur = (b - a) / fs
    n_sp = 0 if spike_times is None else len(spike_times)
    return {
        "C1 (ms)": c1 * 1e3, "C2 (ms)": c2 * 1e3, "Δt (ms)": (c2 - c1) * 1e3,
        "V@C1 (µV)": y[j1], "V@C2 (µV)": y[j2], "ΔV (µV)": y[j2] - y[j1],
        "mean (µV)": seg.mean(), "SD (µV)": seg.std(), "RMS (µV)": float(np.sqrt(np.mean(seg ** 2))),
        "min (µV)": seg[kmin], "t_min (ms)": (i_start + a + kmin) / fs * 1e3,
        "max (µV)": seg[kmax], "t_max (ms)": (i_start + a + kmax) / fs * 1e3,
        "peak-to-peak (µV)": seg[kmax] - seg[kmin], "area (µV·s)": float(np.trapezoid(seg, dx=1 / fs)),
        "spikes": n_sp, "rate (Hz)": n_sp / dur if dur > 0 else np.nan,
    }


# ============================================================================ sweeps, cleanup, spikes, viewer
SWEEP_COLOR = "#b5b5b5"        # individual sweeps when overlaid; the mean is drawn in TRACE_COLOR


def sweep_table(rec):
    """(start sample, n samples) of every recorded sweep; a continuous recording is a single sweep."""
    if rec.sweeps is None or not len(rec.sweeps):
        return [(0, rec.n_samples)]
    return [(int(r.start_index), int(r.n_samples)) for r in rec.sweeps.itertuples()]


def find_artifacts(rec, at_ms=ARTIFACT_MS, search_ms=ARTIFACT_SEARCH_MS, threshold_uv=ARTIFACT_THRESHOLD_UV,
                   n_channels=8):
    """Look for the stimulus artifact near `at_ms` in every recorded sweep.

    Per sweep, the median |signal| over a spread of channels is computed in [at_ms − search_ms, at_ms + search_ms];
    the median ignores a few noisy electrodes. The onset is the first sample above the threshold. With
    `threshold_uv=None` the threshold is half the median of the sweeps' artifact peaks, and never below 15× the
    background, so a sweep without an artifact is reported as not found instead of matching noise.
    Returns one row per recorded sweep.
    """
    chans = np.unique(np.linspace(0, len(rec.labels) - 1, min(n_channels, len(rec.labels))).round().astype(int))
    fs = rec.fs
    rows, traces = [], []
    for k, (start, n) in enumerate(sweep_table(rec)):
        a = int(np.clip(round((at_ms - search_ms) * 1e-3 * fs), 0, n))
        b = int(np.clip(round((at_ms + search_ms) * 1e-3 * fs), a, n))
        m = np.median([np.abs(rec.read(ch, start + a, start + b)) for ch in chans], axis=0) if b > a else np.array([])
        traces.append((a, m))
        rows.append(dict(recorded_sweep=k + 1, sweep_start=start, sweep_samples=n,
                         background_uv=float(np.median(m)) if len(m) else np.nan,
                         artifact_uv=float(m.max()) if len(m) else np.nan))
    df = pd.DataFrame(rows)
    bg = float(np.nanmedian(df.background_uv)) if len(df) else 0.0
    if threshold_uv is None:
        thr, how = max(0.5 * float(np.nanmedian(df.artifact_uv)), 15 * bg), "automatic"
    else:
        thr, how = float(threshold_uv), "ARTIFACT_THRESHOLD_UV"
    onset = []
    for a, m in traces:
        hit = np.flatnonzero(m > thr)
        onset.append(a + int(hit[0]) if len(hit) else -1)
    df["found"] = [o >= 0 for o in onset]
    df["onset_index"] = onset
    df["artifact_ms"] = [o / fs * 1e3 if o >= 0 else np.nan for o in onset]
    df.attrs.update(threshold_uv=thr, threshold_how=how, background_uv=bg)
    return df


def epoch_table(rec, artifacts=None, align_ms=ARTIFACT_MS, verbose=True):
    """The sweeps the layout viewer shows: every recorded sweep with an artifact near `align_ms`.

    Each sweep is shifted by the few samples needed to put its artifact onset exactly at `align_ms`, so all sweeps
    line up sample-accurately. Sweeps where no artifact was found are left out (and listed).
    """
    art = find_artifacts(rec) if artifacts is None else artifacts
    fs, rows = rec.fs, []
    for r in art[art.found].itertuples():
        start = int(r.sweep_start + r.onset_index - round(align_ms * 1e-3 * fs))
        end = int(r.sweep_start + r.sweep_samples)
        rows.append(dict(recorded_sweep=r.recorded_sweep, start_index=start, n_samples=end - start,
                         valid_from=max(0, int(r.sweep_start) - start),   # samples before this belong to the previous sweep
                         stim_ms=r.artifact_ms, artifact_uv=round(r.artifact_uv, 1)))
    df = pd.DataFrame(rows, columns=["recorded_sweep", "start_index", "n_samples", "valid_from", "stim_ms", "artifact_uv"])
    df.insert(0, "epoch", np.arange(1, len(df) + 1))
    if verbose:
        missing = art.recorded_sweep[~art.found].tolist()
        on = df.stim_ms
        print(f"Artifact search {ARTIFACT_MS - ARTIFACT_SEARCH_MS:g}–{ARTIFACT_MS + ARTIFACT_SEARCH_MS:g} ms: found in "
              f"{len(df)} of {len(art)} sweeps · threshold {art.attrs['threshold_uv']:.0f} µV "
              f"({art.attrs['threshold_how']}; background ≈ {art.attrs['background_uv']:.1f} µV)"
              + (f" · onsets {on.min():.2f}–{on.max():.2f} ms, aligned to {align_ms:g} ms" if len(df) else ""))
        if missing:
            print(f"⚠ No artifact near {ARTIFACT_MS:g} ms in recorded sweep(s) {', '.join(map(str, missing))}; left out.")
        if EXPECTED_SWEEPS and len(df) != EXPECTED_SWEEPS:
            print(f"⚠ Expected {EXPECTED_SWEEPS} sweeps with an artifact, found {len(df)}.")
    return df


def read_epoch_window(rec, ch, epoch, t0_ms, t1_ms, mode="Raw"):
    """(t in ms from the epoch start, µV) for one channel; `epoch` is a row of epoch_table()."""
    start, n = int(epoch.start_index), int(epoch.n_samples)
    lo = int(getattr(epoch, "valid_from", 0))       # never reach back into the previous sweep
    a = int(np.clip(round(t0_ms * 1e-3 * rec.fs), lo, n))
    b = int(np.clip(round(t1_ms * 1e-3 * rec.fs), a, n))
    j0, y = read_filtered(rec, ch, (start + a) / rec.fs, (start + b) / rec.fs, mode)
    t = (j0 - start + np.arange(len(y))) / rec.fs * 1e3
    return t, y


def tail_basis(t_ms, t0=None, taus=None):
    """Slow and fast exponential decays starting at t0 (ms); one column per time constant."""
    t0 = TAIL_FIT_MS[0] if t0 is None else t0
    taus = TAIL_TAU_MS if taus is None else taus
    tt = np.clip(np.asarray(t_ms, float) - t0, 0, None)
    return np.column_stack([np.exp(-tt / tau) for tau in taus])


def remove_artifact_tail(t, y, blank=None, fit=None, taus=None):
    """(cleaned µV, removed artifact µV) for one sweep: the pulse in `blank` is set to 0, and the exponential tail
    fitted in `fit` is subtracted from the fit start to the end of the trace. Samples before the pulse are unchanged."""
    blank = BLANK_MS if blank is None else blank
    fit = TAIL_FIT_MS if fit is None else fit
    taus = TAIL_TAU_MS if taus is None else taus
    t, y = np.asarray(t, float), np.asarray(y, float)
    art = np.zeros_like(y)
    post = t >= fit[0]
    m = post & (t < fit[1])
    if m.sum() > len(taus):
        coef, *_ = np.linalg.lstsq(tail_basis(t[m], fit[0], taus), y[m], rcond=None)
        art[post] = tail_basis(t[post], fit[0], taus) @ coef
    pulse = (t >= blank[0]) & (t < blank[1])
    art[pulse] = y[pulse]                     # the blanked pulse counts as artifact
    return y - art, art


def read_clean_window(rec, ch, epoch, t0_ms, t1_ms, mode="Raw", clean=True):
    """(t ms, µV) like read_epoch_window, with the artifact tail removed when `clean` is True. The fit always uses
    TAIL_FIT_MS, whatever window is asked for, so cleaned values do not depend on the window."""
    if not clean:
        return read_epoch_window(rec, ch, epoch, t0_ms, t1_ms, mode)
    a, b = min(t0_ms, BLANK_MS[0]), max(t1_ms, TAIL_FIT_MS[1])
    t, y = read_epoch_window(rec, ch, epoch, a, b, mode)
    y = remove_artifact_tail(t, y)[0]
    keep = (t >= t0_ms) & (t < t1_ms)
    return t[keep], y[keep]


def detect_negative_spike(t, y, thr, t0_ms, t1_ms):
    """First negative spike in [t0_ms, t1_ms): the signal must cross `thr` going down inside the window (so an
    artifact tail that is already below threshold at t0 is not a spike). Returns (peak time ms, peak µV) or None."""
    w = np.flatnonzero((t >= t0_ms) & (t < t1_ms))
    if len(w) < 2:
        return None
    yw = y[w]
    below = yw <= thr
    down = np.flatnonzero(~below[:-1] & below[1:]) + 1          # above → at/below threshold
    if not len(down):
        return None
    i = down[0]
    back = np.flatnonzero(~below[i:])                            # first sample back above threshold
    j = i + (back[0] if len(back) else len(yw) - i)
    k = i + int(np.argmin(yw[i:j]))
    return float(t[w[k]]), float(yw[k])


def _mad_sd(x):
    """Robust noise SD (median absolute deviation / 0.6745); NaN for an empty array."""
    return float(np.median(np.abs(x - np.median(x))) / 0.6745) if len(x) else np.nan


def negative_troughs(t, y, thr, t0_ms, t1_ms):
    """Every negative excursion below `thr` that starts inside [t0_ms, t1_ms): [(time of its minimum, value)], in
    time order. An excursion already below threshold at t0 (e.g. an artifact tail) is skipped."""
    w = np.flatnonzero((t >= t0_ms) & (t < t1_ms))
    yw = y[w]
    below = yw <= thr
    out, i = [], 0
    while i < len(yw):
        if not below[i]:
            i += 1
            continue
        j = i
        while j < len(yw) and below[j]:
            j += 1
        if i > 0:
            k = i + int(np.argmin(yw[i:j]))
            out.append((float(t[w[k]]), float(yw[k])))
        i = j
    return out


def detect_spikes(rec, epochs, mode="Raw", search_ms=SPIKE_SEARCH_MS, baseline_ms=SPIKE_BASELINE_MS,
                  k_sd=SPIKE_THRESHOLD_SD, thr_uv=SPIKE_THRESHOLD_UV, stim_ms=ARTIFACT_MS, clean=False,
                  method=SPIKE_METHOD, pick=SPIKE_TEMPLATE_PICK, tol_ms=SPIKE_TEMPLATE_TOL_MS,
                  min_fraction=SPIKE_MIN_FRACTION, confirm_sd=SPIKE_CONFIRM_SD):
    """Negative-threshold spike detection after the stimulus artifact, for every channel and sweep.

    Threshold per channel and sweep: −k_sd × the baseline noise (MAD-based SD in `baseline_ms`), or the fixed
    `thr_uv` if set. With `clean=True` the artifact tail is removed first (the baseline noise, before the stimulus,
    is the same either way).

    method="first crossing": each sweep on its own — the first downward crossing in `search_ms` and its negative
    peak. When a channel has two spikes this can take the first in one sweep and the second in the next.

    method="template": the same spike in every sweep. The channel's sweeps are averaged (noise drops ≈ √n, so the
    average gets its own threshold, −k_sd × its own baseline noise); every negative peak of the average is a
    candidate if it also reaches the confirmation level (−confirm_sd × the sweeps' noise), taken in time order
    (pick="first") or by size (pick="largest"). Each sweep's own negative spikes below its confirmation level
    (−confirm_sd × its noise) are assigned to the nearest candidate within ±`tol_ms`; the first candidate found in
    at least `min_fraction` of the sweeps is the channel's spike. The confirmation level is lower than the detection
    threshold because the average has already shown where the spike is; it lets small but reproducible spikes count.

    Returns one row per channel × sweep: noise, threshold (for template: the confirmation level), peak time and µV,
    delay from the stimulus (`stim_ms`, where the sweeps are aligned), and the template time (NaN for first
    crossing); NaN where no spike was found.
    """
    rows = []
    lo = min(baseline_ms[0], search_ms[0])
    hi = max(baseline_ms[1], search_ms[1])
    for ch, lab in enumerate(rec.labels):
        sweeps = []
        for i, ep in epochs.iterrows():
            t, y = read_clean_window(rec, ch, ep, lo, hi, mode, clean=clean)
            sd = _mad_sd(y[(t >= baseline_ms[0]) & (t < baseline_ms[1])])
            thr = float(thr_uv) if thr_uv is not None else -k_sd * sd
            sweeps.append((int(ep.epoch), t, y, sd, thr))
        if method == "template":
            peaks, tp = _template_peaks(sweeps, search_ms, baseline_ms, k_sd, thr_uv, pick, tol_ms, min_fraction,
                                        confirm_sd)
            if thr_uv is None:                      # report (and draw) the level the sweeps were checked against
                sweeps = [(sw, t, y, sd, -confirm_sd * sd) for sw, t, y, sd, _ in sweeps]
        else:
            peaks = [detect_negative_spike(t, y, thr, *search_ms) for _, t, y, _, thr in sweeps]
            tp = np.nan
        for (sw, t, y, sd, thr), hit in zip(sweeps, peaks):
            rows.append(dict(channel=lab, sweep=sw, noise_uv=sd, threshold_uv=thr,
                             peak_ms=hit[0] if hit else np.nan, peak_uv=hit[1] if hit else np.nan,
                             delay_ms=hit[0] - stim_ms if hit else np.nan, template_ms=tp))
    return pd.DataFrame(rows)


def _template_peaks(sweeps, search_ms, baseline_ms, k_sd, thr_uv, pick, tol_ms, min_fraction, confirm_sd):
    """([(peak ms, µV) or None per sweep], template time ms or NaN) — see detect_spikes(method="template")."""
    n = min(len(y) for _, _, y, _, _ in sweeps)
    t = sweeps[0][1][:n]
    mean = np.mean([y[:n] for _, _, y, _, _ in sweeps], axis=0)
    thr_mean = float(thr_uv) if thr_uv is not None else \
        -k_sd * _mad_sd(mean[(t >= baseline_ms[0]) & (t < baseline_ms[1])])
    # Confirming a spike the average has already located needs less than full detection: each sweep is checked
    # against a lower threshold (confirm_sd × its noise, instead of k_sd ×). A spike of the average only counts if
    # it reaches that level itself, so small notches of the average are not candidates.
    conf = [float(thr_uv) if thr_uv is not None else -confirm_sd * sd for _, _, _, sd, _ in sweeps]
    cands = [c for c in negative_troughs(t, mean, thr_mean, *search_ms) if c[1] <= np.median(conf)]
    if not cands:
        return [None] * len(sweeps), np.nan
    ctimes = np.array([c[0] for c in cands])
    # each sweep's own spikes, each assigned to the nearest spike of the average (if within tol_ms)
    assigned = []                                       # per sweep: {candidate index: (ms, µV)}
    for (_, ts, y, _, _), thr in zip(sweeps, conf):
        own = {}
        for tm, val in negative_troughs(ts, y, thr, *search_ms):
            j = int(np.argmin(np.abs(ctimes - tm)))
            if abs(ctimes[j] - tm) <= tol_ms and (j not in own or abs(tm - ctimes[j]) < abs(own[j][0] - ctimes[j])):
                own[j] = (tm, val)
        assigned.append(own)
    order = sorted(range(len(cands)), key=lambda j: cands[j][1]) if pick == "largest" else range(len(cands))
    need = max(1, int(np.ceil(min_fraction * len(sweeps))))
    for j in order:
        peaks = [own.get(j) for own in assigned]
        if sum(p is not None for p in peaks) >= need:
            return peaks, float(ctimes[j])
    return [None] * len(sweeps), np.nan


def spike_summary(spikes, labels, min_fraction=SPIKE_MIN_FRACTION, broken_factor=BROKEN_NOISE_FACTOR,
                  broken=BROKEN_CHANNELS):
    """Per channel: status ('spike', 'no spike', 'broken'), sweeps with a spike, mean ± SD delay and peak.

    A channel is broken when its baseline noise is more than `broken_factor` × (or less than 1/`broken_factor` ×)
    the median noise of all channels, or when it is listed in `broken`. It has a spike when one was detected in at
    least `min_fraction` of the sweeps.
    """
    noise = spikes.groupby("channel", sort=False).noise_uv.median()
    ref = float(np.median(noise))
    n_sweeps = spikes.sweep.nunique()
    rows = []
    for lab in labels:
        s = spikes[spikes.channel == lab]
        d = s.delay_ms.dropna()
        nz = float(noise.get(lab, np.nan))
        if str(lab) in {str(b) for b in broken} or not (ref / broken_factor <= nz <= ref * broken_factor):
            status = "broken"
        elif len(d) >= max(1, int(np.ceil(min_fraction * n_sweeps))):
            status = "spike"
        else:
            status = "no spike"
        ok = status == "spike"
        rows.append(dict(channel=lab, status=status, n_spikes=len(d), n_sweeps=n_sweeps, noise_uv=round(nz, 2),
                         delay_mean_ms=d.mean() if ok else np.nan,
                         delay_sd_ms=d.std(ddof=1) if ok and len(d) > 1 else np.nan,
                         peak_mean_uv=s.peak_uv.mean() if ok else np.nan))
    return pd.DataFrame(rows)


ARTIFACT_BAND_COLOR = "#8c6bb1"  # band over the removed artifact (Remove artifact tail)
PANEL_BG = "#f0f0f0"           # panel background in the MEA layout, one-channel view and comparison layout
MAP_COLOR = "#2a78d6"          # default heat-map color (the darkest shade goes a little past it)
FILE_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#c98500", "#e87ba4", "#008300", "#6250d6", "#e34948"]
FILE_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]        # second cue per file, so color is not the only one
FILE_MARKER_GLYPHS = ["●", "■", "▲", "◆", "▼", "✚", "✖", "★"]


def normalize_hex(text):
    """'#1f5fbf', '1F5FBF' or '#abc' → '#1f5fbf' / '#aabbcc'; anything else → None."""
    s = str(text).strip().lstrip("#").lower()
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6 or any(ch not in "0123456789abcdef" for ch in s):
        return None
    return "#" + s


def load_prefs():
    """Saved viewer preferences (VIEWER_PREFS_FILE) as a dict; empty if there is no file yet."""
    try:
        prefs = json.loads(Path(VIEWER_PREFS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return prefs if isinstance(prefs, dict) else {}


def save_pref(key, value):
    """Remember one preference in VIEWER_PREFS_FILE (the others are kept)."""
    prefs = load_prefs()
    prefs[key] = value
    Path(VIEWER_PREFS_FILE).write_text(json.dumps(prefs, indent=1) + "\n", encoding="utf-8")


def load_trace_color():
    """The trace color saved last time, else TRACE_COLOR."""
    return normalize_hex(load_prefs().get("trace_color")) or normalize_hex(TRACE_COLOR) or "#3b3b3b"


def save_trace_color(hexcode):
    save_pref("trace_color", hexcode)


def color_ramp(hexcode):
    """Sequential one-hue ramp for the delay map: a pale tint of `hexcode` → `hexcode` → a darker shade."""
    rgb = np.array(matplotlib.colors.to_rgb(hexcode))
    return matplotlib.colors.LinearSegmentedColormap.from_list(
        "delay", [(0.0, tuple(1 - 0.16 * (1 - rgb))), (0.65, tuple(rgb)), (1.0, tuple(0.55 * rgb))])


def _luminance(color):
    r, g, b = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in matplotlib.colors.to_rgb(color)]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _swatch_html(hexcode):
    return (f"<div title='{hexcode}' style='width:22px;height:18px;border-radius:3px;background:{hexcode};"
            f"border:1px solid #9994'></div>")


def _span(nums):
    nums = [int(x) for x in nums]
    return f"{nums[0]}–{nums[-1]}" if nums == list(range(nums[0], nums[-1] + 1)) else ", ".join(map(str, nums))


def _unused_path(path):
    """`path`, or `path` with _2, _3, … added before the extension if that file already exists."""
    path = Path(path)
    k = 2
    out = path
    while out.exists():
        out = path.with_name(f"{path.stem}_{k}{path.suffix}")
        k += 1
    return out


class MEALayoutViewer:
    """Every channel's waveform in one time window (sweeps aligned on their artifact), placed on the MEA electrode
    layout, plus a view of one channel with every sweep stacked in its own row and two time cursors.
    Switch between several data files with the File menu."""

    def __init__(self, files, window_ms=WINDOW_MS, ylim=Y_LIM_UV, out_dir=None, loader=None):
        self.files = [str(f) for f in files]
        self.loader = loader or load_recording
        self.out_dir = Path(out_dir) if out_dir else None
        self._epoch_cache = {}         # file -> (epoch table, report text)
        self._busy = False
        self._drag = None              # index of the cursor being dragged in the one-channel view
        self.rec = self.epochs = None

        self.w_file = W.Dropdown(options=[(Path(f).name, f) for f in self.files], value=self.files[0],
                                 description="File", layout=W.Layout(width="520px"))
        self.w_view = W.ToggleButtons(options=[("MEA layout", "layout"), ("One channel, all sweeps", "channel"),
                                               ("Spike delay map", "map"), ("Compare files", "compare"),
                                               ("Dot plot", "dots"), ("Δ delay dot plot", "deltas")],
                                      value="layout", style={"button_width": "140px"})
        self.w_chan = W.Dropdown(options=[("—", 0)], value=0, description="Channel", layout=W.Layout(width="170px"))
        self.w_sweep = W.Dropdown(options=[("—", (0,))], value=(0,), description="Sweep",
                                  layout=W.Layout(width="440px"))
        self.w_t0 = W.BoundedFloatText(value=window_ms[0], min=0.0, max=1e9, step=1.0, description="Start (ms)",
                                       layout=W.Layout(width="170px"))
        self.w_t1 = W.BoundedFloatText(value=window_ms[1], min=0.0, max=1e9, step=1.0, description="End (ms)",
                                       layout=W.Layout(width="170px"))
        self.w_ymin = W.FloatText(value=ylim[0], step=50.0, description="Y min (µV)", layout=W.Layout(width="170px"))
        self.w_ymax = W.FloatText(value=ylim[1], step=50.0, description="Y max (µV)", layout=W.Layout(width="170px"))
        self.w_filt = W.Dropdown(options=list(FILTERS), value="Raw", description="Filter",
                                 layout=W.Layout(width="290px"))
        t0, t1 = sorted(window_ms)
        self.w_c1 = W.FloatText(value=round(t0 + 0.3 * (t1 - t0), 2), step=0.1, description="C1 (ms)",
                                layout=W.Layout(width="170px"))
        self.w_c2 = W.FloatText(value=round(t0 + 0.6 * (t1 - t0), 2), step=0.1, description="C2 (ms)",
                                layout=W.Layout(width="170px"))
        self.w_cur = W.HTML()
        self.w_save = W.Button(description="Save PNG", icon="save", layout=W.Layout(width="110px"))
        self._hide_sel = False         # True while saving a PNG without the orange selection frame
        self.w_msg = W.HTML()
        self.w_clean = W.Checkbox(value=bool(load_prefs().get("artifact_cleanup", ARTIFACT_CLEANUP)), indent=False,
                                  description="Remove artifact tail", layout=W.Layout(width="170px"))
        self.w_clean.observe(self._on_clean, names="value")
        det_opts = [("Template · first spike", "template|first"), ("Template · largest spike", "template|largest"),
                    ("First crossing per sweep", "first crossing|")]
        saved_det = load_prefs().get("detection")
        default_det = f"{SPIKE_METHOD}|{SPIKE_TEMPLATE_PICK if SPIKE_METHOD == 'template' else ''}"
        self.w_detect = W.Dropdown(options=det_opts,
                                   value=saved_det if saved_det in [v for _, v in det_opts] else
                                   (default_det if default_det in [v for _, v in det_opts] else "template|first"),
                                   description="Detection", layout=W.Layout(width="290px"))
        self.w_detect.observe(self._on_detect, names="value")
        self.w_marks = W.Checkbox(value=True, description="Show first spike ▼", indent=False,
                                  layout=W.Layout(width="150px"))
        prefs = load_prefs()
        self._syncing = False          # True while a color box is updated from code (no apply / save)
        self._color_boxes = {}         # file -> [(box, swatch), ...] showing that file's color
        self.trace_color = load_trace_color()
        self.w_color, self.w_swatch = self._hex_box("Trace color", self.trace_color, self._set_trace_color)
        self.map_color = normalize_hex(prefs.get("map_color")) or MAP_COLOR
        self.w_map_color, self.w_map_swatch = self._hex_box("Map color", self.map_color, self._set_map_color)
        # Compare files: which files, and one color per file (saved by file name)
        saved = prefs.get("file_colors") if isinstance(prefs.get("file_colors"), dict) else {}
        self.file_colors = {}
        rows = []
        for k, f in enumerate(self.files):
            name = Path(f).name
            default = FILE_COLORS[k] if k < len(FILE_COLORS) else "#6b6b6b"
            self.file_colors[f] = normalize_hex(saved.get(name)) or default
            box, sw = self._hex_box("", self.file_colors[f], lambda h, f=f: self._set_file_color(f, h), width="100px")
            self._color_boxes[f] = [(box, sw)]
            rows.append(W.HBox([sw, box, W.HTML(f"<span style='font-size:12px'>{FILE_MARKER_GLYPHS[k % 8]} "
                                                f"{name}</span>")], layout=W.Layout(align_items="center")))
        # the file shown: its color can be edited next to the File menu, and used in every view
        self.w_file_color, self.w_file_swatch = self._hex_box(
            "File color", self.file_colors[self.files[0]], lambda h: self._set_file_color(self._path, h),
            width="190px")
        self.w_use_file_colors = W.Checkbox(value=bool(prefs.get("use_file_colors", True)), indent=False,
                                            description="Use file colors in every view",
                                            layout=W.Layout(width="220px"))
        self.w_use_file_colors.observe(self._on_use_file_colors, names="value")
        # which files to compare, and in what order (saved by file name; new picks go to the end)
        by_name = {Path(f).name: f for f in self.files}
        order = [by_name[n] for n in prefs.get("compare_order", []) if n in by_name] if isinstance(
            prefs.get("compare_order"), list) else []
        self._cmp_order = order or list(self.files[:4])
        self.w_cmp_files = W.SelectMultiple(options=[(Path(f).name, f) for f in self.files],
                                            value=tuple(self._cmp_order), rows=min(len(self.files), 8),
                                            description="Files", layout=W.Layout(width="520px"))
        self.w_cmp_order = W.Select(options=[], rows=min(len(self.files), 8), description="Order",
                                    layout=W.Layout(width="520px"))
        self.w_up = W.Button(description="Up", icon="arrow-up", layout=W.Layout(width="80px"))
        self.w_down = W.Button(description="Down", icon="arrow-down", layout=W.Layout(width="80px"))
        self.w_up.on_click(lambda b: self._move_compare(-1))
        self.w_down.on_click(lambda b: self._move_compare(+1))
        self._sync_order_list()
        self.w_cmp_box = W.VBox([
            W.HTML("<b>Compare files</b> <small style='opacity:.7'>· Ctrl/Shift-click to select several · "
                   "set the order below (top line in every cell = first file) · type a hex color per file and "
                   "press Enter · all saved</small>"),
            self.w_cmp_files,
            W.HBox([self.w_cmp_order, W.VBox([self.w_up, self.w_down])], layout=W.Layout(align_items="center")),
            W.VBox(rows)])
        # Dot plot: same files, order and colors as Compare files
        self.w_dot_lines = W.Checkbox(value=bool(prefs.get("dot_lines", False)), indent=False,
                                      description="Connect each channel across files", layout=W.Layout(width="260px"))
        self.w_dot_stats = W.Checkbox(value=bool(prefs.get("dot_stats", True)), indent=False,
                                      description="Mean ± 1 SD lines", layout=W.Layout(width="170px"))
        for w, key in ((self.w_dot_lines, "dot_lines"), (self.w_dot_stats, "dot_stats")):
            w.observe(lambda change, key=key: self._on_dot_toggle(key, change["new"]), names="value")
        self.w_save_sel = W.Checkbox(value=bool(prefs.get("save_selection_frame", False)), indent=False,
                                     description="Orange selection frame in saved PNG", layout=W.Layout(width="250px"))
        self.w_save_sel.observe(lambda change: self._save_flag("save_selection_frame", change["new"]), names="value")
        self.w_dot_box = W.HBox([W.HTML("<b>Dot plot</b>&nbsp;&nbsp;"), self.w_dot_lines, self.w_dot_stats],
                                layout=W.Layout(align_items="center"))
        self.w_map_box = W.HBox([self.w_map_color, self.w_map_swatch,
                                 W.HTML("<small style='opacity:.7'>&nbsp;darkest = longest delay (saved)</small>")],
                                layout=W.Layout(align_items="center"))
        self.w_report = W.HTML()
        self.w_table = W.HTML()
        self.w_table_box = W.Accordion(children=[self.w_table])
        self.w_table_box.set_title(0, "Sweep table")
        self.w_table_box.selected_index = None

        with plt.ioff():
            self.fig = plt.figure(figsize=(11, 9.6))
            self.fig2 = plt.figure(figsize=(10, 9))
            self.fig3 = plt.figure(figsize=(10, 8.4))
            self.fig4 = plt.figure(figsize=(11, 9.4))
            self.fig5 = plt.figure(figsize=(10, 6.6))
            self.fig6 = plt.figure(figsize=(10, 6.6))
        self._spike_cache = {}         # (file, filter) -> (per-sweep spikes, per-channel summary)
        self.w_spk_save = W.Button(description="Save spike CSV", icon="table", layout=W.Layout(width="140px"))
        self.w_spk_save.on_click(lambda b: self.save_spikes())
        self._static = None           # Image widget used when ipympl is not available
        self._box = None
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.fig2.canvas.mpl_connect("button_press_event", self._on_press2)
        self.fig2.canvas.mpl_connect("motion_notify_event", self._on_motion2)
        self.fig2.canvas.mpl_connect("button_release_event", self._on_release2)
        self.fig3.canvas.mpl_connect("button_press_event", self._on_click_map)
        self.fig4.canvas.mpl_connect("button_press_event", self._on_click_map)

        self.w_cmp_files.observe(self._on_compare_select, names="value")
        self.w_file.observe(lambda change: self.load(change["new"]), names="value")
        for w in (self.w_view, self.w_chan, self.w_sweep, self.w_t0, self.w_t1, self.w_ymin, self.w_ymax, self.w_filt,
                  self.w_marks):
            w.observe(self._on_change, names="value")
        for w in (self.w_c1, self.w_c2):
            w.observe(lambda change: self._busy or self._update_cursors(), names="value")
        self.w_save.on_click(lambda b: self.save())
        self.load(self.files[0])

    # ---------------------------------------------------------------- files
    def load(self, path):
        """Open `path` (cached after the first time), find its artifacts, and rebuild both figures."""
        self.w_msg.value = f"Loading <code>{Path(path).name}</code> …"
        try:
            rec, _ = self._file_data(path)
        except Exception as e:                       # keep showing the previous file
            self.w_msg.value = f"<span style='color:#b00'>Could not open {Path(path).name}: {e}</span>"
            prev = getattr(self, "_path", None)
            if prev is not None and self.w_file.value != prev:
                self.w_file.unobserve_all("value")
                self.w_file.value = prev
                self.w_file.observe(lambda change: self.load(change["new"]), names="value")
            return
        prev_label = self.rec.labels[self.w_chan.value] if self.rec is not None else None
        self.rec, self._path = rec, path
        self._sync_color_boxes()                     # File color box shows this file's color
        self.epochs, report = self._epoch_cache[path]
        if not len(self.epochs):
            self.w_msg.value = f"<span style='color:#b00'>No artifacts found in {rec.name}.</span>"
        self.w_report.value = ("<pre style='margin:0;font-size:11px;line-height:1.35'>"
                               + report.replace("&", "&amp;").replace("<", "&lt;") + "</pre>")
        self.w_table.value = self.epochs.to_html(index=False, border=0)
        self._busy = True
        try:
            self.w_chan.options = [(lab, i) for i, lab in enumerate(rec.labels)]
            self.w_chan.value = rec.labels.index(prev_label) if prev_label in rec.labels else 0   # keep the electrode
            opts = self._sweep_options()
            keep = self.w_sweep.value[0] if isinstance(self.w_sweep.value[0], str) else None
            self.w_sweep.options = opts
            self.w_sweep.value = next((v for _, v in opts if v[0] == keep), opts[0][1])
        finally:
            self._busy = False
        self._build_layout()
        self._build_channel()
        if len(self.epochs):
            self.w_msg.value = ""
        self.update()

    # ---------------------------------------------------------------- compare order
    def compare_order(self):
        """The files shown in *Compare files*, in display order (top line of every cell first)."""
        return list(self._cmp_order)

    def set_compare_order(self, files):
        """Choose the files to compare and their order in code, e.g. `set_compare_order([DATA_FILES[2], DATA_FILES[0]])`."""
        files = [str(f) for f in files]
        unknown = [f for f in files if f not in self.files]
        if unknown:
            raise ValueError(f"not in DATA_FILES: {unknown}")
        self._cmp_order = list(dict.fromkeys(files))
        self._busy = True
        self.w_cmp_files.value = tuple(self._cmp_order)
        self._busy = False
        self._order_changed()

    def _on_compare_select(self, change):
        """Keep the order of files that stay selected; newly selected files go to the end."""
        if self._busy:
            return
        chosen = set(change["new"])
        self._cmp_order = [f for f in self._cmp_order if f in chosen] + \
                          [f for f in self.files if f in chosen and f not in self._cmp_order]
        self._order_changed()

    def _move_compare(self, step):
        """Move the file highlighted in *Order* up (−1) or down (+1)."""
        f = self.w_cmp_order.value
        if f not in self._cmp_order:
            self.w_msg.value = "Click a file in the <i>Order</i> list first, then Up / Down."
            return
        i = self._cmp_order.index(f)
        j = min(max(i + step, 0), len(self._cmp_order) - 1)
        if i == j:
            return
        self._cmp_order.insert(j, self._cmp_order.pop(i))
        self._order_changed(keep=f)

    def _sync_order_list(self, keep=None):
        self.w_cmp_order.options = [
            (f"{n + 1}. {FILE_MARKER_GLYPHS[self.files.index(f) % 8]} {Path(f).name}", f)
            for n, f in enumerate(self._cmp_order)]
        self.w_cmp_order.value = keep if keep in self._cmp_order else None

    def _order_changed(self, keep=None):
        self._sync_order_list(keep)
        try:
            save_pref("compare_order", [Path(f).name for f in self._cmp_order])
        except OSError:
            pass
        if self.w_view.value in ("compare", "dots", "deltas"):
            self.update()

    def _file_data(self, path):
        """(recording, sweep table) for `path`; opened and searched once, then cached."""
        rec = self.loader(path)
        if path not in self._epoch_cache:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                ep = epoch_table(rec)
            self._epoch_cache[path] = (ep, buf.getvalue().strip())
        return rec, self._epoch_cache[path][0]

    def _sweep_options(self):
        ep = self.epochs
        if not len(ep):
            return [("No sweeps", (0,))]
        opts = [(f"Sweep {r.epoch}  ·  recorded sweep {r.recorded_sweep}, artifact at {r.stim_ms:.2f} ms",
                 (r.epoch - 1,)) for r in ep.itertuples()]
        if len(ep) > 1:
            idx, nums = tuple(ep.index), _span(ep.epoch)
            opts += [(f"All sweeps ({nums}) overlaid", ("overlay",) + idx),
                     (f"All sweeps ({nums}) overlaid + mean", ("all",) + idx),
                     (f"All sweeps ({nums}) mean", ("mean",) + idx)]
        return opts

    # ---------------------------------------------------------------- figures
    def _build_layout(self):
        rec, fig = self.rec, self.fig
        fig.clf()
        self.pos, (nr, nc) = mea_positions(rec.labels)
        self._ch_at = {rc: ch for ch, rc in self.pos.items()}
        self.axes = fig.subplots(nr, nc, sharex=True, sharey=True, squeeze=False)
        used = set(self.pos.values())
        for (r, c), ax in np.ndenumerate(self.axes):
            if (r, c) not in used:
                ax.set_axis_off()
                continue
            ax.grid(False)
            ax.set_facecolor(PANEL_BG)
            ax.tick_params(labelsize=6, length=2, pad=1)
            for s in ax.spines.values():
                s.set_visible(True), s.set_color("0.8")
            # tick labels only on the outer panels of the layout (the corners of an 8×8 MEA are empty)
            ax.tick_params(labelleft=all((r, k) not in used for k in range(c)),
                           labelbottom=all((k, c) not in used for k in range(r + 1, nr)))
        for ch, (r, c) in self.pos.items():
            self.axes[r, c].text(0.97, 0.95, rec.labels[ch], transform=self.axes[r, c].transAxes,
                                 ha="right", va="top", fontsize=7, color="0.3", zorder=5)
        ax0 = self.axes[next(iter(self.pos.values()))]      # axes are shared, so ticks set here apply to all
        ax0.xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5, 10], prune="upper"))   # no labels touching the next panel
        ax0.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5, 10], prune="both"))
        fig.supxlabel("ms from sweep start", fontsize=8, y=0.005)
        fig.supylabel("µV", fontsize=8, x=0.005)
        fig.subplots_adjust(left=0.055, right=0.99, top=0.925, bottom=0.05, wspace=0.06, hspace=0.08)
        self._lines, self._sel_ax = [], None

    def _build_channel(self):
        fig, ep = self.fig2, self.epochs
        fig.clf()
        n = max(len(ep), 1)
        fig.set_size_inches(10, min(1.4 + 0.8 * n, 14), forward=True)
        self.axes2 = fig.subplots(n, 1, sharex=True, sharey=True, squeeze=False)[:, 0]
        for ax, r in zip(self.axes2, ep.itertuples()):
            ax.grid(False)
            ax.set_facecolor(PANEL_BG)
            ax.tick_params(labelsize=6, length=2, pad=1)
            for s in ax.spines.values():
                s.set_visible(True), s.set_color("0.8")
            ax.text(0.005, 0.92, f"Sweep {r.epoch}", transform=ax.transAxes, va="top", fontsize=7.5,
                    fontweight="bold", color="0.2", zorder=5)
            ax.text(0.995, 0.92, f"recorded sweep {r.recorded_sweep} · artifact at {r.stim_ms:.2f} ms · "
                    f"{r.artifact_uv:.0f} µV", transform=ax.transAxes, ha="right", va="top", fontsize=6.5,
                    color="0.45", zorder=5)
        self.axes2[0].xaxis.set_major_locator(MaxNLocator(8, steps=[1, 2, 5, 10]))
        self.axes2[0].yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5, 10], prune="both"))
        h = fig.get_figheight()
        fig.supxlabel("ms from sweep start", fontsize=8, y=0.005)
        fig.supylabel("µV", fontsize=8, x=0.005)
        fig.subplots_adjust(left=0.07, right=0.99, top=1 - 1.2 / h, bottom=0.45 / h, hspace=0.12)   # room for a 4-line title
        # two cursors running through every sweep; their labels sit above the top row
        self._cur_lines = [[ax.axvline(0, color=col, lw=1.0, zorder=6) for ax in self.axes2]
                           for col in CURSOR_COLORS]
        top = self.axes2[0]
        self._cur_text = [top.text(0, 1.04, "", transform=top.get_xaxis_transform(), ha="center", va="bottom",
                                   fontsize=8, fontweight="bold", color=col, clip_on=False, zorder=7)
                          for col in CURSOR_COLORS]
        self._lines2 = []

    # ---------------------------------------------------------------- interaction
    def window(self):
        """(start, end) in ms from the start of each sweep."""
        return tuple(sorted((float(self.w_t0.value), float(self.w_t1.value))))

    def cursors(self):
        """(C1, C2) in ms from the start of each sweep."""
        return float(self.w_c1.value), float(self.w_c2.value)

    def _hex_box(self, description, value, apply, width="190px"):
        """A text box for a hex color with a swatch; `apply(hexcode)` runs for every valid color entered."""
        box = W.Text(value=value, description=description, placeholder="#RRGGBB", continuous_update=False,
                     layout=W.Layout(width=width))
        sw = W.HTML(_swatch_html(value))

        def on_change(change):
            if self._syncing:                        # set from code: just show it
                sw.value = _swatch_html(change["new"])
                return
            hexcode = normalize_hex(change["new"])
            if hexcode is None:
                self.w_msg.value = (f"<span style='color:#b00'>“{change['new']}” is not a hex color; use #RRGGBB "
                                    f"or #RGB, e.g. #1f5fbf.</span>")
                return
            if box.value != hexcode:                 # show the normalized form (re-enters here once)
                box.value = hexcode
                return
            sw.value = _swatch_html(hexcode)
            apply(hexcode)

        box.observe(on_change, names="value")
        return box, sw

    def _saved(self, what, hexcode, key, value):
        try:
            save_pref(key, value)
            self.w_msg.value = f"{what} <code>{hexcode}</code> saved to <code>{VIEWER_PREFS_FILE}</code>"
        except OSError as e:
            self.w_msg.value = f"<span style='color:#b00'>{what} applied but not saved: {e}</span>"
        self.update()

    def _set_trace_color(self, hexcode):
        self.trace_color = hexcode
        self._saved("Trace color", hexcode, "trace_color", hexcode)

    def _set_map_color(self, hexcode):
        self.map_color = hexcode
        self._saved("Map color", hexcode, "map_color", hexcode)

    def _set_file_color(self, path, hexcode):
        self.file_colors[path] = hexcode
        self._sync_color_boxes()
        self._saved(f"Color for {Path(path).name}", hexcode, "file_colors",
                    {Path(f).name: c for f, c in self.file_colors.items()})

    def _sync_color_boxes(self):
        """Show every file's color in the compare list, and the shown file's color next to the File menu."""
        self._syncing = True
        try:
            for f, boxes in self._color_boxes.items():
                for box, _ in boxes:
                    if box.value != self.file_colors[f]:
                        box.value = self.file_colors[f]
            path = getattr(self, "_path", None)
            if path in self.file_colors and self.w_file_color.value != self.file_colors[path]:
                self.w_file_color.value = self.file_colors[path]
        finally:
            self._syncing = False

    def _on_use_file_colors(self, change):
        try:
            save_pref("use_file_colors", bool(change["new"]))
        except OSError:
            pass
        self._color_controls()
        self.update()

    def _color_controls(self):
        """With file colors on, the separate Trace / Map colors are not used, so their boxes are disabled."""
        use = self.w_use_file_colors.value
        self.w_color.disabled = self.w_map_color.disabled = use

    def trace_color_now(self):
        """Color of the traces in the MEA layout and one-channel view for the file shown."""
        return self.file_colors.get(self._path, self.trace_color) if self.w_use_file_colors.value else self.trace_color

    def spike_mark_color(self):
        """Green for the ▼ markers and threshold, or near-black when the traces themselves are a similar green."""
        a, b = (np.array(matplotlib.colors.to_rgb(c)) for c in (self.trace_color_now(), SPIKE_COLOR))
        return "#1a1a1a" if np.linalg.norm(a - b) < 0.35 else SPIKE_COLOR

    def map_color_now(self):
        """Color of the spike delay map for the file shown."""
        return self.file_colors.get(self._path, self.map_color) if self.w_use_file_colors.value else self.map_color

    def current_figure(self):
        return {"layout": self.fig, "channel": self.fig2, "map": self.fig3, "compare": self.fig4,
                "dots": self.fig5, "deltas": self.fig6}[self.w_view.value]

    # ---------------------------------------------------------------- spikes
    @property
    def spikes(self):
        """Per channel × sweep detection for the current file and filter (computed once, then cached)."""
        return self._spike_results()[0]

    @property
    def spike_table(self):
        """Per channel: status, sweeps with a spike, mean ± SD delay (ms from the stimulus) and peak."""
        return self._spike_results()[1]

    def _spike_results(self, path=None):
        """(per-sweep spikes, per-channel summary) for `path` (default: the file shown) and the current filter."""
        path = path or self._path
        key = (path, self.w_filt.value, self.w_clean.value, self.w_detect.value)
        if key not in self._spike_cache:
            rec, ep = self._file_data(path)
            method, pick = self.w_detect.value.split("|")
            sp = detect_spikes(rec, ep, mode=self.w_filt.value, clean=self.w_clean.value, method=method,
                               pick=pick or SPIKE_TEMPLATE_PICK)
            self._spike_cache[key] = (sp, spike_summary(sp, rec.labels))
        return self._spike_cache[key]

    def compare_changes(self, files=None):
        """Per channel, the change in mean delay between consecutive compared files (file k+1 − file k, ms).
        NaN where either file has no spike on that channel (broken or no spike)."""
        files = list(files) if files else list(self._cmp_order)
        tabs = [self._spike_results(f)[1].set_index("channel") for f in files]
        rows = []
        for k in range(len(files) - 1):
            a, b = tabs[k], tabs[k + 1]
            for lab in a.index:
                ma = a.loc[lab].delay_mean_ms if a.loc[lab].status == "spike" else np.nan
                mb = (b.loc[lab].delay_mean_ms if lab in b.index and b.loc[lab].status == "spike" else np.nan)
                rows.append(dict(step=f"{k + 1} → {k + 2}", from_file=Path(files[k]).name,
                                 to_file=Path(files[k + 1]).name, channel=lab, from_mean_ms=ma, to_mean_ms=mb,
                                 change_ms=mb - ma))
        return pd.DataFrame(rows)

    def compare_table(self, files=None):
        """Per channel × file: status, sweeps with a spike, mean ± SD delay — for the files chosen to compare."""
        files = list(files) if files else list(self._cmp_order)
        parts = [self._spike_results(f)[1].assign(file=Path(f).name) for f in files]
        if not parts:
            return pd.DataFrame()
        df = pd.concat(parts, ignore_index=True)
        return df[["file"] + [c for c in df.columns if c != "file"]]

    def save_spikes(self):
        """Write the per-sweep detections and the per-channel summary as CSV to OUT_DIR (in *Compare files*: the
        per-channel statistics of every selected file in one table)."""
        if self.w_view.value in ("compare", "dots", "deltas"):
            out = self.out_dir or Path(".")
            out.mkdir(parents=True, exist_ok=True)
            p = out / "spike_delay_compare_files.csv"
            p2 = out / "spike_delay_compare_changes.csv"
            self.compare_table().to_csv(p, index=False)
            self.compare_changes().to_csv(p2, index=False)
            self.w_msg.value = f"Saved <code>{p}</code> and <code>{p2}</code>"
            return p, p2
        stem = Path(self.rec.name).stem + ("" if self.w_filt.value == "Raw" else "_" + self.w_filt.value.split()[0]) \
            + ("_tail-removed" if self.w_clean.value else "") + "_" + self._detect_tag()
        out = self.out_dir or Path(".")
        out.mkdir(parents=True, exist_ok=True)
        p1, p2 = out / f"{stem}_spikes_per_sweep.csv", out / f"{stem}_spike_delay_per_channel.csv"
        self.spikes.to_csv(p1, index=False)
        self.spike_table.to_csv(p2, index=False)
        self.w_msg.value = f"Saved <code>{p1}</code> and <code>{p2}</code>"
        return p1, p2

    def _toolbar_active(self, fig):
        tb = getattr(fig.canvas, "toolbar", None)
        return bool(tb is not None and getattr(tb, "mode", ""))

    def _on_change(self, change):
        if not self._busy:
            self.update()

    def _on_click(self, event):
        """Click a panel of the layout to make it the channel of the one-channel view."""
        if event.inaxes is None or self._toolbar_active(self.fig):
            return
        for rc, ax in np.ndenumerate(self.axes):
            if ax is event.inaxes and rc in self._ch_at:
                self.w_chan.value = self._ch_at[rc]
                return

    def _on_press2(self, event):
        """Press in the one-channel view: grab the nearest cursor and move it to the mouse."""
        if event.inaxes not in self.axes2 or event.xdata is None or self._toolbar_active(self.fig2):
            return
        self._drag = int(np.argmin([abs(event.xdata - c) for c in self.cursors()]))
        self._set_cursor(self._drag, event.xdata)

    def _on_motion2(self, event):
        if self._drag is not None and event.inaxes in self.axes2 and event.xdata is not None:
            self._set_cursor(self._drag, event.xdata)

    def _on_release2(self, event):
        self._drag = None

    def _set_cursor(self, k, x):
        (self.w_c1, self.w_c2)[k].value = round(float(x), 2)     # observer redraws the cursors

    def _update_cursors(self, draw=True):
        """Move both cursor lines; C1 is labelled with its time, C2 with its distance from C1."""
        if not hasattr(self, "_cur_lines"):
            return
        c1, c2 = self.cursors()
        for lines, x in zip(self._cur_lines, (c1, c2)):
            for ln in lines:
                ln.set_xdata([x, x])
        self._cur_text[0].set_x(c1), self._cur_text[0].set_text(f"C1  {c1:.2f} ms")
        self._cur_text[1].set_x(c2), self._cur_text[1].set_text(f"C2  Δt = {c2 - c1:+.2f} ms")
        r, b = CURSOR_COLORS
        self.w_cur.value = (f"<span style='color:{r}'><b>C1</b> {c1:.2f} ms</span> &nbsp;&nbsp; "
                            f"<span style='color:{b}'><b>C2 − C1</b> {c2 - c1:+.2f} ms</span>")
        if draw and self.w_view.value == "channel":
            self._refresh()

    def _clamp_cursors(self):
        """Keep both cursors inside the time window."""
        t0, t1 = self.window()
        self._busy = True
        try:
            for w, f in ((self.w_c1, 0.3), (self.w_c2, 0.6)):
                if not t0 <= w.value <= t1:
                    w.value = round(t0 + f * (t1 - t0), 2)
        finally:
            self._busy = False

    # ---------------------------------------------------------------- drawing
    def _traces(self, ch):
        """[(t, y, is_mean)] for the current sweep choice."""
        t0, t1 = self.window()
        mode, choice = self.w_filt.value, self.w_sweep.value
        kind, idx = (choice[0], choice[1:]) if isinstance(choice[0], str) else ("one", choice)
        parts = [self._read(ch, self.epochs.loc[i], t0, t1, mode) for i in idx]
        if kind in ("one", "overlay"):
            return [(t, y, False) for t, y in parts]
        n = min(len(y) for _, y in parts)
        if n == 0:
            return []
        mean = np.mean([y[:n] for _, y in parts], axis=0)
        out = [(t, y, False) for t, y in parts] if kind == "all" else []
        return out + [(parts[0][0][:n], mean, True)]

    def _mark_selected(self):
        """Orange frame around the selected channel's panel in the layout (left out while saving without it)."""
        r, c = self.pos[self.w_chan.value]
        if self._sel_ax is not None:
            for s in self._sel_ax.spines.values():
                s.set_color("0.8"), s.set_linewidth(0.8)
        if self._hide_sel:
            self._sel_ax = None
            return
        self._sel_ax = self.axes[r, c]
        for s in self._sel_ax.spines.values():
            s.set_color(SEL_COLOR), s.set_linewidth(1.6)

    def _draw_layout(self, t0, t1, y0, y1):
        for ln in self._lines:
            ln.remove()
        self._lines = []
        choice = self.w_sweep.value
        kind, idx = (choice[0], choice[1:]) if isinstance(choice[0], str) else ("one", choice)
        color = self.trace_color_now()
        marks = self.w_marks.value
        if marks:
            spikes = self.spikes.set_index(["channel", "sweep"])
            status = self.spike_table.set_index("channel").status
            sweeps = [int(self.epochs.loc[i].epoch) for i in idx]
        for ch, (r, c) in self.pos.items():
            ax = self.axes[r, c]
            traces = self._traces(ch)
            for t, y, is_mean in traces:
                if is_mean:
                    style = dict(lw=0.9, color=color, zorder=3)
                elif kind == "all":                 # sweeps behind their mean
                    style = dict(lw=0.6, color=SWEEP_COLOR, zorder=2)
                elif kind == "overlay":             # sweeps only: slightly transparent so overlaps show
                    style = dict(lw=0.5, color=color, alpha=0.45, zorder=2)
                else:
                    style = dict(lw=0.6, color=color, zorder=2)
                self._lines += ax.plot(t, y, **style)
            self._lines += self._artifact_band(ax)
            lab = self.rec.labels[ch]
            if not marks or status.get(lab) != "spike":      # same channels as the delay map
                continue
            pk = spikes.loc[[(lab, s) for s in sweeps]].dropna(subset=["peak_ms"])
            if kind == "mean" and len(pk) and traces:  # one marker on the mean trace, at the mean peak time
                tm, ym, _ = traces[-1]
                xs = [float(pk.peak_ms.mean())]
                ys = [float(np.interp(xs[0], tm, ym))]
            else:                                    # first spike of every sweep shown
                xs, ys = pk.peak_ms.tolist(), pk.peak_uv.tolist()
            if xs:
                self._lines += ax.plot(xs, ys, ls="none", marker="v", ms=4.5, color=self.spike_mark_color(), mec="white",
                                       mew=0.4, zorder=6)
        ax0 = self.axes[next(iter(self.pos.values()))]
        ax0.set_xlim(t0, t1)
        ax0.set_ylim(y0, y1)
        self.fig.suptitle(f"{self.rec.name}  ·  {self.rec.stream or 'data'}  ·  "
                          f"{self.w_sweep.label.split('  ·  ')[0]}  ·  {t0:g}–{t1:g} ms  ·  each panel {y0:g} to {y1:g} µV\n"
                          f"{self._proc_label()}" + ("  ·  ▼ first negative peak" if marks else "")
                          + (f"\nshaded = artifact removed (dark {BLANK_MS[0]:g}–{BLANK_MS[1]:g} ms pulse blanked, "
                             f"light {TAIL_FIT_MS[0]:g}–{TAIL_FIT_MS[1]:g} ms tail fitted and subtracted)"
                             if self.w_clean.value else ""), fontsize=10, linespacing=1.5)

    def _draw_channel(self, t0, t1, y0, y1):
        for ln in self._lines2:
            ln.remove()
        self._lines2 = []
        ch = self.w_chan.value
        lab = self.rec.labels[ch]
        sp = self.spikes
        sp = sp[sp.channel == lab].set_index("sweep")
        status = self.spike_table.set_index("channel").loc[lab]
        a0, a1 = ARTIFACT_MS, SPIKE_SEARCH_MS[0]
        for ax, (_, row) in zip(self.axes2, self.epochs.iterrows()):
            t, y = self._read(ch, row, t0, t1, self.w_filt.value)
            self._lines2 += ax.plot(t, y, lw=0.7, color=self.trace_color_now())
            if self.w_clean.value:
                self._lines2 += self._artifact_band(ax)
            else:
                self._lines2.append(ax.axvspan(a0, a1, color="0.6", alpha=0.12, lw=0, zorder=0))    # artifact, not searched
            d = sp.loc[int(row.epoch)]
            self._lines2 += ax.plot(SPIKE_SEARCH_MS, [d.threshold_uv] * 2, ls="--", lw=0.7, color=self.spike_mark_color(),
                                    alpha=0.8, zorder=3)
            if np.isfinite(d.template_ms):           # where the template method looked in this sweep
                self._lines2.append(ax.axvspan(d.template_ms - SPIKE_TEMPLATE_TOL_MS, d.template_ms + SPIKE_TEMPLATE_TOL_MS,
                                               color=SPIKE_COLOR, alpha=0.10, lw=0, zorder=1))
            if np.isfinite(d.peak_ms):
                self._lines2 += ax.plot([d.peak_ms], [d.peak_uv], marker="v", ms=6, color=self.spike_mark_color(),
                                        mec="white", mew=0.6, ls="none", zorder=7)
                txt = f"negative peak {d.peak_ms:.2f} ms · delay {d.delay_ms:.2f} ms · {d.peak_uv:.0f} µV"
            else:
                txt = "no spike"
            self._lines2.append(ax.text(0.995, 0.06, txt, transform=ax.transAxes, ha="right", va="bottom",
                                        fontsize=6.5, color="0.25", zorder=5))
        self.axes2[0].set_xlim(t0, t1)
        self.axes2[0].set_ylim(y0, y1)
        summary = {"broken": "broken channel", "no spike": "no spike detected"}.get(
            status.status, f"delay {status.delay_mean_ms:.2f} ± {status.delay_sd_ms:.2f} ms "
                           f"({status.n_spikes}/{status.n_sweeps} sweeps)")
        tpl = sp.template_ms.dropna()
        tpl_note = (f"  ·  green band = template search ±{SPIKE_TEMPLATE_TOL_MS:g} ms around {tpl.iloc[0]:.2f} ms"
                    if len(tpl) else "")
        self.fig2.suptitle(f"{self.rec.name}  ·  electrode {lab}  ·  {t0:g}–{t1:g} ms  ·  "
                           f"each sweep {y0:g} to {y1:g} µV\n{self._proc_label()}\n"
                           f"{summary}  ·  ▼ negative peak, - - threshold{tpl_note}\n"
                           + (f"shaded = artifact removed (dark: pulse blanked {BLANK_MS[0]:g}–{BLANK_MS[1]:g} ms, "
                              f"light: tail fitted {TAIL_FIT_MS[0]:g}–{TAIL_FIT_MS[1]:g} ms and subtracted)"
                              if self.w_clean.value else f"gray = artifact ({a0:g}–{a1:g} ms, not searched)"),
                           fontsize=9.5, y=1 - 0.08 / self.fig2.get_figheight(), va="top", linespacing=1.5)
        self._clamp_cursors()
        self._update_cursors(draw=False)

    def _draw_map(self):
        """One cell per electrode on the MEA layout: mean ± SD delay from the stimulus to the negative peak."""
        fig, tab = self.fig3, self.spike_table.set_index("channel")
        fig.clf()
        ax = fig.add_axes([0.03, 0.05, 0.8, 0.83])
        cax = fig.add_axes([0.86, 0.2, 0.02, 0.55])
        pos, (nr, nc) = mea_positions(self.rec.labels)
        ok = tab[tab.status == "spike"].delay_mean_ms
        lo, hi = (float(ok.min()), float(ok.max())) if len(ok) else (0.0, 1.0)
        if hi - lo < 0.1:
            lo, hi = lo - 0.05, hi + 0.05
        norm = matplotlib.colors.Normalize(lo, hi)
        cmap = color_ramp(self.map_color_now())
        shade = lambda v: cmap(float(norm(v)))                  # light (short delay) → dark (long delay)
        for ch, (r, c) in pos.items():
            lab = self.rec.labels[ch]
            s = tab.loc[lab]
            if s.status == "spike":
                fc = shade(s.delay_mean_ms)
                ink = "#1a1a1a" if _luminance(fc) > 0.42 else "white"
                sd = f"{s.delay_sd_ms:.2f}" if np.isfinite(s.delay_sd_ms) else "–"
                main, sub = f"{s.delay_mean_ms:.2f}\n± {sd} ms", f"{s.n_spikes}/{s.n_sweeps}"
                hatch = None
            else:
                fc, ink, hatch = "#f2f2f2", "#8a8a8a", "////" if s.status == "broken" else None
                main, sub = "N/A", "broken" if s.status == "broken" else f"no spike ({s.n_spikes}/{s.n_sweeps})"
            ax.add_patch(Rectangle((c, r), 0.94, 0.94, facecolor=fc, edgecolor="white", lw=1.5, hatch=hatch))
            sel = ch == self.w_chan.value and not self._hide_sel
            if sel:
                ax.add_patch(Rectangle((c + 0.02, r + 0.02), 0.9, 0.9, fill=False, edgecolor=SEL_COLOR, lw=2))
            ax.text(c + 0.06, r + 0.08, lab, ha="left", va="top", fontsize=7.5, color=ink, fontweight="bold")
            ax.text(c + 0.47, r + 0.5, main, ha="center", va="center", fontsize=8.5 if main != "N/A" else 9,
                    color=ink, linespacing=1.2)
            ax.text(c + 0.47, r + 0.87, sub, ha="center", va="bottom", fontsize=6.5, color=ink)
        ax.set_xlim(-0.03, nc), ax.set_ylim(nr, -0.03)
        ax.set_aspect("equal"), ax.set_axis_off()
        cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
        cb.set_label("mean delay to negative peak (ms)", fontsize=8)
        cb.ax.tick_params(labelsize=7)
        cb.outline.set_visible(False)
        thr = (f"{SPIKE_THRESHOLD_UV:g} µV" if SPIKE_THRESHOLD_UV is not None
               else f"−{SPIKE_THRESHOLD_SD:g} × noise SD ({SPIKE_BASELINE_MS[0]:g}–{SPIKE_BASELINE_MS[1]:g} ms)")
        n = tab.status.value_counts()
        fig.suptitle(f"{self.rec.name}  ·  {self._proc_label()}  ·  delay from stimulus ({ARTIFACT_MS:g} ms) to the "
                     f"first negative peak in {SPIKE_SEARCH_MS[0]:g}–{SPIKE_SEARCH_MS[1]:g} ms\n"
                     f"threshold {thr} · spike if found in ≥ {SPIKE_MIN_FRACTION:.0%} of sweeps · mean ± SD over "
                     f"those sweeps · {n.get('spike', 0)} with spike, {n.get('no spike', 0)} without, "
                     f"{n.get('broken', 0)} broken",
                     fontsize=9.5, y=0.985, va="top", linespacing=1.5)
        self._map_pos = {(c, r): ch for ch, (r, c) in pos.items()}

    def _draw_compare(self):
        """MEA layout with, in every electrode cell, one line per selected file: mean ± SD delay (ms), in the
        file's color and marked with the file's symbol."""
        fig = self.fig4
        fig.clf()
        files = list(self._cmp_order)
        if not files:
            fig.text(0.5, 0.5, "Select one or more files in the Compare files list", ha="center", va="center",
                     fontsize=11, color="0.4")
            return
        self.w_msg.value = f"Computing spike delays for {len(files)} file(s) …"
        tabs = [self._spike_results(f)[1].set_index("channel") for f in files]
        self.w_msg.value = ""
        ax = fig.add_axes([0.02, 0.03, 0.96, 0.8])   # cells wider than tall: room for the Δ brackets
        pos, (nr, nc) = mea_positions(self.rec.labels)
        n = len(files)
        fs = 7.5 if n <= 3 else 6.8 if n <= 4 else 6.0 if n <= 6 else 5.2
        top, bottom = 0.28, 0.9
        step = (bottom - top) / max(n, 1)
        xb, wb = 0.66, 0.025                     # bracket position and depth (cell units)
        for ch, (r, c) in pos.items():
            lab = self.rec.labels[ch]
            ax.add_patch(Rectangle((c, r), 0.94, 0.94, facecolor=PANEL_BG, edgecolor="#cfcfcf", lw=0.8))
            if ch == self.w_chan.value and not self._hide_sel:
                ax.add_patch(Rectangle((c + 0.02, r + 0.02), 0.9, 0.9, fill=False, edgecolor=SEL_COLOR, lw=2))
            ax.text(c + 0.06, r + 0.06, lab, ha="left", va="top", fontsize=7.5, color="#1a1a1a", fontweight="bold")
            means = []
            for k, (f, tab) in enumerate(zip(files, tabs)):
                y = r + top + (k + 0.5) * step
                col = self.file_colors[f]
                if lab in tab.index and tab.loc[lab].status == "spike":
                    st = tab.loc[lab]
                    sd = f"{st.delay_sd_ms:.2f}" if np.isfinite(st.delay_sd_ms) else "–"
                    txt, alpha = f"{st.delay_mean_ms:.2f} ± {sd}", 1.0
                    means.append(float(st.delay_mean_ms))
                else:
                    txt, alpha = "N/A", 0.55
                    means.append(np.nan)
                ax.plot([c + 0.1], [y], ls="none", marker=FILE_MARKERS[self.files.index(f) % 8], ms=fs * 0.75,
                        color=col, alpha=alpha, mec="white", mew=0.3)
                ax.text(c + 0.17, y, txt, ha="left", va="center", fontsize=fs, color=col, alpha=alpha)
            # Δ mean delay between consecutive files (k → k+1): a bracket joining the two lines, value beside it
            for k in range(n - 1):
                d = means[k + 1] - means[k]
                if not np.isfinite(d):
                    continue
                ya = r + top + (k + 0.5) * step + 0.12 * step     # stop short of the line centres so the
                yb = r + top + (k + 1.5) * step - 0.12 * step     # brackets of neighbouring pairs don't touch
                ax.plot([c + xb, c + xb + wb, c + xb + wb, c + xb], [ya, ya, yb, yb], color="#4d4d4d", lw=0.7,
                        solid_joinstyle="miter")
                ax.text(c + xb + wb + 0.015, (ya + yb) / 2, "0.00" if round(d, 2) == 0 else f"{d:+.2f}", ha="left", va="center",
                        fontsize=fs * 0.85, color="#1a1a1a")
        ax.set_xlim(-0.03, nc), ax.set_ylim(nr, -0.03)
        ax.set_axis_off()
        handles = [matplotlib.lines.Line2D([], [], ls="none", marker=FILE_MARKERS[self.files.index(f) % 8], ms=7,
                                           color=self.file_colors[f]) for f in files]
        labels = [f"{k + 1}. {Path(f).stem}" for k, f in enumerate(files)]
        ncol = 2 if n > 1 else 1
        idx = sorted(range(n), key=lambda k: (k % ncol, k // ncol))   # legend fills columns first; read across
        fig.legend([handles[k] for k in idx], [labels[k] for k in idx], loc="upper center",
                   bbox_to_anchor=(0.5, 0.925), ncol=ncol, fontsize=8, frameon=False, handletextpad=0.3,
                   columnspacing=1.5)
        fig.suptitle(f"Delay from stimulus ({ARTIFACT_MS:g} ms) to the first negative peak · mean ± SD (ms) per file  ·  "
                     f"{self._proc_label()}  ·  N/A = broken or no spike\n"
                     f"] brackets: change in mean delay to the next file (ms), file 2 − file 1, 3 − 2, …",
                     fontsize=10, y=0.985, va="top", linespacing=1.5)
        self._map_pos = {(c, r): ch for ch, (r, c) in pos.items()}

    def _read(self, ch, epoch, t0, t1, mode):
        """One channel and sweep of the file shown, with the artifact tail removed when that is ticked."""
        return read_clean_window(self.rec, ch, epoch, t0, t1, mode, clean=self.w_clean.value)

    def _artifact_band(self, ax):
        """Transparent bands over the removed artifact while *Remove artifact tail* is ticked: darker where the pulse
        was blanked, lighter where the tail was fitted (it is subtracted from there on, fading to nothing)."""
        if not self.w_clean.value:
            return []
        return [ax.axvspan(*BLANK_MS, color=ARTIFACT_BAND_COLOR, alpha=0.30, lw=0, zorder=1),
                ax.axvspan(*TAIL_FIT_MS, color=ARTIFACT_BAND_COLOR, alpha=0.14, lw=0, zorder=1)]

    def _proc_label(self):
        return self.w_filt.value + ("  ·  artifact tail removed" if self.w_clean.value else "") + \
            "  ·  " + self.w_detect.label.lower()

    def _detect_tag(self):
        """Short file-name term for the detection method."""
        return {"template|first": "tpl-first", "template|largest": "tpl-largest"}.get(self.w_detect.value, "first-xing")

    def _on_detect(self, change):
        self._save_flag_value("detection", change["new"])
        self.update()

    def _save_flag_value(self, key, value):
        try:
            save_pref(key, value)
        except OSError:
            pass

    def _on_clean(self, change):
        self._save_flag("artifact_cleanup", change["new"])
        self.update()

    def _save_flag(self, key, value):
        try:
            save_pref(key, bool(value))
        except OSError:
            pass

    def _on_dot_toggle(self, key, value):
        try:
            save_pref(key, bool(value))
        except OSError:
            pass
        if self.w_view.value in ("dots", "deltas"):
            self.update()

    def _dot_columns(self, fig, columns, ylabel, title, zero_line=False):
        """Columns of dots, left to right. `columns`: dicts with label, color, marker and values {channel: y}.
        A channel sits at the same horizontal offset in every column; the toggles add channel lines and
        mean ± 1 SD lines."""
        fig.clf()
        ax = fig.add_axes([0.09, 0.14, 0.88, 0.73])
        ax.set_facecolor(PANEL_BG)
        ax.grid(True, axis="y", color="white", lw=0.9, alpha=1)
        ax.grid(False, axis="x")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if zero_line:
            ax.axhline(0, color="#4d4d4d", lw=0.9, ls="--", zorder=2.5)   # above the grid, below the dots
        jitter = lambda lab: (zlib.crc32(str(lab).encode()) % 1000 / 999 - 0.5) * 0.36   # same spot in every column
        points, ticks = [], []
        for k, col in enumerate(columns):
            pts = {lab: (k + jitter(lab), float(y)) for lab, y in col["values"].items() if np.isfinite(y)}
            points.append(pts)
            if pts:
                xs, ys = zip(*pts.values())
                ax.scatter(xs, ys, s=30, color=col["color"], marker=col["marker"], edgecolors="white",
                           linewidths=0.6, zorder=3, alpha=0.9)
            d = np.array([p[1] for p in pts.values()])
            m = float(np.mean(d)) if len(d) else np.nan
            sd = float(np.std(d, ddof=1)) if len(d) > 1 else np.nan
            if self.w_dot_stats.value and np.isfinite(m):
                dark = tuple(0.62 * np.array(matplotlib.colors.to_rgb(col["color"])))
                ax.hlines(m, k - 0.34, k + 0.34, color=dark, lw=2.4, zorder=4)
                if np.isfinite(sd):
                    ax.hlines([m - sd, m + sd], k - 0.17, k + 0.17, color=dark, lw=1.4, zorder=4)
            sign = "+" if zero_line else ""
            ticks.append(f"{col['label']}\nn = {len(d)}"
                         + (f"  ·  {m:{sign}.2f} ± {sd:.2f} ms" if np.isfinite(m) and np.isfinite(sd) else ""))
        if self.w_dot_lines.value:                   # one line per channel from each column to the next
            segs = [[points[k][lab], points[k + 1][lab]] for k in range(len(columns) - 1)
                    for lab in points[k] if lab in points[k + 1]]
            ax.add_collection(matplotlib.collections.LineCollection(segs, colors="#8c8c8c", linewidths=0.6,
                                                                    alpha=0.6, zorder=2))
        ax.set_xticks(range(len(columns)))
        ax.set_xticklabels(ticks, fontsize=8)
        for lbl, col in zip(ax.get_xticklabels(), columns):
            lbl.set_color(col["color"])
        ax.tick_params(axis="x", length=0, pad=6)
        ax.tick_params(axis="y", labelsize=8)
        ax.set_xlim(-0.6, len(columns) - 0.4)
        ax.set_ylabel(ylabel, fontsize=9)
        extras = (["lines join each channel across columns"] if self.w_dot_lines.value else []) + \
                 (["thick line = mean of channels, short lines = ± 1 SD"] if self.w_dot_stats.value else [])
        fig.suptitle(title + ("\n" + "; ".join(extras) if extras else ""), fontsize=10, y=0.985, va="top",
                     linespacing=1.5)

    def _short_names(self, files):
        """File names without the part all of them share (shown once in the title instead)."""
        stems = [Path(f).stem for f in files]
        prefix = os.path.commonprefix(stems) if len(stems) > 1 else ""
        prefix = prefix[:prefix.rfind("_") + 1] if "_" in prefix else ""
        return [st[len(prefix):] or st for st in stems], prefix

    def _no_files(self, fig, need=1):
        fig.clf()
        fig.text(0.5, 0.5, "Select " + ("one or more files" if need == 1 else "at least two files")
                 + " in the Compare files list", ha="center", va="center", fontsize=11, color="0.4")

    def _draw_dots(self):
        """One column per compared file (left → right in the chosen order): each dot is one channel's mean delay."""
        files = list(self._cmp_order)
        if not files:
            return self._no_files(self.fig5)
        self.w_msg.value = f"Computing spike delays for {len(files)} file(s) …"
        tabs = [self._spike_results(f)[1] for f in files]
        self.w_msg.value = ""
        names, prefix = self._short_names(files)
        columns = []
        for k, (f, tab) in enumerate(zip(files, tabs)):
            ok = tab[tab.status == "spike"]
            columns.append(dict(label=f"{k + 1}. {names[k]}", color=self.file_colors[f],
                                marker=FILE_MARKERS[self.files.index(f) % 8],
                                values=dict(zip(ok.channel, ok.delay_mean_ms))))
        self._dot_columns(self.fig5, columns, "mean delay to first negative peak (ms)",
                          f"Delay from stimulus ({ARTIFACT_MS:g} ms) to the first negative peak · one dot per channel "
                          f"with a spike  ·  {self._proc_label()}" + (f"\nfiles: {prefix}…" if prefix else ""))

    def _draw_deltas(self):
        """One column per consecutive pair of compared files (1 → 2, 2 → 3, …): each dot is one channel's change in
        mean delay (later − earlier file), in the color and symbol of the later (second) file of the pair."""
        files = list(self._cmp_order)
        if len(files) < 2:
            return self._no_files(self.fig6, need=2)
        self.w_msg.value = f"Computing spike delays for {len(files)} file(s) …"
        ch = self.compare_changes(files)
        self.w_msg.value = ""
        names, prefix = self._short_names(files)
        columns = []
        for k in range(len(files) - 1):
            step = ch[ch.step == f"{k + 1} → {k + 2}"].dropna(subset=["change_ms"])
            f2 = files[k + 1]
            columns.append(dict(label=f"{k + 1} → {k + 2}\n{names[k]} → {names[k + 1]}", color=self.file_colors[f2],
                                marker=FILE_MARKERS[self.files.index(f2) % 8],
                                values=dict(zip(step.channel, step.change_ms))))
        self._dot_columns(self.fig6, columns, "change in mean delay (ms), later − earlier file",
                          f"Change in delay to the first negative peak between consecutive files · one dot per channel "
                          f"with a spike in both  ·  {self._proc_label()}\ncolumn color = second file of the pair · "
                          f"dashed line = no change" + (f" · files: {prefix}…" if prefix else ""), zero_line=True)

    def _on_click_map(self, event):
        """Click a cell of the delay map to open that channel's sweeps."""
        if event.inaxes is None or event.xdata is None or self._toolbar_active(event.canvas.figure):
            return
        ch = getattr(self, "_map_pos", {}).get((int(np.floor(event.xdata)), int(np.floor(event.ydata))))
        if ch is not None:
            self._busy = True
            self.w_chan.value = ch
            self._busy = False
            self.w_view.value = "channel"

    def update(self):
        if self.rec is None or not len(self.epochs):
            return
        t0, t1 = self.window()
        y0, y1 = sorted((float(self.w_ymin.value), float(self.w_ymax.value)))
        if t1 <= t0 or y1 <= y0:
            self.w_msg.value = "<span style='color:#b00'>Start must be before End, and Y min below Y max.</span>"
            return
        view = self.w_view.value
        self.w_sweep.disabled = view != "layout"     # the other views always use every sweep
        self.w_c1.disabled = self.w_c2.disabled = view != "channel"
        self.w_map_box.layout.display = "" if view == "map" else "none"
        self.w_cmp_box.layout.display = "" if view in ("compare", "dots", "deltas") else "none"
        self.w_dot_box.layout.display = "" if view in ("dots", "deltas") else "none"
        self._mark_selected()
        if view == "layout":
            self._draw_layout(t0, t1, y0, y1)
        elif view == "channel":
            self._draw_channel(t0, t1, y0, y1)
        elif view == "map":
            self._draw_map()
        elif view == "compare":
            self._draw_compare()
        elif view == "dots":
            self._draw_dots()
        else:
            self._draw_deltas()
        if self.w_msg.value.startswith("<span style='color:#b00'>Start"):
            self.w_msg.value = ""
        self._refresh()

    def _refresh(self):
        """Show the current view's figure and hide the others (all stay in place, so nothing piles up)."""
        fig = self.current_figure()
        if self._static is not None:                # static fallback: one image widget, its picture replaced
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=100)
            self._static.value = buf.getvalue()
            return
        if self._box is not None:
            for f in (self.fig, self.fig2, self.fig3, self.fig4, self.fig5, self.fig6):
                f.canvas.layout.display = "" if f is fig else "none"
        fig.canvas.draw_idle()

    def save(self, path=None):
        t0, t1 = self.window()
        if self.w_view.value == "channel":
            tag = f"ch{self.rec.labels[self.w_chan.value]}_all-sweeps_{t0:g}-{t1:g}ms"
        elif self.w_view.value == "map":
            tag = f"spike-delay-map_{SPIKE_SEARCH_MS[0]:g}-{SPIKE_SEARCH_MS[1]:g}ms"
        elif self.w_view.value in ("compare", "dots", "deltas"):
            kind = {"compare": "spike_delay_compare", "dots": "spike_delay_dotplot",
                    "deltas": "spike_delay_change_dotplot"}[self.w_view.value]
            name = f"{kind}_{len(self.w_cmp_files.value)}files"
        else:
            choice = self.w_sweep.value
            tag = (f"sweep{choice[0] + 1}" if not isinstance(choice[0], str)
                   else f"sweeps{_span(self.epochs.epoch[list(choice[1:])]).replace('–', '-').replace(', ', '_')}_{choice[0]}")
            tag += f"_{t0:g}-{t1:g}ms"
        if path:                                     # a name chosen in code: used as given, but never overwritten
            out = _unused_path(Path(path))
        else:                                        # Save PNG: always a new file, named with the cleanup state and time
            if self.w_view.value not in ("compare", "dots", "deltas"):
                name = f"{Path(self.rec.name).stem}_layout_{tag}"
            state = ("tail-removed" if self.w_clean.value else "as-recorded") + "_" + self._detect_tag()
            stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
            out = _unused_path((self.out_dir or Path(".")) / f"{name}_{state}_{stamp}.png")
        out.parent.mkdir(parents=True, exist_ok=True)
        hide = not self.w_save_sel.value and self.w_view.value in ("layout", "map", "compare")
        if hide:                                     # redraw without the orange frame, save, then put it back
            self._hide_sel = True
            self.update()
        try:
            self.current_figure().savefig(out, dpi=200)
        finally:
            if hide:
                self._hide_sel = False
                self.update()
        self.w_msg.value = f"Saved <code>{out}</code>" + (" (without the selection frame)" if hide else "")
        return out

    def show(self):
        row = lambda *ch: W.HBox(list(ch), layout=W.Layout(flex_flow="row wrap", align_items="center"))
        figs = (self.fig, self.fig2, self.fig3, self.fig4, self.fig5, self.fig6)
        if isinstance(self.fig.canvas, W.DOMWidget):
            for f in figs:
                f.canvas.header_visible = False
                f.canvas.toolbar_position = "left"
            self._box = W.VBox([f.canvas for f in figs])
        else:
            print("⚠ ipympl is not active in this kernel; showing a static figure that is redrawn on every change.")
            for f in figs:
                plt.close(f)                        # keep the inline backend from also printing them
            self._box = self._static = W.Image(format="png", layout=W.Layout(max_width="100%", height="auto"))
        self._refresh()
        hint = W.HTML("<small style='opacity:.7'>Click a panel of the MEA layout to choose the channel for "
                      "<i>One channel, all sweeps</i> (orange frame); click a cell of the <i>Spike delay map</i> or "
                      "<i>Compare files</i> to open that channel. In the one-channel view, click or drag to move the nearest cursor, or "
                      "type C1 / C2.</small>")
        self._color_controls()
        return W.VBox([row(self.w_file, self.w_file_color, self.w_file_swatch, self.w_use_file_colors),
                       self.w_report, self.w_table_box,
                       row(self.w_view, self.w_chan),
                       row(self.w_sweep, self.w_filt, self.w_clean, self.w_detect),
                       row(self.w_t0, self.w_t1, self.w_ymin, self.w_ymax, self.w_save, self.w_spk_save,
                           self.w_save_sel),
                       row(self.w_color, self.w_swatch, self.w_marks), self.w_map_box, self.w_dot_box,
                       self.w_cmp_box,
                       row(self.w_c1, self.w_c2, self.w_cur),
                       self.w_msg, self._box, hint])
