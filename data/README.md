# Data

The data are not part of this repository. Place them under `data/` (excluded from git), or pass another location with
`--data-root`, `--jt` and `--cruise`.

## Laboratory recordings (hardware-in-the-loop)

A. Blatnik and I. Kesić, “Hardware-in-the-Loop GNSS Jamming Dataset: u-blox MAX-M10S under CW, 3×CW and FM Jamming at Six
Static Locations and on Eleven Railway and Bus Routes,” Zenodo, v1.0, 2026,
doi:[10.5281/zenodo.24774870](https://doi.org/10.5281/zenodo.24774870) (CC BY 4.0).

The dataset contains:

- **Recordings:** 1,615 recordings of a u-blox MAX-M10S receiver (firmware SPG 5.10, default GPS + Galileo + BeiDou B1I
  configuration), fed by cable from a GNSS simulator together with a jamming signal.
- **Settings:** CW, 3×CW and FM jamming at −45, −50, −55, −60, −65 and −70 dBm, plus recordings without jamming
  (19 settings), five repetitions each, which gives 95 recordings per location or route.
- **Static scenario:** six locations (Koper, Mrakovica, Nanos, Rožnik, Triglav, ULFE).
- **Kinematic scenario:** eleven routes, the bus lines FE–UKC and Medvode–Topol and the railway lines T01 to T09.
- **Recording protocol:** UBX output at 5 Hz, logged from before jammer switch-on until 300 s after it (static locations,
  bus routes) or until the end of the railway trajectory.

Download the archives `static_*.7z`, `route_*.7z` and `ground_truth.7z` and extract them into `data/`, for example with
`7z x <archive>.7z -odata` (p7zip or 7-Zip) or Python `py7zr`. This gives:

```text
data/
├── Koper_static_13_73333_E_45_55000_N/      # static locations: the truth position is read from the folder name
│   ├── NONE/   *.ubx + *.meta.json
│   ├── CW/     ...  (file names carry the power and the repetition, e.g. ..._CW_pwr-45dBm_run1.ubx)
│   ├── 3CW/
│   └── FM/
├── FE_UKC_dynamic/                          # routes: FE_UKC_dynamic, Medvode_Topol_dynamic, T01_... to T09_...
│   ├── NONE/ CW/ 3CW/ FM/
└── ground_truth/routes/FE_UKC_dynamic.nmea  # truth trajectory of each route, found by its name
```

Folders are found recursively under `--data-root`. The jammer type and power come from the folder and file names and
are cross-checked against each `*.meta.json`. `prep` lists disagreements and drops runs whose median position is more
than 1 km from the truth.

## Over-the-air recordings (detection only)

- **Jammertest 2024.** M. I. Sayyaf, M. Ortiz and V. Renaudin, “GNSS dataset under jamming, spoofing, and meaconing
  conditions,” Zenodo, version 2, 2025, doi:[10.5281/zenodo.15911359](https://doi.org/10.5281/zenodo.15911359).
  This is the u-blox ZED-F9P output at the Jammertest 2024 event (Andøya, Norway). The scripts use the folder
  `GNSS_DATASET_JAMMING_SPOOFING/Jamming/`, in which each scenario holds a `.ubx` log, `mon_rf.csv` and `scenario.json`
  with the jamming period.
- **Laura Bassi cruise.** B. Bertalanič, F. Dimc, M. Bažec and A. Blatnik, “Voyage to the frozen continent: A
  comprehensive GNSS dataset from a ship's expedition to Antarctica,” *Scientific Data*, vol. 13, p. 49, 2025,
  doi:[10.1038/s41597-025-06366-x](https://doi.org/10.1038/s41597-025-06366-x). This is the u-blox M10 output of an
  icebreaker cruise to Antarctica. `antarctica_detect.py` reads per-second feature tables derived from it,
  `<cruise>/features/<YYYYMMDD>.features.parquet`, with one row per second and satellite (`t_ns`, `svId`, `gnssId`,
  `cno_track`, `elev`, `azim`, `label`, `wkey`, …), and the interference event table `<cruise>/interference_events.csv`.
  These derived tables are not part of this repository.
