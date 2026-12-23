# Satellite fog worker

Turns Meteosat-9 images (night AND day) into a small fog map of North India every
30 minutes, so the website can show fog along any route instantly.

```
Meteosat-9 (EUMETSAT, every 15 min)
   │  run.py, every 30 min, day and night (GitHub Actions: .github/workflows/fog_satellite.yml)
   ▼
download newest scan (.nat, whole Earth) → keep 0.6 + 1.6 + 3.9 + 10.8 + 12.0 µm over 72–89°E, 23–33°N (0.05° grid)
   ▼
fogmask.py  per pixel: fog / clear / unknown  →  km to nearest fog  →  fog PATCHES tracked vs the previous scene
   ▼
Supabase Storage bucket "fog-satellite" (public read)
   latest.json                 newest 3 scenes (time, file, fog share)
   scenes/YYYYMMDD_HHMM.npz    fog, dist_km, patch_id map, patch table (p_*), btd, t108, vis06 (day)   (~100-400 KB)
   ▼
backend/fog_satellite.py  →  POST /fog/satellite  →  frontend "Satellite" fog source
```

## Fog rule

Each pixel uses the method that fits its own sun angle (dawn sweeps across the
region west→east in ~70 min, so one scene can be half night, half day):

| Sun elevation | Method |
|---|---|
| ≤ −3° | **night** test below (3.9 / 10.8 µm) |
| −3° … +8° (dawn / dusk) | unknown (neither method trustworthy) |
| ≥ +8° | **day** test below (visible 0.6 µm + 1.6 µm) |

### Night (Night Microphysics logic)

Same physics as EUMETSAT's **Night Microphysics RGB** (the fog product shown by
Meteologix): fog/low stratus is the whitish blob that **stands out from the
clear ground around it** in T10.8 − T3.9 (BTD), not a fixed BTD value.

| Pixel test | Class |
|---|---|
| T10.8 < 255 K (cold high cloud on top) | unknown |
| T10.8 − T12.0 > 3 K (thin ice cloud, split window) | unknown |
| BTD > max(3.75 K, local clear ground + 2 K) **and** T10.8 ≥ 268 K | **fog / low stratus** |
| BTD stands out but T10.8 < 268 K (cloud deck above the ground) | unknown |
| otherwise | clear |

**Local clear ground** = 25th percentile of 3×3-pixel block means in a ~300 km
window, capped at the scene median + 0.5 K (so the middle of a fog sheet bigger
than the window cannot become its own "background"). Specks are removed and
small holes filled as before.

Why: on 12 Dec 2026 18:15 IST the clear land peaked at 3.5–4.5 K BTD, so the old
fixed 4.25 K (the "per-scene valley" never triggered) marked ~32% of North India
as fog. With the local-background rule the same scene gives ~2.6%: the
Chandpur–Amroha streak (BTD 6.7 K), a streak north of Ludhiana and patches
toward Etah — matching Meteologix's Night Microphysics image — while Delhi,
Agra, the Punjab plains and Rajasthan (4.2–4.8 K) stay clear.

Known limit: a fog sheet covering more than half of the night part of the
region would push the scene median up too; validate against METAR on big fog nights.

### Day

By day the 3.9 µm channel is swamped by reflected sunlight, so fog is found the
way a person sees it on a satellite photo: a **bright, smooth, flat sheet with a
warm (near-ground) top**.

| Pixel test (reflectance = VIS0.6 ÷ sin(sun elevation)) | Class |
|---|---|
| T10.8 < 255 K | unknown |
| bright AND T10.8 ≥ 268 K AND 3×3 spread ≤ 0.06 AND not snow | **fog / low stratus** |
| bright but colder or lumpy (mid cloud, cumulus) | unknown (cloud on top) |
| snow (bright at 0.6 µm, dark at 1.6 µm: NDSI > 0.4) | clear |
| otherwise (dark ground) | clear |

"Bright" = above the valley of the scene's reflectance histogram (clamped
0.25–0.42, fallback 0.32). Dividing by sin(sun elevation) keeps a 9 am fog sheet
as bright as a noon one. When the share of daytime pixels changes by more than
0.2 between two scenes (dawn/dusk), patch tracking restarts instead of turning
the method switch into fake growth.

## Fog patches (why not just "distance to nearest fog")

Fog mostly forms in place and spreads; it rarely travels like rain. If only the
distance to the nearest fog pixel were tracked, a NEW patch appearing 5 km away
(after the nearest fog was 20 km away) would look like fog moving 30 km/h. So:

1. Touching fog pixels (8 neighbours) form a **patch** (`scipy.ndimage.label`);
   specks under 3 pixels are not tracked (they still count as fog).
2. Each patch is matched with the previous scene by **pixel overlap**
   (overlap ≥ 30% of the smaller patch):
   no overlap → **born**, one parent → **tracked** (keeps its id), several
   parents → **merged**, a parent with several children → **split**,
   previous scene missing / older than 75 min → **untracked**.
3. Motion per patch: **growth** = change of equivalent radius √(area/π) in km/h,
   **drift** = centre movement (km/h east/north). Tracked patches are smoothed
   with their previous values. Born and split patches get **no speed**.

## Per waypoint (backend)

3×3 pixel window (~15 km): ≥3 fog pixels → **fog**, 1–2 → **patchy**,
>4 unknown → **unknown**. Otherwise every patch within 50 km is checked:
approach speed = growth + drift toward the waypoint; ETA = distance ÷ speed.
If the soonest patch arrives before the driver (+15 min) → **approaching**;
else if a **born** patch is within 15 km → **forming** (new fog nearby, no
ETA); else **clear**. Arrivals more than 3 h ahead are flagged `outlook`.

## Known limits

- Dawn and dusk (sun −3° … +8°, about 1 h each) are unknown.
- Daytime method is tuned on synthetic scenes and one real morning; bright
  desert/sand in west Rajasthan and haze over cities can push reflectance up.
- By day, fog under a deck of mid/high cloud is invisible (unknown).
- Cannot see under high cloud ("unknown", never "clear"). Cloud covering part
  of a patch can look like a split or shrink, so motion near cloud edges is
  unreliable.
- Patch distances are to pixel centres (±3 km). Fog merges/splits often; merged
  patches are compared with all their parents combined.
- Sees cloud tops: low stratus over cities (Delhi) can look like ground fog.
- ~5 km pixels: very small patches (a canal, a river crossing) can be missed.
- Bare desert (west Rajasthan) can give a positive BTD on clear nights; the
  threshold must be checked there.

## Running

```bash
pip install -r satellite_worker/requirements.txt
# local test, no Supabase: one historical scene + a picture
EUMETSAT_USERNAME=... EUMETSAT_PASSWORD=... \
  python satellite_worker/run.py --local fog_test --time 2025-01-03T22:00 --quicklook fog_test/map.png
# offline tests (no keys needed)
python -m pytest satellite_worker/test_worker.py -q
```

The native scene is around 271 MB. Interrupted downloads (including urllib3
`IncompleteRead` / `ProtocolError`) are retried up to three attempts with short
backoff, resuming the existing partial file when EUMETSAT honors the exact byte
range. If the server ignores/rejects Range, the worker restarts the transfer.
The partial file is never passed to Satpy; a failed download leaves the last
published scene untouched. GitHub Actions allows 28 minutes for the job and
runs offline download-recovery tests before processing.
Run those tests locally with `python -m unittest discover -s satellite_worker -p test_fetch.py`.

Production needs 4 GitHub repo secrets: `EUMETSAT_USERNAME`, `EUMETSAT_PASSWORD`,
`SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, and the bucket from
`supabase_setup.sql`. Without the secrets, scheduled runs exit with
"not configured" (green), so merging this is safe before setup.
