"""
Satellite fog worker - settings.

Everything tunable lives here. The backend (backend/fog_satellite.py) reads the
grid geometry from each scene's manifest, so changing the grid here does not
require a backend change.
"""

# ── Region: North India / Indo-Gangetic Plain, regular lat/lon grid ─────────
GRID = {
    "lon_min": 72.0, "lon_max": 89.0,   # Punjab/Rajasthan edge -> West Bengal
    "lat_min": 23.0, "lat_max": 33.0,
    "res": 0.05,                        # degrees (~5.5 km N-S, ~4.9 km E-W)
}

# ── Satellite: EUMETSAT Meteosat-9 over the Indian Ocean (45.5 E), SEVIRI ────
EUMETSAT_COLLECTION = "EO:EUM:DAT:MSG:HRSEVIRI-IODC"
SATPY_READER = "seviri_l1b_native"
CH_039 = "IR_039"   # 3.9 um  (fog droplets look colder here at night)
CH_108 = "IR_108"   # 10.8 um (cloud-top / surface temperature)
CH_120 = "IR_120"   # 12.0 um (split window: thin ice cloud shows T10.8 >> T12.0)
CH_VIS06 = "VIS006" # 0.6 um visible reflectance (daytime: fog is bright white)
CH_NIR16 = "IR_016" # 1.6 um reflectance (daytime: water cloud bright, snow dark)
SEARCH_BACK_MIN = 50          # look for the newest scan in the last N minutes
RESAMPLE_RADIUS_M = 10_000

# ── Night-time fog test (per pixel) ─────────────────────────────────────────
# Fog / low stratus at night: T10.8 - T3.9 (BTD) clearly ABOVE the clear ground
# around it, with a warm (near-ground) top. This is the same physics as EUMETSAT's
# "Night Microphysics" RGB (the fog product Meteologix shows): there fog is the
# whitish/aqua blob standing out from magenta clear land, not a fixed BTD value.
#
# Why not a fixed threshold: the clear-land BTD level moves from night to night and
# place to place (12 Dec 2026, 18:15 IST: clear land peaked at 3.5-4.5 K, so a fixed
# 4.25 K marked half of North India as fog; the 3-4 Jan 2025 night had clear ~2 K).
#   background = low percentile of BTD in a ~300 km window (clear ground, even when
#                fog covers a lot of the window)
#   fog        = BTD > max(BTD_MIN_K, background + BTD_ABOVE_BG_K)  AND  T10.8 >= T108_LOW_CLOUD_K
#   BTD high but colder top -> a cloud deck above the ground -> "unknown"
BTD_ABOVE_BG_K = 2.0          # fog must stand out this much above the local clear ground
BTD_MIN_K = 3.75              # never call fog below this BTD
BTD_BG_PERCENTILE = 25        # clear-ground level = this percentile of the window
BTD_BG_BLOCK = 3              # background computed on 3x3-pixel blocks (~15 km) ...
BTD_BG_WINDOW = 21            # ... in a 21x21-block window (~300 km)
BTD_BG_FALLBACK_K = 2.25      # background where the window has no usable pixels
BTD_BG_CAP_MARGIN_K = 0.5     # background never above scene median + this: inside a fog sheet
                              # bigger than the window the local level would be fog itself
SPLIT_CIRRUS_K = 3.0          # T10.8 - T12.0 above this = thin ice cloud on top -> "unknown"
CLEAN_MIN_NEIGHBOURS = 3      # fog pixel with fewer fog neighbours (of 8) -> noise, removed
FILL_MIN_NEIGHBOURS = 6       # clear pixel with this many fog neighbours -> hole, filled
T108_HIGH_CLOUD_K = 255.0     # colder than this -> "unknown" (blind)
SUN_ELEV_NIGHT_DEG = -3.0     # sun higher than this -> 3.9 um contaminated -> "unknown"

# ── Daytime fog test (per pixel) ────────────────────────────────────────────
# By day 3.9 um is swamped by reflected sunlight, so the visible channel is used:
# fog / low stratus is a BRIGHT, SMOOTH, WARM-topped sheet; clear ground is dark.
#   reflectance = VIS0.6 / sin(sun elevation)   (removes the low-sun dimming)
#   fog = reflectance > per-scene valley threshold
#         AND T10.8 >= T108_LOW_CLOUD_K  (top near the ground, not mid/high cloud)
#         AND 3x3 reflectance spread <= VIS_STD_MAX (fog is flat, cumulus is lumpy)
#         AND not snow (snow is bright at 0.6 um but dark at 1.6 um)
# Bright but colder/lumpy cloud -> "unknown" (a cloud is on top, cannot see below).
# Between SUN_ELEV_NIGHT_DEG and SUN_ELEV_DAY_DEG (dawn/dusk) neither method is
# trustworthy -> "unknown".
SUN_ELEV_DAY_DEG = 8.0
VIS_FOG_REFL = 0.32           # fallback reflectance threshold (fraction, 0..1)
VIS_SEARCH = (0.20, 0.50)     # look for the valley in this range
VIS_CLAMP = (0.25, 0.42)      # never use a threshold outside this range
T108_LOW_CLOUD_K = 268.0      # daytime: bright cloud colder than this is not fog
VIS_STD_MAX = 0.06            # daytime: max 3x3 reflectance std-dev for a fog sheet
SNOW_NDSI_MIN = 0.4           # (VIS - NIR1.6) / (VIS + NIR1.6) above this -> snow, not fog
DAYNIGHT_SWITCH_MAX = 0.2     # day share changed more than this since previous scene -> no tracking

# Pixel classes written to the fog map
CLEAR, FOG, UNKNOWN = 0, 1, 2

# ── Products ────────────────────────────────────────────────────────────────
DIST_MAX_KM = 150.0           # distance-to-fog is capped here

# ── Fog patch tracking ──────────────────────────────────────────────────────
# Touching fog pixels (8 neighbours) form a patch. Each patch is matched with the
# previous scene by OVERLAP (fog barely moves, so a patch overlaps itself):
#   no overlap -> born, one parent -> tracked, several parents -> merged,
#   parent with several children -> split, no usable previous scene -> untracked
PATCH_MIN_PIXELS = 3          # smaller fog specks are not tracked (still count as fog)
PATCH_OVERLAP_MIN = 0.3       # overlap / (smaller of the two patches) to call them linked
PATCH_MAX_GAP_MIN = 75        # previous scene older than this -> no tracking
PATCH_GROWTH_MAX_KMH = 40.0   # faster radius change = noise -> no growth value
PATCH_DRIFT_MAX_KMH = 60.0    # faster centre movement = noise -> no drift value
PATCH_SMOOTH = 0.5            # weight of the new growth/drift vs the patch's previous value

# ── Storage (Supabase Storage, public-read bucket) ──────────────────────────
BUCKET = "fog-satellite"
MANIFEST = "latest.json"      # newest scene + the two before it
SCENE_DIR = "scenes"          # scenes/YYYYMMDD_HHMM.npz (history kept)
