"""
Fog nowcast for one place (Nowcast tab, "Fog" view) - the fog twin of the rain
nowcast + radar_scene player.

Inputs (all precomputed by satellite_worker/ and aifs_worker/, read from the
public Supabase bucket through fog_satellite / fog_aifs):
  * the newest Meteosat-9 fog scene (fog map, distance to fog, tracked fog
    patches with growth + drift) - "where fog IS and where it is heading";
  * up to HISTORY_FRAMES earlier scenes (every 30 min), fog map only, for the
    observed half of the animation;
  * the ECMWF AIFS fog forecast at the place for each slot - "will the air make
    fog there", the only source for fog that has not formed yet.

fog_scene(lat, lon) -> compact JSON (~20-40 KB) for the frontend canvas player
(FogScenePlayer) + slot cards (FogNowcastSlots):

  grid     : crop of the 0.05 deg fog grid around the place (+-CROP_KM)
  history  : [{time, time_ist, mins (vs now), fog: base64 uint8 (0 clear, 1 fog, 2 unknown)}]
  owner    : base64 uint8 - which patch (index into `patches`, 0 = none) owns each
             fog cell of the newest scene
  patches  : per patch: centroid (grid x/y), equivalent radius (cells), growth
             and drift in cells/hour, status (born/tracked/...)
  slots    : now, +30 ... +120 min at the place: fog | likely | possible | clear | unknown
  places   : named towns inside the crop

Forecast rule (per slot, mirrored by the player's animation):
  a tracked patch's EDGE moves toward the place at growth + drift-toward-place
  (km/h, same as fog_satellite._approach_kmh). It reaches the place when
  distance_to_edge - speed * t <= ARRIVE_TOL_KM. Fog already at the place stays
  unless its patch is shrinking fast. A just-born patch nearby -> "possible".
  No satellite signal but AIFS says fog/possible at that time -> "possible".
  Confidence falls with lead time (tracking from 30-min scenes drifts quickly).

Memory: history fog maps are cached as uint8 (~70 KB each), at most
HISTORY_FRAMES + 2 of them. Never raises to the caller.
"""
import base64
import io
import math
import threading
import zlib
from collections import OrderedDict
from datetime import datetime, timedelta, timezone

import numpy as np

import fog_aifs
import fog_satellite as FS

HISTORY_FRAMES = 6            # newest + 5 earlier scenes (2.5 h of observed fog)
SCENE_STEP_MIN = 30
CROP_KM = 160                 # crop radius around the place
APPROACH_KM = 120             # patches farther than this are ignored for slots
ARRIVE_TOL_KM = 3.0           # projected edge within this -> fog at the place
SLOTS_MIN = (0, 30, 60, 90, 120)
SHRINK_CLEAR_KMH = -4.0       # patch radius shrinking faster than this -> "clearing"
IST = timezone(timedelta(hours=5, minutes=30))

# Towns drawn on the player (Indo-Gangetic Plain + edges). (name, lat, lon)
PLACES = [
    ("Amritsar", 31.634, 74.872), ("Jalandhar", 31.326, 75.576), ("Ludhiana", 30.901, 75.857),
    ("Chandigarh", 30.733, 76.779), ("Patiala", 30.340, 76.386), ("Bathinda", 30.211, 74.945),
    ("Muktsar", 30.474, 74.516), ("Ferozepur", 30.925, 74.613), ("Mansa", 29.999, 75.393),
    ("Sangrur", 30.245, 75.842), ("Sirsa", 29.534, 75.029), ("Hisar", 29.149, 75.722),
    ("Ambala", 30.378, 76.777), ("Karnal", 29.686, 76.990), ("Panipat", 29.391, 76.970),
    ("Rohtak", 28.895, 76.606), ("Delhi", 28.614, 77.209), ("Gurugram", 28.459, 77.027),
    ("Meerut", 28.984, 77.706), ("Saharanpur", 29.964, 77.546), ("Dehradun", 30.317, 78.032),
    ("Moradabad", 28.839, 78.773), ("Amroha", 28.904, 78.468), ("Bareilly", 28.367, 79.430),
    ("Aligarh", 27.883, 78.080), ("Agra", 27.177, 78.008), ("Mathura", 27.492, 77.674),
    ("Etah", 27.558, 78.656), ("Mainpuri", 27.235, 79.025), ("Etawah", 26.785, 79.015),
    ("Shahjahanpur", 27.880, 79.910), ("Lucknow", 26.847, 80.947), ("Kanpur", 26.449, 80.331),
    ("Sitapur", 27.570, 80.683), ("Bahraich", 27.575, 81.595), ("Ayodhya", 26.792, 82.199),
    ("Prayagraj", 25.435, 81.846), ("Varanasi", 25.318, 82.974), ("Gorakhpur", 26.760, 83.373),
    ("Azamgarh", 26.068, 83.184), ("Patna", 25.594, 85.138), ("Gaya", 24.796, 85.008),
    ("Muzaffarpur", 26.120, 85.391), ("Darbhanga", 26.152, 85.897), ("Bhagalpur", 25.243, 86.984),
    ("Purnia", 25.778, 87.475), ("Jaipur", 26.912, 75.787), ("Alwar", 27.553, 76.635),
    ("Bikaner", 28.022, 73.312), ("Sri Ganganagar", 29.904, 73.877), ("Gwalior", 26.218, 78.183),
    ("Jhansi", 25.448, 78.569), ("Bhopal", 23.260, 77.413), ("Siliguri", 26.727, 88.396),
    ("Kota", 25.213, 75.865), ("Ajmer", 26.450, 74.640), ("Rewari", 28.197, 76.617),
]

_lock = threading.Lock()
_cache = OrderedDict()        # path -> fog uint8 map (or None when the scene is missing)


def _b64(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.uint8).tobytes()).decode("ascii")


def _scene_path(t):
    return f"scenes/{t:%Y%m%d_%H%M}.npz"


def _history_fog(path):
    """Fog map of an older scene (cached; None when that scene does not exist)."""
    with _lock:
        if path in _cache:
            _cache.move_to_end(path)
            return _cache[path]
    try:
        with np.load(io.BytesIO(FS._get(path))) as z:
            fog = z["fog"].astype(np.uint8)
    except Exception:
        fog = None
    with _lock:
        _cache[path] = fog
        while len(_cache) > HISTORY_FRAMES + 2:
            _cache.popitem(last=False)
    return fog


def _crop_box(grid, shape, lat, lon):
    res = grid["res"]
    dr = int(math.ceil(CROP_KM / (res * 111.32)))
    dc = int(math.ceil(CROP_KM / (res * 111.32 * math.cos(math.radians(lat)))))
    row, col = FS._pixel(grid, lat, lon)
    r0, r1 = max(0, row - dr), min(shape[0], row + dr + 1)
    c0, c1 = max(0, col - dc), min(shape[1], col + dc + 1)
    return row, col, r0, r1, c0, c1


def _crop_patches(scene, grid, r0, r1, c0, c1, lat):
    """Patches present in the crop: index map (0 = none) + per-patch motion in cells/hour."""
    ids = scene["patch_id"][r0:r1, c0:c1]
    P = scene["patches"]
    res_km_y = grid["res"] * 111.32
    res_km_x = res_km_y * math.cos(math.radians(lat))
    present = [int(p) for p in np.unique(ids) if p > 0 and int(p) in scene["patch_row"]]
    owner = np.zeros(ids.shape, np.uint8)
    out = []
    for k, pid in enumerate(present[:254], start=1):
        i = scene["patch_row"][pid]
        owner[ids == pid] = k
        clat, clon = float(P["lat"][i]), float(P["lon"][i])
        g = float(P["growth_kmh"][i])
        de, dn = float(P["drift_e_kmh"][i]), float(P["drift_n_kmh"][i])
        area = float(P["area_km2"][i])
        out.append({
            "k": k, "id": pid,
            "status": FS.PATCH_STATUS.get(int(P["status"][i]), "untracked"),
            "cx": round((clon - grid["lon_min"]) / grid["res"] - c0, 2),
            "cy": round((grid["lat_max"] - clat) / grid["res"] - r0, 2),
            "r_cells": round(math.sqrt(area / math.pi) / ((res_km_x + res_km_y) / 2), 2),
            "area_km2": round(area),
            "growth_kmh": None if not math.isfinite(g) else round(g, 2),
            "growth_cph": 0.0 if not math.isfinite(g) else round(g / ((res_km_x + res_km_y) / 2), 3),
            "vx_cph": 0.0 if not math.isfinite(de) else round(de / res_km_x, 3),
            "vy_cph": 0.0 if not math.isfinite(dn) else round(-dn / res_km_y, 3),   # grid y grows south
        })
    return owner, out


def _aifs_slots(lat, lon):
    try:
        r = fog_aifs.route_fog([{"lat": lat, "lon": lon, "eta_mins": s} for s in SLOTS_MIN])
        return {int(p["eta_mins"]): p.get("status") for p in r.get("points", [])}, r.get("run") or {}
    except Exception as e:
        print(f"[fog_nowcast] aifs failed: {e}")
        return {}, {}


def point_slots(scene, grid, classes, lat, lon, aifs=None, sat_ok=True):
    """Fog outlook at one place for each slot. Pure - unit-tested."""
    aifs = aifs or {}
    slots = []
    now_pt = FS.classify_point(scene, grid, classes, lat, lon, 0) if (sat_ok and scene is not None) else None
    if now_pt and now_pt.get("status") == "outside":
        now_pt = None
    near = []
    if now_pt and now_pt.get("status") not in ("unknown",):
        row, col = FS._pixel(grid, lat, lon)
        near = FS._nearby_patches(scene, grid, lat, lon, row, col)
    P = scene["patches"] if scene is not None else None
    for s in SLOTS_MIN:
        lead_conf = max(0.35, 0.9 - 0.12 * (s / 30))
        st, conf, why, eta = "clear", None, None, None
        a = aifs.get(s)
        if now_pt is None:
            st = {"fog": "likely", "possible": "possible"}.get(a, "clear" if a == "clear" else "unknown")
            why = "forecast" if a in ("fog", "possible", "clear") else "no data"
        elif now_pt["status"] == "unknown":
            st, why = ("possible", "forecast") if a in ("fog", "possible") else ("unknown", "cloud above")
        elif now_pt["status"] in ("fog", "patchy"):
            # fog here now: stays unless its patch is shrinking fast
            shrink = None
            if near:
                g = float(P["growth_kmh"][near[0][0]])
                shrink = g if math.isfinite(g) else None
            if s == 0:
                st, conf, why = ("fog" if now_pt["status"] == "fog" else "likely"), 0.9, "seen now"
            elif shrink is not None and shrink < SHRINK_CLEAR_KMH and s >= 60:
                st, conf, why = "possible", lead_conf * 0.6, "clearing"
            else:
                st, conf, why = "fog", lead_conf, "persists"
        else:
            best = None
            for (i, dist, unit) in near:
                if dist > APPROACH_KM:
                    continue
                speed = FS._approach_kmh(P, i, unit)
                status = FS.PATCH_STATUS.get(int(P["status"][i]), "untracked")
                if speed is not None and speed > FS.MIN_APPROACH_KMH:
                    arrive = max(0.0, (dist - ARRIVE_TOL_KM) / speed * 60.0)
                    if arrive <= s and (best is None or arrive < best[0]):
                        best = (arrive, "approaching")
                elif status == "born" and dist <= FS.FORMING_WARN_KM and s >= 30:
                    best = best or (None, "forming")
            if best and best[1] == "approaching":
                st, conf, why, eta = "likely", lead_conf, "approaching", round(best[0])
            elif best and best[1] == "forming":
                st, conf, why = "possible", lead_conf * 0.6, "forming nearby"
            elif a == "fog" and s > 0:
                st, conf, why = "possible", lead_conf * 0.55, "forecast"
            elif a == "possible" and s > 0:
                st, conf, why = "possible", lead_conf * 0.4, "forecast"
            else:
                st, why = "clear", "no fog nearby"
        slots.append({
            "slot_mins": s, "status": st, "why": why,
            "confidence": None if conf is None else int(round(conf * 100)),
            "arrive_mins": eta, "aifs": a,
        })
    return slots, now_pt


def _summary(slots, now_pt):
    first = next((x for x in slots if x["status"] in ("fog", "likely")), None)
    if slots and slots[0]["status"] == "fog":
        later = slots[-1]["status"]
        return "Fog here now" + (" - likely to stay" if later in ("fog", "likely") else " - may thin out")
    if first:
        return f"Fog likely in ~{first['slot_mins']} min" + (" (fog patch approaching)" if first["why"] == "approaching" else "")
    if any(x["status"] == "possible" for x in slots):
        return "Fog possible in the next 2 hours"
    if all(x["status"] == "unknown" for x in slots):
        return "Satellite cannot see the ground here right now"
    d = now_pt.get("dist_km") if now_pt else None
    if d is not None and d < FS.APPROACH_MAX_KM:
        return f"No fog expected - nearest fog ~{round(d)} km away"
    return "No fog expected in the next 2 hours"


def fog_scene(lat, lon):
    meta = FS.status()
    m = FS._state["manifest"] or {}
    scene = FS._state["scene"]
    grid = m.get("grid")
    out = {"state": meta["state"], "scene_time": meta.get("scene_time"), "scene_age_min": meta.get("scene_age_min"),
           "in_region": False, "history": [], "patches": [], "slots": [], "places": [], "summary": None}
    aifs, run = _aifs_slots(lat, lon)
    out["aifs_run"] = run.get("run")
    out["aifs_state"] = run.get("state")
    if not grid or scene is None:
        out["slots"], _ = point_slots(None, None, None, lat, lon, aifs, sat_ok=False)
        out["summary"] = _summary(out["slots"], None)
        return out
    in_region = (grid["lat_min"] <= lat <= grid["lat_max"]) and (grid["lon_min"] <= lon <= grid["lon_max"])
    out["in_region"] = in_region
    if not in_region:
        out["summary"] = "Outside the satellite fog area (North India: 72-89 E, 23-33 N)"
        return out
    sat_ok = meta["state"] == "ok"
    row, col, r0, r1, c0, c1 = _crop_box(grid, scene["fog"].shape, lat, lon)
    now = datetime.now(timezone.utc)
    t_new = FS._parse_time(meta["scene_time"])
    frames = []
    for k in range(HISTORY_FRAMES - 1, -1, -1):
        t = t_new - timedelta(minutes=SCENE_STEP_MIN * k)
        fog = scene["fog"] if k == 0 else _history_fog(_scene_path(t))
        if fog is None:
            continue
        frames.append({
            "time": t.strftime("%Y-%m-%dT%H:%MZ"),
            "time_ist": t.astimezone(IST).strftime("%H:%M"),
            "mins": round((t - now).total_seconds() / 60),
            "fog": _b64(fog[r0:r1, c0:c1]),
        })
    owner, patches = _crop_patches(scene, grid, r0, r1, c0, c1, lat)
    places = []
    for name, plat, plon in PLACES:
        gy = (grid["lat_max"] - plat) / grid["res"] - r0
        gx = (plon - grid["lon_min"]) / grid["res"] - c0
        if 0 <= gy < r1 - r0 and 0 <= gx < c1 - c0:
            places.append({"name": name, "gx": round(gx, 1), "gy": round(gy, 1)})
    slots, now_pt = point_slots(scene, grid, m.get("classes") or {}, lat, lon, aifs, sat_ok=sat_ok)
    out.update({
        "grid": {"w": c1 - c0, "h": r1 - r0, "res_deg": grid["res"],
                 "km_x": round(grid["res"] * 111.32 * math.cos(math.radians(lat)), 3),
                 "km_y": round(grid["res"] * 111.32, 3)},
        "crop": {"user_gx": col - c0, "user_gy": row - r0, "radius_km": CROP_KM,
                 "lat_max": round(grid["lat_max"] - r0 * grid["res"], 4),
                 "lon_min": round(grid["lon_min"] + c0 * grid["res"], 4)},
        "history": frames,
        "lag_mins": round((now - t_new).total_seconds() / 60),
        "owner": _b64(owner),
        "patches": patches,
        "places": places,
        "slots": slots,
        "here_now": None if now_pt is None else {
            "status": now_pt.get("status"), "dist_km": now_pt.get("dist_km")},
        "summary": _summary(slots, now_pt),
    })
    return out


ROUTE_FRAMES_MAX = 3
ROUTE_PAD_DEG = 0.35          # margin around the route box
ROUTE_MAX_CELLS = 260_000     # refuse silly boxes (whole-region box is ~68k cells)


def _z64(a):
    """uint8 grid -> zlib -> base64 (fog maps are mostly long runs: ~20x smaller)."""
    return base64.b64encode(zlib.compress(np.ascontiguousarray(a, dtype=np.uint8).tobytes(), 6)).decode("ascii")


def route_frames(lat_min, lat_max, lon_min, lon_max, n=ROUTE_FRAMES_MAX, whole=False):
    """
    whole=True: ignore the box and return the full satellite grid (the route map
    then shows fog edge to edge at any zoom); frames are zlib-compressed ("enc": "zlib").
    Last n satellite fog maps (oldest first) cropped to a route's bounding box,
    for the looping fog overlay on the route map. Cells: 0 clear, 1 fog, 2 unknown.
    bounds = outer pixel edges [[south, west], [north, east]] for a Leaflet imageOverlay.
    """
    meta = FS.status()
    m = FS._state["manifest"] or {}
    scene = FS._state["scene"]
    grid = m.get("grid")
    out = {"state": meta["state"], "frames": [], "bounds": None, "w": 0, "h": 0, "enc": "zlib" if whole else "raw"}
    if not grid or scene is None:
        return out
    n = max(1, min(int(n), HISTORY_FRAMES))
    if whole:
        lat_min, lat_max = grid["lat_min"] + ROUTE_PAD_DEG, grid["lat_max"] - ROUTE_PAD_DEG
        lon_min, lon_max = grid["lon_min"] + ROUTE_PAD_DEG, grid["lon_max"] - ROUTE_PAD_DEG
    res = grid["res"]
    shape = scene["fog"].shape
    lat0, lat1 = sorted((float(lat_min), float(lat_max)))
    lon0, lon1 = sorted((float(lon_min), float(lon_max)))
    lat0, lat1, lon0, lon1 = lat0 - ROUTE_PAD_DEG, lat1 + ROUTE_PAD_DEG, lon0 - ROUTE_PAD_DEG, lon1 + ROUTE_PAD_DEG
    r0 = max(0, int(math.floor((grid["lat_max"] - lat1) / res)))
    r1 = min(shape[0], int(math.ceil((grid["lat_max"] - lat0) / res)) + 1)
    c0 = max(0, int(math.floor((lon0 - grid["lon_min"]) / res)))
    c1 = min(shape[1], int(math.ceil((lon1 - grid["lon_min"]) / res)) + 1)
    if r1 <= r0 or c1 <= c0:
        out["state"] = "outside"
        return out
    if (r1 - r0) * (c1 - c0) > ROUTE_MAX_CELLS:
        out["state"] = "too_big"
        return out
    t_new = FS._parse_time(meta["scene_time"])
    now = datetime.now(timezone.utc)
    for k in range(n - 1, -1, -1):
        t = t_new - timedelta(minutes=SCENE_STEP_MIN * k)
        fog = scene["fog"] if k == 0 else _history_fog(_scene_path(t))
        if fog is None:
            continue
        out["frames"].append({
            "time": t.strftime("%Y-%m-%dT%H:%MZ"),
            "time_ist": t.astimezone(IST).strftime("%H:%M"),
            "age_min": round((now - t).total_seconds() / 60),
            "fog": (_z64 if whole else _b64)(fog[r0:r1, c0:c1]),
        })
    out.update({
        "w": c1 - c0, "h": r1 - r0,
        "bounds": [[round(grid["lat_max"] - (r1 - 1) * res - res / 2, 4), round(grid["lon_min"] + c0 * res - res / 2, 4)],
                   [round(grid["lat_max"] - r0 * res + res / 2, 4), round(grid["lon_min"] + (c1 - 1) * res + res / 2, 4)]],
    })
    return out
