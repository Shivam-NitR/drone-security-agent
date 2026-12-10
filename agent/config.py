"""Site configuration and rule thresholds.

Everything a security manager would want to tune lives here, so rules are
data-driven rather than buried in code.
"""
import math

SITE_NAME = "Riverside Logistics Park (simulated site)"
DAY = "2026-12-10"
DRONE_ID = "DOCK-01 / Drone-A"

# Night / after-hours window, minutes after midnight. Wraps past midnight.
NIGHT_START_MIN = 22 * 60  # 22:00
NIGHT_END_MIN = 6 * 60     # 06:00

# Site plan in local metres (dock at origin). Used for telemetry + map.
ZONES = {
    "dock":            {"x": 0,    "y": 0,    "label": "drone dock"},
    "main_gate":       {"x": -120, "y": -80,  "label": "main gate"},
    "parking_lot":     {"x": -60,  "y": -60,  "label": "parking lot"},
    "office_entrance": {"x": -25,  "y": -25,  "label": "office entrance"},
    "garage":          {"x": 40,   "y": -75,  "label": "garage"},
    "loading_dock":    {"x": 70,   "y": -20,  "label": "loading dock"},
    "warehouse_roof":  {"x": 40,   "y": 25,   "label": "warehouse roof"},
    "fire_lane":       {"x": -10,  "y": 45,   "label": "fire lane"},
    "perimeter_north": {"x": 0,    "y": 115,  "label": "north perimeter"},
    "perimeter_east":  {"x": 145,  "y": 20,   "label": "east perimeter"},
    "fuel_storage":    {"x": 115,  "y": -85,  "label": "fuel storage"},
}

# Zones where only authorised staff / guards should be.
RESTRICTED_ZONES = {"fuel_storage", "warehouse_roof"}
ENTRY_ZONES = {"main_gate"}

# Rule thresholds
LOITER_MIN = 5            # person dwelling in one zone (minutes)
VEHICLE_IDLE_MIN = 5      # vehicle idling after hours (minutes)
DWELL_GAP_MIN = 3         # max gap between sightings to count as continuous
REVISIT_GAP_MIN = 45      # unseen this long + seen again at gate = new visit
REPEAT_VISIT_THRESHOLD = 3
ALERT_COOLDOWN_MIN = 15   # suppress duplicate alerts for the same thing
MIN_CONFIDENCE = 0.3      # ignore detections below this; 0.3-0.75 alert one level lower

BATTERY_WARN_PCT = 25
BATTERY_CRIT_PCT = 20
WIND_MAX_MPS = 12.0
MIN_SAFE_ALT_M = 20
MAX_ALT_M = 120

# Geo origin (generic, not a real customer site)
ORIGIN_LAT, ORIGIN_LON = 18.5600, 73.9000


def zone_label(zone: str | None) -> str:
    if not zone:
        return "unknown area"
    return ZONES.get(zone, {}).get("label", zone.replace("_", " "))


def xy_to_latlon(x: float, y: float) -> tuple[float, float]:
    lat = ORIGIN_LAT + y / 111_320
    lon = ORIGIN_LON + x / (111_320 * math.cos(math.radians(ORIGIN_LAT)))
    return round(lat, 6), round(lon, 6)


def is_night(minute_of_day: int) -> bool:
    return minute_of_day >= NIGHT_START_MIN or minute_of_day < NIGHT_END_MIN
