"""Simulated 24h of a docked drone patrolling one property.

Each frame = a text description of what the camera sees (stand-in for a
VLM caption) + telemetry (position, altitude, battery, wind, zone).

The day is a scripted storyline (so tests have ground truth) padded with
seeded "quiet" patrol frames so the agent has to find signal in noise.

Run `python -m sim.scenario` to write data/frames.json.
"""
from __future__ import annotations

import json
import random
from datetime import datetime, timedelta
from pathlib import Path

from agent.config import DAY, DRONE_ID, ZONES, xy_to_latlon

QUIET = {
    "main_gate": ["Main gate closed, no movement", "Main gate area clear, floodlight on",
                  "Empty road outside the main gate"],
    "parking_lot": ["Parking lot quiet, no movement", "Rows of empty parking bays"],
    "office_entrance": ["Office entrance closed, area clear", "Office entrance quiet"],
    "garage": ["Garage shutter closed, area clear", "Garage forecourt empty"],
    "loading_dock": ["Loading dock bays closed, no activity", "Loading dock clear"],
    "warehouse_roof": ["Warehouse roof clear, solar panels intact", "Roof area clear"],
    "fire_lane": ["Fire lane clear", "Fire lane unobstructed"],
    "perimeter_north": ["North perimeter fence intact, no movement", "North fence line clear"],
    "perimeter_east": ["East perimeter fence intact, no movement", "East fence line clear"],
    "fuel_storage": ["Fuel storage tanks secure, area clear", "Fuel storage area quiet"],
    "dock": ["Drone over the dock"],
}

# (name, start, end, cadence_min, battery_drain_per_min, patrol route, scripted events)
# scripted events: "HH:MM": (zone, description[, telemetry overrides])
MISSIONS = [
    ("Night patrol A", "00:00", "00:18", 1, 1.0,
     ["main_gate", "perimeter_north", "perimeter_east", "fuel_storage"], {
        "00:00": ("main_gate", "Main gate closed, area lit by floodlight, no movement"),
        "00:01": ("main_gate", "Person in dark hoodie standing near the main gate, looking at the keypad"),
        "00:02": ("main_gate", "Person in dark hoodie still standing at the main gate, pacing slowly"),
        "00:03": ("main_gate", "Person in dark hoodie lingering at the main gate, checking the lock"),
        "00:04": ("main_gate", "Person in dark hoodie waiting near the main gate, using a phone"),
        "00:05": ("main_gate", "Person in dark hoodie loitering at the main gate"),
        "00:06": ("main_gate", "Person in dark hoodie standing at the main gate, looking toward the warehouse"),
        "00:07": ("main_gate", "Person in dark hoodie walking away from the main gate toward the north fence"),
        "00:08": ("perimeter_north", "Person in dark hoodie walking along the north perimeter fence"),
        "00:09": ("perimeter_north", "Person in dark hoodie climbing the north perimeter fence"),
        "00:10": ("perimeter_north", "Person in dark hoodie climbing over the fence, carrying a backpack"),
        "00:11": ("perimeter_north", "Person in dark hoodie running away from the fence, outside the property"),
        "00:12": ("perimeter_north", "Damaged section of the north perimeter fence, no people visible"),
     }),
    ("Night patrol B", "02:00", "02:12", 1, 1.0,
     ["perimeter_east", "fuel_storage", "loading_dock", "garage"], {
        "02:04": ("perimeter_east", "Fox crossing near the east perimeter fence"),
        "02:05": ("perimeter_east", "Fox sniffing along the east perimeter fence"),
     }),
    ("Night patrol C", "04:00", "04:10", 1, 1.0,
     ["office_entrance", "parking_lot", "main_gate"], {
        "04:06": ("office_entrance", "Office entrance lights on, door closed, no people visible"),
     }),
    ("Morning patrol", "06:30", "06:50", 1, 1.0,
     ["main_gate", "parking_lot", "office_entrance"], {
        "06:32": ("main_gate", "Security guard in uniform opening the main gate"),
        "06:35": ("main_gate", "White Tata Ace van entering through the main gate, plate MH12KT4401"),
        "06:37": ("parking_lot", "White Tata Ace van parked in the parking lot"),
        "06:40": ("office_entrance", "Two staff in orange hi-vis vests walking to the office entrance"),
     }),
    ("Arrivals watch", "08:50", "09:30", 1, 1.0,
     ["main_gate", "parking_lot", "loading_dock"], {
        "08:52": ("main_gate", "Silver Toyota Corolla entering through the main gate, plate MH14CX2290"),
        "08:55": ("parking_lot", "Silver Toyota Corolla parked in the parking lot"),
        "09:00": ("main_gate", "Red Honda Civic entering through the main gate, plate MH12RD7781"),
        "09:03": ("parking_lot", "Red Honda Civic parked; driver walking to the office"),
        "09:15": ("main_gate", "Blue Ford F150 pickup truck entering through the main gate, plate MH12FB1501"),
        "09:17": ("loading_dock", "Blue Ford F150 pickup truck parked at the loading dock"),
        "09:25": ("loading_dock", "Two workers in orange hi-vis vests unloading crates from the blue Ford F150 pickup truck"),
     }),
    ("Delivery watch", "10:00", "10:40", 1, 1.0,
     ["main_gate", "loading_dock", "warehouse_roof"], {
        "10:02": ("main_gate", "White box truck with FastFreight logo entering through the main gate, plate KA01FF3321"),
        "10:05": ("loading_dock", "White box truck reversing into the loading dock"),
        "10:10": ("loading_dock", "White box truck parked at the loading dock; forklift unloading pallets"),
        "10:20": ("warehouse_roof", "Worker in orange hi-vis vest on the warehouse roof without a safety harness, inspecting solar panels", {"alt": 60}),
        "10:21": ("warehouse_roof", "Worker in orange hi-vis vest on the warehouse roof without a safety harness, near the roof edge", {"alt": 60}),
        "10:35": ("main_gate", "White box truck exiting through the main gate"),
     }),
    ("Midday patrol", "11:55", "12:35", 1, 1.0,
     ["garage", "parking_lot", "fire_lane", "main_gate"], {
        "12:00": ("garage", "Blue Ford F150 pickup truck at the garage; driver inspecting a tyre"),
        "12:10": ("fire_lane", "Silver Toyota Corolla parked in the fire lane"),
        "12:11": ("fire_lane", "Silver Toyota Corolla still parked in the fire lane, no driver"),
        "12:30": ("main_gate", "Blue Ford F150 pickup truck exiting through the main gate"),
     }),
    ("Afternoon extended patrol", "14:00", "16:16", 2, 0.6,
     ["main_gate", "garage", "fuel_storage", "loading_dock", "perimeter_east", "perimeter_north"], {
        "14:10": ("main_gate", "Blue Ford F150 pickup truck entering through the main gate, plate MH12FB1501"),
        "14:40": ("garage", "Blue Ford F150 pickup truck parked at the garage"),
        "15:00": ("main_gate", "Blue Ford F150 pickup truck exiting through the main gate"),
        "15:20": ("fuel_storage", "Thin grey smoke rising near the fuel storage tanks"),
        "15:21": ("fuel_storage", "Smoke near the fuel storage tanks increasing, no people visible"),
        "15:24": ("fuel_storage", "Worker in orange hi-vis vest using a fire extinguisher at the fuel storage tanks"),
        "15:28": ("fuel_storage", "Fuel storage area clear, no smoke visible"),
        "16:16": ("dock", "Drone returning to dock on low battery"),
     }),
    ("Evening patrol", "17:30", "18:45", 1, 0.3,
     ["main_gate", "parking_lot", "warehouse_roof", "perimeter_north"], {
        "17:40": ("main_gate", "Blue Ford F150 pickup truck entering through the main gate, plate MH12FB1501"),
        "17:55": ("main_gate", "Red Honda Civic exiting through the main gate"),
        "18:05": ("main_gate", "Silver Toyota Corolla exiting through the main gate"),
        "18:30": ("warehouse_roof", "Roof area clear, strong gusts moving loose sheeting", {"wind": 13.5}),
        "18:31": ("warehouse_roof", "Roof area clear, loose sheeting flapping in wind", {"wind": 14.2}),
        "18:32": ("perimeter_north", "North fence line clear", {"wind": 13.1, "alt": 17}),
        "18:40": ("main_gate", "Blue Ford F150 pickup truck exiting through the main gate"),
     }),
    ("Late night patrol", "22:00", "22:45", 1, 1.0,
     ["main_gate", "parking_lot", "office_entrance"], {
        "22:05": ("main_gate", "Main gate left open, no guard present"),
        "22:30": ("parking_lot", "Black sedan with no number plate idling in the parking lot, headlights off"),
        "22:31": ("parking_lot", "Black sedan with no number plate idling in the parking lot"),
        "22:32": ("parking_lot", "Black sedan with no number plate idling in the parking lot, engine running"),
        "22:33": ("parking_lot", "Black sedan with no number plate idling in the parking lot"),
        "22:34": ("parking_lot", "Black sedan with no number plate idling in the parking lot, one occupant inside"),
        "22:35": ("parking_lot", "Black sedan with no number plate idling in the parking lot"),
        "22:36": ("parking_lot", "Black sedan with no number plate idling in the parking lot"),
        "22:37": ("main_gate", "Black sedan with no number plate leaving through the main gate"),
     }),
    ("Midnight sweep", "23:40", "23:59", 1, 1.0,
     ["fuel_storage", "loading_dock", "main_gate"], {
        "23:45": ("fuel_storage", "Person in red jacket walking near the fuel storage tanks, carrying a jerry can"),
        "23:46": ("fuel_storage", "Person in red jacket standing at the fuel storage tanks, carrying a jerry can"),
        "23:47": ("fuel_storage", "Security guard in uniform approaching the fuel storage; person in red jacket standing near the tanks"),
        "23:49": ("main_gate", "Person in red jacket walking toward the main gate; security guard in uniform walking beside them"),
     }),
]


def _hm(s: str) -> datetime:
    return datetime.fromisoformat(f"{DAY}T{s}:00")


def build_frames(seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    frames: list[dict] = []
    fid = 0
    for name, start, end, cadence, drain, route, events in MISSIONS:
        t0, t1 = _hm(start), _hm(end)
        minutes = set(range(0, int((t1 - t0).total_seconds() // 60) + 1, cadence))
        minutes |= {int((_hm(k) - t0).total_seconds() // 60) for k in events}
        for m in sorted(minutes):
            t = t0 + timedelta(minutes=m)
            key = t.strftime("%H:%M")
            if key in events:
                ev = events[key]
                zone, desc = ev[0], ev[1]
                over = ev[2] if len(ev) > 2 else {}
            else:
                zone = route[(m // 3) % len(route)]
                desc = rng.choice(QUIET[zone])
                over = {}
            z = ZONES[zone]
            x = z["x"] + rng.uniform(-6, 6)
            y = z["y"] + rng.uniform(-6, 6)
            lat, lon = xy_to_latlon(x, y)
            fid += 1
            frames.append({
                "frame_id": fid,
                "timestamp": t.isoformat(),
                "description": desc,
                "telemetry": {
                    "drone_id": DRONE_ID,
                    "mission": name,
                    "zone": zone,
                    "x_m": round(x, 1), "y_m": round(y, 1),
                    "lat": lat, "lon": lon,
                    "alt_m": over.get("alt", 45 if zone != "dock" else 8),
                    "battery_pct": round(max(0.0, 100 - drain * m), 1),
                    "wind_mps": over.get("wind", round(rng.uniform(2.0, 5.5), 1)),
                    "heading_deg": rng.randrange(0, 360, 5),
                },
            })
    return frames


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "data" / "frames.json"
    out.parent.mkdir(exist_ok=True)
    frames = build_frames()
    out.write_text(json.dumps(frames, indent=1))
    print(f"wrote {len(frames)} frames -> {out}")
