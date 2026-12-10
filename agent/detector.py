"""Perception: frame description (text) -> structured detections.

In production this sits behind a VLM / object detector. The prototype parses
caption text, so the rest of the pipeline (tracking, rules, index) is the
same whichever perception model produces the captions.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

COLORS = ["black", "white", "silver", "grey", "gray", "red", "blue", "green", "yellow",
          "orange", "brown", "maroon", "dark"]
MAKES = {"ford": "Ford", "toyota": "Toyota", "honda": "Honda", "tata": "Tata",
         "mahindra": "Mahindra", "maruti": "Maruti", "hyundai": "Hyundai", "suzuki": "Suzuki"}
MODELS = {"f150": "F150", "f-150": "F150", "corolla": "Corolla", "civic": "Civic",
          "ace": "Ace", "innova": "Innova", "bolero": "Bolero", "creta": "Creta", "swift": "Swift"}
MODEL_TYPE = {"F150": "pickup truck", "Corolla": "sedan", "Civic": "sedan", "Ace": "van",
              "Innova": "suv", "Bolero": "suv", "Creta": "suv", "Swift": "car"}
VEHICLE_TYPES = ["box truck", "pickup truck", "pickup", "truck", "lorry", "van", "suv", "sedan",
                 "hatchback", "car", "motorcycle", "motorbike", "scooter", "bus", "forklift", "vehicle"]
VEHICLE_NORMAL = {"pickup": "pickup truck", "lorry": "truck", "motorbike": "motorcycle"}
PERSON_WORDS = r"\b(person|people|persons|man|men|woman|women|individual|figure|worker|workers|" \
               r"guard|guards|staff|intruder|pedestrian|driver|technician|employee|someone)\b"
ANIMALS = ["dog", "cat", "fox", "deer", "cow", "monkey", "jackal", "bird", "birds"]
COUNT_WORDS = {"two": 2, "three": 3, "four": 4, "five": 5, "several": 3, "group of": 4, "2": 2, "3": 3}

# Activity vocabulary, highest priority first.
ACTIVITIES = [
    ("climbing", r"\b(climb\w*|scal\w+|jump\w* over|over the fence|cutting the fence)\b"),
    ("tampering", r"\b(trying (?:to open )?(?:the )?(?:[a-z]+ ){0,3}(?:door|lock|handle|window)|forc\w+ (?:the |open )|break\w* (?:in|into|the)|pry\w*|"
                  r"pried|tamper\w*|pick\w* the lock|smash\w*)\b"),
    ("running",r"(?<!engine )\b(run\w*|sprint\w*|fleeing|flee\w*)\b"),
    ("entering", r"\b(enter\w*|arriv\w*|drives? in|pulls? in|coming in)\b"),
    ("exiting", r"\b(exit\w*|leav\w*|left through|departs?|departing|drives? out)\b"),
    ("unloading", r"\b(unload\w*|loading)\b"),
    ("idling", r"\b(idl\w+|engine running)\b"),
    ("loitering", r"\b(loiter\w*|linger\w*|pacing|waiting|standing|still at|hanging around)\b"),
    ("parked", r"\b(parked|parking)\b"),
    ("maneuvering", r"\b(revers\w*|turning)\b"),
    ("walking", r"\b(walk\w*|approach\w*|crossing)\b"),
    ("working", r"\b(inspect\w*|repair\w*|using|operat\w*|checking)\b"),
]
UNCERTAIN = r"\b(possibly|maybe|unclear|blurry|appears to|might be|partially visible)\b"
NEGATED = r"\bno (?:people|persons?|one|movement|activity|vehicles?|smoke|fire|guard|driver|occupants?)(?: present| visible)?\b"


@dataclass
class Detection:
    obj_class: str                 # person | vehicle | animal | hazard | scene
    subtype: str                   # e.g. "pickup truck", "person", "fox", "smoke", "gate_open"
    activity: str = "present"
    color: str | None = None
    make: str | None = None
    model: str | None = None
    plate: str | None = None       # "NONE" = explicitly no plate
    role: str | None = None        # guard | staff | None(unknown)
    clothing: str | None = None
    count: int = 1
    attributes: list[str] = field(default_factory=list)
    confidence: float = 0.9
    zone: str | None = None
    text: str = ""

    @property
    def label(self) -> str:
        if self.obj_class == "vehicle":
            parts = [self.color.title() if self.color else None, self.make, self.model]
            if not self.model:
                parts.append(self.subtype)
            lab = " ".join(p for p in parts if p)
            lab = lab[:1].upper() + lab[1:]
            return lab +(" (no plate)" if self.plate == "NONE" else "")
        if self.obj_class == "person":
            if self.role == "guard":
                base = "Security guard"
            elif "driver" in self.attributes:
                base = "Driver"
            elif self.role == "staff":
                base = "Worker"
            else:
                base = "Person"
            if self.count > 1:
                base = f"{self.count} {'staff' if self.role == 'staff' else 'people'}"
            return f"{base} in {self.clothing}" if self.clothing else base
        if self.obj_class == "scene":
            return {"gate_open": "Main gate left open", "fence_damage": "Damaged fence"}.get(
                self.subtype, self.subtype)
        return self.subtype.capitalize()

    def to_dict(self) -> dict:
        d = asdict(self)
        d["label"] = self.label
        return d


def _first(pattern: str, text: str):
    m = re.search(pattern, text)
    return m


def _activity(clause: str) -> str:
    for name, pat in ACTIVITIES:
        if re.search(pat, clause):
            return name
    return "present"


def _vehicle(clause: str) -> Detection | None:
    make = model = vtype = None
    pos = None
    for k, v in MAKES.items():
        m = re.search(rf"\b{k}\b", clause)
        if m:
            make, pos = v, m.start()
            break
    for k, v in MODELS.items():
        m = re.search(rf"\b{re.escape(k)}\b", clause)
        if m and not (k == "ace" and make is None):  # "ace" alone is too ambiguous
            model = v
            pos = m.start() if pos is None else min(pos, m.start())
            break
    for t in VEHICLE_TYPES:
        m = re.search(rf"\b{t}s?\b", clause)
        if m:
            vtype = VEHICLE_NORMAL.get(t, t)
            pos = m.start() if pos is None else min(pos, m.start())
            break
    if not (make or model or vtype):
        return None
    if vtype in (None, "vehicle") and model:
        vtype = MODEL_TYPE.get(model, "vehicle")
    # colour = last colour word within ~25 chars before the vehicle mention
    window = clause[max(0, pos - 25):pos + 1]
    colors = [c for c in COLORS if re.search(rf"\b{c}\b", window)]
    color = None
    if colors:
        color = max(colors, key=lambda c: window.rfind(c))
        color = "grey" if color == "gray" else color
    plate = None
    pm = re.search(r"\bplate\s*(?:no\.?|number)?\s*([a-z]{2}[\s-]?\d{1,2}[\s-]?[a-z]{1,3}[\s-]?\d{3,4})\b", clause)
    if pm:
        plate = re.sub(r"[\s-]", "", pm.group(1)).upper()
    elif re.search(r"\b(no|without|missing|covered) (?:a |the )?(?:number |licen[cs]e )?plates?\b", clause):
        plate = "NONE"
    attrs = []
    if "fire lane" in clause:
        attrs.append("in_fire_lane")
    if re.search(r"headlights off", clause):
        attrs.append("headlights_off")
    return Detection("vehicle", vtype or "vehicle", color=color, make=make, model=model, plate=plate,
                     attributes=attrs)


def _person(clause: str) -> Detection | None:
    m = re.search(PERSON_WORDS, clause)
    if not m:
        return None
    word = m.group(1)
    role = None
    if re.search(r"\b(guard|guards|security officer)\b", clause):
        role = "guard"
    elif re.search(r"\b(hi-vis|high-vis|worker|workers|staff|employee|technician|driver)\b", clause):
        role = "staff"
    count = 1
    for w, n in COUNT_WORDS.items():
        if re.search(rf"\b{w}\b", clause[:m.end() + 1]):
            count = n
            break
    if word in ("people", "persons", "men", "women", "workers", "guards") and count == 1:
        count = 2
    clothing = None
    cm = re.search(r"\b(?:in|wearing) (?:an? |the )?((?:[a-z-]+ ){0,3}?(?:hoodie|jacket|vests?|shirt|"
                   r"uniform|coat|raincoat|helmet|cap|t-shirt|overalls|mask))\b", clause)
    if cm:
        clothing = re.sub(r"vests$", "vest", cm.group(1))
        if clothing == "uniform":
            clothing = None if role == "guard" else "uniform"
    attrs = ["driver"] if word == "driver" else []
    if re.search(r"\b(without (?:a |any )?(?:safety )?harness|no (?:safety )?harness|unharnessed)\b", clause):
        attrs.append("no_harness")
    if re.search(r"\b(roof edge|near the edge)\b", clause):
        attrs.append("near_edge")
    cam = re.search(r"\bcarrying (?:an? |the )?([a-z -]+?)(?=$|,| toward| to | near| at| along)", clause)
    if cam:
        attrs.append(f"carrying {cam.group(1).strip()}")
    if re.search(r"\b(mask|balaclava|face covered|hood up)\b", clause):
        attrs.append("face_covered")
    if re.search(r"\boutside the property\b", clause):
        attrs.append("outside_property")
    return Detection("person", "person", role=role, clothing=clothing, count=count, attributes=attrs)


def _parse_clause(raw: str, zone: str | None) -> list[Detection]:
    clause = raw.lower().strip()
    dets: list[Detection] = []
    activity = _activity(clause)
    conf = 0.6 if re.search(UNCERTAIN, clause) else 0.9
    scan = re.sub(NEGATED, " ", clause)

    # hazards ("fire lane"/"fire extinguisher" are not fires)
    hm = re.search(r"\b(smoke|flames?|fire(?! (?:lane|extinguisher|exit|door|alarm))|sparks|fuel leak|spill)\b", scan)
    if hm:
        sub = {"flame": "fire", "flames": "fire"}.get(hm.group(1), hm.group(1))
        dets.append(Detection("hazard", sub, activity="present"))
    if re.search(r"\bgate (?:is |was )?(?:left |wide )?(?:open|ajar)\b", scan):
        dets.append(Detection("scene", "gate_open"))
    if re.search(r"\bfence\b", scan) and re.search(r"\b(damaged|cut|broken|hole|bent)\b", scan):
        dets.append(Detection("scene", "fence_damage"))

    v = _vehicle(scan)
    if v:
        v.activity = activity
        dets.append(v)
    p = _person(scan)
    if p:
        p.activity = activity
        dets.append(p)
    for a in ANIMALS:
        if re.search(rf"\b{a}\b", scan):
            dets.append(Detection("animal", "bird" if a == "birds" else a, activity=activity))
            break
    for d in dets:
        d.zone = zone
        d.text = raw.strip()
        d.confidence = conf
    return dets


def detect(description: str, zone: str | None = None) -> list[Detection]:
    """Split a caption into clauses and extract every object mentioned."""
    clauses = [c for c in re.split(r"[;.]\s*|\s+while\s+", description) if c.strip()]
    out: list[Detection] = []
    seen = set()
    for c in clauses:
        for d in _parse_clause(c, zone):
            key = (d.obj_class, d.label)
            if key not in seen:
                seen.add(key)
                out.append(d)
    return out
