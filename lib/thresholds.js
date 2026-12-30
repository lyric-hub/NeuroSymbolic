// Ported directly from src/symbolic_engine/threshold_registry.py

export const THRESHOLD_PROVENANCE = {
  HARD_BRAKING: {
    value: 3.0,
    unit: "m/s²",
    source: "UK Highway Code / NCHRP Report 600",
    description:
      "Signed deceleration exceeding -3.0 m/s² is classified as firm/emergency braking. Normal comfortable braking is 1.5–2.5 m/s²; panic braking is 7–8 m/s². The -3.0 m/s² threshold catches aggressive braking events that create rear-end collision risk for following drivers at urban following distances (2 s headway at 50 km/h = 27.8 m stopping distance).",
  },
  AGGRESSIVE_ACCELERATION: {
    value: 3.0,
    unit: "m/s²",
    source: "SHRP2 NDS / PIEV research / ADAS calibration standards",
    description:
      "Signed forward acceleration above +3.0 m/s² exceeds comfortable passenger tolerance and correlates with aggressive driving in naturalistic driving studies (SHRP2 NDS dataset). Only forward acceleration is evaluated — braking events are handled by HARD_BRAKING. Maximum tyre friction on dry asphalt is ~9 m/s².",
  },
  TAILGATING: {
    value: 1.5,
    unit: "s (time headway)",
    source: "FHWA SSAM / Highway Capacity Manual / UN ECE R131",
    description:
      "A time headway below 1.5 s is classified as tailgating. At 50 km/h (13.9 m/s), 1.5 s headway = 20.8 m gap — the minimum safe following distance per the Highway Capacity Manual. Human perception-reaction time is 1.5 s under emergency conditions (FHWA SSAM TTC critical threshold). Sustained tailgating (> 3 s) is a primary cause of rear-end collisions.",
  },
  SPEEDING_DEFAULT: {
    value: 50.0,
    unit: "km/h",
    source: "WHO Global Speed Management Manual (Safe System approach)",
    description:
      "50 km/h is the WHO-recommended default urban speed limit. At 50 km/h a pedestrian impact has ~20% fatality risk; at 65 km/h it rises to ~85%. This default is overridden per-zone by speed_limit_kmh in zone_config.json (school zones, motorways, etc.).",
  },
  TTC_CRITICAL: {
    value: 1.5,
    unit: "s",
    source: "FHWA SSAM (Surrogate Safety Assessment Model)",
    description:
      "TTC < 1.5s is a CRITICAL conflict — the driver has insufficient time to perceive, react, and brake before impact. Human perception-reaction time is approximately 1.5s under emergency conditions. This is the SSAM threshold used by FHWA for imminent crash classification.",
  },
  TTC_SERIOUS: {
    value: 3.0,
    unit: "s",
    source: "FHWA SSAM / Highway Capacity Manual",
    description:
      "TTC < 3.0s is a SERIOUS conflict — secondary SSAM classification. At highway speeds (30 m/s), 3s corresponds to a 90m following distance, the minimum safe headway recommended by the Highway Capacity Manual. Below this threshold, evasive action is needed.",
  },
  WRONG_WAY_ANGLE: {
    value: 90.0,
    unit: "degrees",
    source: "Geometric road design convention (mathematical bearing system)",
    description:
      "A heading more than 90° from the expected flow direction means the vehicle is travelling in the opposing angular half-space — definitively against traffic flow. The 90° boundary is the perpendicular bisector between correct and wrong-way travel in the CCW bearing convention (0°=East, 90°=North).",
  },
  WRONG_WAY_MIN_SPEED: {
    value: 1.0,
    unit: "m/s",
    source: "Engineering judgement / Savitzky-Golay noise suppression",
    description:
      "Stationary or near-stationary vehicles have unreliable heading estimates because vel_x and vel_y approach zero, making atan2 unstable. The 1 m/s minimum speed filter prevents false positives from parked vehicles or vehicles executing very slow manoeuvres.",
  },
  WRONG_WAY_MIN_DURATION: {
    value: 1.0,
    unit: "s",
    source: "Engineering judgement / false positive suppression",
    description:
      "A single-frame wrong-way heading can occur during a U-turn or lane change completing. Requiring 1s of sustained wrong-way heading (at 30 fps = 30 frames) filters transient manoeuvres and targets genuine contraflow driving.",
  },
  STATIONARY_IN_LANE_DURATION: {
    value: 10.0,
    unit: "s",
    source: "Highway Code / secondary collision research",
    description:
      "10 seconds is the threshold above which a stationary vehicle in an active lane becomes a secondary collision hazard. Research shows following drivers require 5–8s to react and manoeuvre around an obstruction at urban speeds; 10s provides a 2s safety margin. Catches broken-down vehicles, double-parking, and stalled engines.",
  },
  STATIONARY_SPEED: {
    value: 0.5,
    unit: "m/s",
    source: "Savitzky-Golay noise floor / measurement uncertainty",
    description:
      "The SG filter produces residual velocity noise of ~0.3 m/s for truly stationary vehicles due to detection jitter and homography projection error. The 0.5 m/s threshold sits above this noise floor while remaining well below typical walking speed (1.4 m/s).",
  },
  V85_DESIGN_SPEED: {
    value: 85.0,
    unit: "percentile",
    source: "AASHTO Green Book / Road Safety Audit guidelines",
    description:
      "The 85th percentile speed (V85) is the standard design speed metric. It represents the speed below which 85% of drivers travel under free-flow conditions. If V85 exceeds the posted speed limit, the limit may require enforcement action or re-assessment. Used in speed limit reviews and road safety audits worldwide.",
  },
};

export function explainThreshold(ruleName) {
  const key = String(ruleName || "")
    .trim()
    .toUpperCase()
    .replace(/[\s-]+/g, "_");

  if (key && Object.prototype.hasOwnProperty.call(THRESHOLD_PROVENANCE, key)) {
    return { rule: key, ...THRESHOLD_PROVENANCE[key] };
  }

  const allKeys = Object.keys(THRESHOLD_PROVENANCE);
  if (key) {
    const match = allKeys.find((k) => k.includes(key) || key.includes(k));
    if (match) {
      return {
        rule: match,
        ...THRESHOLD_PROVENANCE[match],
        _note: `Fuzzy match for '${ruleName}'. All available rules: ${allKeys.join(", ")}`,
      };
    }
  }

  return {
    error: `No threshold record found for '${ruleName}'.`,
    available_rules: allKeys,
  };
}

export function matchThresholdFromQuery(query) {
  const q = String(query || "").toLowerCase();
  const patterns = [
    { key: "HARD_BRAKING", re: /hard[\s-]*brak|decel|3\s*m\/s|4\s*m\/s/i },
    { key: "AGGRESSIVE_ACCELERATION", re: /aggressive[\s-]*accel|forward[\s-]*accel/i },
    { key: "TAILGATING", re: /tailgat|headway/i },
    { key: "TTC_CRITICAL", re: /ttc[\s-]*crit|critical\s+ttc/i },
    { key: "TTC_SERIOUS", re: /ttc[\s-]*ser|serious\s+ttc|\bttc\b/i },
    { key: "WRONG_WAY_ANGLE", re: /wrong[\s-]*way|contraflow|bearing/i },
    { key: "STATIONARY_IN_LANE_DURATION", re: /stationary|stopped|stalled/i },
    { key: "V85_DESIGN_SPEED", re: /v85|85th\s+percentile|design\s+speed/i },
    { key: "SPEEDING_DEFAULT", re: /speed\s+limit.*threshold|default\s+speed|50\s*km\/h/i },
  ];
  const isThresholdQuestion = /threshold|why\s+\d|standard|provenance|explain.*rule|set\s+to/i.test(q);
  if (!isThresholdQuestion) return null;

  const matched = patterns.filter((p) => p.re.test(q)).map((p) => p.key);
  if (matched.length === 0) return null;
  return matched.map((k) => ({ rule: k, ...THRESHOLD_PROVENANCE[k] }));
}
