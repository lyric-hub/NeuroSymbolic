import "dotenv/config";
import express from "express";
import cors from "cors";
import multer from "multer";
import yaml from "js-yaml";
import AdmZip from "adm-zip";
import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { fileURLToPath } from "node:url";

import { THRESHOLD_PROVENANCE, matchThresholdFromQuery } from "./lib/thresholds.js";
import {
  findHomography,
  computeReprojectionErrors,
  latLonToLocalMetres,
  parseKmlPlacemarks,
} from "./lib/homography.js";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const HOST = "0.0.0.0";

const FRONTEND_DIR = path.join(__dirname, "frontend");
const MODELS_DIR = path.join(__dirname, "models");
const DATA_DIR = path.join(__dirname, "data");
const VIDEOS_DIR = path.join(DATA_DIR, "raw_videos");
const CALIBRATION_FILE = path.join(__dirname, "calibration.yaml");
const ZONE_CONFIG_PATH = path.join(__dirname, "zone_config.json");
const LANE_CONFIG_PATH = path.join(__dirname, "lane_config.json");
const SUPPORTED_VIDEO_EXTS = new Set([".mp4", ".avi", ".mov"]);

const app = express();
app.use(cors());
app.use(express.json({ limit: "2mb" }));

// ---------------------------------------------------------------------------
// In-memory state (matching original single-process FastAPI registries)
// ---------------------------------------------------------------------------
const jobRegistry = new Map();
const alertSubscribers = new Set();
const ALERT_HISTORY_SIZE = 200;
const alertHistory = [];

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
function safeFilename(rawName) {
  return path.basename(String(rawName || "")).replace(/[^a-zA-Z0-9._-]/g, "_");
}

function listFilesRecursive(dir, predicate, baseDir = dir) {
  if (!fs.existsSync(dir)) return [];
  const results = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      results.push(...listFilesRecursive(full, predicate, baseDir));
    } else if (entry.isFile() && predicate(full, entry.name)) {
      results.push(path.relative(baseDir, full).replace(/\\/g, "/"));
    }
  }
  return results.sort();
}

function listModelFiles() {
  fs.mkdirSync(MODELS_DIR, { recursive: true });
  return fs
    .readdirSync(MODELS_DIR)
    .filter((f) => f.endsWith(".pt"))
    .map((name) => {
      const stat = fs.statSync(path.join(MODELS_DIR, name));
      return { name, mtimeMs: stat.mtimeMs };
    })
    .sort((a, b) => b.mtimeMs - a.mtimeMs)
    .map((item) => item.name);
}

function readYamlSafe(filePath) {
  if (!fs.existsSync(filePath)) return null;
  try {
    return yaml.load(fs.readFileSync(filePath, "utf8"));
  } catch {
    return null;
  }
}

function readJsonSafe(filePath) {
  if (!fs.existsSync(filePath)) return null;
  try {
    return JSON.parse(fs.readFileSync(filePath, "utf8"));
  } catch {
    return null;
  }
}

// Configure multer disk storage with sanitized filenames
const modelStorage = multer.diskStorage({
  destination: (_req, _file, cb) => {
    fs.mkdirSync(MODELS_DIR, { recursive: true });
    cb(null, MODELS_DIR);
  },
  filename: (_req, file, cb) => {
    cb(null, safeFilename(file.originalname));
  },
});

const videoStorage = multer.diskStorage({
  destination: (_req, _file, cb) => {
    fs.mkdirSync(VIDEOS_DIR, { recursive: true });
    cb(null, VIDEOS_DIR);
  },
  filename: (_req, file, cb) => {
    cb(null, safeFilename(file.originalname));
  },
});

const uploadModel = multer({ storage: modelStorage });
const uploadVideo = multer({ storage: videoStorage });
const uploadMemory = multer({ storage: multer.memoryStorage(), limits: { fileSize: 10 * 1024 * 1024 } });

// ---------------------------------------------------------------------------
// Core Health & Stats Endpoints
// ---------------------------------------------------------------------------
app.get(["/health", "/health/"], (_req, res) => {
  res.json({ status: "healthy", system: "Neuro-Symbolic Agentic Brain" });
});

app.get(["/stats", "/stats/"], (_req, res) => {
  res.json({
    duckdb_rows: 0,
    milvus_events: 0,
    milvus_profiles: 0,
    kuzu_nodes: 0,
    kuzu_edges: 0,
    error: null,
  });
});

// ---------------------------------------------------------------------------
// Model Management Endpoints
// ---------------------------------------------------------------------------
app.get(["/models", "/models/"], (_req, res) => {
  const models = listModelFiles();
  res.json({
    models,
    active: models.length > 0 ? models[0] : "yolov8n.pt (default)",
  });
});

app.post(["/upload_model", "/upload_model/"], uploadModel.single("file"), (req, res) => {
  if (!req.file) {
    return res.status(400).json({ detail: "No file uploaded." });
  }
  const orig = req.file.originalname || "";
  if (!orig.endsWith(".pt")) {
    try {
      fs.unlinkSync(req.file.path);
    } catch {
      /* ignore cleanup error */
    }
    return res.status(400).json({ detail: "Only .pt files are accepted." });
  }
  res.status(201).json({ filename: req.file.filename, active: req.file.filename });
});

// ---------------------------------------------------------------------------
// Video Upload & Listing Endpoints
// ---------------------------------------------------------------------------
app.get("/videos", (_req, res) => {
  const videos = listFilesRecursive(DATA_DIR, (full) => full.toLowerCase().endsWith(".mp4"), __dirname);
  res.json({ videos });
});

app.post(["/upload_video", "/upload_video/"], uploadVideo.single("file"), (req, res) => {
  if (!req.file) {
    return res.status(400).json({ detail: "No file uploaded." });
  }
  const ext = path.extname(req.file.originalname || "").toLowerCase();
  if (!SUPPORTED_VIDEO_EXTS.has(ext)) {
    try {
      fs.unlinkSync(req.file.path);
    } catch {
      /* ignore cleanup error */
    }
    return res.status(400).json({ detail: "Unsupported file type." });
  }
  res.status(201).json({
    filename: req.file.filename,
    path: path.relative(__dirname, req.file.path).replace(/\\/g, "/"),
  });
});

// ---------------------------------------------------------------------------
// Physics Pipeline Endpoints (Python/CV/ML runtime required)
// ---------------------------------------------------------------------------
app.post(["/run_physics", "/run_physics/"], (req, res) => {
  const videoPath = req.body?.video_path;
  if (!videoPath || typeof videoPath !== "string") {
    return res.status(400).json({ detail: "video_path is required." });
  }
  const resolved = path.resolve(VIDEOS_DIR, path.basename(videoPath));
  if (!fs.existsSync(resolved)) {
    return res.status(404).json({ detail: `Video not found: ${videoPath}` });
  }
  return res.status(501).json({
    error: "Not yet migrated",
    detail:
      "Video physics & VLM processing requires the Python runtime (OpenCV, YOLO, ByteTrack, DuckDB, Milvus Lite, Kùzu, and Ollama).",
  });
});

app.get("/job/:job_id", (req, res) => {
  const job = jobRegistry.get(req.params.job_id);
  if (!job) {
    return res.status(404).json({ detail: "Job not found." });
  }
  res.json({ job_id: req.params.job_id, ...job });
});

app.get("/stream", (_req, res) => {
  res.status(501).json({
    error: "Not yet migrated",
    detail: "MJPEG live detection streaming requires Python, OpenCV, and YOLO.",
  });
});

// ---------------------------------------------------------------------------
// Alerts SSE Stream & History
// ---------------------------------------------------------------------------
app.get("/alerts/stream", (req, res) => {
  res.writeHead(200, {
    "Content-Type": "text/event-stream",
    "Cache-Control": "no-cache",
    Connection: "keep-alive",
    "X-Accel-Buffering": "no",
  });
  res.flushHeaders?.();

  const subscriber = {
    send(payload) {
      res.write(`data: ${JSON.stringify(payload)}\n\n`);
    },
  };
  alertSubscribers.add(subscriber);

  const heartbeat = setInterval(() => {
    res.write(": heartbeat\n\n");
  }, 15000);

  req.on("close", () => {
    clearInterval(heartbeat);
    alertSubscribers.delete(subscriber);
  });
});

app.get("/alerts/history", (req, res) => {
  const parsed = Number.parseInt(String(req.query.limit ?? "50"), 10);
  const limit = Number.isFinite(parsed) ? Math.min(Math.max(parsed, 1), 500) : 50;
  res.json({ alerts: alertHistory.slice(-limit) });
});

// ---------------------------------------------------------------------------
// Calibration Router (/calibrate/*)
// ---------------------------------------------------------------------------
app.get("/calibrate/videos", (_req, res) => {
  fs.mkdirSync(VIDEOS_DIR, { recursive: true });
  const videos = listFilesRecursive(
    VIDEOS_DIR,
    (full) => SUPPORTED_VIDEO_EXTS.has(path.extname(full).toLowerCase()),
    VIDEOS_DIR
  );
  res.json({ videos });
});

app.get("/calibrate/frame", (_req, res) => {
  res.status(501).json({
    error: "Not yet migrated",
    detail: "Video frame extraction requires Python and OpenCV (cv2).",
  });
});

app.get("/calibrate/status", (_req, res) => {
  const exists = fs.existsSync(CALIBRATION_FILE);
  let detail = {};
  if (exists) {
    const data = readYamlSafe(CALIBRATION_FILE);
    if (data && typeof data === "object") {
      detail = {
        video_path: data.video_path ?? null,
        frame_idx: data.frame_idx ?? null,
        rmse_meters: data.rmse_meters ?? null,
        num_points: Array.isArray(data.image_points) ? data.image_points.length : 0,
      };
    }
  }
  res.json({ calibrated: exists, detail });
});

app.get("/calibrate/points", (_req, res) => {
  if (!fs.existsSync(CALIBRATION_FILE)) {
    return res.status(404).json({ detail: "calibration.yaml not found." });
  }
  const data = readYamlSafe(CALIBRATION_FILE);
  if (!data || typeof data !== "object") {
    return res.status(500).json({ detail: "Failed to parse calibration.yaml." });
  }

  const nameLookup = new Map();
  for (const entry of data.named_points || []) {
    const key = `${Number(entry.world_x).toFixed(3)},${Number(entry.world_y).toFixed(3)}`;
    nameLookup.set(key, entry.name);
  }

  const points = [];
  const imgPts = data.image_points || [];
  const wldPts = data.world_points || [];
  for (let i = 0; i < Math.min(imgPts.length, wldPts.length); i++) {
    const img = imgPts[i];
    const wld = wldPts[i];
    const key = `${Number(wld[0]).toFixed(3)},${Number(wld[1]).toFixed(3)}`;
    points.push({
      name: nameLookup.get(key) || `(${Number(wld[0]).toFixed(1)},${Number(wld[1]).toFixed(1)})`,
      pixel_x: Number(img[0]),
      pixel_y: Number(img[1]),
      world_x: Number(wld[0]),
      world_y: Number(wld[1]),
      is_validation: false,
    });
  }

  const valImgPts = data.validation_image_points || [];
  const valWldPts = data.validation_world_points || [];
  for (let i = 0; i < Math.min(valImgPts.length, valWldPts.length); i++) {
    const img = valImgPts[i];
    const wld = valWldPts[i];
    const key = `${Number(wld[0]).toFixed(3)},${Number(wld[1]).toFixed(3)}`;
    points.push({
      name: nameLookup.get(key) || `(${Number(wld[0]).toFixed(1)},${Number(wld[1]).toFixed(1)})`,
      pixel_x: Number(img[0]),
      pixel_y: Number(img[1]),
      world_x: Number(wld[0]),
      world_y: Number(wld[1]),
      is_validation: true,
    });
  }

  res.json({ points });
});

app.post("/calibrate/compute", (req, res) => {
  const { video_path = "", frame_idx = 0, point_pairs = [], n_calib_points = 4 } = req.body || {};
  const nCalib = Math.max(4, Number(n_calib_points) || 4);

  if (!Array.isArray(point_pairs) || point_pairs.length < nCalib) {
    return res.status(422).json({
      detail: `Need at least ${nCalib} point pairs to compute a homography (received ${
        Array.isArray(point_pairs) ? point_pairs.length : 0
      }).`,
    });
  }

  const calibPairs = point_pairs.slice(0, nCalib);
  const valPairs = point_pairs.slice(nCalib);

  const calibImg = calibPairs.map((p) => [Number(p.pixel_x), Number(p.pixel_y)]);
  const calibWld = calibPairs.map((p) => [Number(p.world_x), Number(p.world_y)]);

  const H = findHomography(calibImg, calibWld);
  if (!H) {
    return res.status(422).json({
      detail: "Homography computation failed. Check that the calibration points are not collinear.",
    });
  }

  const calibErrors = computeReprojectionErrors(calibImg, calibWld, H, 0, false);
  const calibRmse = Math.sqrt(
    calibErrors.reduce((sum, e) => sum + e.error_px * e.error_px, 0) / calibErrors.length
  );

  let valErrors = [];
  let validationRmse = 0;
  if (valPairs.length > 0) {
    const valImg = valPairs.map((p) => [Number(p.pixel_x), Number(p.pixel_y)]);
    const valWld = valPairs.map((p) => [Number(p.world_x), Number(p.world_y)]);
    valErrors = computeReprojectionErrors(valImg, valWld, H, nCalib, true);
    validationRmse = Math.sqrt(
      valErrors.reduce((sum, e) => sum + e.error_px * e.error_px, 0) / valErrors.length
    );
  }

  const namedPoints = point_pairs.map((p, i) => ({
    name: String(p.name || "").trim() || `Point ${i + 1}`,
    world_x: Number(p.world_x),
    world_y: Number(p.world_y),
  }));

  const ref =
    namedPoints.find((p) => p.world_x === 0 && p.world_y === 0) || namedPoints[0];

  const calibrationData = {
    homography: H,
    image_points: calibImg,
    world_points: calibWld,
    video_path: String(video_path),
    frame_idx: Number(frame_idx) || 0,
    rmse_meters: Number(calibRmse.toFixed(4)),
    named_points: namedPoints,
    reference_point: {
      name: ref.name,
      world_x: ref.world_x,
      world_y: ref.world_y,
    },
  };

  if (valPairs.length > 0) {
    calibrationData.validation_image_points = valPairs.map((p) => [Number(p.pixel_x), Number(p.pixel_y)]);
    calibrationData.validation_world_points = valPairs.map((p) => [Number(p.world_x), Number(p.world_y)]);
    calibrationData.validation_rmse_meters = Number(validationRmse.toFixed(4));
  }

  fs.writeFileSync(CALIBRATION_FILE, yaml.dump(calibrationData), "utf8");

  res.json({
    calib_rmse: Number(calibRmse.toFixed(4)),
    validation_rmse: Number(validationRmse.toFixed(4)),
    n_calib: nCalib,
    n_validation: valPairs.length,
    point_errors: [...calibErrors, ...valErrors],
    saved_to: CALIBRATION_FILE,
  });
});

app.post("/calibrate/import-kml", uploadMemory.single("file"), (req, res) => {
  if (!req.file) {
    return res.status(400).json({ detail: "No KML/KMZ file uploaded." });
  }
  let xmlText = "";
  const lowerName = (req.file.originalname || "").toLowerCase();

  if (lowerName.endsWith(".kmz")) {
    try {
      const zip = new AdmZip(req.file.buffer);
      const entry = zip.getEntries().find((e) => e.entryName.toLowerCase().endsWith(".kml"));
      if (!entry) {
        return res.status(422).json({ detail: "No .kml file found inside KMZ." });
      }
      xmlText = entry.getData().toString("utf8");
    } catch {
      return res.status(422).json({ detail: "Uploaded file is not a valid KMZ archive." });
    }
  } else {
    xmlText = req.file.buffer.toString("utf8");
  }

  const placemarks = parseKmlPlacemarks(xmlText);
  if (placemarks.length === 0) {
    return res.status(422).json({
      detail: "No Point Placemarks found in the KML. Make sure you placed markers (not paths or polygons).",
    });
  }

  const originIdx = Math.max(
    0,
    placemarks.findIndex((p) => p.name.toLowerCase() === "origin")
  );
  const origin = placemarks[originIdx];
  const points = placemarks.map((p) => {
    const { east, north } = latLonToLocalMetres(p.lat, p.lon, origin.lat, origin.lon);
    return {
      name: p.name,
      lat: p.lat,
      lon: p.lon,
      world_x: east,
      world_y: north,
    };
  });

  res.json({
    origin_name: origin.name,
    origin_lat: origin.lat,
    origin_lon: origin.lon,
    points,
  });
});

// ---------------------------------------------------------------------------
// Zone Router (/zone/*)
// ---------------------------------------------------------------------------
app.get("/zone/status", (_req, res) => {
  if (!fs.existsSync(ZONE_CONFIG_PATH)) {
    return res.json({ exists: false, zone_id: "", gate_count: 0, polygon_point_count: 0 });
  }
  const data = readJsonSafe(ZONE_CONFIG_PATH);
  if (!data) {
    return res.json({ exists: true, zone_id: "", gate_count: 0, polygon_point_count: 0 });
  }
  res.json({
    exists: true,
    zone_id: data.zone_id || "",
    gate_count: Array.isArray(data.gates) ? data.gates.length : 0,
    polygon_point_count: Array.isArray(data.polygon) ? data.polygon.length : 0,
  });
});

app.get("/zone/config", (_req, res) => {
  if (!fs.existsSync(ZONE_CONFIG_PATH)) {
    return res.status(404).json({ detail: "zone_config.json not found." });
  }
  const data = readJsonSafe(ZONE_CONFIG_PATH);
  if (!data) {
    return res.status(500).json({ detail: "Failed to parse zone_config.json." });
  }
  res.json(data);
});

app.post("/zone/save", (req, res) => {
  const { zone_id, polygon, gates, speed_limit_kmh = 50.0 } = req.body || {};

  if (!Array.isArray(polygon) || polygon.length < 3) {
    return res.status(400).json({ detail: "A zone polygon needs at least 3 points." });
  }
  if (!Array.isArray(gates) || gates.length < 1) {
    return res.status(400).json({ detail: "At least one gate is required." });
  }
  if (typeof zone_id !== "string" || !zone_id.trim()) {
    return res.status(400).json({ detail: "zone_id must not be empty." });
  }

  const data = {
    zone_id: zone_id.trim(),
    speed_limit_kmh: Number(speed_limit_kmh) || 50.0,
    polygon: polygon.map((pt) => [Number(pt[0]), Number(pt[1])]),
    gates: gates.map((g) => ({
      name: String(g.name || ""),
      type: String(g.type || "bidirectional"),
      p1: [Number(g.p1[0]), Number(g.p1[1])],
      p2: [Number(g.p2[0]), Number(g.p2[1])],
    })),
  };

  fs.writeFileSync(ZONE_CONFIG_PATH, JSON.stringify(data, null, 2), "utf8");
  res.json({
    saved_to: "zone_config.json",
    zone_id: data.zone_id,
    gate_count: data.gates.length,
  });
});

// ---------------------------------------------------------------------------
// Chat / Agent Endpoint (deterministic threshold & config tools + optional OpenAI-compatible LLM)
// ---------------------------------------------------------------------------
app.post(["/chat", "/chat/"], async (req, res) => {
  const query = String(req.body?.query || "").trim();
  if (!query) {
    return res.status(400).json({ detail: "Query must not be empty." });
  }

  const sessionId = crypto.randomUUID();
  const thresholdMatches = matchThresholdFromQuery(query);
  if (thresholdMatches) {
    const lines = thresholdMatches.map(
      (t) =>
        `### ${t.rule} (${t.value} ${t.unit})\n- **Source**: ${t.source}\n- **Rationale**: ${t.description}`
    );
    return res.json({
      query,
      summary: lines.join("\n\n"),
      reasoning_steps: thresholdMatches.map((t, i) => ({
        step: i + 1,
        tool: "explain_threshold",
        output_excerpt: `${t.rule}: ${t.value} ${t.unit} (${t.source})`,
      })),
      route: "symbolic_thresholds",
      session_id: sessionId,
      contradictions: [],
    });
  }

  // Config-inspection queries (calibration, zone, lanes)
  if (/\b(calibration|homography|rmse|zone|gate|speed\s+limit|lane)\b/i.test(query) && /config|status|current|what\s+is|show|list/i.test(query)) {
    const calib = readYamlSafe(CALIBRATION_FILE);
    const zone = readJsonSafe(ZONE_CONFIG_PATH);
    const lanes = readJsonSafe(LANE_CONFIG_PATH);
    const parts = [];
    const steps = [];

    if (calib) {
      parts.push(
        `### Calibration (\`calibration.yaml\`)\n- **Video**: \`${calib.video_path || "unknown"}\`\n- **Calibration points**: ${(calib.image_points || []).length}\n- **Train RMSE**: ${calib.rmse_meters ?? "—"} m\n- **Validation RMSE**: ${calib.validation_rmse_meters ?? "—"} m`
      );
      steps.push({ step: steps.length + 1, tool: "read_calibration_config", output_excerpt: `RMSE=${calib.validation_rmse_meters ?? calib.rmse_meters ?? "—"} m` });
    }
    if (zone) {
      const gateList = (zone.gates || []).map((g) => `${g.name} (${g.type})`).join(", ");
      parts.push(
        `### Zone (\`zone_config.json\`)\n- **Zone ID**: ${zone.zone_id}\n- **Speed limit**: ${zone.speed_limit_kmh} km/h\n- **Polygon vertices**: ${(zone.polygon || []).length}\n- **Gates**: ${gateList || "none"}`
      );
      steps.push({ step: steps.length + 1, tool: "read_zone_config", output_excerpt: `${zone.zone_id}, ${zone.speed_limit_kmh} km/h` });
    }
    if (lanes) {
      parts.push(
        `### Lanes (\`lane_config.json\`)\n- **Lane count**: ${lanes.n_lanes}\n- **World-Y boundaries**: ${(lanes.lane_boundaries_world_y || []).join(", ")} m`
      );
      steps.push({ step: steps.length + 1, tool: "read_lane_config", output_excerpt: `${lanes.n_lanes} lanes` });
    }

    if (parts.length > 0) {
      return res.json({
        query,
        summary: parts.join("\n\n"),
        reasoning_steps: steps,
        route: "config_inspection",
        session_id: sessionId,
        contradictions: [],
      });
    }
  }

  // Forward to configured OpenAI-compatible provider if AGENT_API_KEY is set
  const provider = process.env.AGENT_LLM_PROVIDER || "openai";
  const apiKey = process.env.AGENT_API_KEY || "";
  if (provider === "openai" && apiKey) {
    try {
      const baseUrl = (process.env.AGENT_API_BASE_URL || "https://api.groq.com/openai/v1").replace(/\/+$/, "");
      const model = process.env.AGENT_MODEL || "llama-3.3-70b-versatile";
      const zone = readJsonSafe(ZONE_CONFIG_PATH);
      const calib = readYamlSafe(CALIBRATION_FILE);

      const response = await fetch(`${baseUrl}/chat/completions`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${apiKey}`,
        },
        body: JSON.stringify({
          model,
          temperature: 0,
          messages: [
            {
              role: "system",
              content:
                "You are TrafficAgent. Answer honestly. No DuckDB, Milvus, or Kùzu video trajectory databases are loaded in this Node.js runtime, so do not fabricate vehicle IDs, speeds, or accident findings. You may reference the configured symbolic thresholds, zone config, and calibration config provided below.\n" +
                `Thresholds: ${JSON.stringify(Object.keys(THRESHOLD_PROVENANCE))}\n` +
                `Zone: ${zone ? JSON.stringify({ zone_id: zone.zone_id, speed_limit_kmh: zone.speed_limit_kmh, gates: (zone.gates || []).map((g) => g.name) }) : "none"}\n` +
                `Calibration: ${calib ? JSON.stringify({ video_path: calib.video_path, rmse_meters: calib.rmse_meters, validation_rmse_meters: calib.validation_rmse_meters }) : "none"}`,
            },
            { role: "user", content: query },
          ],
        }),
      });

      if (!response.ok) {
        const text = await response.text();
        return res.status(502).json({ detail: `LLM provider error (${response.status}): ${text.slice(0, 200)}` });
      }
      const data = await response.json();
      const answer = data?.choices?.[0]?.message?.content || "No summary generated.";
      return res.json({
        query,
        summary: answer,
        reasoning_steps: [
          { step: 1, tool: "llm_completion", output_excerpt: `${model} via ${baseUrl}` },
        ],
        route: "openai_compatible",
        session_id: sessionId,
        contradictions: [],
      });
    } catch (err) {
      return res.status(500).json({ detail: err instanceof Error ? err.message : String(err) });
    }
  }

  // Honest fallback when Python databases & LLM provider are not configured
  return res.json({
    query,
    summary:
      "The Python video-analytics runtime (**DuckDB**, **Milvus Lite**, **Kùzu**, **YOLO/OpenCV**, and **Ollama**) is not active in this Node.js environment, and no `AGENT_API_KEY` is configured.\n\n" +
      "You can still query:\n" +
      "- **Symbolic rule thresholds** (e.g. *\"Why is the hard braking threshold set to 3 m/s²?\"*, *\"Explain the tailgating threshold\"*, *\"What is the V85 design speed standard?\"*)\n" +
      "- **Current camera/zone configuration** (e.g. *\"Show current calibration status\"*, *\"What is the current zone config?\"*)\n\n" +
      "To enable LLM responses, set `AGENT_API_KEY` in your environment (see `.env.example`).",
    reasoning_steps: [
      {
        step: 1,
        tool: "runtime_capability_check",
        output_excerpt: "Node.js Express server active; Python DB/ML engines unavailable",
      },
    ],
    route: "node_fallback",
    session_id: sessionId,
    contradictions: [],
  });
});

// ---------------------------------------------------------------------------
// Frontend Static Files & HTML Routes (matching api.py order — AFTER API routes)
// ---------------------------------------------------------------------------
app.use("/static", express.static(FRONTEND_DIR));

app.get("/", (_req, res) => {
  res.sendFile(path.join(FRONTEND_DIR, "index.html"));
});

app.get("/calibrate-ui", (_req, res) => {
  res.sendFile(path.join(FRONTEND_DIR, "calibration.html"));
});

app.get("/zone-ui", (_req, res) => {
  res.sendFile(path.join(FRONTEND_DIR, "zone.html"));
});

app.listen(PORT, HOST, () => {
  console.log(`TrafficAgent server listening on http://${HOST}:${PORT}`);
});
