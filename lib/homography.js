// Pure-JS planar homography (DLT + least-squares normal equations)
// and KML coordinate conversion ported from src/physics_engine/calibration_router.py

function solveLinearSystem(A, b) {
  const n = A.length;
  const M = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      const val = Math.abs(M[r][col]);
      if (val > maxVal) {
        maxVal = val;
        pivotRow = r;
      }
    }
    if (maxVal < 1e-12) return null;
    if (pivotRow !== col) {
      const tmp = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmp;
    }

    const pivot = M[col][col];
    for (let j = col; j <= n; j++) M[col][j] /= pivot;

    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      for (let j = col; j <= n; j++) {
        M[r][j] -= factor * M[col][j];
      }
    }
  }

  return M.map((row) => row[n]);
}

function normalizePoints(pts) {
  const n = pts.length;
  let mx = 0;
  let my = 0;
  for (const [x, y] of pts) {
    mx += x;
    my += y;
  }
  mx /= n;
  my /= n;

  let meanDist = 0;
  for (const [x, y] of pts) {
    meanDist += Math.hypot(x - mx, y - my);
  }
  meanDist /= n;
  const scale = meanDist > 1e-12 ? Math.SQRT2 / meanDist : 1;

  const T = [
    [scale, 0, -scale * mx],
    [0, scale, -scale * my],
    [0, 0, 1],
  ];
  const norm = pts.map(([x, y]) => [scale * (x - mx), scale * (y - my)]);
  return { T, norm };
}

function matMul3(A, B) {
  const C = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      C[i][j] = A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j];
    }
  }
  return C;
}

function invert3x3(m) {
  const [
    [a, b, c],
    [d, e, f],
    [g, h, i],
  ] = m;
  const A = e * i - f * h;
  const B = -(d * i - f * g);
  const C = d * h - e * g;
  const D = -(b * i - c * h);
  const E = a * i - c * g;
  const F = -(a * h - b * g);
  const G = b * f - c * e;
  const H = -(a * f - c * d);
  const I = a * e - b * d;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-15) return null;
  const inv = 1 / det;
  return [
    [A * inv, D * inv, G * inv],
    [B * inv, E * inv, H * inv],
    [C * inv, F * inv, I * inv],
  ];
}

/**
 * Computes a 3x3 planar homography mapping imagePts -> worldPts using
 * normalized DLT solved with normal equations (h_33 = 1).
 */
export function findHomography(imagePts, worldPts) {
  const n = imagePts.length;
  if (n < 4 || worldPts.length !== n) return null;

  const { T: Timg, norm: src } = normalizePoints(imagePts);
  const { T: Twld, norm: dst } = normalizePoints(worldPts);
  const TwldInv = invert3x3(Twld);
  if (!TwldInv) return null;

  // Normal equations (A^T A) h = A^T b for 8 unknowns [h11,h12,h13,h21,h22,h23,h31,h32]
  const ATA = Array.from({ length: 8 }, () => Array(8).fill(0));
  const ATb = Array(8).fill(0);

  for (let i = 0; i < n; i++) {
    const [x, y] = src[i];
    const [u, v] = dst[i];

    const r1 = [x, y, 1, 0, 0, 0, -u * x, -u * y];
    const b1 = u;
    const r2 = [0, 0, 0, x, y, 1, -v * x, -v * y];
    const b2 = v;

    for (let r = 0; r < 8; r++) {
      ATb[r] += r1[r] * b1 + r2[r] * b2;
      for (let c = 0; c < 8; c++) {
        ATA[r][c] += r1[r] * r1[c] + r2[r] * r2[c];
      }
    }
  }

  const h = solveLinearSystem(ATA, ATb);
  if (!h) return null;

  const Hnorm = [
    [h[0], h[1], h[2]],
    [h[3], h[4], h[5]],
    [h[6], h[7], 1.0],
  ];

  const H = matMul3(matMul3(TwldInv, Hnorm), Timg);
  const s = H[2][2];
  if (Math.abs(s) < 1e-12) return null;
  return H.map((row) => row.map((v) => v / s));
}

export function projectPoint(H, [x, y]) {
  const denom = H[2][0] * x + H[2][1] * y + H[2][2];
  if (Math.abs(denom) < 1e-12) return [NaN, NaN];
  const wx = (H[0][0] * x + H[0][1] * y + H[0][2]) / denom;
  const wy = (H[1][0] * x + H[1][1] * y + H[1][2]) / denom;
  return [wx, wy];
}

export function computeReprojectionErrors(imagePts, worldPts, H, indexOffset = 0, isValidation = false) {
  return imagePts.map((imgPt, i) => {
    const [px, py] = projectPoint(H, imgPt);
    const [wx, wy] = worldPts[i];
    const err = Math.hypot(px - wx, py - wy);
    return {
      index: indexOffset + i,
      pixel_x: Number(imgPt[0]),
      pixel_y: Number(imgPt[1]),
      projected_x: Number(px),
      projected_y: Number(py),
      error_px: Number(err.toFixed(4)),
      is_validation: isValidation,
    };
  });
}

export function latLonToLocalMetres(lat, lon, originLat, originLon) {
  const dLat = lat - originLat;
  const dLon = lon - originLon;
  const north = dLat * 111320.0;
  const east = dLon * 111320.0 * Math.cos((originLat * Math.PI) / 180);
  return {
    east: Number(east.toFixed(4)),
    north: Number(north.toFixed(4)),
  };
}

export function parseKmlPlacemarks(xmlText) {
  const results = [];
  const placemarkRegex = /<(?:[\w-]+:)?Placemark\b[^>]*>([\s\S]*?)<\/(?:[\w-]+:)?Placemark>/gi;
  let match;
  while ((match = placemarkRegex.exec(xmlText)) !== null) {
    const block = match[1];
    const pointMatch = /<(?:[\w-]+:)?Point\b[^>]*>[\s\S]*?<(?:[\w-]+:)?coordinates\b[^>]*>([\s\S]*?)<\/(?:[\w-]+:)?coordinates>/i.exec(
      block
    );
    if (!pointMatch) continue;
    const parts = pointMatch[1].trim().split(",").map((s) => s.trim());
    if (parts.length < 2) continue;
    const lon = Number(parts[0]);
    const lat = Number(parts[1]);
    if (!Number.isFinite(lon) || !Number.isFinite(lat)) continue;

    const nameMatch = /<(?:[\w-]+:)?name\b[^>]*>([\s\S]*?)<\/(?:[\w-]+:)?name>/i.exec(block);
    const rawName = nameMatch ? nameMatch[1].replace(/<!\[CDATA\[([\s\S]*?)\]\]>/g, "$1").trim() : "";
    results.push({
      name: rawName || `pt${results.length}`,
      lat,
      lon,
    });
  }
  return results;
}
