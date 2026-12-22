/* Scroll-only Orthographic World Globe & Anchored Pin Callout for Hall of Shame.
   Uses Natural Earth 1:110m countries TopoJSON via world-atlas@2.0.2 (ISC / Public Domain).
   Features spherical linear interpolation (slerp), distance-scaled duration,
   parabolic zoom dip, staged highlight crossfades, progressive travel arc,
   and interruption-safe rapid-scroll redirection.
   Zero external dependencies, zero runtime fetches, offline file:// safe. */

(function () {
  "use strict";

  const DEG = Math.PI / 180;

  function clamp01(v) {
    return v < 0 ? 0 : v > 1 ? 1 : v;
  }

  function decodeTopoCountries(topology) {
    if (!topology || !topology.objects || !topology.objects.countries) return [];
    const scale = (topology.transform && topology.transform.scale) || [1, 1];
    const translate = (topology.transform && topology.transform.translate) || [0, 0];

    const decodedArcs = (topology.arcs || []).map((arc) => {
      let x = 0;
      let y = 0;
      return arc.map((pt) => {
        x += pt[0];
        y += pt[1];
        return [x * scale[0] + translate[0], y * scale[1] + translate[1]];
      });
    });

    function buildRing(arcIndices) {
      const coords = [];
      for (let i = 0; i < arcIndices.length; i++) {
        const idx = arcIndices[i];
        const pts = idx < 0 ? decodedArcs[~idx].slice().reverse() : decodedArcs[idx];
        for (let j = i === 0 ? 0 : 1; j < pts.length; j++) {
          coords.push(pts[j]);
        }
      }
      return coords;
    }

    const geoms = topology.objects.countries.geometries || [];
    const features = [];
    for (const g of geoms) {
      const rings = [];
      if (g.type === "Polygon") {
        for (const r of g.arcs || []) rings.push(buildRing(r));
      } else if (g.type === "MultiPolygon") {
        for (const poly of g.arcs || []) {
          for (const r of poly) rings.push(buildRing(r));
        }
      }
      features.push({
        id: String(g.id || ""),
        name: (g.properties && g.properties.name) || "",
        rings
      });
    }
    return features;
  }

  function lonLatToVec(lon, lat) {
    const phi = lat * DEG;
    const lam = lon * DEG;
    const cp = Math.cos(phi);
    return [cp * Math.cos(lam), cp * Math.sin(lam), Math.sin(phi)];
  }

  function vecToLonLat(v) {
    const len = Math.hypot(v[0], v[1], v[2]) || 1;
    const nx = v[0] / len;
    const ny = v[1] / len;
    const nz = v[2] / len;
    const lon = Math.atan2(ny, nx) / DEG;
    const lat = Math.asin(Math.max(-1, Math.min(1, nz))) / DEG;
    return [lon, lat];
  }

  function slerpVec(a, b, t) {
    const dot = Math.max(-1, Math.min(1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]));
    const omega = Math.acos(dot);
    if (omega < 1e-4) {
      return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
    }
    const sinO = Math.sin(omega);
    const s0 = Math.sin((1 - t) * omega) / sinO;
    const s1 = Math.sin(t * omega) / sinO;
    return [a[0] * s0 + b[0] * s1, a[1] * s0 + b[1] * s1, a[2] * s0 + b[2] * s1];
  }

  function angularDistanceDeg(lon1, lat1, lon2, lat2) {
    const a = lonLatToVec(lon1, lat1);
    const b = lonLatToVec(lon2, lat2);
    const dot = Math.max(-1, Math.min(1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]));
    return Math.acos(dot) / DEG;
  }

  function greatCirclePoints(lon1, lat1, lon2, lat2, steps) {
    const a = lonLatToVec(lon1, lat1);
    const b = lonLatToVec(lon2, lat2);
    const pts = [];
    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      const ll = vecToLonLat(slerpVec(a, b, t));
      pts.push({ lon: ll[0], lat: ll[1], t });
    }
    return pts;
  }

  function shortestLonDelta(from, to) {
    return ((to - from + 540) % 360) - 180;
  }

  function easeInOutCubic(t) {
    return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  }

  function easeOutCubic(t) {
    return 1 - Math.pow(1 - t, 3);
  }

  function createHallOfShameGlobe(opts) {
    const stageEl = opts.stageEl;
    const canvas = opts.canvas;
    const leaderSvg = opts.leaderSvg;
    const calloutEl = opts.calloutEl;
    const counterEl = opts.counterEl;
    const renderCalloutHtml = opts.renderCalloutHtml;

    const ctx = canvas.getContext("2d");
    const countries = decodeTopoCountries(window.WORLD_ATLAS_110M);

    let width = 760;
    let height = 680;
    let dpr = Math.min(window.devicePixelRatio || 1, 2);

    // Neutral landing camera centered on Argentina before first scroll
    const NEUTRAL_CAMERA = { lon: -63.6167, lat: -38.4161, zoom: 1.48 };

    // Live camera state (updated on every rAF tick so interruptions launch from here)
    let camLon = NEUTRAL_CAMERA.lon;
    let camLat = NEUTRAL_CAMERA.lat;
    let camZoom = NEUTRAL_CAMERA.zoom;

    let startVec = lonLatToVec(camLon, camLat);
    let targetVec = lonLatToVec(camLon, camLat);
    let startZoom = camZoom;
    let targetZoom = camZoom;
    let zoomDipAmp = 0;

    let prevEntry = null;
    let activeEntry = null;
    let activeIndex = 0;
    let totalVisible = 0;

    // Choreographed phase parameters (0..1)
    let animStart = 0;
    let animDuration = 900;
    let pulseTailMs = 360;
    let animFrame = 0;
    let flightToken = 0;
    let prevAlpha = 0;
    let nextAlpha = 1;
    let travelArcProgress = 0;
    let travelArcAlpha = 0;
    let secondaryArcProgress = 1;
    let pinDropProgress = 1;
    let pulseProgress = 1;
    let leaderProgress = 1;
    let calloutAlpha = 1;
    let calloutHtmlDirty = false;
    let travelFrom = null;
    let travelTo = null;

    function isReducedMotion() {
      return Boolean(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
    }

    function readPalette() {
      const light = document.documentElement.getAttribute("data-theme") === "light";
      const cs = getComputedStyle(document.documentElement);
      const signal = cs.getPropertyValue("--signal").trim() || (light ? "#D12028" : "#FF5A52");
      return light
        ? {
            oceanTop: "#F0EDE6",
            oceanBot: "#E5E1D7",
            rim: "rgba(20, 19, 17, 0.20)",
            graticule: "rgba(20, 19, 17, 0.065)",
            landFill: "#DFDBD1",
            landStroke: "rgba(20, 19, 17, 0.16)",
            signal,
            signalBorder: "#9E1219",
            secondaryFill: "rgba(209, 32, 40, 0.22)",
            secondaryStroke: "rgba(209, 32, 40, 0.72)",
            unsolvedFill: "rgba(209, 32, 40, 0.18)",
            pinCore: "#FFFFFF",
            arcStroke: "rgba(209, 32, 40, 0.85)",
            travelStroke: "rgba(209, 32, 40, 0.75)",
            leaderStroke: "rgba(209, 32, 40, 0.72)"
          }
        : {
            oceanTop: "#141414",
            oceanBot: "#0B0B0B",
            rim: "rgba(243, 241, 236, 0.18)",
            graticule: "rgba(243, 241, 236, 0.055)",
            landFill: "#201F1D",
            landStroke: "rgba(243, 241, 236, 0.11)",
            signal,
            signalBorder: "#FF8B85",
            secondaryFill: "rgba(255, 90, 82, 0.27)",
            secondaryStroke: "rgba(255, 90, 82, 0.72)",
            unsolvedFill: "rgba(255, 90, 82, 0.20)",
            pinCore: "#0E0E0E",
            arcStroke: "rgba(255, 90, 82, 0.88)",
            travelStroke: "rgba(255, 90, 82, 0.78)",
            leaderStroke: "rgba(255, 90, 82, 0.74)"
          };
    }

    function getSphereMetrics() {
      const baseR = Math.min(width, height) * 0.42;
      const R = baseR * camZoom;
      const cx = width * 0.44;
      const cy = height * 0.51;
      return { cx, cy, R };
    }

    function projectPoint(lon, lat, elevScale) {
      const { cx, cy, R } = getSphereMetrics();
      const phi0 = camLat * DEG;
      const lam0 = camLon * DEG;
      const phi = lat * DEG;
      const lam = lon * DEG;
      const dLam = lam - lam0;
      const cosC = Math.sin(phi0) * Math.sin(phi) + Math.cos(phi0) * Math.cos(phi) * Math.cos(dLam);
      const rEff = R * (elevScale || 1);
      const x = cx + rEff * Math.cos(phi) * Math.sin(dLam);
      const y = cy - rEff * (Math.cos(phi0) * Math.sin(phi) - Math.sin(phi0) * Math.cos(phi) * Math.cos(dLam));
      return { x, y, cosC, visible: cosC >= 0 };
    }

    function traceRing(ring) {
      let started = false;
      let prev = null;
      for (let i = 0; i < ring.length; i++) {
        const pt = projectPoint(ring[i][0], ring[i][1], 1);
        if (pt.cosC >= -0.02) {
          if (!started) {
            ctx.moveTo(pt.x, pt.y);
            started = true;
          } else {
            const dx = pt.x - prev.x;
            const dy = pt.y - prev.y;
            if (dx * dx + dy * dy > 16000) ctx.moveTo(pt.x, pt.y);
            else ctx.lineTo(pt.x, pt.y);
          }
        } else {
          started = false;
        }
        prev = pt;
      }
      if (started) ctx.closePath();
    }

    function drawGraticule(pal) {
      ctx.save();
      ctx.strokeStyle = pal.graticule;
      ctx.lineWidth = 1;
      for (let lon = -180; lon < 180; lon += 30) {
        ctx.beginPath();
        let down = false;
        for (let lat = -80; lat <= 80; lat += 6) {
          const p = projectPoint(lon, lat, 1);
          if (p.visible) {
            if (!down) { ctx.moveTo(p.x, p.y); down = true; }
            else ctx.lineTo(p.x, p.y);
          } else {
            down = false;
          }
        }
        ctx.stroke();
      }
      for (let lat = -60; lat <= 60; lat += 30) {
        ctx.beginPath();
        let down = false;
        for (let lon = -180; lon <= 180; lon += 6) {
          const p = projectPoint(lon, lat, 1);
          if (p.visible) {
            if (!down) { ctx.moveTo(p.x, p.y); down = true; }
            else ctx.lineTo(p.x, p.y);
          } else {
            down = false;
          }
        }
        ctx.stroke();
      }
      ctx.restore();
    }

    function drawCountryLayer(entry, alpha, pal, byId) {
      if (!entry || !entry.geo || alpha <= 0.005) return;
      const geo = entry.geo;
      const isUnsolved = entry.status === "Unsolved" || entry.shameScore === null;

      ctx.save();
      ctx.globalAlpha = alpha;

      if (geo.secondary && geo.secondary.countryIso) {
        const secFeat = byId.get(geo.secondary.countryIso);
        if (secFeat) {
          ctx.beginPath();
          for (const r of secFeat.rings) traceRing(r);
          ctx.fillStyle = pal.secondaryFill;
          ctx.strokeStyle = pal.secondaryStroke;
          ctx.lineWidth = 1.1;
          ctx.fill();
          ctx.stroke();
        }
      }

      if (geo.primary && geo.primary.countryIso) {
        const priFeat = byId.get(geo.primary.countryIso);
        if (priFeat) {
          ctx.beginPath();
          for (const r of priFeat.rings) traceRing(r);
          if (isUnsolved) {
            ctx.fillStyle = pal.unsolvedFill;
            ctx.strokeStyle = pal.signal;
            ctx.lineWidth = 1.6;
            ctx.setLineDash([4, 3]);
          } else {
            ctx.fillStyle = pal.signal;
            ctx.strokeStyle = pal.signalBorder;
            ctx.lineWidth = 1.3;
          }
          ctx.fill();
          ctx.stroke();
        }
      }

      ctx.restore();
    }

    function drawPartialArc(lon1, lat1, lon2, lat2, maxT, elevScale, stroke, lineWidth, alpha, dash) {
      if (maxT <= 0.005 || alpha <= 0.005) return;
      const pts = greatCirclePoints(lon1, lat1, lon2, lat2, 48);
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.beginPath();
      let down = false;
      for (const pt of pts) {
        if (pt.t > maxT) break;
        const elev = 1 + elevScale * Math.sin(Math.PI * pt.t);
        const p = projectPoint(pt.lon, pt.lat, elev);
        if (p.visible) {
          if (!down) { ctx.moveTo(p.x, p.y); down = true; }
          else ctx.lineTo(p.x, p.y);
        } else {
          down = false;
        }
      }
      ctx.strokeStyle = stroke;
      ctx.lineWidth = lineWidth;
      ctx.setLineDash(dash);
      ctx.stroke();
      ctx.restore();
    }

    function positionCallout(pinPt, pal) {
      if (!activeEntry || calloutAlpha <= 0.01 || !pinPt || !pinPt.visible) {
        if (calloutAlpha <= 0.01) {
          calloutEl.classList.remove("is-visible");
          calloutEl.hidden = true;
          calloutEl.style.opacity = "0";
        }
        leaderSvg.innerHTML = "";
        return;
      }

      if (calloutHtmlDirty) {
        calloutEl.innerHTML = renderCalloutHtml ? renderCalloutHtml(activeEntry) : "";
        calloutHtmlDirty = false;
      }

      calloutEl.hidden = false;
      const cardW = Math.min(340, Math.max(296, Math.round(width * 0.40)));
      calloutEl.style.width = `${cardW}px`;

      const pad = 16;
      const gap = 36;
      const preferRight = pinPt.x <= width * 0.54;
      let placeRight = preferRight;
      if (placeRight && pinPt.x + gap + cardW + pad > width) placeRight = false;
      if (!placeRight && pinPt.x - gap - cardW < pad) placeRight = true;

      let left = placeRight ? pinPt.x + gap : pinPt.x - gap - cardW;
      left = Math.max(pad, Math.min(width - cardW - pad, left));

      const cardH = Math.min(calloutEl.offsetHeight || 340, height - pad * 2);
      let top = pinPt.y - cardH * 0.42;
      top = Math.max(pad, Math.min(height - cardH - pad, top));

      const shiftY = (1 - easeOutCubic(calloutAlpha)) * 8;
      calloutEl.style.left = `${Math.round(left)}px`;
      calloutEl.style.top = `${Math.round(top)}px`;
      calloutEl.style.opacity = calloutAlpha.toFixed(3);
      calloutEl.style.transform = `translateY(${shiftY.toFixed(1)}px)`;
      calloutEl.classList.toggle("is-visible", calloutAlpha > 0.05);

      const anchorX = placeRight ? left : left + cardW;
      const anchorY = Math.max(top + 24, Math.min(top + cardH - 24, pinPt.y));
      const midX = placeRight ? pinPt.x + gap * 0.52 : pinPt.x - gap * 0.52;

      leaderSvg.setAttribute("viewBox", `0 0 ${width} ${height}`);
      const x1 = pinPt.x;
      const y1 = pinPt.y;
      const pLen = Math.max(0.01, leaderProgress);
      const pts = pLen < 0.5
        ? `${x1.toFixed(1)},${y1.toFixed(1)} ${(x1 + (midX - x1) * (pLen * 2)).toFixed(1)},${(y1 + (anchorY - y1) * (pLen * 2)).toFixed(1)}`
        : `${x1.toFixed(1)},${y1.toFixed(1)} ${midX.toFixed(1)},${anchorY.toFixed(1)} ${(midX + (anchorX - midX) * ((pLen - 0.5) * 2)).toFixed(1)},${anchorY.toFixed(1)}`;
      const dot = pLen > 0.96 ? `<circle cx="${anchorX.toFixed(1)}" cy="${anchorY.toFixed(1)}" r="2.8" fill="${pal.signal}"/>` : "";
      leaderSvg.innerHTML = `<polyline points="${pts}" fill="none" stroke="${pal.leaderStroke}" stroke-width="1.25" stroke-dasharray="3 2" opacity="${calloutAlpha.toFixed(2)}"/>${dot}`;
    }

    const countriesById = new Map(countries.map((f) => [f.id, f]));

    function drawArgentineTerritory(pal, byId) {
      const CELESTE = "#74ACDF";
      const CELESTE_STROKE = "rgba(42, 92, 140, 0.55)";

      ctx.save();
      ctx.fillStyle = CELESTE;
      ctx.strokeStyle = CELESTE_STROKE;
      ctx.lineWidth = 0.75;

      // Mainland Argentina + Tierra del Fuego (032) and Malvinas Islands (238)
      for (const id of ["032", "238"]) {
        const feat = byId.get(id);
        if (!feat) continue;
        ctx.beginPath();
        for (const r of feat.rings) traceRing(r);
        ctx.fill();
        ctx.stroke();
      }

      // South Georgia and South Sandwich Islands (omitted at 110m scale; render compact geo shapes)
      const islandPolys = [
        [[-38.0, -54.0], [-36.0, -54.1], [-35.8, -54.8], [-37.6, -54.6]],
        [[-27.8, -56.3], [-26.2, -57.1], [-26.4, -59.4], [-27.6, -58.8]]
      ];
      for (const poly of islandPolys) {
        const vis = poly.some(([lon, lat]) => projectPoint(lon, lat, 1).cosC >= 0);
        if (!vis) continue;
        ctx.beginPath();
        traceRing(poly);
        ctx.fill();
        ctx.stroke();
      }

      // Argentine Antarctic sector (74W to 25W, south of 60S) clipped strictly to Antarctica landmass (010)
      const antFeat = byId.get("010");
      if (antFeat) {
        ctx.save();
        ctx.beginPath();
        for (const r of antFeat.rings) traceRing(r);
        ctx.clip();

        const sectorRing = [];
        for (let lon = -74; lon <= -25; lon += 2) sectorRing.push([lon, -60]);
        for (let lat = -60; lat >= -90; lat -= 2) sectorRing.push([-25, lat]);
        for (let lat = -90; lat <= -60; lat += 2) sectorRing.push([-74, lat]);

        ctx.beginPath();
        traceRing(sectorRing);
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      }

      ctx.restore();
    }

    function draw() {
      const pal = readPalette();
      const { cx, cy, R } = getSphereMetrics();

      ctx.save();
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);

      // Sphere ocean gradient
      ctx.beginPath();
      ctx.arc(cx, cy, R, 0, Math.PI * 2);
      const grad = ctx.createRadialGradient(cx - R * 0.25, cy - R * 0.25, R * 0.1, cx, cy, R);
      grad.addColorStop(0, pal.oceanTop);
      grad.addColorStop(1, pal.oceanBot);
      ctx.fillStyle = grad;
      ctx.fill();

      ctx.save();
      ctx.clip();

      drawGraticule(pal);

      // Base neutral countries pass
      ctx.fillStyle = pal.landFill;
      ctx.strokeStyle = pal.landStroke;
      ctx.lineWidth = 0.7;
      for (const feat of countries) {
        ctx.beginPath();
        for (const r of feat.rings) traceRing(r);
        ctx.fill();
        ctx.stroke();
      }

      // Argentine territory in solid celeste (#74ACDF)
      drawArgentineTerritory(pal, countriesById);

      // Crossfading previous & destination country highlights
      if (prevEntry && prevEntry !== activeEntry) {
        drawCountryLayer(prevEntry, prevAlpha, pal, countriesById);
      }
      drawCountryLayer(activeEntry, nextAlpha, pal, countriesById);

      // Progressive inter-city travel arc during camera flight
      if (travelFrom && travelTo && travelArcAlpha > 0.005) {
        drawPartialArc(
          travelFrom.lon, travelFrom.lat,
          travelTo.lon, travelTo.lat,
          travelArcProgress, 0.08, pal.travelStroke, 1.8, travelArcAlpha, [6, 4]
        );
      }

      // Dual-country secondary dashed great-circle arc on arrival
      const geo = activeEntry && activeEntry.geo;
      if (geo && geo.primary && geo.secondary && typeof geo.secondary.lat === "number" && nextAlpha > 0.05) {
        drawPartialArc(
          geo.primary.lon, geo.primary.lat,
          geo.secondary.lon, geo.secondary.lat,
          secondaryArcProgress, 0.035, pal.arcStroke, 1.5, nextAlpha, [5, 4]
        );
        const secPt = projectPoint(geo.secondary.lon, geo.secondary.lat, 1);
        if (secPt.visible && secondaryArcProgress > 0.85) {
          ctx.save();
          ctx.globalAlpha = nextAlpha;
          ctx.beginPath();
          ctx.arc(secPt.x, secPt.y, 3.6, 0, Math.PI * 2);
          ctx.fillStyle = pal.secondaryStroke;
          ctx.fill();
          ctx.restore();
        }
      }

      ctx.restore(); // end sphere clip

      // Crisp sphere rim
      ctx.beginPath();
      ctx.arc(cx, cy, R, 0, Math.PI * 2);
      ctx.strokeStyle = pal.rim;
      ctx.lineWidth = 1.1;
      ctx.stroke();

      // Primary city pin + single landing pulse ring
      let pinPt = null;
      const isUnsolved = Boolean(activeEntry && (activeEntry.status === "Unsolved" || activeEntry.shameScore === null));
      if (geo && geo.primary) {
        pinPt = projectPoint(geo.primary.lon, geo.primary.lat, 1);
        if (pinPt.visible && pinDropProgress > 0) {
          const dropOffset = (1 - easeOutCubic(pinDropProgress)) * 26;
          const py = pinPt.y - dropOffset;

          if (pulseProgress > 0 && pulseProgress < 1) {
            const pR = 6 + pulseProgress * 20;
            ctx.save();
            ctx.beginPath();
            ctx.arc(pinPt.x, pinPt.y, pR, 0, Math.PI * 2);
            ctx.strokeStyle = pal.signal;
            ctx.globalAlpha = (1 - pulseProgress) * 0.6;
            ctx.lineWidth = 1.4;
            ctx.stroke();
            ctx.restore();
          }

          ctx.save();
          ctx.globalAlpha = Math.min(1, pinDropProgress * 1.6);
          if (isUnsolved) {
            ctx.beginPath();
            ctx.arc(pinPt.x, py, 6.5, 0, Math.PI * 2);
            ctx.fillStyle = pal.pinCore;
            ctx.fill();
            ctx.strokeStyle = pal.signal;
            ctx.lineWidth = 1.8;
            ctx.setLineDash([3, 2]);
            ctx.stroke();
          } else {
            ctx.beginPath();
            ctx.arc(pinPt.x, py, 6.5, 0, Math.PI * 2);
            ctx.fillStyle = pal.signal;
            ctx.fill();
            ctx.strokeStyle = pal.pinCore;
            ctx.lineWidth = 2;
            ctx.stroke();
          }
          ctx.restore();
        }
      }

      ctx.restore();
      positionCallout(pinPt, pal);
    }

    function stepAnimation(now, myToken) {
      if (myToken !== flightToken) return;
      const elapsed = now - animStart;
      const t = clamp01(elapsed / animDuration);
      const flightT = clamp01(t / 0.86);
      const eCam = easeInOutCubic(flightT);

      // Spherical slerp camera rotation + parabolic zoom dip
      const curVec = slerpVec(startVec, targetVec, eCam);
      const ll = vecToLonLat(curVec);
      camLon = ll[0];
      camLat = ll[1];
      camZoom = startZoom + (targetZoom - startZoom) * eCam - zoomDipAmp * Math.sin(Math.PI * flightT);

      // Phase 1 (0 -> 42%): smooth departure fade (keeps prior country visible during rapid passes)
      prevAlpha = 1 - clamp01(t / 0.42);

      // Phase 2 (0 -> 78%): progressive travel arc
      travelArcProgress = easeInOutCubic(clamp01(t / 0.72));
      travelArcAlpha = t < 0.72 ? clamp01(t / 0.14) : 1 - clamp01((t - 0.72) / 0.28);

      // Phase 3 (40% -> 88%): arrival country fade + pin drop + secondary arc
      if (activeEntry) {
        nextAlpha = easeOutCubic(clamp01((t - 0.40) / 0.36));
        secondaryArcProgress = easeOutCubic(clamp01((t - 0.56) / 0.32));
        pinDropProgress = clamp01((t - 0.64) / 0.24);

        // Phase 4 (68% -> 100%): leader line + callout reveal
        leaderProgress = easeOutCubic(clamp01((t - 0.68) / 0.20));
        calloutAlpha = easeOutCubic(clamp01((t - 0.72) / 0.28));

        // Single pulse ring upon pin landing
        const pulseStart = animDuration * 0.84;
        pulseProgress = elapsed >= pulseStart ? clamp01((elapsed - pulseStart) / pulseTailMs) : 0;
      } else {
        nextAlpha = 0;
        secondaryArcProgress = 0;
        pinDropProgress = 0;
        leaderProgress = 0;
        calloutAlpha = 0;
        pulseProgress = 1;
      }

      draw();

      if (myToken !== flightToken) return;
      if (t < 1 || pulseProgress < 1) {
        animFrame = requestAnimationFrame((ts) => stepAnimation(ts, myToken));
      } else {
        animFrame = 0;
        prevEntry = null;
        prevAlpha = 0;
        nextAlpha = activeEntry ? 1 : 0;
        travelArcAlpha = 0;
        travelFrom = null;
        travelTo = null;
        secondaryArcProgress = activeEntry ? 1 : 0;
        pinDropProgress = activeEntry ? 1 : 0;
        pulseProgress = 1;
        leaderProgress = activeEntry ? 1 : 0;
        calloutAlpha = activeEntry ? 1 : 0;
        const endLl = vecToLonLat(targetVec);
        camLon = endLl[0];
        camLat = endLl[1];
        camZoom = targetZoom;
        draw();
      }
    }

    function computeCameraForEntry(entry) {
      if (!entry || !entry.geo || !entry.geo.primary) {
        return { lon: NEUTRAL_CAMERA.lon, lat: NEUTRAL_CAMERA.lat, zoom: NEUTRAL_CAMERA.zoom };
      }
      const p = entry.geo.primary;
      const s = entry.geo.secondary;
      let focusLon = p.lon;
      let focusLat = p.lat;
      let z = Math.min(1.92, (p.zoom || 1.8) * 0.85);

      if (s && typeof s.lon === "number" && typeof s.lat === "number") {
        const dLon = shortestLonDelta(p.lon, s.lon);
        focusLon = p.lon + dLon * 0.25;
        focusLat = p.lat + (s.lat - p.lat) * 0.22;
        if (Math.abs(dLon) > 45) z = Math.min(z, 1.32);
      }
      return { lon: focusLon + 16, lat: Math.max(-52, Math.min(60, focusLat)), zoom: z };
    }

    function focusEntry(entry, idx, total, immediate) {
      const myToken = ++flightToken;
      if (animFrame) {
        cancelAnimationFrame(animFrame);
        animFrame = 0;
      }

      const priorEntry = activeEntry;
      const hadPrior = Boolean(priorEntry && priorEntry.geo && priorEntry.geo.primary);
      activeEntry = entry || null;
      activeIndex = idx || 0;
      totalVisible = total || 0;
      calloutHtmlDirty = true;

      if (counterEl) {
        if (activeEntry && totalVisible > 0) {
          counterEl.textContent = `${activeEntry.era} · CASE ${activeIndex + 1} OF ${totalVisible}`;
        } else if (totalVisible > 0) {
          counterEl.textContent = "STARTING LOCATION - ARGENTINA";
        } else {
          counterEl.textContent = "NO MATCHING CASES";
        }
      }

      const target = computeCameraForEntry(activeEntry);
      startVec = lonLatToVec(camLon, camLat);
      targetVec = lonLatToVec(target.lon, target.lat);
      startZoom = camZoom;
      targetZoom = target.zoom;

      const distDeg = angularDistanceDeg(camLon, camLat, target.lon, target.lat);
      animDuration = Math.round(Math.max(660, Math.min(1280, 620 + distDeg * 7.2)));
      zoomDipAmp = Math.min(0.42, (distDeg / 90) * 0.36);

      const returningToNeutral = !activeEntry && hadPrior && totalVisible > 0;
      if (immediate || isReducedMotion() || (!activeEntry && !returningToNeutral)) {
        camLon = target.lon;
        camLat = target.lat;
        camZoom = target.zoom;
        prevEntry = null;
        prevAlpha = 0;
        nextAlpha = activeEntry ? 1 : 0;
        travelFrom = null;
        travelTo = null;
        travelArcAlpha = 0;
        secondaryArcProgress = activeEntry ? 1 : 0;
        pinDropProgress = activeEntry ? 1 : 0;
        pulseProgress = 1;
        leaderProgress = activeEntry ? 1 : 0;
        calloutAlpha = activeEntry ? 1 : 0;
        draw();
        return;
      }

      // Launch from current live state cleanly (interruption-safe)
      prevEntry = hadPrior ? priorEntry : null;
      prevAlpha = hadPrior ? 1 : 0;
      nextAlpha = 0;
      if (hadPrior && activeEntry && activeEntry.geo && activeEntry.geo.primary && priorEntry !== activeEntry) {
        travelFrom = { lon: priorEntry.geo.primary.lon, lat: priorEntry.geo.primary.lat };
        travelTo = { lon: activeEntry.geo.primary.lon, lat: activeEntry.geo.primary.lat };
        travelArcProgress = 0;
        travelArcAlpha = 0;
      } else {
        travelFrom = null;
        travelTo = null;
        travelArcAlpha = 0;
      }

      secondaryArcProgress = 0;
      pinDropProgress = 0;
      pulseProgress = 0;
      leaderProgress = 0;
      calloutAlpha = 0;
      animStart = performance.now();
      animFrame = requestAnimationFrame((ts) => stepAnimation(ts, myToken));
    }

    function resize() {
      const rect = stageEl.getBoundingClientRect();
      if (rect.width < 10 || rect.height < 10) return;
      width = Math.round(rect.width);
      height = Math.round(rect.height);
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
      draw();
    }

    const ro = new ResizeObserver(resize);
    ro.observe(stageEl);

    const mo = new MutationObserver(draw);
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

    resize();

    return {
      focusEntry,
      resize,
      redraw: draw
    };
  }

  window.HallOfShameGlobe = { create: createHallOfShameGlobe };
})();
