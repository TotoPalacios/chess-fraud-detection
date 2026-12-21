/* Scroll-only Orthographic World Globe & Anchored Pin Callout for Hall of Shame.
   Uses Natural Earth 1:110m countries TopoJSON via world-atlas@2.0.2 (ISC / Public Domain).
   Zero external dependencies, zero runtime fetches, offline file:// safe. */

(function () {
  "use strict";

  const DEG = Math.PI / 180;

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
    const lon = Math.atan2(v[1], v[0]) / DEG;
    const lat = Math.asin(Math.max(-1, Math.min(1, v[2]))) / DEG;
    return [lon, lat];
  }

  function greatCirclePoints(lon1, lat1, lon2, lat2, steps) {
    const a = lonLatToVec(lon1, lat1);
    const b = lonLatToVec(lon2, lat2);
    const dot = Math.max(-1, Math.min(1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]));
    const omega = Math.acos(dot);
    const pts = [];
    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      let v;
      if (omega < 1e-4) {
        v = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
      } else {
        const s0 = Math.sin((1 - t) * omega) / Math.sin(omega);
        const s1 = Math.sin(t * omega) / Math.sin(omega);
        v = [a[0] * s0 + b[0] * s1, a[1] * s0 + b[1] * s1, a[2] * s0 + b[2] * s1];
      }
      const ll = vecToLonLat(v);
      pts.push({ lon: ll[0], lat: ll[1], t });
    }
    return pts;
  }

  function shortestLonDelta(from, to) {
    return ((to - from + 540) % 360) - 180;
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

    let camLon = 22;
    let camLat = 36;
    let camZoom = 1.6;

    let startLon = camLon;
    let startLat = camLat;
    let startZoom = camZoom;
    let targetLon = camLon;
    let targetLat = camLat;
    let targetZoom = camZoom;

    let activeEntry = null;
    let activeIndex = 0;
    let totalVisible = 0;

    let animStart = 0;
    let animDuration = 620;
    let animFrame = 0;
    let pinDropProgress = 1;
    let pulseProgress = 1;
    let calloutShown = false;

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
            arcStroke: "rgba(209, 32, 40, 0.82)",
            leaderStroke: "rgba(209, 32, 40, 0.65)"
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
            arcStroke: "rgba(255, 90, 82, 0.85)",
            leaderStroke: "rgba(255, 90, 82, 0.68)"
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
            // Break long jumps across the horizon rim.
            const dx = pt.x - prev.x;
            const dy = pt.y - prev.y;
            if (dx * dx + dy * dy > 16000) {
              ctx.moveTo(pt.x, pt.y);
            } else {
              ctx.lineTo(pt.x, pt.y);
            }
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

    function positionCallout(pinPt, pal) {
      if (!activeEntry || !calloutShown || !pinPt || !pinPt.visible) {
        calloutEl.classList.remove("is-visible");
        calloutEl.hidden = true;
        leaderSvg.innerHTML = "";
        return;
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

      calloutEl.style.left = `${Math.round(left)}px`;
      calloutEl.style.top = `${Math.round(top)}px`;
      calloutEl.classList.add("is-visible");

      // Leader line from exact pin to nearest edge of callout card.
      const anchorX = placeRight ? left : left + cardW;
      const anchorY = Math.max(top + 24, Math.min(top + cardH - 24, pinPt.y));
      const midX = placeRight ? pinPt.x + gap * 0.52 : pinPt.x - gap * 0.52;

      leaderSvg.setAttribute("viewBox", `0 0 ${width} ${height}`);
      leaderSvg.innerHTML = `
        <polyline points="${pinPt.x.toFixed(1)},${pinPt.y.toFixed(1)} ${midX.toFixed(1)},${anchorY.toFixed(1)} ${anchorX.toFixed(1)},${anchorY.toFixed(1)}"
          fill="none" stroke="${pal.leaderStroke}" stroke-width="1.25" stroke-dasharray="3 2"/>
        <circle cx="${anchorX.toFixed(1)}" cy="${anchorY.toFixed(1)}" r="2.8" fill="${pal.signal}"/>
      `;
    }

    function draw() {
      const pal = readPalette();
      const { cx, cy, R } = getSphereMetrics();

      ctx.save();
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);

      // Sphere clip & ocean gradient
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

      const geo = activeEntry && activeEntry.geo;
      const primaryIso = geo && geo.primary ? geo.primary.countryIso : null;
      const secondaryIso = geo && geo.secondary ? geo.secondary.countryIso : null;
      const isUnsolved = Boolean(activeEntry && (activeEntry.status === "Unsolved" || activeEntry.shameScore === null));

      let primaryFeature = null;
      let secondaryFeature = null;

      // Base countries pass
      ctx.fillStyle = pal.landFill;
      ctx.strokeStyle = pal.landStroke;
      ctx.lineWidth = 0.7;
      for (const feat of countries) {
        if (feat.id === primaryIso) {
          primaryFeature = feat;
          continue;
        }
        if (feat.id === secondaryIso) {
          secondaryFeature = feat;
          continue;
        }
        ctx.beginPath();
        for (const r of feat.rings) traceRing(r);
        ctx.fill();
        ctx.stroke();
      }

      // Secondary country highlight (translucent crimson)
      if (secondaryFeature) {
        ctx.save();
        ctx.beginPath();
        for (const r of secondaryFeature.rings) traceRing(r);
        ctx.fillStyle = pal.secondaryFill;
        ctx.strokeStyle = pal.secondaryStroke;
        ctx.lineWidth = 1.1;
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      }

      // Primary country highlight (solid crimson, or dashed translucent crimson if Unsolved)
      if (primaryFeature) {
        ctx.save();
        ctx.beginPath();
        for (const r of primaryFeature.rings) traceRing(r);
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
        ctx.restore();
      }

      // Great-circle dashed arc linking primary -> secondary
      if (geo && geo.primary && geo.secondary && typeof geo.secondary.lat === "number") {
        const arcPts = greatCirclePoints(
          geo.primary.lon, geo.primary.lat,
          geo.secondary.lon, geo.secondary.lat,
          44
        );
        ctx.save();
        ctx.beginPath();
        let down = false;
        for (const pt of arcPts) {
          const elev = 1 + 0.035 * Math.sin(Math.PI * pt.t);
          const p = projectPoint(pt.lon, pt.lat, elev);
          if (p.visible) {
            if (!down) { ctx.moveTo(p.x, p.y); down = true; }
            else ctx.lineTo(p.x, p.y);
          } else {
            down = false;
          }
        }
        ctx.strokeStyle = pal.arcStroke;
        ctx.lineWidth = 1.5;
        ctx.setLineDash([5, 4]);
        ctx.stroke();

        // Secondary city marker dot
        const secPt = projectPoint(geo.secondary.lon, geo.secondary.lat, 1);
        if (secPt.visible) {
          ctx.setLineDash([]);
          ctx.beginPath();
          ctx.arc(secPt.x, secPt.y, 3.6, 0, Math.PI * 2);
          ctx.fillStyle = pal.secondaryStroke;
          ctx.fill();
        }
        ctx.restore();
      }

      ctx.restore(); // end sphere clip

      // Crisp sphere outer rim
      ctx.beginPath();
      ctx.arc(cx, cy, R, 0, Math.PI * 2);
      ctx.strokeStyle = pal.rim;
      ctx.lineWidth = 1.1;
      ctx.stroke();

      // Primary city pin + subtle concentric pulse ring
      let pinPt = null;
      if (geo && geo.primary) {
        pinPt = projectPoint(geo.primary.lon, geo.primary.lat, 1);
        if (pinPt.visible && pinDropProgress > 0) {
          const dropOffset = (1 - easeOutCubic(pinDropProgress)) * 22;
          const py = pinPt.y - dropOffset;

          // Subtle concentric pulse ring
          if (pulseProgress > 0 && pulseProgress < 1) {
            const pR = 6 + pulseProgress * 18;
            ctx.save();
            ctx.beginPath();
            ctx.arc(pinPt.x, pinPt.y, pR, 0, Math.PI * 2);
            ctx.strokeStyle = pal.signal;
            ctx.globalAlpha = (1 - pulseProgress) * 0.55;
            ctx.lineWidth = 1.4;
            ctx.stroke();
            ctx.restore();
          }

          ctx.save();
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

    function stepAnimation(now) {
      const elapsed = now - animStart;
      const t = Math.min(1, elapsed / animDuration);
      const e = easeOutCubic(t);

      camLon = startLon + shortestLonDelta(startLon, targetLon) * e;
      camLat = startLat + (targetLat - startLat) * e;
      camZoom = startZoom + (targetZoom - startZoom) * e;

      if (t >= 0.72) {
        pinDropProgress = Math.min(1, (t - 0.72) / 0.28);
        if (!calloutShown) {
          calloutShown = true;
        }
      }
      if (t >= 0.85) {
        pulseProgress = Math.min(1, (elapsed - animDuration * 0.85) / 420);
      }

      draw();

      if (t < 1 || pulseProgress < 1) {
        animFrame = requestAnimationFrame(stepAnimation);
      } else {
        animFrame = 0;
        pulseProgress = 1;
        pinDropProgress = 1;
        draw();
      }
    }

    function computeCameraForEntry(entry) {
      if (!entry || !entry.geo || !entry.geo.primary) {
        return { lon: 20, lat: 30, zoom: 1.3 };
      }
      const p = entry.geo.primary;
      const s = entry.geo.secondary;
      let focusLon = p.lon;
      let focusLat = p.lat;
      let z = Math.min(1.95, (p.zoom || 1.8) * 0.85);

      if (s && typeof s.lon === "number" && typeof s.lat === "number") {
        const dLon = shortestLonDelta(p.lon, s.lon);
        focusLon = p.lon + dLon * 0.25;
        focusLat = p.lat + (s.lat - p.lat) * 0.22;
        if (Math.abs(dLon) > 45) z = Math.min(z, 1.32);
      }
      // Offset longitude right so primary pin sits cleanly on the left side of the globe,
      // leaving generous room on the right for the floating callout card.
      return { lon: focusLon + 16, lat: Math.max(-52, Math.min(60, focusLat)), zoom: z };
    }

    function focusEntry(entry, idx, total, immediate) {
      if (animFrame) {
        cancelAnimationFrame(animFrame);
        animFrame = 0;
      }

      activeEntry = entry || null;
      activeIndex = idx || 0;
      totalVisible = total || 0;

      if (counterEl) {
        counterEl.textContent = activeEntry && totalVisible > 0
          ? `${activeEntry.era} · CASE ${activeIndex + 1} OF ${totalVisible}`
          : "NO MATCHING CASES";
      }

      if (activeEntry && renderCalloutHtml) {
        calloutEl.innerHTML = renderCalloutHtml(activeEntry);
      } else {
        calloutEl.innerHTML = "";
      }

      const target = computeCameraForEntry(activeEntry);
      startLon = camLon;
      startLat = camLat;
      startZoom = camZoom;
      targetLon = target.lon;
      targetLat = target.lat;
      targetZoom = target.zoom;

      if (immediate || isReducedMotion() || !activeEntry) {
        camLon = targetLon;
        camLat = targetLat;
        camZoom = targetZoom;
        pinDropProgress = activeEntry ? 1 : 0;
        pulseProgress = 1;
        calloutShown = Boolean(activeEntry);
        draw();
        return;
      }

      pinDropProgress = 0;
      pulseProgress = 0;
      calloutShown = false;
      animStart = performance.now();
      animFrame = requestAnimationFrame(stepAnimation);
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
