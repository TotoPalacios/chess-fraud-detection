/* Museum-grade 3D Starting Chessboard Hero for FairPlay Studio (Cheat Meter).
   Uses vendored Three.js (offline file:// & GitHub Pages safe, zero runtime CDN fetches).
   32 legal Staunton pieces: a1 dark / h1 light, White Queen d1, White King e1, e2 empty,
   and ONLY the e3 pawn crafted from translucent surgical crimson ruby glass.
   Non-interactive centerpiece with subtle passive scroll-linked camera pitch and dynamic SVG callout. */

(function () {
  "use strict";

  function buildLathe(THREE, pts, segs) {
    const v2 = pts.map(([r, y]) => new THREE.Vector2(r, y));
    const geo = new THREE.LatheGeometry(v2, segs || 36);
    geo.computeVertexNormals();
    return geo;
  }

  function makePieceGeometries(THREE) {
    // 1. Pawn
    const pawn = buildLathe(THREE, [
      [0.0, 0.0], [0.34, 0.0], [0.34, 0.07], [0.29, 0.13],
      [0.24, 0.18], [0.16, 0.42], [0.13, 0.62], [0.19, 0.66],
      [0.12, 0.72], [0.19, 0.84], [0.17, 0.94], [0.09, 1.01], [0.0, 1.03]
    ], 36);

    // 2. Rook (turned body + crenellated crown merged conceptually via group helper)
    const rookBase = buildLathe(THREE, [
      [0.0, 0.0], [0.37, 0.0], [0.37, 0.08], [0.32, 0.15],
      [0.26, 0.22], [0.20, 0.56], [0.18, 0.88], [0.26, 0.96],
      [0.27, 1.12], [0.21, 1.12], [0.20, 1.06], [0.0, 1.06]
    ], 36);

    // 3. Bishop
    const bishop = buildLathe(THREE, [
      [0.0, 0.0], [0.37, 0.0], [0.37, 0.08], [0.31, 0.15],
      [0.24, 0.22], [0.16, 0.58], [0.14, 0.86], [0.22, 0.92],
      [0.14, 0.98], [0.22, 1.14], [0.18, 1.30], [0.07, 1.41],
      [0.08, 1.47], [0.0, 1.50]
    ], 36);

    // 4. Queen
    const queen = buildLathe(THREE, [
      [0.0, 0.0], [0.40, 0.0], [0.40, 0.09], [0.34, 0.16],
      [0.27, 0.24], [0.18, 0.66], [0.15, 1.06], [0.24, 1.14],
      [0.16, 1.22], [0.27, 1.44], [0.21, 1.50], [0.11, 1.55],
      [0.09, 1.64], [0.0, 1.67]
    ], 40);

    // 5. King
    const king = buildLathe(THREE, [
      [0.0, 0.0], [0.42, 0.0], [0.42, 0.09], [0.36, 0.17],
      [0.29, 0.26], [0.19, 0.72], [0.16, 1.16], [0.26, 1.24],
      [0.18, 1.32], [0.27, 1.54], [0.20, 1.62], [0.10, 1.66], [0.0, 1.68]
    ], 40);

    // 6. Knight pedestal + sculpted Staunton horse silhouette
    const knightBase = buildLathe(THREE, [
      [0.0, 0.0], [0.37, 0.0], [0.37, 0.08], [0.32, 0.15],
      [0.26, 0.22], [0.22, 0.34], [0.0, 0.34]
    ], 32);

    const kShape = new THREE.Shape();
    kShape.moveTo(-0.18, 0.30);
    kShape.lineTo(0.20, 0.30);
    kShape.quadraticCurveTo(0.24, 0.58, 0.14, 0.84);
    kShape.quadraticCurveTo(0.28, 0.82, 0.28, 0.94);
    kShape.lineTo(0.18, 1.04);
    kShape.quadraticCurveTo(0.10, 1.24, -0.02, 1.32);
    kShape.lineTo(-0.08, 1.22);
    kShape.quadraticCurveTo(-0.24, 1.06, -0.22, 0.72);
    kShape.quadraticCurveTo(-0.20, 0.48, -0.18, 0.30);

    const knightHead = new THREE.ExtrudeGeometry(kShape, {
      depth: 0.20,
      bevelEnabled: true,
      bevelThickness: 0.05,
      bevelSize: 0.045,
      bevelSegments: 4
    });
    knightHead.translate(0, 0, -0.10);
    knightHead.computeVertexNormals();

    const crossV = new THREE.BoxGeometry(0.075, 0.24, 0.075);
    const crossH = new THREE.BoxGeometry(0.20, 0.07, 0.075);
    const merlon = new THREE.BoxGeometry(0.11, 0.11, 0.10);

    return { pawn, rookBase, bishop, queen, king, knightBase, knightHead, crossV, crossH, merlon };
  }

  function buildPieceMesh(THREE, type, mat, geos, isWhite) {
    const g = new THREE.Group();
    if (type === "P") {
      const m = new THREE.Mesh(geos.pawn, mat);
      m.castShadow = true;
      m.receiveShadow = true;
      g.add(m);
    } else if (type === "R") {
      const m = new THREE.Mesh(geos.rookBase, mat);
      m.castShadow = true;
      m.receiveShadow = true;
      g.add(m);
      for (let i = 0; i < 6; i++) {
        const ang = (i / 6) * Math.PI * 2;
        const c = new THREE.Mesh(geos.merlon, mat);
        c.position.set(Math.cos(ang) * 0.21, 1.15, Math.sin(ang) * 0.21);
        c.rotation.y = -ang;
        c.castShadow = true;
        g.add(c);
      }
    } else if (type === "B") {
      const m = new THREE.Mesh(geos.bishop, mat);
      m.castShadow = true;
      m.receiveShadow = true;
      g.add(m);
    } else if (type === "Q") {
      const m = new THREE.Mesh(geos.queen, mat);
      m.castShadow = true;
      m.receiveShadow = true;
      g.add(m);
    } else if (type === "K") {
      const m = new THREE.Mesh(geos.king, mat);
      m.castShadow = true;
      m.receiveShadow = true;
      g.add(m);
      const cv = new THREE.Mesh(geos.crossV, mat);
      cv.position.y = 1.78;
      const ch = new THREE.Mesh(geos.crossH, mat);
      ch.position.y = 1.81;
      g.add(cv, ch);
    } else if (type === "N") {
      const base = new THREE.Mesh(geos.knightBase, mat);
      const head = new THREE.Mesh(geos.knightHead, mat);
      base.castShadow = true;
      base.receiveShadow = true;
      head.castShadow = true;
      head.receiveShadow = true;
      // Rotate knight to face across the board cleanly
      head.rotation.y = isWhite ? Math.PI * 0.5 : -Math.PI * 0.5;
      g.add(base, head);
    }
    return g;
  }

  function createHeroChessboard(opts) {
    const container = opts.container;
    const canvas = opts.canvas;
    const leaderSvg = opts.leaderSvg;
    const calloutLabel = opts.calloutLabel;
    if (!container || !canvas || !window.THREE) return null;

    const THREE = window.THREE;
    let renderer;
    try {
      renderer = new THREE.WebGLRenderer({
        canvas,
        antialias: true,
        alpha: true,
        powerPreference: "high-performance"
      });
    } catch (_err) {
      return null;
    }

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.shadowMap.autoUpdate = false;
    renderer.shadowMap.needsUpdate = true;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(31, 1.3, 0.1, 100);

    // Subtle three-quarter front elevation framing all 32 pieces & full board cleanly
    const baseCamPos = new THREE.Vector3(4.8, 7.6, 13.4);
    const baseLookAt = new THREE.Vector3(-0.1, 0.35, 0.25);
    camera.position.copy(baseCamPos);
    camera.lookAt(baseLookAt);

    // Studio PBR lighting + Chess.com diagonal forest-green rim accent
    const hemi = new THREE.HemisphereLight(0xf4f3ef, 0x0b0d0e, 0.55);
    scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xf6f4ee, 1.35);
    keyLight.position.set(-6.5, 11.0, 7.5);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.width = 1024;
    keyLight.shadow.mapSize.height = 1024;
    keyLight.shadow.camera.near = 2;
    keyLight.shadow.camera.far = 26;
    const sc = 6.5;
    keyLight.shadow.camera.left = -sc;
    keyLight.shadow.camera.right = sc;
    keyLight.shadow.camera.top = sc;
    keyLight.shadow.camera.bottom = -sc;
    keyLight.shadow.bias = -0.0008;
    scene.add(keyLight);

    const greenRimLight = new THREE.DirectionalLight(0x4e7837, 0.85);
    greenRimLight.position.set(8.5, 5.5, -6.5);
    scene.add(greenRimLight);

    const frontFill = new THREE.DirectionalLight(0xd8d6cf, 0.35);
    frontFill.position.set(3.0, 2.5, 9.0);
    scene.add(frontFill);

    // Board & piece materials (theme-adaptive)
    const darkSqMat = new THREE.MeshPhysicalMaterial({
      color: 0x0e1012,
      roughness: 0.34,
      metalness: 0.18,
      clearcoat: 0.45,
      clearcoatRoughness: 0.25
    });
    const lightSqMat = new THREE.MeshPhysicalMaterial({
      color: 0x1c2023,
      roughness: 0.30,
      metalness: 0.14,
      clearcoat: 0.55,
      clearcoatRoughness: 0.22
    });
    const frameMat = new THREE.MeshPhysicalMaterial({
      color: 0x090a0c,
      roughness: 0.42,
      metalness: 0.28,
      clearcoat: 0.35
    });

    const whitePieceMat = new THREE.MeshPhysicalMaterial({
      color: 0xe7e4dc,
      roughness: 0.38,
      metalness: 0.04,
      clearcoat: 0.22,
      clearcoatRoughness: 0.35
    });
    const blackPieceMat = new THREE.MeshPhysicalMaterial({
      color: 0x2a2d30,
      roughness: 0.34,
      metalness: 0.24,
      clearcoat: 0.32,
      clearcoatRoughness: 0.28
    });
    const crimsonPawnMat = new THREE.MeshPhysicalMaterial({
      color: 0xdc2626,
      emissive: 0x991111,
      emissiveIntensity: 0.48,
      roughness: 0.09,
      metalness: 0.08,
      clearcoat: 1.0,
      clearcoatRoughness: 0.06,
      transparent: true,
      opacity: 0.88
    });

    // Build 8x8 board (a1 dark, h1 light)
    const SQ = 1.0;
    const boardGroup = new THREE.Group();
    scene.add(boardGroup);

    const frameGeo = new THREE.BoxGeometry(8.56, 0.28, 8.56);
    const frameMesh = new THREE.Mesh(frameGeo, frameMat);
    frameMesh.position.y = -0.15;
    frameMesh.receiveShadow = true;
    boardGroup.add(frameMesh);

    const sqGeo = new THREE.BoxGeometry(SQ * 0.992, 0.06, SQ * 0.992);
    for (let file = 0; file < 8; file++) {
      for (let rank = 0; rank < 8; rank++) {
        const isLight = (file + rank) % 2 === 1;
        const sq = new THREE.Mesh(sqGeo, isLight ? lightSqMat : darkSqMat);
        sq.position.set((file - 3.5) * SQ, -0.02, (3.5 - rank) * SQ);
        sq.receiveShadow = true;
        boardGroup.add(sq);
      }
    }

    // Place all 32 legal pieces (White rank 0/1, e2 empty -> e3 crimson pawn; Black rank 6/7)
    const geos = makePieceGeometries(THREE);
    const backRank = ["R", "N", "B", "Q", "K", "B", "N", "R"];
    const pieceScale = 0.84;

    function squarePos(file, rank) {
      return [(file - 3.5) * SQ, 0.01, (3.5 - rank) * SQ];
    }

    // White back rank (d1=Queen, e1=King)
    for (let f = 0; f < 8; f++) {
      const m = buildPieceMesh(THREE, backRank[f], whitePieceMat, geos, true);
      const [x, y, z] = squarePos(f, 0);
      m.position.set(x, y, z);
      m.scale.setScalar(pieceScale);
      boardGroup.add(m);
    }

    // White pawns (a2..d2, f2..h2; e2 empty)
    for (let f = 0; f < 8; f++) {
      if (f === 4) continue;
      const m = buildPieceMesh(THREE, "P", whitePieceMat, geos, true);
      const [x, y, z] = squarePos(f, 1);
      m.position.set(x, y, z);
      m.scale.setScalar(pieceScale);
      boardGroup.add(m);
    }

    // Single anomaly: crimson ruby glass pawn on e3 (file=4, rank=2)
    const crimsonPawn = buildPieceMesh(THREE, "P", crimsonPawnMat, geos, true);
    const [e3x, e3y, e3z] = squarePos(4, 2);
    crimsonPawn.position.set(e3x, e3y, e3z);
    crimsonPawn.scale.setScalar(pieceScale * 1.04);
    boardGroup.add(crimsonPawn);

    // Localized subtle crimson glow casting faint reflection on e3, d2, e1
    const crimsonLight = new THREE.PointLight(0xef4444, 1.45, 3.6, 1.8);
    crimsonLight.position.set(e3x, 0.65, e3z + 0.15);
    boardGroup.add(crimsonLight);

    // Subtle crimson reflection disc right on e3 square
    const e3GlowGeo = new THREE.CircleGeometry(0.42, 32);
    const e3GlowMat = new THREE.MeshBasicMaterial({
      color: 0xdc2626,
      transparent: true,
      opacity: 0.24,
      depthWrite: false
    });
    const e3Glow = new THREE.Mesh(e3GlowGeo, e3GlowMat);
    e3Glow.rotation.x = -Math.PI / 2;
    e3Glow.position.set(e3x, 0.015, e3z);
    boardGroup.add(e3Glow);

    // Black pawns (rank 6) & Black back rank (rank 7)
    for (let f = 0; f < 8; f++) {
      const p = buildPieceMesh(THREE, "P", blackPieceMat, geos, false);
      const [px, py, pz] = squarePos(f, 6);
      p.position.set(px, py, pz);
      p.scale.setScalar(pieceScale);
      boardGroup.add(p);

      const b = buildPieceMesh(THREE, backRank[f], blackPieceMat, geos, false);
      const [bx, by, bz] = squarePos(f, 7);
      b.position.set(bx, by, bz);
      b.scale.setScalar(pieceScale);
      boardGroup.add(b);
    }

    // Slight natural angle so board looks sculptural and architectural
    boardGroup.rotation.y = -0.26;

    function syncThemeMaterials() {
      const light = document.documentElement.getAttribute("data-theme") === "light";
      if (light) {
        darkSqMat.color.setHex(0x2d3035);
        lightSqMat.color.setHex(0xdddad1);
        frameMat.color.setHex(0x1f2226);
        whitePieceMat.color.setHex(0xfaf8f3);
        blackPieceMat.color.setHex(0x22252a);
        crimsonPawnMat.color.setHex(0xb91c1c);
        crimsonLight.intensity = 1.05;
        e3GlowMat.opacity = 0.20;
        hemi.intensity = 0.85;
      } else {
        darkSqMat.color.setHex(0x0d0f11);
        lightSqMat.color.setHex(0x1e2226);
        frameMat.color.setHex(0x08090b);
        whitePieceMat.color.setHex(0xe7e4dc);
        blackPieceMat.color.setHex(0x2a2d30);
        crimsonPawnMat.color.setHex(0xdc2626);
        crimsonLight.intensity = 1.45;
        e3GlowMat.opacity = 0.24;
        hemi.intensity = 0.55;
      }
    }
    syncThemeMaterials();

    const anchorWorld = new THREE.Vector3();
    let width = 760;
    let height = 560;
    let scrollTarget = 0;
    let scrollCur = 0;
    let rafId = 0;
    let active = false;
    let settling = false;

    function isReducedMotion() {
      return Boolean(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
    }

    function updateCalloutLeader() {
      if (!leaderSvg) return;
      anchorWorld.set(0, 0.92, 0);
      crimsonPawn.localToWorld(anchorWorld);
      anchorWorld.project(camera);

      const px = (anchorWorld.x * 0.5 + 0.5) * width;
      const py = (-anchorWorld.y * 0.5 + 0.5) * height;

      // 45-degree elbow up-right into crisp horizontal hairline
      const elbowX = Math.min(width - 196, px + 46);
      const elbowY = Math.max(44, py - 46);
      const endX = Math.min(width - 14, elbowX + 178);
      const light = document.documentElement.getAttribute("data-theme") === "light";
      const lineStroke = light ? "rgba(185, 28, 28, 0.72)" : "rgba(239, 68, 68, 0.75)";
      const dotFill = light ? "#B91C1C" : "#EF4444";

      leaderSvg.setAttribute("viewBox", `0 0 ${width} ${height}`);
      leaderSvg.innerHTML = `
        <circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="3.2" fill="${dotFill}"/>
        <circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="7" fill="none" stroke="${lineStroke}" stroke-width="1" opacity="0.45"/>
        <polyline points="${px.toFixed(1)},${py.toFixed(1)} ${elbowX.toFixed(1)},${elbowY.toFixed(1)} ${endX.toFixed(1)},${elbowY.toFixed(1)}"
          fill="none" stroke="${lineStroke}" stroke-width="1"/>
      `;
      if (calloutLabel) {
        calloutLabel.style.left = `${Math.round(elbowX + 8)}px`;
        calloutLabel.style.top = `${Math.round(elbowY - 22)}px`;
      }
    }

    function renderFrame() {
      const reduced = isReducedMotion();
      if (!reduced) {
        scrollCur += (scrollTarget - scrollCur) * 0.14;
        camera.position.set(
          baseCamPos.x + scrollCur * 0.35,
          baseCamPos.y + scrollCur * 0.85,
          baseCamPos.z - scrollCur * 0.35
        );
      } else {
        camera.position.copy(baseCamPos);
      }
      camera.lookAt(baseLookAt);
      renderer.render(scene, camera);
      updateCalloutLeader();
    }

    function loop() {
      if (!active) {
        rafId = 0;
        settling = false;
        return;
      }
      renderFrame();
      if (!isReducedMotion() && Math.abs(scrollTarget - scrollCur) > 0.002) {
        rafId = requestAnimationFrame(loop);
      } else {
        scrollCur = scrollTarget;
        renderFrame();
        rafId = 0;
        settling = false;
      }
    }

    function requestRender() {
      if (!active) return;
      if (isReducedMotion()) {
        renderFrame();
        return;
      }
      if (!rafId) {
        settling = true;
        rafId = requestAnimationFrame(loop);
      }
    }

    function resize() {
      const rect = container.getBoundingClientRect();
      if (rect.width < 40 || rect.height < 40) return;
      width = Math.round(rect.width);
      height = Math.round(rect.height);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      renderer.setSize(width, height, false);
      renderer.shadowMap.needsUpdate = true;
      renderFrame();
    }

    function setActive(isOn) {
      active = Boolean(isOn);
      if (active) {
        resize();
      } else if (rafId) {
        cancelAnimationFrame(rafId);
        rafId = 0;
        settling = false;
      }
    }

    window.addEventListener("scroll", () => {
      if (!active) return;
      const maxS = Math.max(1, window.innerHeight);
      scrollTarget = Math.max(0, Math.min(1, window.scrollY / maxS));
      requestRender();
    }, { passive: true });

    const ro = new ResizeObserver(resize);
    ro.observe(container);

    const mo = new MutationObserver(() => {
      syncThemeMaterials();
      if (active) {
        renderer.shadowMap.needsUpdate = true;
        renderFrame();
      }
    });
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

    container.classList.add("is-ready");
    return { setActive, resize };
  }

  window.FairPlayHeroBoard = { create: createHeroChessboard };
})();
