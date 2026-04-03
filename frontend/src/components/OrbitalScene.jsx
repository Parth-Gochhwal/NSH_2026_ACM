/**
 * OrbitalScene – Three.js powered orbital visualization.
 *
 * Renders:
 *   - Procedural Earth sphere with atmosphere glow
 *   - Satellite instances (InstancedMesh, up to 50)
 *   - Debris cloud (InstancedMesh, up to 10k+ objects)
 *   - Orbit trail lines
 *   - Click raycasting for satellite selection
 *   - Smooth orbit camera controls
 *
 * Performance targets: 60 FPS with 50 sats + 10,000 debris
 */

import React, { useEffect, useRef, useCallback } from 'react';
import * as THREE from 'three';

const R_EARTH = 6378.137;
const SCALE = 1 / R_EARTH; // Normalize so Earth radius = 1

// Color palette
const COLORS = {
  earthDay: 0x1a3a5c,
  earthNight: 0x0a1628,
  atmosphere: 0x00d4ff,
  satellite: {
    NOMINAL: 0x00e676,
    MANEUVERING: 0x4a9eff,
    DRIFTING: 0xffd740,
    EOL: 0xff9100,
    DEORBITED: 0x5a6478,
  },
  debris: 0x3a4562,
  debrisWarn: 0xffd740,
  orbit: 0x1a2a42,
  selected: 0x00d4ff,
  conjunction: 0xff3d5a,
};

export default function OrbitalScene({ data, selectedId, onSelect }) {
  const mountRef = useRef(null);
  const sceneRef = useRef(null);
  const rendererRef = useRef(null);
  const cameraRef = useRef(null);
  const frameRef = useRef(null);
  const satMeshRef = useRef(null);
  const debrisMeshRef = useRef(null);
  const satDataRef = useRef([]);
  const mouseRef = useRef({ x: 0, y: 0, isDown: false, moved: false });
  const cameraStateRef = useRef({
    theta: Math.PI / 4,
    phi: Math.PI / 3,
    distance: 4.0,
    target: new THREE.Vector3(0, 0, 0),
  });

  // Initialize Three.js scene
  useEffect(() => {
    const mount = mountRef.current;
    if (!mount) return;

    // Renderer
    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      powerPreference: 'high-performance',
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(mount.clientWidth, mount.clientHeight);
    renderer.setClearColor(0x030508, 1);
    renderer.sortObjects = true;
    mount.appendChild(renderer.domElement);
    rendererRef.current = renderer;

    // Scene
    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x030508, 0.08);
    sceneRef.current = scene;

    // Camera
    const camera = new THREE.PerspectiveCamera(
      50,
      mount.clientWidth / mount.clientHeight,
      0.01,
      100
    );
    camera.position.set(2.5, 2, 2.5);
    camera.lookAt(0, 0, 0);
    cameraRef.current = camera;

    // Lighting
    const ambient = new THREE.AmbientLight(0x334466, 0.6);
    scene.add(ambient);

    const sun = new THREE.DirectionalLight(0xffeedd, 1.2);
    sun.position.set(5, 3, 4);
    scene.add(sun);

    const rim = new THREE.DirectionalLight(0x4488cc, 0.3);
    rim.position.set(-3, -1, -2);
    scene.add(rim);

    // ─── Earth ───
    const earthGeo = new THREE.SphereGeometry(1, 64, 48);
    const earthMat = new THREE.MeshPhongMaterial({
      color: COLORS.earthDay,
      emissive: COLORS.earthNight,
      emissiveIntensity: 0.15,
      shininess: 25,
      specular: 0x222244,
    });
    const earth = new THREE.Mesh(earthGeo, earthMat);
    scene.add(earth);

    // Grid lines on Earth (latitude/longitude)
    const gridMat = new THREE.LineBasicMaterial({
      color: 0x1a2a42,
      transparent: true,
      opacity: 0.2,
    });

    // Latitude lines
    for (let lat = -60; lat <= 60; lat += 30) {
      const r = Math.cos((lat * Math.PI) / 180);
      const y = Math.sin((lat * Math.PI) / 180);
      const pts = [];
      for (let i = 0; i <= 64; i++) {
        const angle = (i / 64) * Math.PI * 2;
        pts.push(new THREE.Vector3(
          r * Math.cos(angle) * 1.002,
          y * 1.002,
          r * Math.sin(angle) * 1.002
        ));
      }
      const geo = new THREE.BufferGeometry().setFromPoints(pts);
      scene.add(new THREE.Line(geo, gridMat));
    }

    // Longitude lines
    for (let lon = 0; lon < 360; lon += 30) {
      const pts = [];
      for (let i = 0; i <= 64; i++) {
        const lat = ((i / 64) * Math.PI) - Math.PI / 2;
        const r = Math.cos(lat);
        const y = Math.sin(lat);
        const lonRad = (lon * Math.PI) / 180;
        pts.push(new THREE.Vector3(
          r * Math.cos(lonRad) * 1.002,
          y * 1.002,
          r * Math.sin(lonRad) * 1.002
        ));
      }
      const geo = new THREE.BufferGeometry().setFromPoints(pts);
      scene.add(new THREE.Line(geo, gridMat));
    }

    // Atmosphere glow
    const atmoGeo = new THREE.SphereGeometry(1.02, 48, 36);
    const atmoMat = new THREE.MeshBasicMaterial({
      color: COLORS.atmosphere,
      transparent: true,
      opacity: 0.06,
      side: THREE.BackSide,
    });
    scene.add(new THREE.Mesh(atmoGeo, atmoMat));

    // Outer glow
    const glowGeo = new THREE.SphereGeometry(1.08, 32, 24);
    const glowMat = new THREE.MeshBasicMaterial({
      color: COLORS.atmosphere,
      transparent: true,
      opacity: 0.02,
      side: THREE.BackSide,
    });
    scene.add(new THREE.Mesh(glowGeo, glowMat));

    // ─── Satellites (InstancedMesh) ───
    const satGeo = new THREE.OctahedronGeometry(0.012, 1);
    const satMat = new THREE.MeshPhongMaterial({
      color: 0x00e676,
      emissive: 0x00e676,
      emissiveIntensity: 0.5,
      shininess: 80,
    });
    const satMesh = new THREE.InstancedMesh(satGeo, satMat, 60);
    satMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    satMesh.count = 0;
    scene.add(satMesh);
    satMeshRef.current = satMesh;

    // ─── Debris Cloud (InstancedMesh — 10k+ points) ───
    const debGeo = new THREE.SphereGeometry(0.003, 3, 2);
    const debMat = new THREE.MeshBasicMaterial({
      color: COLORS.debris,
      transparent: true,
      opacity: 0.35,
    });
    const debMesh = new THREE.InstancedMesh(debGeo, debMat, 12000);
    debMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    debMesh.count = 0;
    scene.add(debMesh);
    debrisMeshRef.current = debMesh;

    // Stars background
    const starGeo = new THREE.BufferGeometry();
    const starPositions = new Float32Array(3000 * 3);
    for (let i = 0; i < 3000; i++) {
      const dir = new THREE.Vector3(
        Math.random() - 0.5,
        Math.random() - 0.5,
        Math.random() - 0.5
      ).normalize().multiplyScalar(40 + Math.random() * 40);
      starPositions[i * 3] = dir.x;
      starPositions[i * 3 + 1] = dir.y;
      starPositions[i * 3 + 2] = dir.z;
    }
    starGeo.setAttribute('position', new THREE.BufferAttribute(starPositions, 3));
    const starMat = new THREE.PointsMaterial({
      color: 0x8899bb,
      size: 0.08,
      sizeAttenuation: true,
      transparent: true,
      opacity: 0.6,
    });
    scene.add(new THREE.Points(starGeo, starMat));

    // ─── Camera Controls ───
    const onMouseDown = (e) => {
      mouseRef.current.isDown = true;
      mouseRef.current.moved = false;
      mouseRef.current.x = e.clientX;
      mouseRef.current.y = e.clientY;
    };

    const onMouseMove = (e) => {
      if (!mouseRef.current.isDown) return;
      const dx = e.clientX - mouseRef.current.x;
      const dy = e.clientY - mouseRef.current.y;
      if (Math.abs(dx) > 2 || Math.abs(dy) > 2) mouseRef.current.moved = true;
      const cs = cameraStateRef.current;
      cs.theta -= dx * 0.005;
      cs.phi = Math.max(0.1, Math.min(Math.PI - 0.1, cs.phi - dy * 0.005));
      mouseRef.current.x = e.clientX;
      mouseRef.current.y = e.clientY;
    };

    const onMouseUp = (e) => {
      if (!mouseRef.current.moved) {
        // Click — raycast for satellite selection
        handleClick(e);
      }
      mouseRef.current.isDown = false;
    };

    const onWheel = (e) => {
      e.preventDefault();
      const cs = cameraStateRef.current;
      cs.distance = Math.max(1.5, Math.min(20, cs.distance + e.deltaY * 0.002));
    };

    const canvas = renderer.domElement;
    canvas.addEventListener('mousedown', onMouseDown);
    canvas.addEventListener('mousemove', onMouseMove);
    canvas.addEventListener('mouseup', onMouseUp);
    canvas.addEventListener('wheel', onWheel, { passive: false });

    // Touch support
    canvas.addEventListener('touchstart', (e) => {
      if (e.touches.length === 1) {
        mouseRef.current.isDown = true;
        mouseRef.current.moved = false;
        mouseRef.current.x = e.touches[0].clientX;
        mouseRef.current.y = e.touches[0].clientY;
      }
    });
    canvas.addEventListener('touchmove', (e) => {
      if (e.touches.length === 1 && mouseRef.current.isDown) {
        const dx = e.touches[0].clientX - mouseRef.current.x;
        const dy = e.touches[0].clientY - mouseRef.current.y;
        if (Math.abs(dx) > 2 || Math.abs(dy) > 2) mouseRef.current.moved = true;
        const cs = cameraStateRef.current;
        cs.theta -= dx * 0.005;
        cs.phi = Math.max(0.1, Math.min(Math.PI - 0.1, cs.phi - dy * 0.005));
        mouseRef.current.x = e.touches[0].clientX;
        mouseRef.current.y = e.touches[0].clientY;
      }
    });
    canvas.addEventListener('touchend', () => { mouseRef.current.isDown = false; });

    // Resize handler
    const onResize = () => {
      const w = mount.clientWidth;
      const h = mount.clientHeight;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener('resize', onResize);

    // Animation loop
    const dummy = new THREE.Object3D();
    const tempColor = new THREE.Color();

    const animate = () => {
      frameRef.current = requestAnimationFrame(animate);

      // Update camera from orbit controls state
      const cs = cameraStateRef.current;
      camera.position.set(
        cs.distance * Math.sin(cs.phi) * Math.cos(cs.theta),
        cs.distance * Math.cos(cs.phi),
        cs.distance * Math.sin(cs.phi) * Math.sin(cs.theta)
      );
      camera.lookAt(cs.target);

      // Slow Earth rotation
      earth.rotation.y += 0.0003;

      renderer.render(scene, camera);
    };

    animate();

    // Click handler (raycast)
    function handleClick(e) {
      const rect = renderer.domElement.getBoundingClientRect();
      const ndcX = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      const ndcY = -((e.clientY - rect.top) / rect.height) * 2 + 1;

      const raycaster = new THREE.Raycaster();
      raycaster.setFromCamera(new THREE.Vector2(ndcX, ndcY), camera);
      raycaster.params.Line = { threshold: 0.02 };

      // Check satellite intersections
      if (satMeshRef.current && satMeshRef.current.count > 0) {
        const intersects = raycaster.intersectObject(satMeshRef.current);
        if (intersects.length > 0) {
          const idx = intersects[0].instanceId;
          const sats = satDataRef.current;
          if (idx < sats.length) {
            onSelect?.(sats[idx].id);
            return;
          }
        }
      }
      // Click on empty space — deselect
      onSelect?.(null);
    }

    return () => {
      cancelAnimationFrame(frameRef.current);
      canvas.removeEventListener('mousedown', onMouseDown);
      canvas.removeEventListener('mousemove', onMouseMove);
      canvas.removeEventListener('mouseup', onMouseUp);
      canvas.removeEventListener('wheel', onWheel);
      window.removeEventListener('resize', onResize);
      renderer.dispose();
      mount.removeChild(renderer.domElement);
    };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  // Update satellite and debris positions when data changes
  useEffect(() => {
    if (!data) return;

    const satMesh = satMeshRef.current;
    const debMesh = debrisMeshRef.current;
    if (!satMesh || !debMesh) return;

    const dummy = new THREE.Object3D();
    const tempColor = new THREE.Color();

    // Update satellites
    if (data.satellites && data.satellites.length > 0) {
      satDataRef.current = data.satellites;
      satMesh.count = data.satellites.length;

      // Allocate color buffer if needed
      if (!satMesh.instanceColor) {
        satMesh.instanceColor = new THREE.InstancedBufferAttribute(
          new Float32Array(60 * 3), 3
        );
      }

      for (let i = 0; i < data.satellites.length; i++) {
        const sat = data.satellites[i];
        const pos = sat.pos; // ECI [x, y, z] in km

        dummy.position.set(
          pos[0] * SCALE,
          pos[2] * SCALE,  // Z → Y (ECI Z is up, Three.js Y is up)
          pos[1] * SCALE   // Y → Z
        );

        // Scale selected satellite larger
        const isSelected = sat.id === selectedId;
        const s = isSelected ? 2.0 : 1.0;
        dummy.scale.set(s, s, s);
        dummy.updateMatrix();
        satMesh.setMatrixAt(i, dummy.matrix);

        // Color based on status
        const statusColor = COLORS.satellite[sat.status] || COLORS.satellite.NOMINAL;
        const color = isSelected ? COLORS.selected : statusColor;
        tempColor.set(color);
        satMesh.setColorAt(i, tempColor);
      }

      satMesh.instanceMatrix.needsUpdate = true;
      if (satMesh.instanceColor) satMesh.instanceColor.needsUpdate = true;
    }

    // Update debris cloud
    if (data.debris_positions && data.debris_positions.length > 0) {
      const debCount = data.debris_count || (data.debris_positions.length / 3);
      debMesh.count = Math.min(debCount, 12000);

      for (let i = 0; i < debMesh.count; i++) {
        const x = data.debris_positions[i * 3] * SCALE;
        const y = data.debris_positions[i * 3 + 1] * SCALE;
        const z = data.debris_positions[i * 3 + 2] * SCALE;

        dummy.position.set(x, z, y);  // ECI→Three.js coordinate swap
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();
        debMesh.setMatrixAt(i, dummy.matrix);
      }

      debMesh.instanceMatrix.needsUpdate = true;
    }
  }, [data, selectedId]);

  return <div ref={mountRef} className="three-canvas-container" />;
}
