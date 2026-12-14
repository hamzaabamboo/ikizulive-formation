import { useCallback, useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type {
  DancerObservation,
  FormationDocument,
  Member,
} from "@shared/schema/formation.ts";
import {
  resolveMemberId,
  type StageBounds,
  type TrailSample,
} from "../lib/formationLookup";
import { createMannequinGeometries, disposeMannequinGeometries } from "../lib/mannequin3d";
import {
  createDancerRig,
  disposeRig,
  updateDancerRig,
  type DancerRig,
  type SharedRigGeometries,
} from "../lib/dancerRig3d";
import { presentationDancers } from "../lib/stablePose";
import { buildStageFloor, disposeGroupResources } from "../lib/stageFloor3d";
import { token } from "../lib/theme";
import { ORBIT_KEY_MOVES, orbitCamera, type OrbitMove } from "../lib/cameraOrbit";
import { STAGE_FOV_DEG } from "../lib/cameraFit";
import {
  REFIT_PRESETS,
  computePresetTween as computePresetTweenFor,
  type CameraTween,
} from "../lib/cameraPresets";
import { CameraToolbar, type CameraPreset } from "./CameraToolbar";

interface Stage3DProps {
  doc: FormationDocument;
  stageBounds: StageBounds;
  dancers: DancerObservation[];
  timeSec: number;
  trailsByTrack: Map<number, TrailSample[]>;
  memberById: Map<string, Member>;
  focusMemberId: string | null;
  selectedTrackId: number | null;
  mirror: boolean;
  active?: boolean;
  onSelectTrack: (trackId: number | null) => void;
  className?: string;
}

const TMP_DELTA = new THREE.Vector3();

export function Stage3D({
  doc,
  stageBounds,
  dancers,
  timeSec,
  trailsByTrack,
  memberById,
  focusMemberId,
  selectedTrackId,
  mirror,
  active = true,
  onSelectTrack,
  className = "",
}: Stage3DProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [activePreset, setActivePreset] = useState<CameraPreset>("iso");

  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const keyLightRef = useRef<THREE.DirectionalLight | null>(null);
  const stageGroupRef = useRef<THREE.Group | null>(null);
  const dancersGroupRef = useRef<THREE.Group | null>(null);
  const trailsGroupRef = useRef<THREE.Group | null>(null);
  const rigsRef = useRef<Map<number, DancerRig>>(new Map());
  const cameraTweenRef = useRef<CameraTween | null>(null);
  const presetLockedRef = useRef<CameraPreset | null>("iso");

  const sharedGeosRef = useRef<SharedRigGeometries | null>(null);

  const onSelectTrackRef = useRef(onSelectTrack);
  onSelectTrackRef.current = onSelectTrack;

  const latestFrameDataRef = useRef({
    dancers,
    doc,
    focusMemberId,
    mirror,
    stageBounds,
  });
  latestFrameDataRef.current = {
    dancers,
    doc,
    focusMemberId,
    mirror,
    stageBounds,
  };

  const computePresetTween = useCallback(
    (preset: CameraPreset, aspect = cameraRef.current?.aspect ?? 1.6): CameraTween =>
      computePresetTweenFor(preset, aspect, latestFrameDataRef.current),
    [],
  );

  const handleSelectPreset = useCallback(
    (preset: CameraPreset) => {
      setActivePreset(preset);
      presetLockedRef.current = preset;
      cameraTweenRef.current = computePresetTween(preset);
    },
    [computePresetTween],
  );

  const orbit = useCallback((move: OrbitMove) => {
    const camera = cameraRef.current;
    const controls = controlsRef.current;
    if (!camera || !controls) return;
    cameraTweenRef.current = null;
    presetLockedRef.current = null;
    orbitCamera(camera, controls, move);
  }, []);

  const handleOrbitKey = (e: React.KeyboardEvent<HTMLDivElement>) => {
    const move = ORBIT_KEY_MOVES[e.key];
    if (!move) return;
    e.preventDefault();
    orbit(move);
  };

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(token("--color-ink"));
    scene.fog = new THREE.Fog(token("--color-ink"), 34, 90);

    const rect = container.getBoundingClientRect();
    const width = Math.max(1, rect.width);
    const height = Math.max(1, rect.height);

    const camera = new THREE.PerspectiveCamera(STAGE_FOV_DEG, width / height, 0.1, 120);
    const initial = computePresetTween("iso", width / height);
    camera.position.copy(initial.pos);

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      powerPreference: "high-performance",
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height, false);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.06;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.domElement.style.width = "100%";
    renderer.domElement.style.height = "100%";
    renderer.domElement.style.display = "block";
    renderer.domElement.style.touchAction = "none";
    container.appendChild(renderer.domElement);

    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.copy(initial.target);
    controls.enableDamping = !reducedMotion;
    controls.dampingFactor = 0.08;
    controls.minDistance = 2.0;
    controls.maxDistance = 48;
    controls.minPolarAngle = 0.05;
    controls.maxPolarAngle = Math.PI * 0.485;
    controls.update();

    const onControlStart = () => {
      cameraTweenRef.current = null;
      presetLockedRef.current = null;
    };
    controls.addEventListener("start", onControlStart);

    const ambientLight = new THREE.AmbientLight(token("--color-fg"), 0.52);
    const hemiLight = new THREE.HemisphereLight(token("--color-fg"), token("--color-ink"), 0.62);
    const keyLight = new THREE.DirectionalLight(token("--color-fg"), 1.45);
    keyLight.position.set(4.5, 11, 5.5);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(2048, 2048);
    keyLight.shadow.camera.near = 1;
    keyLight.shadow.camera.far = 28;
    keyLight.shadow.bias = -0.0004;
    keyLight.shadow.normalBias = 0.02;

    const rimLight = new THREE.DirectionalLight(token("--color-soft"), 0.4);
    rimLight.position.set(-6, 5, -8);
    const fillLight = new THREE.DirectionalLight(token("--color-soft"), 0.34);
    fillLight.position.set(0, 3, 9);
    scene.add(
      ambientLight,
      hemiLight,
      keyLight,
      keyLight.target,
      rimLight,
      fillLight,
    );

    const stageGroup = new THREE.Group();
    const dancersGroup = new THREE.Group();
    const trailsGroup = new THREE.Group();
    scene.add(stageGroup, trailsGroup, dancersGroup);

    const shadowGeo = new THREE.CircleGeometry(1, 24);
    shadowGeo.rotateX(-Math.PI / 2);
    const ringGeo = new THREE.RingGeometry(0.32, 0.4, 32);
    ringGeo.rotateX(-Math.PI / 2);
    const dropLineGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0, 0),
      new THREE.Vector3(0, 1, 0),
    ]);

    sharedGeosRef.current = {
      mannequin: createMannequinGeometries(),
      shadow: shadowGeo,
      ring: ringGeo,
      dropLine: dropLineGeo,
    };

    sceneRef.current = scene;
    cameraRef.current = camera;
    controlsRef.current = controls;
    rendererRef.current = renderer;
    keyLightRef.current = keyLight;
    stageGroupRef.current = stageGroup;
    dancersGroupRef.current = dancersGroup;
    trailsGroupRef.current = trailsGroup;

    const raycaster = new THREE.Raycaster();
    const pointerNdc = new THREE.Vector2();
    let downX = 0;
    let downY = 0;

    const onPointerDown = (e: PointerEvent) => {
      downX = e.clientX;
      downY = e.clientY;
    };

    const onPointerUp = (e: PointerEvent) => {
      if (Math.hypot(e.clientX - downX, e.clientY - downY) > 5) return;
      const domRect = renderer.domElement.getBoundingClientRect();
      if (domRect.width <= 0 || domRect.height <= 0) return;

      pointerNdc.x = ((e.clientX - domRect.left) / domRect.width) * 2 - 1;
      pointerNdc.y = -((e.clientY - domRect.top) / domRect.height) * 2 + 1;
      raycaster.setFromCamera(pointerNdc, camera);

      const hits = raycaster.intersectObjects(dancersGroup.children, true);
      let hitTrackId: number | null = null;
      for (const hit of hits) {
        const tid = hit.object.userData?.trackId;
        if (typeof tid === "number") {
          hitTrackId = tid;
          break;
        }
      }
      onSelectTrackRef.current(hitTrackId);
    };

    renderer.domElement.addEventListener("pointerdown", onPointerDown);
    renderer.domElement.addEventListener("pointerup", onPointerUp);

    let visible = width > 1 && height > 1;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const { width: rawW, height: rawH } = entry.contentRect;
        visible = rawW > 0 && rawH > 0;
        if (!visible) continue;
        camera.aspect = rawW / rawH;
        camera.updateProjectionMatrix();
        renderer.setSize(rawW, rawH, false);
        const locked = presetLockedRef.current;
        if (locked && REFIT_PRESETS.includes(locked)) {
          cameraTweenRef.current = computePresetTween(locked, camera.aspect);
        }
      }
    });
    ro.observe(container);

    let rafId = 0;
    let prevTime = performance.now();
    const animate = (now: number) => {
      const dt = Math.min(0.05, (now - prevTime) / 1000);
      prevTime = now;

      const tween = cameraTweenRef.current;
      if (tween) {
        const blend = reducedMotion ? 1 : 1 - Math.exp(-8.5 * dt);
        camera.position.lerp(tween.pos, blend);
        controls.target.lerp(tween.target, blend);
        if (
          camera.position.distanceTo(tween.pos) < 0.02 &&
          controls.target.distanceTo(tween.target) < 0.02
        ) {
          camera.position.copy(tween.pos);
          controls.target.copy(tween.target);
          cameraTweenRef.current = null;
        }
      }

      if (visible) {
        controls.update();
        renderer.render(scene, camera);
      }
      rafId = requestAnimationFrame(animate);
    };
    rafId = requestAnimationFrame(animate);

    const rigsMap = rigsRef.current;
    const sharedGeos = sharedGeosRef.current;

    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
      controls.removeEventListener("start", onControlStart);
      renderer.domElement.removeEventListener("pointerdown", onPointerDown);
      renderer.domElement.removeEventListener("pointerup", onPointerUp);
      controls.dispose();

      disposeGroupResources(stageGroup);

      for (const rig of rigsMap.values()) {
        disposeRig(rig);
      }
      rigsMap.clear();
      dancersGroup.clear();
      trailsGroup.clear();

      if (sharedGeos) {
        disposeMannequinGeometries(sharedGeos.mannequin);
        sharedGeos.shadow.dispose();
        sharedGeos.ring.dispose();
        sharedGeos.dropLine.dispose();
      }

      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
      sceneRef.current = null;
      cameraRef.current = null;
      controlsRef.current = null;
      rendererRef.current = null;
      keyLightRef.current = null;
      stageGroupRef.current = null;
      dancersGroupRef.current = null;
      trailsGroupRef.current = null;
      sharedGeosRef.current = null;
    };
  }, [computePresetTween]);

  useEffect(() => {
    const stageGroup = stageGroupRef.current;
    if (!stageGroup) return;

    const widthM = doc.stage.width_m || 10;
    const depthM = doc.stage.depth_m || 6;
    const stepM = doc.stage.numbering_step_m || 1;
    buildStageFloor(stageGroup, widthM, depthM, stepM, mirror);

    const keyLight = keyLightRef.current;
    if (keyLight) {
      keyLight.target.position.set(0, 0, -depthM / 2);
      keyLight.target.updateMatrixWorld();
      const padX = widthM / 2 + 1.8;
      const padZ = depthM / 2 + 2.5;
      keyLight.shadow.camera.left = -padX;
      keyLight.shadow.camera.right = padX;
      keyLight.shadow.camera.top = padZ;
      keyLight.shadow.camera.bottom = -padZ;
      keyLight.shadow.camera.updateProjectionMatrix();
    }
  }, [doc.stage.depth_m, doc.stage.numbering_step_m, doc.stage.width_m, mirror]);

  useEffect(() => {
    const dancersGroup = dancersGroupRef.current;
    const trailsGroup = trailsGroupRef.current;
    const geos = sharedGeosRef.current;
    if (!active || !dancersGroup || !trailsGroup || !geos) return;

    const getOrCreateRig = (trackId: number): DancerRig => {
      const existing = rigsRef.current.get(trackId);
      if (existing) return existing;
      const rig = createDancerRig(geos, trackId, dancersGroup, trailsGroup);
      rigsRef.current.set(trackId, rig);
      return rig;
    };

    for (const rig of rigsRef.current.values()) {
      rig.root.visible = false;
      rig.trailLine.visible = false;
    }

    const shown = presentationDancers(doc, timeSec, dancers);
    for (const dancer of shown.dancers) {
      if (dancer.visible === false) continue;
      const rig = getOrCreateRig(dancer.track_id);
      rig.root.visible = true;
      updateDancerRig(rig, {
        dancer,
        doc,
        poseTime: shown.poseTime,
        memberById,
        focusMemberId,
        selectedTrackId,
        mirror,
        stageBounds,
        trail: trailsByTrack.get(dancer.track_id),
      });
    }

    if (rigsRef.current.size > 48) {
      for (const [tid, rig] of rigsRef.current.entries()) {
        if (!rig.root.visible) {
          dancersGroup.remove(rig.root);
          trailsGroup.remove(rig.trailLine);
          disposeRig(rig);
          rigsRef.current.delete(tid);
        }
      }
    }
  }, [
    active,
    dancers,
    doc,
    timeSec,
    focusMemberId,
    memberById,
    mirror,
    selectedTrackId,
    stageBounds.minY,
    trailsByTrack,
  ]);

  const prevFocusMemberRef = useRef<string | null>(null);

  useEffect(() => {
    const focusChanged = prevFocusMemberRef.current !== focusMemberId;
    prevFocusMemberRef.current = focusMemberId;
    if (activePreset !== "focus") return;
    if (focusChanged) {
      cameraTweenRef.current = computePresetTween("focus");
      return;
    }
    if (!focusMemberId) return;
    const focusedDancer = dancers.find(
      (d) => resolveMemberId(d, doc.track_member_map) === focusMemberId,
    );
    const controls = controlsRef.current;
    if (!focusedDancer || !controls || cameraTweenRef.current) return;

    const sx = mirror ? -focusedDancer.x : focusedDancer.x;
    const sz = -(focusedDancer.y - stageBounds.minY);
    const sy = focusedDancer.z ?? 0;
    TMP_DELTA.set(
      sx - controls.target.x,
      sy + 0.9 - controls.target.y,
      sz - controls.target.z,
    );
    controls.target.set(sx, sy + 0.9, sz);
    cameraRef.current?.position.add(TMP_DELTA);
  }, [
    activePreset,
    computePresetTween,
    dancers,
    doc.track_member_map,
    focusMemberId,
    mirror,
    stageBounds.minY,
  ]);

  return (
    <section className={`flex min-h-0 flex-col ${className}`}>
      <CameraToolbar
        activePreset={activePreset}
        focusMemberId={focusMemberId}
        onSelectPreset={handleSelectPreset}
        onOrbit={orbit}
      />

      <div
        ref={containerRef}
        tabIndex={0}
        role="group"
        aria-label="3D stage. Arrow keys orbit, plus and minus zoom."
        onKeyDown={handleOrbitKey}
        className="relative min-h-0 flex-1 touch-none cursor-grab overflow-hidden rounded-lg border border-line bg-ink -outline-offset-2 active:cursor-grabbing"
      />
    </section>
  );
}
