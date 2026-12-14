import { useCallback, useEffect, useRef, useState } from "react";
import { Box, FlipHorizontal2, Focus, RotateCcw } from "lucide-react";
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
import {
  createMannequinGeometries,
  createMannequinRig,
  disposeMannequinGeometries,
  disposeMannequinMaterials,
  updateMannequinRig,
  type MannequinGeometries,
  type MannequinRig,
} from "../lib/mannequin3d";
import { H36M } from "../lib/pose3d";
import { buildCompleteSkeleton3D, presentationDancers } from "../lib/stablePose";
import { buildStageFloor, disposeGroupResources } from "../lib/stageFloor3d";

export type CameraPreset = "front" | "iso" | "top" | "focus";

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
  onSelectTrack: (trackId: number | null) => void;
  className?: string;
}

interface DancerRig {
  trackId: number;
  root: THREE.Group;
  mannequin: MannequinRig;
  shadowMesh: THREE.Mesh;
  shadowMaterial: THREE.MeshBasicMaterial;
  ringMesh: THREE.Mesh;
  ringMaterial: THREE.MeshBasicMaterial;
  dropLine: THREE.Line;
  dropLineMaterial: THREE.LineBasicMaterial;
  labelSprite: THREE.Sprite;
  labelMaterial: THREE.SpriteMaterial;
  labelTexture: THREE.CanvasTexture;
  labelCanvas: HTMLCanvasElement;
  lastLabelKey: string;
  trailLine: THREE.Line;
  trailGeo: THREE.BufferGeometry;
  trailPositions: Float32Array;
  trailMaterial: THREE.LineBasicMaterial;
}

interface CameraTween {
  pos: THREE.Vector3;
  target: THREE.Vector3;
}

const MAX_TRAIL_POINTS = 120;
const TMP_DELTA = new THREE.Vector3();

function redrawLabelCanvas(
  canvas: HTMLCanvasElement,
  text: string,
  color: string,
  isSelected: boolean,
  isFocused: boolean,
): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  ctx.font = "700 28px Inter, Hiragino Sans, Noto Sans JP, sans-serif";
  const textW = ctx.measureText(text).width;
  const pillW = Math.min(w - 12, Math.max(108, textW + 44));
  const pillH = 60;
  const x = (w - pillW) / 2;
  const y = (h - pillH) / 2;

  ctx.fillStyle = isFocused ? "rgba(15, 23, 42, 0.94)" : "rgba(7, 8, 13, 0.86)";
  ctx.strokeStyle = isSelected ? "#ffffff" : color;
  ctx.lineWidth = isSelected ? 5 : isFocused ? 4 : 2.5;
  ctx.beginPath();
  ctx.roundRect(x, y, pillW, pillH, 16);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = isSelected ? "#ffffff" : color;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, w / 2, h / 2 + 1);
}

function disposeRig(rig: DancerRig): void {
  disposeMannequinMaterials(rig.mannequin.materials);
  rig.shadowMaterial.dispose();
  rig.ringMaterial.dispose();
  rig.dropLineMaterial.dispose();
  rig.labelTexture.dispose();
  rig.labelMaterial.dispose();
  rig.trailGeo.dispose();
  rig.trailMaterial.dispose();
}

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

  const sharedGeosRef = useRef<{
    mannequin: MannequinGeometries;
    shadow: THREE.CircleGeometry;
    ring: THREE.RingGeometry;
    dropLine: THREE.BufferGeometry;
  } | null>(null);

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
    (preset: CameraPreset): CameraTween => {
      const {
        doc: curDoc,
        dancers: curDancers,
        focusMemberId: curFocus,
        mirror: curMirror,
        stageBounds: curBounds,
      } = latestFrameDataRef.current;
      const widthM = curDoc.stage.width_m || 10;
      const depthM = curDoc.stage.depth_m || 6;
      const centerZ = -depthM / 2;

      if (preset === "front") {
        return {
          pos: new THREE.Vector3(0, 2.5, Math.max(4.8, widthM * 0.62)),
          target: new THREE.Vector3(0, 0.9, centerZ),
        };
      }
      if (preset === "top") {
        return {
          pos: new THREE.Vector3(0, Math.max(10.5, widthM * 1.12), centerZ + 0.02),
          target: new THREE.Vector3(0, 0, centerZ),
        };
      }
      if (preset === "focus") {
        const focusedDancer =
          curFocus !== null
            ? curDancers.find(
                (d) => resolveMemberId(d, curDoc.track_member_map) === curFocus,
              )
            : undefined;
        if (focusedDancer) {
          const sx = curMirror ? -focusedDancer.x : focusedDancer.x;
          const sz = -(focusedDancer.y - curBounds.minY);
          const sy = focusedDancer.z ?? 0;
          return {
            pos: new THREE.Vector3(sx + 1.7, sy + 2.05, sz + 3.1),
            target: new THREE.Vector3(sx, sy + 0.9, sz),
          };
        }
      }
      return {
        pos: new THREE.Vector3(widthM * 0.62, 5.2, depthM * 0.72),
        target: new THREE.Vector3(0, 0.75, centerZ),
      };
    },
    [],
  );

  const handleSelectPreset = useCallback(
    (preset: CameraPreset) => {
      setActivePreset(preset);
      cameraTweenRef.current = computePresetTween(preset);
    },
    [computePresetTween],
  );

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#070910");
    scene.fog = new THREE.Fog("#070910", 18, 38);

    const rect = container.getBoundingClientRect();
    const width = Math.max(1, rect.width);
    const height = Math.max(1, rect.height);

    const camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 80);
    const initial = computePresetTween("iso");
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

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.copy(initial.target);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.minDistance = 2.0;
    controls.maxDistance = 24;
    controls.minPolarAngle = 0.05;
    controls.maxPolarAngle = Math.PI * 0.485;
    controls.update();

    const onControlStart = () => {
      cameraTweenRef.current = null;
    };
    controls.addEventListener("start", onControlStart);

    const ambientLight = new THREE.AmbientLight("#dbeafe", 0.52);
    const hemiLight = new THREE.HemisphereLight("#e0f2fe", "#0f172a", 0.62);
    const keyLight = new THREE.DirectionalLight("#fffbf2", 1.45);
    keyLight.position.set(4.5, 11, 5.5);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(2048, 2048);
    keyLight.shadow.camera.near = 1;
    keyLight.shadow.camera.far = 28;
    keyLight.shadow.bias = -0.0004;
    keyLight.shadow.normalBias = 0.02;

    const rimLight = new THREE.DirectionalLight("#38bdf8", 0.55);
    rimLight.position.set(-6, 5, -8);
    const fillLight = new THREE.DirectionalLight("#e2e8f0", 0.34);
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

    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.max(1, entry.contentRect.width);
        const h = Math.max(1, entry.contentRect.height);
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h, false);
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
        const blend = 1 - Math.exp(-8.5 * dt);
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

      controls.update();
      renderer.render(scene, camera);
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
    if (!dancersGroup || !trailsGroup || !geos) return;

    const getOrCreateRig = (trackId: number): DancerRig => {
      const existing = rigsRef.current.get(trackId);
      if (existing) return existing;

      const root = new THREE.Group();
      const mannequin = createMannequinRig(geos.mannequin, trackId);
      root.add(mannequin.figureGroup);

      const shadowMaterial = new THREE.MeshBasicMaterial({
        color: "#000000",
        transparent: true,
        opacity: 0.28,
        depthWrite: false,
      });
      const shadowMesh = new THREE.Mesh(geos.shadow, shadowMaterial);
      shadowMesh.position.y = 0.005;
      root.add(shadowMesh);

      const ringMaterial = new THREE.MeshBasicMaterial({
        color: "#ffffff",
        transparent: true,
        opacity: 0.9,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      const ringMesh = new THREE.Mesh(geos.ring, ringMaterial);
      ringMesh.position.y = 0.008;
      ringMesh.visible = false;
      root.add(ringMesh);

      const dropLineMaterial = new THREE.LineBasicMaterial({
        color: "#ffffff",
        transparent: true,
        opacity: 0.45,
      });
      const dropLine = new THREE.Line(geos.dropLine, dropLineMaterial);
      dropLine.visible = false;
      root.add(dropLine);

      const labelCanvas = document.createElement("canvas");
      labelCanvas.width = 320;
      labelCanvas.height = 88;
      const labelTexture = new THREE.CanvasTexture(labelCanvas);
      labelTexture.colorSpace = THREE.SRGBColorSpace;
      const labelMaterial = new THREE.SpriteMaterial({
        map: labelTexture,
        transparent: true,
        depthTest: false,
      });
      const labelSprite = new THREE.Sprite(labelMaterial);
      labelSprite.scale.set(0.95, 0.26, 1);
      labelSprite.renderOrder = 10;
      mannequin.figureGroup.add(labelSprite);

      const trailPositions = new Float32Array(MAX_TRAIL_POINTS * 3);
      const trailGeo = new THREE.BufferGeometry();
      trailGeo.setAttribute(
        "position",
        new THREE.BufferAttribute(trailPositions, 3),
      );
      trailGeo.setDrawRange(0, 0);
      const trailMaterial = new THREE.LineBasicMaterial({
        color: "#94a3b8",
        transparent: true,
        opacity: 0.55,
      });
      const trailLine = new THREE.Line(trailGeo, trailMaterial);
      trailLine.frustumCulled = false;

      dancersGroup.add(root);
      trailsGroup.add(trailLine);

      const rig: DancerRig = {
        trackId,
        root,
        mannequin,
        shadowMesh,
        shadowMaterial,
        ringMesh,
        ringMaterial,
        dropLine,
        dropLineMaterial,
        labelSprite,
        labelMaterial,
        labelTexture,
        labelCanvas,
        lastLabelKey: "",
        trailLine,
        trailGeo,
        trailPositions,
        trailMaterial,
      };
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

      const memberId = resolveMemberId(dancer, doc.track_member_map);
      const member = memberId ? memberById.get(memberId) : undefined;
      const colorHex = member?.color ?? "#94a3b8";
      const isFocused = focusMemberId !== null && memberId === focusMemberId;
      const isDimmed = focusMemberId !== null && !isFocused;
      const isSelected = selectedTrackId === dancer.track_id;
      const isOccluded = Boolean(dancer.occluded);

      const stageX = mirror ? -dancer.x : dancer.x;
      const stageDepthZ = -(dancer.y - stageBounds.minY);
      const jumpZ = Math.max(0, dancer.z ?? 0);
      const isAirborne = dancer.is_airborne ?? jumpZ > 0.04;

      rig.root.position.set(stageX, 0, stageDepthZ);
      rig.mannequin.figureGroup.position.set(0, jumpZ, 0);

      const skeleton = buildCompleteSkeleton3D(doc, dancer, shown.poseTime, mirror);
      updateMannequinRig(
        rig.mannequin,
        skeleton,
        memberId,
        colorHex,
        isFocused,
        isDimmed,
        isOccluded,
      );

      const shadowScale = Math.max(0.16, 0.34 * (1 - jumpZ * 0.65));
      rig.shadowMesh.scale.set(shadowScale, 1, shadowScale);
      rig.shadowMaterial.opacity =
        (isDimmed ? 0.1 : 0.28) * Math.max(0.28, 1 - jumpZ * 0.65);

      if (isSelected || isFocused) {
        rig.ringMesh.visible = true;
        rig.ringMaterial.color.set(isSelected ? "#ffffff" : colorHex);
        rig.ringMaterial.opacity = isSelected ? 0.95 : 0.8;
        const rScale = isFocused ? 1.25 : 1.08;
        rig.ringMesh.scale.set(rScale, 1, rScale);
      } else if (isAirborne && !isDimmed) {
        rig.ringMesh.visible = true;
        rig.ringMaterial.color.set(colorHex);
        rig.ringMaterial.opacity = 0.45;
        rig.ringMesh.scale.set(0.88, 1, 0.88);
      } else if (isOccluded) {
        rig.ringMesh.visible = true;
        rig.ringMaterial.color.set(colorHex);
        rig.ringMaterial.opacity = isDimmed ? 0.16 : 0.62;
        rig.ringMesh.scale.set(0.95, 1, 0.95);
      } else {
        rig.ringMesh.visible = false;
      }

      if (isAirborne && jumpZ > 0.04) {
        rig.dropLine.visible = true;
        rig.dropLine.scale.set(1, jumpZ, 1);
        rig.dropLineMaterial.color.set(colorHex);
        rig.dropLineMaterial.opacity = isDimmed ? 0.12 : 0.48;
      } else {
        rig.dropLine.visible = false;
      }

      const labelText = member
        ? `${member.number} ${member.short_name}`
        : `#${dancer.track_id}`;
      const labelKey = `${labelText}|${colorHex}|${isSelected ? 1 : 0}|${isFocused ? 1 : 0}`;
      if (rig.lastLabelKey !== labelKey) {
        redrawLabelCanvas(
          rig.labelCanvas,
          labelText,
          colorHex,
          isSelected,
          isFocused,
        );
        rig.labelTexture.needsUpdate = true;
        rig.lastLabelKey = labelKey;
      }
      const anchorJoint = skeleton.jointVisible[H36M.HEAD_TOP]
        ? skeleton.headCenter
        : skeleton.jointVisible[H36M.THORAX]
          ? skeleton.joints[H36M.THORAX]
          : skeleton.jointVisible[H36M.PELVIS]
            ? skeleton.joints[H36M.PELVIS]
            : ([0, 0.85, 0] as const);
      rig.labelSprite.position.set(
        anchorJoint[0],
        anchorJoint[1] + 0.3,
        anchorJoint[2],
      );
      rig.labelMaterial.opacity = isDimmed ? 0.25 : 1;

      const trail = trailsByTrack.get(dancer.track_id);
      if (trail && trail.length >= 2) {
        const count = Math.min(MAX_TRAIL_POINTS, trail.length);
        const startIdx = trail.length - count;
        for (let i = 0; i < count; i++) {
          const sample = trail[startIdx + i];
          const tx = mirror ? -sample.x : sample.x;
          const tz = -(sample.y - stageBounds.minY);
          rig.trailPositions[i * 3] = tx;
          rig.trailPositions[i * 3 + 1] = 0.012;
          rig.trailPositions[i * 3 + 2] = tz;
        }
        const posAttr = rig.trailGeo.getAttribute(
          "position",
        ) as THREE.BufferAttribute;
        posAttr.needsUpdate = true;
        rig.trailGeo.setDrawRange(0, count);
        rig.trailMaterial.color.set(colorHex);
        rig.trailMaterial.opacity = isDimmed ? 0.09 : isFocused ? 0.85 : 0.48;
        rig.trailLine.visible = true;
      }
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

  const presetButtons: ReadonlyArray<{
    id: CameraPreset;
    label: string;
    shortLabel: string;
  }> = [
    { id: "front", label: "Front", shortLabel: "Front" },
    { id: "iso", label: "Iso 3/4", shortLabel: "Iso" },
    { id: "top", label: "Top-Down", shortLabel: "Top" },
  ];

  return (
    <section
      className={`flex min-h-0 flex-col overflow-hidden rounded-xl border border-white/10 bg-[#0c0e16] ${className}`}
    >
      <div className="flex items-center justify-between gap-1.5 border-b border-white/8 px-2.5 py-1.5 sm:gap-2 sm:px-3.5 sm:py-2">
        <div className="flex min-w-0 items-center gap-1.5 sm:gap-2">
          <Box className="h-4 w-4 shrink-0 text-sky-400" />
          <span className="truncate text-xs font-semibold tracking-wider text-zinc-200 uppercase">
            <span className="sm:hidden">3D</span>
            <span className="hidden sm:inline">3D Stage View</span>
          </span>
          <span className="hidden text-[11px] whitespace-nowrap text-zinc-500 sm:inline">
            {doc.stage.width_m}m × {doc.stage.depth_m}m
          </span>
          {mirror && (
            <span className="inline-flex shrink-0 items-center gap-1 rounded bg-amber-400/15 px-1.5 py-0.5 text-[10px] font-semibold text-amber-300">
              <FlipHorizontal2 className="h-3 w-3" />
              <span className="sm:hidden">MIRROR</span>
              <span className="hidden sm:inline">MIRROR X</span>
            </span>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-1">
          {presetButtons.map((preset) => {
            const active = activePreset === preset.id;
            return (
              <button
                key={preset.id}
                type="button"
                onClick={() => handleSelectPreset(preset.id)}
                className={`shrink-0 rounded-md border px-2 py-1 text-[11px] font-medium transition sm:py-0.5 ${
                  active
                    ? "border-sky-400/50 bg-sky-500/15 text-sky-200"
                    : "border-white/10 bg-[#121522] text-zinc-400 hover:border-white/25 hover:text-zinc-200"
                }`}
              >
                <span className="sm:hidden">{preset.shortLabel}</span>
                <span className="hidden sm:inline">{preset.label}</span>
              </button>
            );
          })}
          <button
            type="button"
            onClick={() => handleSelectPreset("focus")}
            className={`inline-flex shrink-0 items-center gap-1 rounded-md border px-2 py-1 text-[11px] font-medium transition sm:py-0.5 ${
              activePreset === "focus"
                ? "border-amber-300/50 bg-amber-400/15 text-amber-200"
                : "border-white/10 bg-[#121522] text-zinc-400 hover:border-white/25 hover:text-zinc-200"
            }`}
            title={
              focusMemberId
                ? "Orbit around focused member"
                : "Center stage (select a Focus member to track)"
            }
          >
            {focusMemberId ? (
              <Focus className="h-3 w-3" />
            ) : (
              <RotateCcw className="h-3 w-3" />
            )}
            Focus
          </button>
        </div>
      </div>

      <div
        ref={containerRef}
        className="relative min-h-0 flex-1 touch-none cursor-grab bg-[#070910] active:cursor-grabbing"
      />
    </section>
  );
}
