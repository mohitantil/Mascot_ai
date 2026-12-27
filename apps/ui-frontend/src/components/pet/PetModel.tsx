// apps/ui-frontend/src/components/pet/PetModel.tsx
import React, { useRef, useEffect } from 'react';
import { useFrame, useThree } from '@react-three/fiber';
import { useGLTF, useAnimations, Center } from '@react-three/drei';
import * as THREE from 'three';
import characterUrl from './Female_Character.glb';

export type HitRect = [number, number, number, number]; // [x, y, w, h] in CSS viewport px

interface PetModelProps {
  animState: 'idle' | 'thinking' | 'talking';
  onHitRectsChange?: (rects: HitRect[]) => void;
}

const _tmpV = new THREE.Vector3();
const _tmpBox = new THREE.Box3();
const _ringPts = Array.from({ length: 12 }, (_, i) => {
  const a = (i / 12) * Math.PI * 2;
  return new THREE.Vector3(Math.cos(a) * 0.62, Math.sin(a) * 0.62, 0);
});

// Bone-group names for tight silhouette boxes (avoids huge empty rectangular padding around model)
const HEAD_KEYS = ['head', 'neck'];
const TORSO_KEYS = ['spine', 'shoulder', 'arm', 'hand', 'hips'];
const LEG_KEYS = ['upleg', 'leg', 'foot', 'toe'];

function projectPointsToRect(
  points: THREE.Vector3[],
  camera: THREE.Camera,
  canvasRect: DOMRect,
  padX: number,
  padY: number
): HitRect | null {
  if (points.length === 0) return null;
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;

  for (const p of points) {
    _tmpV.copy(p).project(camera);
    const sx = ((_tmpV.x + 1) * 0.5) * canvasRect.width + canvasRect.left;
    const sy = ((1 - _tmpV.y) * 0.5) * canvasRect.height + canvasRect.top;
    if (sx < minX) minX = sx;
    if (sy < minY) minY = sy;
    if (sx > maxX) maxX = sx;
    if (sy > maxY) maxY = sy;
  }

  if (!isFinite(minX)) return null;
  const x = Math.round(minX - padX);
  const y = Math.round(minY - padY);
  const w = Math.round(maxX - minX + padX * 2);
  const h = Math.round(maxY - minY + padY * 2);
  if (w <= 2 || h <= 2) return null;
  return [x, y, w, h];
}

export default function PetModel({ animState, onHitRectsChange }: PetModelProps) {
  const groupRef = useRef<THREE.Group>(null);
  const ringRef = useRef<THREE.Mesh>(null);
  const bonesRef = useRef<{ name: string; bone: THREE.Object3D }[]>([]);
  const lastReportRef = useRef<number>(0);
  const lastSigRef = useRef<string>('');
  const { camera, gl } = useThree();

  // Load Female_Character.glb with its embedded PBR textures and animations (single texture source)
  const { scene, animations } = useGLTF(characterUrl);
  const { actions } = useAnimations(animations, groupRef);

  useEffect(() => {
    const bones: { name: string; bone: THREE.Object3D }[] = [];
    scene.traverse((child: any) => {
      if (child.isMesh) {
        child.castShadow = true;
        child.receiveShadow = true;
        if (child.skeleton?.bones) {
          for (const b of child.skeleton.bones) {
            bones.push({ name: (b.name || '').toLowerCase(), bone: b });
          }
        }
      }
    });
    bonesRef.current = bones;
  }, [scene]);

  useEffect(() => {
    // Female_Character.glb animation clips:
    //   'Alert', 'Boom_Dance', 'Running', 'Walking', 'Walking_Woman'
    let actionName = 'Walking_Woman';
    if (animState === 'thinking') {
      actionName = actions['Alert'] ? 'Alert' : 'Walking_Woman';
    } else if (animState === 'talking') {
      actionName = actions['Boom_Dance'] ? 'Boom_Dance' : (actions['Running'] ? 'Running' : 'Walking_Woman');
    } else {
      actionName = actions['Walking_Woman'] ? 'Walking_Woman' : (Object.keys(actions)[0] || '');
    }

    const currentAction = actions[actionName];
    if (currentAction) {
      currentAction.reset().fadeIn(0.3).play();
      return () => {
        currentAction.fadeOut(0.3);
      };
    }
  }, [animState, actions]);

  useFrame((state, delta) => {
    if (!groupRef.current) return;

    const time = state.clock.getElapsedTime();

    if (animState === 'thinking') {
      groupRef.current.rotation.y += delta * 1.5;
    } else if (animState === 'talking') {
      groupRef.current.rotation.y = Math.sin(time * 4) * 0.2;
    } else {
      groupRef.current.rotation.y = Math.sin(time * 0.8) * 0.15;
    }

    if (ringRef.current) {
      ringRef.current.rotation.z += delta * 1.5;
      ringRef.current.rotation.x = (Math.PI / 2) + Math.sin(time) * 0.18;
    }

    // Throttle projected silhouette hit-rect updates (~8 Hz, quantized to 4px to avoid IPC churn)
    if (!onHitRectsChange) return;
    const now = performance.now();
    if (now - lastReportRef.current < 120) return;
    lastReportRef.current = now;

    const canvasRect = gl.domElement.getBoundingClientRect();
    if (canvasRect.width < 10 || canvasRect.height < 10) return;

    const rects: HitRect[] = [];
    const bones = bonesRef.current;

    if (bones.length > 0) {
      const headPts: THREE.Vector3[] = [];
      const torsoPts: THREE.Vector3[] = [];
      const legPts: THREE.Vector3[] = [];

      for (const { name, bone } of bones) {
        const wp = new THREE.Vector3();
        bone.getWorldPosition(wp);
        if (HEAD_KEYS.some((k) => name.includes(k))) headPts.push(wp);
        else if (LEG_KEYS.some((k) => name.includes(k))) legPts.push(wp);
        else if (TORSO_KEYS.some((k) => name.includes(k))) torsoPts.push(wp);
      }

      // Add slight top-of-head crown extension above the Head bone (hair height)
      if (headPts.length > 0) {
        const top = headPts[0].clone();
        top.y += 0.20;
        headPts.push(top);
        const r = projectPointsToRect(headPts, camera, canvasRect, 20, 12);
        if (r) rects.push(r);
      }
      const rTorso = projectPointsToRect(torsoPts, camera, canvasRect, 14, 10);
      if (rTorso) rects.push(rTorso);
      const rLegs = projectPointsToRect(legPts, camera, canvasRect, 16, 8);
      if (rLegs) rects.push(rLegs);
    } else {
      // Fallback: tight world bounding box of the model
      _tmpBox.setFromObject(groupRef.current);
      const corners = [
        new THREE.Vector3(_tmpBox.min.x, _tmpBox.min.y, _tmpBox.min.z),
        new THREE.Vector3(_tmpBox.max.x, _tmpBox.max.y, _tmpBox.max.z),
      ];
      const r = projectPointsToRect(corners, camera, canvasRect, 6, 6);
      if (r) rects.push(r);
    }

    if (ringRef.current) {
      const worldRingPts = _ringPts.map((lp) => lp.clone().applyMatrix4(ringRef.current!.matrixWorld));
      const rRing = projectPointsToRect(worldRingPts, camera, canvasRect, 4, 4);
      if (rRing) rects.push(rRing);
    }

    if (rects.length === 0) return;

    // Quantize to 4px grid so tiny idle sway doesn't spam IPC / SetWindowRgn
    const q = (n: number) => Math.round(n / 4) * 4;
    const quantized: HitRect[] = rects.map(([x, y, w, h]) => {
      const clX = Math.max(0, Math.round(x));
      const clY = Math.max(0, Math.round(y));
      const clR = Math.min(Math.round(window.innerWidth), Math.round(x + w));
      const clB = Math.min(Math.round(window.innerHeight), Math.round(y + h));
      return [q(clX), q(clY), Math.max(8, q(clR - clX)), Math.max(8, q(clB - clY))];
    });

    const sig = quantized.map((r) => r.join(',')).join('|');
    if (sig !== lastSigRef.current) {
      lastSigRef.current = sig;
      onHitRectsChange(quantized);
    }
  });

  return (
    <group ref={groupRef} position={[0, 0.08, 0]} scale={[0.68, 0.68, 0.68]}>
      {/* Centered Female Character Model */}
      <Center position={[0, 0, 0]}>
        <primitive object={scene} />
      </Center>

      {/* Orbiting Pedestal Ring right under feet */}
      <mesh ref={ringRef} position={[0, -0.68, 0]}>
        <torusGeometry args={[0.62, 0.03, 16, 64]} />
        <meshStandardMaterial
          color="#c084fc"
          emissive="#a855f7"
          emissiveIntensity={0.8}
          transparent
          opacity={0.85}
        />
      </mesh>
    </group>
  );
}

useGLTF.preload(characterUrl);
