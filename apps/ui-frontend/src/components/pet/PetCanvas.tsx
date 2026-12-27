// apps/ui-frontend/src/components/pet/PetCanvas.tsx
import React, { Suspense } from 'react';
import { Canvas } from '@react-three/fiber';
import { Float } from '@react-three/drei';
import PetModel, { type HitRect } from './PetModel';

interface PetCanvasProps {
  animState: 'idle' | 'thinking' | 'talking';
  onHitRectsChange?: (rects: HitRect[]) => void;
}

export default function PetCanvas({ animState, onHitRectsChange }: PetCanvasProps) {
  return (
    <Canvas
      gl={{ antialias: true, alpha: true }}
      camera={{ position: [0, 0, 2.08], fov: 45 }}
      style={{ background: 'transparent', pointerEvents: 'none' }}
    >
      <ambientLight intensity={1.2} />
      <directionalLight position={[5, 10, 5]} intensity={1.8} />
      <directionalLight position={[-5, -5, -5]} intensity={0.8} />
      <Suspense fallback={
        <mesh position={[0, 0, 0]}>
          <sphereGeometry args={[0.45, 32, 32]} />
          <meshStandardMaterial color="#c084fc" emissive="#8b5cf6" emissiveIntensity={0.6} wireframe />
        </mesh>
      }>
        <Float speed={1.5} rotationIntensity={0.12} floatIntensity={0.12}>
          <PetModel animState={animState} onHitRectsChange={onHitRectsChange} />
        </Float>
      </Suspense>
    </Canvas>
  );
}
