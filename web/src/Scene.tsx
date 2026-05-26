import { useRef } from "react";
import { useFrame } from "@react-three/fiber";
import type { Mesh } from "three";

export function Scene() {
  const mesh = useRef<Mesh>(null);

  useFrame((_, dt) => {
    if (mesh.current) {
      mesh.current.rotation.y += dt * 0.4;
      mesh.current.rotation.x += dt * 0.1;
    }
  });

  return (
    <mesh ref={mesh}>
      <icosahedronGeometry args={[1.2, 1]} />
      <meshStandardMaterial color="#7aa6ff" wireframe />
    </mesh>
  );
}
