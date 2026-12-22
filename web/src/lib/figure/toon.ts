import * as THREE from "three";

export interface ToonUniforms {
  [name: string]: THREE.IUniform;
  uLight: THREE.IUniform<THREE.Vector3>;
  uTint: THREE.IUniform<THREE.Color>;
  uFade: THREE.IUniform<number>;
  uOpacity: THREE.IUniform<number>;
}

const LIGHT = new THREE.Vector3(0.42, 0.72, 0.55).normalize();

const SKINNED_POSITION = `
  #include <beginnormal_vertex>
  #include <skinbase_vertex>
  #include <skinnormal_vertex>
  #include <defaultnormal_vertex>
  #include <begin_vertex>
  #include <skinning_vertex>
  #include <project_vertex>
`;

const BODY_VERTEX = `
  #include <common>
  #include <skinning_pars_vertex>
  attribute vec3 color;
  attribute vec3 shade;
  varying vec3 vBase;
  varying vec3 vShade;
  varying vec3 vSeen;
  void main() {
    ${SKINNED_POSITION}
    vBase = color;
    vShade = shade;
    vSeen = mvPosition.xyz;
  }
`;

const BODY_FRAGMENT = `
  uniform vec3 uLight;
  uniform vec3 uTint;
  uniform float uFade;
  uniform float uOpacity;
  varying vec3 vBase;
  varying vec3 vShade;
  varying vec3 vSeen;
  void main() {
    vec3 facet = normalize(cross(dFdx(vSeen), dFdy(vSeen)));
    float lit = dot(facet, normalize((viewMatrix * vec4(uLight, 0.0)).xyz));
    vec3 color = mix(vShade, vBase, smoothstep(-0.3, 0.65, lit));
    color = mix(color, uTint, uFade);
    gl_FragColor = vec4(color, uOpacity);
    #include <colorspace_fragment>
  }
`;

const HULL_VERTEX = `
  #include <common>
  #include <skinning_pars_vertex>
  uniform float uWidth;
  uniform float uMinPx;
  uniform float uMaxPx;
  uniform float uBack;
  uniform vec2 uView;
  void main() {
    ${SKINNED_POSITION}
    vec2 dir = normalize(vec2(1e-5) - transformedNormal.xy);
    float px = clamp(uWidth * projectionMatrix[1][1] * uView.y * 0.5 / gl_Position.w, uMinPx, uMaxPx);
    gl_Position.xy += dir * px * 2.0 / uView * gl_Position.w;
    vec4 pushed = projectionMatrix * vec4(mvPosition.xy, mvPosition.z - uBack, 1.0);
    gl_Position.z = pushed.z / pushed.w * gl_Position.w;
  }
`;

const HULL_FRAGMENT = `
  uniform vec3 uColor;
  void main() {
    gl_FragColor = vec4(uColor, 1.0);
    #include <colorspace_fragment>
  }
`;

export const viewSize = new THREE.Vector2(1, 1);

export function bodyMaterial(): THREE.ShaderMaterial & { uniforms: ToonUniforms } {
  return new THREE.ShaderMaterial({
    vertexShader: BODY_VERTEX,
    fragmentShader: BODY_FRAGMENT,
    side: THREE.DoubleSide,
    uniforms: {
      uLight: { value: LIGHT },
      uTint: { value: new THREE.Color() },
      uFade: { value: 0 },
      uOpacity: { value: 1 },
    },
  }) as THREE.ShaderMaterial & { uniforms: ToonUniforms };
}

export function rimMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    vertexShader: HULL_VERTEX,
    fragmentShader: HULL_FRAGMENT,
    side: THREE.BackSide,
    uniforms: {
      uView: { value: viewSize },
      uWidth: { value: 0.009 },
      uMinPx: { value: 0.5 },
      uMaxPx: { value: 3 },
      uBack: { value: 0.35 },
      uColor: { value: new THREE.Color() },
    },
  });
}
