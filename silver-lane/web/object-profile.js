import { views,overhead } from "./object-observations.js";
import { footprint,silhouette,proportions,shape,validate,lidLocal } from "./object-model.js";
export const storageKey = "throw-again-dimensions-v1";
const reference = overhead[1];
const side = views.find((v) => v.outline);
export const hex = (rgb) =>
  "#" + rgb.map((c) => c.toString(16).padStart(2, "0")).join("");
export function appearance(source=reference) {
  const span = source.prop.span || source.prop.ellipse.slice(2, 4);
  const relative = source.manual ? proportions(source) : footprint(overhead);
  const profile = {
    cup: hex(side.rgb),
    pill: hex(source.prop.rgb),
    lid: hex(source.lid.rgb),
    ...silhouette(side),
    pillSpan: relative?.length ?? span[0] / source.lid.ellipse[2],
    aspect: relative ? relative.length / relative.width : span[0] / span[1],
    turn: -(relative?.angle ?? (Math.PI * source.prop.ellipse[4]) / 180),
    offX: 0,
    offY: 0,
  };
  if (relative) {
    const dx = (relative.offset[0] * 2) / (1 - relative.length),
      dy = (-relative.offset[1] * 2) / (1 - relative.length);
    const limit = Math.max(Math.hypot(dx, dy) / 0.8, 1);
    profile.offX = dx / limit;
    profile.offY = dy / limit;
  }
  return profile;
}

export function readDimensions(){
  try { return validate(JSON.parse(localStorage.getItem(storageKey)||"{}")); }
  catch { return {}; }
}
export function geometry(values={},profile=appearance()) {
  const d=shape(values,profile);
  // A different measured pill length must not move the observed centre.
  const offset = values.lidOffset ?? d.lid*Math.hypot(profile.offX,profile.offY)*(1-profile.pillSpan)/2;
  return {...d, lidOffset:offset};
}

// Approximate the *spacing* of the earlier objects in lid diameters. The
// photo's right and up directions define the virtual desk, with no extrinsics.
// Use only the same-frame lower edge of the cup. Its opening is far higher.
export function earlierSpacing() {
  const samples=overhead.map(({lid,foot})=>lidLocal(lid,foot.ellipse[0]-lid.ellipse[0],foot.ellipse[1]-lid.ellipse[1]));
  const median=i=>samples.map(v=>v[i]).sort((a,b)=>a-b)[1];
  return [median(0),-median(1)];
}
