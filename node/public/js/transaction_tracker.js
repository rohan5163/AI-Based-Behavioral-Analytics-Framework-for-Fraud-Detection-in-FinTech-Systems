let behaviour = {
  typing_speed_wpm: 0,
  avg_key_hold_ms: 0,
  avg_key_interval_ms: 0,
  mouse_distance_px: 0,
  session_duration_s: 0,
  text_length: 0,
  illegal_edit_detected: false
};

let keyTimes = [];
let keyIntervals = [];

let mouseLast = null;
let mouseDistance = 0;

let sessionStart = Date.now();

document.addEventListener("keydown", (e) => {
  let t = performance.now();

  if (e.key === "Backspace" || e.key === "Delete") {
    behaviour.illegal_edit_detected = true;
  }

  keyTimes.push(t);

  if (keyTimes.length > 1) {
    keyIntervals.push(t - keyTimes[keyTimes.length - 2]);
  }
});

document.addEventListener("keyup", () => {
  if (keyTimes.length > 1) {
    let hold = performance.now() - keyTimes[keyTimes.length - 1];
  }
});

document.addEventListener("mousemove", (e) => {
  if (mouseLast) {
    let dx = e.clientX - mouseLast.x;
    let dy = e.clientY - mouseLast.y;
    mouseDistance += Math.sqrt(dx * dx + dy * dy);
  }
  mouseLast = { x: e.clientX, y: e.clientY };
});

function finalizeBehaviour(textLength = 0) {
  behaviour.text_length = textLength;
  behaviour.session_duration_s = (Date.now() - sessionStart) / 1000;

  if (keyIntervals.length > 0)
    behaviour.avg_key_interval_ms = keyIntervals.reduce((a,b)=>a+b) / keyIntervals.length;

  behaviour.mouse_distance_px = mouseDistance;

  return behaviour;
}
