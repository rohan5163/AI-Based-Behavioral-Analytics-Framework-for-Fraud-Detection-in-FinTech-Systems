// =====================================================
// Behavioural Biometrics Capture (FINAL STABLE VERSION)
// =====================================================

// ---------- Keyboard dynamics ----------
let keyDownTimes = {};
let holdTimes = [];
let interKeyIntervals = [];
let lastKeyPressTime = null;

// ---------- Mouse / session ----------
let mouseDistance = 0;
let lastMouseX = null;
let lastMouseY = null;
let clickCount = 0;

// ---------- Security Flags ----------
let illegalEditDetected = false;

// ---------- Session ----------
let sessionStart = performance.now();

// =====================================================
// Utility
// =====================================================
function avg(arr) {
  if (!arr || arr.length === 0) return 0;
  return arr.reduce((a, b) => a + b, 0) / arr.length;
}

function resetSessionMetrics() {
  keyDownTimes = {};
  holdTimes = [];
  interKeyIntervals = [];
  lastKeyPressTime = null;

  mouseDistance = 0;
  lastMouseX = null;
  lastMouseY = null;
  clickCount = 0;

  illegalEditDetected = false;
  sessionStart = performance.now();
}

// =====================================================
// Keyboard listeners
// =====================================================
function onKeyDown(e) {
  const now = performance.now();

  // 🚨 SECURITY: If user edits text aggressively → Block login
  if (e.key === "Backspace" || e.key === "Enter") {
    illegalEditDetected = true;
  }

  keyDownTimes[e.code] = now;

  if (lastKeyPressTime !== null) {
    interKeyIntervals.push(now - lastKeyPressTime);
  }

  lastKeyPressTime = now;
}

function onKeyUp(e) {
  const now = performance.now();
  const down = keyDownTimes[e.code];

  if (down) {
    holdTimes.push(now - down);
    delete keyDownTimes[e.code];
  }
}

// Attach listeners to **ALL possible login/enroll fields**
function attachKeyListeners() {
  const ids = [
    "username",
    "password",
    "regUsername",
    "regPassword",
    "enrollUsername",
    "enrollPassword",
    "empId",
    "empPass"
  ];

  ids.forEach(id => {
    const el = document.getElementById(id);
    if (!el) return;
    el.addEventListener("keydown", onKeyDown);
    el.addEventListener("keyup", onKeyUp);
  });
}

// =====================================================
// Mouse tracking
// =====================================================
document.addEventListener("mousemove", e => {
  if (lastMouseX !== null && lastMouseY !== null) {
    const dx = e.clientX - lastMouseX;
    const dy = e.clientY - lastMouseY;
    mouseDistance += Math.sqrt(dx * dx + dy * dy);
  }
  lastMouseX = e.clientX;
  lastMouseY = e.clientY;
});

document.addEventListener("click", () => clickCount++);

// =====================================================
// Build Behaviour Vector
// =====================================================
window.buildBehaviourVector = function (role) {
  const now = performance.now();
  const durationSec = (now - sessionStart) / 1000;

  // Detect correct fields depending on page
  let inputIds;

  if (role === "employee") {
    inputIds = ["empId", "empPass"];
  } 
  else if (document.getElementById("enrollUsername")) {
    inputIds = ["enrollUsername", "enrollPassword"];
  } 
  else {
    inputIds = ["username", "password"];
  }

  const combinedText = inputIds
    .map(id => document.getElementById(id)?.value || "")
    .join(" ");

  const typingWpm =
    durationSec > 0
      ? (combinedText.length / 5) / (durationSec / 60)
      : 0;

  return {
    role,
    typing_speed_wpm: Number(typingWpm.toFixed(3)),
    avg_key_hold_ms: Number(avg(holdTimes).toFixed(3)),
    avg_key_interval_ms: Number(avg(interKeyIntervals).toFixed(3)),
    mouse_distance_px: Number(mouseDistance.toFixed(3)),
    click_count: clickCount,
    session_duration_s: Number(durationSec.toFixed(3)),
    text_length: combinedText.length,

    // 🚨 Security Flag
    illegal_edit_detected: illegalEditDetected
  };
};

window.addEventListener("DOMContentLoaded", () => {
  resetSessionMetrics();
  attachKeyListeners();
});
