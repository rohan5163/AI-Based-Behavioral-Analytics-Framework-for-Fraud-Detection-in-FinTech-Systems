// =====================================================
// Behavioural Biometrics Capture (Extended)
// =====================================================

// ---------- Keyboard dynamics ----------
let keyDownTimes = {};
let holdTimes = [];
let keyPressTimes = [];
let keyReleaseTimes = [];
let interKeyIntervals = [];
let lastKeyPressTime = null;

// ---------- Mouse / interaction ----------
let mouseDistance = 0;
let lastMouseX = null;
let lastMouseY = null;
let clickCount = 0;

// ---------- Touch / sensors ----------
let touches = [];
let accelSamples = [];
let gyroSamples = [];
let magSamples = [];

// ---------- Session ----------
let sessionStart = performance.now();

// =====================================================
// Utility helpers
// =====================================================
function avg(arr) {
  if (!arr || arr.length === 0) return null;
  return arr.reduce((a, b) => a + b, 0) / arr.length;
}

function resetSessionMetrics() {
  keyDownTimes = {};
  holdTimes = [];
  keyPressTimes = [];
  keyReleaseTimes = [];
  interKeyIntervals = [];
  lastKeyPressTime = null;

  mouseDistance = 0;
  lastMouseX = null;
  lastMouseY = null;
  clickCount = 0;

  touches = [];
  accelSamples = [];
  gyroSamples = [];
  magSamples = [];

  sessionStart = performance.now();
}

// =====================================================
// Keyboard listeners
// =====================================================
function onKeyDown(e) {
  const now = performance.now();
  keyDownTimes[e.code] = now;
  keyPressTimes.push(now);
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
    keyReleaseTimes.push(now);
    delete keyDownTimes[e.code];
  }
}

function attachKeyListeners(inputIds) {
  inputIds.forEach(id => {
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

document.addEventListener("click", () => {
  clickCount++;
});

// =====================================================
// Touch tracking (mobile)
// =====================================================
document.addEventListener("touchstart", ev => {
  for (const t of Array.from(ev.touches)) {
    touches.push({
      x: t.clientX,
      y: t.clientY,
      pressure: t.force ?? null,
      ts: performance.now()
    });
  }
});

// =====================================================
// Device motion / orientation
// =====================================================
if (window.DeviceMotionEvent) {
  window.addEventListener(
    "devicemotion",
    ev => {
      const a = ev.accelerationIncludingGravity;
      const g = ev.rotationRate;
      accelSamples.push({
        x: a?.x ?? 0,
        y: a?.y ?? 0,
        z: a?.z ?? 0,
        ts: performance.now()
      });
      if (g) {
        gyroSamples.push({
          alpha: g.alpha,
          beta: g.beta,
          gamma: g.gamma,
          ts: performance.now()
        });
      }
    },
    { passive: true }
  );
}

// =====================================================
// Build behaviour vector (sent to backend ALWAYS)
// =====================================================
window.buildBehaviourVector = function (role) {
  const now = performance.now();
  const durationSec = (now - sessionStart) / 1000;

  const inputIds =
    role === "employee" ? ["empId", "empPass"] : ["username", "password"];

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
    avg_key_hold_ms: holdTimes.length ? Number(avg(holdTimes).toFixed(3)) : null,
    hold_times: holdTimes.slice(-200),
    avg_key_interval_ms: interKeyIntervals.length
      ? Number(avg(interKeyIntervals).toFixed(3))
      : null,
    inter_key_intervals: interKeyIntervals.slice(-200),
    mouse_distance_px: Number(mouseDistance.toFixed(3)),
    click_count: clickCount,
    touches: touches.slice(-50),
    accel_samples: accelSamples.slice(-200),
    gyro_samples: gyroSamples.slice(-200),
    session_duration_s: Number(durationSec.toFixed(3)),
    text_length: combinedText.length
  };
};

// =====================================================
// Attach forms and submit handlers
// =====================================================
window.addEventListener("DOMContentLoaded", () => {
  resetSessionMetrics();

  // ---------- Customer login ----------
  const loginForm = document.getElementById("loginForm");
  if (loginForm) {
    attachKeyListeners(["username", "password"]);

    loginForm.addEventListener("submit", async e => {
      e.preventDefault();

      const username = document.getElementById("username").value;
      const password = document.getElementById("password").value;
      const behaviour = window.buildBehaviourVector("customer");

      try {
        const res = await fetch("/api/customer-login", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ username, password, behaviour })
        });

        const data = await res.json();
        const msgEl = document.getElementById("loginMessage");
        if (msgEl) msgEl.textContent = data.message || "";

        // ❌ blocked → stay on page (event already logged server-side)
        if (!data.allowed) {
          resetSessionMetrics();
          return;
        }

        // ✅ allowed → redirect
        if (data.redirect) {
          window.location.href = data.redirect;
        }
      } catch (err) {
        console.error("Customer login error:", err);
      }
    });
  }

  // ---------- Employee login ----------
  const empForm = document.getElementById("employeeLoginForm");
  if (empForm) {
    attachKeyListeners(["empId", "empPass"]);

    empForm.addEventListener("submit", async e => {
      e.preventDefault();

      const username = document.getElementById("empId").value;
      const password = document.getElementById("empPass").value;
      const behaviour = window.buildBehaviourVector("employee");

      try {
        const res = await fetch("/api/employee-login", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ username, password, behaviour })
        });

        const data = await res.json();
        const msgEl = document.getElementById("empMessage");
        if (msgEl) msgEl.textContent = data.message || "";

        if (!data.allowed) {
          resetSessionMetrics();
          return;
        }

        if (data.redirect) {
          window.location.href = data.redirect;
        }
      } catch (err) {
        console.error("Employee login error:", err);
      }
    });
  }
});
