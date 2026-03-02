// =====================================================
// Employee Dashboard – Fraud Event Inbox
// =====================================================

async function loadEvents() {
  try {
    const res = await fetch("/api/login-events");
    const events = await res.json();

    const tbody = document
      .getElementById("eventsTable")
      .querySelector("tbody");

    tbody.innerHTML = "";

    if (!events || events.length === 0) {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td colspan="6" style="text-align:center;">No login events yet.</td>`;
      tbody.appendChild(tr);
      return;
    }

    events.forEach((ev, idx) => {
      const tr = document.createElement("tr");

      // ---------- Risk badge ----------
      const risk = Number(ev.riskScore ?? 0);
      const riskText = risk.toFixed(2);

      let badgeClass = "badge-success";
      if (ev.decision === "block") {
        badgeClass = "badge-danger";
      } else if (risk >= 0.55) {
        badgeClass = "badge-medium";
      }

      // ---------- Decision badge ----------
      const decisionBadge =
        ev.decision === "block"
          ? `<span class="decision-badge decision-block">BLOCKED</span>`
          : `<span class="decision-badge decision-allow">ALLOWED</span>`;

      tr.innerHTML = `
        <td>${ev.timestamp}</td>
        <td>${ev.username || "-"}</td>
        <td>${ev.role || "-"}</td>
        <td><span class="${badgeClass}">${riskText}</span></td>
        <td>${decisionBadge}</td>
        <td>${ev.model || "-"}</td>
      `;

      tr.addEventListener("click", () => showDetails(ev));
      tbody.appendChild(tr);

      // auto-select the most recent event
      if (idx === 0) showDetails(ev);
    });
  } catch (err) {
    console.error("Failed to load events:", err);
  }
}

// =====================================================
// Detailed event panel (right side)
// =====================================================
function showDetails(ev) {
  const scoreEl = document.getElementById("selRiskScore");
  const statusEl = document.getElementById("selRiskStatus");
  const explEl = document.getElementById("selExplanation");
  const featEl = document.getElementById("selFeatures");

  const risk = Number(ev.riskScore ?? 0);
  scoreEl.textContent = risk.toFixed(2);

  // ---------- Status text uses DECISION + SCORE ----------
  let statusText = "";
  let statusClass = "";

  if (ev.decision === "block") {
    statusText = "BLOCKED – Login attempt rejected by fraud system.";
    statusClass = "status-high";
  } else if (risk < 0.3) {
    statusText = "Low Risk – Behaviour consistent with genuine user.";
    statusClass = "status-low";
  } else if (risk < 0.55) {
    statusText = "Medium Risk – Monitor or review recommended.";
    statusClass = "status-medium";
  } else {
    statusText = "Elevated Risk – Behavioural anomaly detected.";
    statusClass = "status-medium";
  }

  statusEl.textContent = statusText;
  statusEl.className = "risk-status " + statusClass;

  // ---------- Explanation ----------
  explEl.textContent =
    ev.explanation ||
    "No explanation returned. Event logged for audit purposes.";

  // ---------- Behavioural features (ONLY SHOWN HERE) ----------
  if (ev.behaviour) {
    const b = ev.behaviour;
    const lines = [
      `Username           : ${ev.username || "-"}`,
      `Role               : ${ev.role || "-"}`,
      `Decision           : ${ev.decision}`,
      `Model Used          : ${ev.model || "-"}`,
      `--- Behavioural Metrics ---`,
      `Typing speed (WPM)  : ${b.typing_speed_wpm ?? "-"}`,
      `Avg key hold (ms)   : ${b.avg_key_hold_ms ?? "-"}`,
      `Avg key interval   : ${b.avg_key_interval_ms ?? "-"}`,
      `Mouse distance (px): ${b.mouse_distance_px ?? "-"}`,
      `Click count        : ${b.click_count ?? "-"}`,
      `Session duration   : ${b.session_duration_s ?? "-"}`,
      `Text length        : ${b.text_length ?? "-"}`
    ];

    // Optional sensor summary (avoid dumping raw arrays)
    if (b.accel_samples && b.accel_samples.length > 0)
      lines.push(`Accelerometer samples: ${b.accel_samples.length}`);
    if (b.gyro_samples && b.gyro_samples.length > 0)
      lines.push(`Gyroscope samples     : ${b.gyro_samples.length}`);
    if (b.touches && b.touches.length > 0)
      lines.push(`Touch events          : ${b.touches.length}`);

    featEl.textContent = lines.join("\n");
  } else {
    featEl.textContent =
      "No behavioural features captured for this login attempt.";
  }
}

// =====================================================
window.addEventListener("DOMContentLoaded", loadEvents);
