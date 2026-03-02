document.addEventListener("DOMContentLoaded", () => {
  loadTransactionEvents();
});

// Load transaction events
async function loadTransactionEvents() {
  const res = await fetch("/api/transaction-events");
  const events = await res.json();

  const tbody = document.querySelector("#txnTable tbody");
  tbody.innerHTML = "";

  events.forEach((ev) => {
    const riskBadge =
      ev.decision === "allow"
        ? `<span class="badge-success">${Number(ev.riskScore).toFixed(2)}</span>`
        : `<span class="badge-danger">${Number(ev.riskScore).toFixed(2)}</span>`;

    const tr = document.createElement("tr");

    tr.innerHTML = `
      <td>${ev.timestamp}</td>
      <td>${ev.owner}</td>
      <td>${ev.acct}</td>
      <td>${ev.amt}</td>
      <td>${riskBadge}</td>
      <td>${ev.decision.toUpperCase()}</td>
      <td>${ev.model}</td>
    `;

    tr.addEventListener("click", () => showTxnDetails(ev));
    tbody.appendChild(tr);
  });
}

// Right-side panel details
function showTxnDetails(ev) {
  const box = document.getElementById("txnSessionDetails");

  box.innerHTML = `
    <div class="risk-circle">
      <div class="risk-inner">
        <div class="risk-score">${Number(ev.riskScore).toFixed(2)}</div>
        <div class="risk-status">
          ${ev.riskScore < 0.55 ? "Low Risk" : ev.riskScore < 0.75 ? "Medium Risk" : "High Risk"}
        </div>
      </div>
    </div>

    <h4>Transaction Metadata</h4>
    <pre>
Owner     : ${ev.owner}
Account   : ${ev.acct}
Amount    : ${ev.amt}
Decision  : ${ev.decision}
Model     : ${ev.model}
Timestamp : ${ev.timestamp}
    </pre>

    <h4>Model Explanation</h4>
    <div class="small-muted">Behavioural risk interpreted using CNN + Mahalanobis + Cohort.</div>
  `;
}
