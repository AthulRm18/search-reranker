// ── Popup Script — checks backend health on open ─────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  const dot   = document.getElementById("status-dot");
  const text  = document.getElementById("status-text");
  const model = document.getElementById("model-name");
  const version = document.getElementById("api-version");

  chrome.runtime.sendMessage({ type: "health" }, (response) => {
    if (response && response.ok) {
      dot.className = "status-dot online";
      text.textContent = "Backend connected";
      text.style.color = "#059669";
      model.textContent = response.data.model || "—";
      version.textContent = response.data.version || "—";
    } else {
      dot.className = "status-dot offline";
      text.textContent = "Backend offline";
      text.style.color = "#ef4444";
    }
  });
});
