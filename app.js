const ticketInput = document.getElementById("ticketInput");
const charCount = document.getElementById("charCount");
const classifyBtn = document.getElementById("classifyBtn");
const modeSelect = document.getElementById("modeSelect");
const promptSelect = document.getElementById("promptSelect");

const emptyState = document.getElementById("emptyState");
const loadingState = document.getElementById("loadingState");
const resultContent = document.getElementById("resultContent");
const errorState = document.getElementById("errorState");

ticketInput.addEventListener("input", () => {
  charCount.textContent = `${ticketInput.value.length} / 3000`;
});

function showState(state) {
  [emptyState, loadingState, resultContent, errorState].forEach(el => el.classList.add("hidden"));
  state.classList.remove("hidden");
}

function titleCase(value) {
  return value.replaceAll("_", " ").replace(/\b\w/g, char => char.toUpperCase());
}

async function checkApi() {
  const status = document.getElementById("apiStatus");
  const dot = document.querySelector(".status-dot");
  try {
    const response = await fetch("/api/health");
    if (!response.ok) throw new Error("API unavailable");
    await response.json();
    status.textContent = "API connected";
    dot.classList.add("online");
  } catch {
    status.textContent = "API connection unavailable";
  }
}

async function loadCategories() {
  const grid = document.getElementById("categoryGrid");
  try {
    const response = await fetch("/api/categories");
    if (!response.ok) throw new Error("Could not load categories");
    const categories = await response.json();
    grid.innerHTML = categories.map(item => `
      <article class="category-card">
        <strong>${titleCase(item.name)}</strong>
        <p>${item.description}</p>
      </article>
    `).join("");
  } catch (error) {
    grid.innerHTML = `<p>${error.message}</p>`;
  }
}

classifyBtn.addEventListener("click", async () => {
  const ticket = ticketInput.value.trim();
  if (!ticket) {
    showState(errorState);
    errorState.textContent = "Please enter a customer ticket before classification.";
    ticketInput.focus();
    return;
  }

  classifyBtn.disabled = true;
  showState(loadingState);

  try {
    const response = await fetch("/api/classify", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        ticket,
        prompt_version: promptSelect.value,
        mode: modeSelect.value
      })
    });

    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "Classification request failed.");
    }

    document.getElementById("categoryName").textContent = titleCase(data.category);
    document.getElementById("confidenceValue").textContent =
      `${(data.confidence * 100).toFixed(1)}%`;
    document.getElementById("confidenceBar").style.width =
      `${Math.max(0, Math.min(100, data.confidence * 100))}%`;
    document.getElementById("summaryText").textContent = data.summary;
    document.getElementById("rationaleText").textContent = data.rationale;
    document.getElementById("modelName").textContent = data.model_used;
    showState(resultContent);
  } catch (error) {
    showState(errorState);
    errorState.textContent = error.message;
  } finally {
    classifyBtn.disabled = false;
  }
});

document.getElementById("evaluateBtn").addEventListener("click", async (event) => {
  const button = event.currentTarget;
  const output = document.getElementById("evaluationResult");
  button.disabled = true;
  button.textContent = "Evaluating...";
  output.classList.remove("hidden");
  output.textContent = "Running evaluation on held-out eval data...";
  try {
    const response = await fetch("/api/evaluate");
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Evaluation failed.");
    const report = data.classification_report;
    const rows = data.labels.map(label => {
      const item = report[label] || {};
      return `<tr><td>${titleCase(label)}</td><td>${(item.precision || 0).toFixed(3)}</td><td>${(item.recall || 0).toFixed(3)}</td><td>${(item["f1-score"] || 0).toFixed(3)}</td><td>${item.support || 0}</td></tr>`;
    }).join("");
    output.innerHTML = `
      <div class="step-label">HELD-OUT MODEL EVALUATION</div>
      <div class="metric-row">
        <div class="metric"><span>Accuracy</span><strong>${(data.accuracy * 100).toFixed(1)}%</strong></div>
        <div class="metric"><span>Training tickets</span><strong>${data.training_rows}</strong></div>
        <div class="metric"><span>Evaluation tickets</span><strong>${data.evaluation_rows}</strong></div>
        <div class="metric"><span>Categories</span><strong>${data.category_count}</strong></div>
      </div>
      <h3>Classification report</h3>
      <table><thead><tr><th>Category</th><th>Precision</th><th>Recall</th><th>F1-score</th><th>Support</th></tr></thead><tbody>${rows}</tbody></table>
      <p class="privacy-note">The evaluation split contains only held-out tickets. Results are preliminary because the test set is small.</p>
    `;
  } catch (error) {
    output.textContent = error.message;
  } finally {
    button.disabled = false;
    button.textContent = "Run evaluation ↗";
  }
});

checkApi();
loadCategories();
