const form = document.getElementById("detectForm");
const submitBtn = document.getElementById("submitBtn");
const resultCard = document.getElementById("resultCard");
const loadingOverlay = document.getElementById("loadingOverlay");

const finalPrediction = document.getElementById("finalPrediction");
const diseaseStatus = document.getElementById("diseaseStatus");
const imagePrediction = document.getElementById("imagePrediction");
const symptomPrediction = document.getElementById("symptomPrediction");
const symptomMeta = document.getElementById("symptomMeta");
const advice = document.getElementById("advice");
const possibleDiseases = document.getElementById("possibleDiseases");

function formatLabel(text) {
  return (text || "-")
    .replaceAll("_", " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

function showLoading() {
  if (loadingOverlay) {
    loadingOverlay.classList.remove("hidden");
  }
}

function hideLoading() {
  if (loadingOverlay) {
    loadingOverlay.classList.add("hidden");
  }
}

function renderPossibleDiseases(items) {
  if (!possibleDiseases) return;

  const list = Array.isArray(items) ? items : [];
  if (!list.length) {
    possibleDiseases.innerHTML = "<li>No strong candidates available.</li>";
    return;
  }

  possibleDiseases.innerHTML = list
    .map((item) => {
      const score = item.source === "image" ? `${Math.round((item.score || 0) * 100)}%` : `score ${item.score || 0}`;
      return `<li>${formatLabel(item.label)} <span>(${item.source}, ${score})</span></li>`;
    })
    .join("");
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();

  const formData = new FormData(form);
  const imageFile = formData.get("image");
  if (!imageFile || !imageFile.size) {
    alert("Please upload an image before analyzing.");
    return;
  }

  submitBtn.disabled = true;
  submitBtn.textContent = "Analyzing...";
  showLoading();

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      body: formData,
    });

    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || "Failed to analyze image.");
    }

    const diseaseText = data.has_disease ? "Disease Detected" : "No Clear Disease";

    finalPrediction.textContent = formatLabel(data.final_prediction);
    diseaseStatus.textContent = diseaseText;
    imagePrediction.textContent = `${formatLabel(
      data.image_prediction?.label
    )} (${Math.round((data.image_prediction?.confidence || 0) * 100)}%)`;
    symptomPrediction.textContent = formatLabel(data.symptom_prediction?.label);

    const matches = (data.symptom_prediction?.matched_keywords || []).slice(0, 3);
    const candidates = (data.top_symptom_candidates || []).slice(0, 2);
    if (matches.length) {
      symptomMeta.textContent = `Matched: ${matches.join(", ")}`;
    } else if (candidates.length) {
      symptomMeta.textContent = `Possible: ${candidates
        .map((c) => formatLabel(c.label))
        .join(", ")}`;
    } else {
      symptomMeta.textContent = "Add detailed symptoms for better text analysis.";
    }

    advice.textContent = data.advice || "";
    renderPossibleDiseases(data.possible_diseases);

    diseaseStatus.classList.remove("status-healthy", "status-disease");
    diseaseStatus.classList.add(data.has_disease ? "status-disease" : "status-healthy");

    resultCard.classList.remove("hidden");
  } catch (err) {
    alert(err.message || "Something went wrong.");
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Analyze Plant";
    hideLoading();
  }
});
