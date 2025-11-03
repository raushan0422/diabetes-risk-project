// Create toggle buttons dynamically for all Yes/No fields
document.querySelectorAll(".toggle").forEach(toggle => {
  const yes = document.createElement("span");
  const no = document.createElement("span");
  yes.textContent = "Yes";
  no.textContent = "No";
  toggle.appendChild(yes);
  toggle.appendChild(no);
  no.classList.add("active");

  // store value in dataset
  toggle.dataset.value = "No";

  [yes, no].forEach(btn => {
    btn.addEventListener("click", () => {
      yes.classList.remove("active");
      no.classList.remove("active");
      btn.classList.add("active");
      toggle.dataset.value = btn.textContent;
    });
  });
});

// Handle form submission
document.getElementById("riskForm").addEventListener("submit", async (e) => {
  e.preventDefault();

  const data = {};
  document.querySelectorAll("input, select").forEach(el => {
    data[el.name] = el.value;
  });
  document.querySelectorAll(".toggle").forEach(tg => {
    data[tg.dataset.name] = tg.dataset.value;
  });

  const response = await fetch("/predict", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(data)
  });

  const result = await response.json();
  const resDiv = document.getElementById("result");

  resDiv.innerHTML = `🧬 Prediction: <span>${result.prediction}</span>`;
  resDiv.style.color = result.prediction.includes("High") ? "#d32f2f" : "#2e7d32";
});
