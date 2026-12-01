/* Frontend rekomendera ISI-09: rekomendacje, cold start, test A/B, panel metryk. */
"use strict";

const state = {
  engine: "hybrid",
  weight: 0.2,
  movies: [],
  picked: [],
  abVariant: "A",
  charts: {},
};

const $ = (id) => document.getElementById(id);
const api = async (url, options) => {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || `blad ${response.status}`);
  return data;
};

/* ------------------------------------------------------------------ zakladki */
function initTabs() {
  document.querySelectorAll(".tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
      document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
      tab.classList.add("active");
      $(`view-${tab.dataset.view}`).classList.add("active");
      if (tab.dataset.view === "metrics") loadMetrics();
      if (tab.dataset.view === "ab") loadAbResults();
    });
  });
}

/* --------------------------------------------------------------------- karty */
function card(item, options = {}) {
  const node = document.createElement("article");
  node.className = "card";

  const parts = item.parts || {};
  const bars = Object.keys(parts)
    .map((name) => {
      const value = Math.max(0, Math.min(1, parts[name]));
      return `<div class="bar"><span>${name}</span>
        <span class="track"><span class="fill ${name}" style="width:${(value * 100).toFixed(0)}%"></span></span>
        <span>${value.toFixed(2)}</span></div>`;
    })
    .join("");

  node.innerHTML = `
    <div class="rank">#${item.rank} &middot; wynik ${item.score.toFixed(3)}</div>
    <div class="title">${item.title}</div>
    <div class="genres">${(item.genres || "").split("|").join(" &middot; ")}</div>
    ${item.why ? `<div class="why">${item.why}</div>` : ""}
    <div class="bars">${bars}</div>`;

  if (options.vote) {
    const vote = document.createElement("div");
    vote.className = "vote";
    vote.innerHTML = `<button class="up">Lubie</button><button class="down">Nie lubie</button>`;
    vote.querySelector(".up").addEventListener("click", (e) => sendVote(e.target, item, 1, options));
    vote.querySelector(".down").addEventListener("click", (e) => sendVote(e.target, item, -1, options));
    node.appendChild(vote);
  }
  return node;
}

async function sendVote(button, item, value, options) {
  button.parentElement.querySelectorAll("button").forEach((b) => b.classList.remove("done"));
  button.classList.add("done");
  await api("/api/feedback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      userId: options.userId,
      movieId: item.movieId,
      value,
      variant: options.variant || "A",
      engine: options.engine || state.engine,
    }),
  });
  if (options.refreshAb) loadAbResults();
}

function renderCards(target, items, options = {}) {
  target.innerHTML = "";
  if (!items || !items.length) {
    target.innerHTML = `<p class="empty">Brak rekomendacji do pokazania.</p>`;
    return;
  }
  items.forEach((item) => target.appendChild(card(item, options)));
}

/* -------------------------------------------------------------- rekomendacje */
async function loadRecommendations() {
  const user = $("user-select").value;
  if (!user) return;
  const count = $("count").value || 5;
  try {
    const data = await api(
      `/api/recommend?user=${user}&engine=${state.engine}&weight=${state.weight}&n=${count}`
    );
    const mix = Object.entries(data.weights || {})
      .map(([name, value]) => `<span>${name}: ${(value * 100).toFixed(0)}%</span>`)
      .join("");
    $("mix").innerHTML = mix || `<span>silnik: ${data.engine}</span>`;
    renderCards($("recs"), data.items, { vote: true, userId: Number(user), engine: state.engine });
  } catch (error) {
    $("recs").innerHTML = `<p class="empty">${error.message}</p>`;
  }
}

function initControls() {
  document.querySelectorAll("#engine-switch button").forEach((button) => {
    button.addEventListener("click", () => {
      document.querySelectorAll("#engine-switch button").forEach((b) => b.classList.remove("active"));
      button.classList.add("active");
      state.engine = button.dataset.engine;
      loadRecommendations();
    });
  });

  const slider = $("weight");
  slider.addEventListener("input", () => {
    state.weight = Number(slider.value);
    $("weight-value").textContent = state.weight.toFixed(2);
    $("weight-rest").textContent = (1 - state.weight).toFixed(2);
  });
  slider.addEventListener("change", loadRecommendations);
  $("user-select").addEventListener("change", loadRecommendations);
  $("count").addEventListener("change", loadRecommendations);
}

/* ----------------------------------------------------------------- cold start */
function initColdStart() {
  const picker = $("movie-picker");
  picker.innerHTML = "";
  state.movies.forEach((movie) => {
    const button = document.createElement("button");
    button.className = "pick";
    button.innerHTML = `${movie.title}<small>${movie.year} &middot; ${movie.genres.split("|").join(", ")}</small>`;
    button.addEventListener("click", () => {
      const index = state.picked.indexOf(movie.movieId);
      if (index >= 0) {
        state.picked.splice(index, 1);
        button.classList.remove("selected");
      } else {
        state.picked.push(movie.movieId);
        button.classList.add("selected");
      }
      $("picked-count").textContent = `wybrano ${state.picked.length} z 3`;
      $("cold-go").disabled = state.picked.length < 3;
    });
    picker.appendChild(button);
  });

  $("cold-go").addEventListener("click", async () => {
    try {
      const data = await api("/api/coldstart", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ liked: state.picked, n: 6, weight: state.weight }),
      });
      renderCards($("cold-recs"), data.items, { vote: true, userId: data.userId, engine: "hybrid" });
      $("picked-count").textContent = `nowy uzytkownik #${data.userId} - profil z ${data.liked.length} filmow`;
    } catch (error) {
      $("cold-recs").innerHTML = `<p class="empty">${error.message}</p>`;
    }
  });

  $("cold-reset").addEventListener("click", () => {
    state.picked = [];
    document.querySelectorAll(".pick").forEach((b) => b.classList.remove("selected"));
    $("picked-count").textContent = "wybrano 0 z 3";
    $("cold-go").disabled = true;
    $("cold-recs").innerHTML = "";
  });
}

/* -------------------------------------------------------------------- test A/B */
function initAb() {
  $("ab-go").addEventListener("click", async () => {
    const user = $("ab-user").value;
    if (!user) return;
    try {
      const data = await api(`/api/ab?user=${user}&n=5`);
      state.abVariant = data.variant;
      $("ab-variant").textContent = `wariant ${data.variant} - ${data.label}`;
      renderCards($("ab-recs"), data.items, {
        vote: true,
        userId: Number(user),
        variant: data.variant,
        engine: data.variant === "A" ? "hybrid" : "cf",
        refreshAb: true,
      });
    } catch (error) {
      $("ab-recs").innerHTML = `<p class="empty">${error.message}</p>`;
    }
  });
}

async function loadAbResults() {
  const data = await api("/api/ab/results");
  const variants = data.variants || [];
  $("ab-summary").innerHTML = variants.length
    ? variants
        .map(
          (row) => `<div class="kpi">
            <div class="value">${(row.like_rate * 100).toFixed(0)}%</div>
            <div class="label">wariant ${row.variant} (${row.label}) &middot; ${row.likes}/${row.total} lajkow,
              ${row.users} uzytkownikow</div></div>`
        )
        .join("")
    : `<p class="empty">Brak ocen - zaglosuj na kilka pozycji, zeby zobaczyc wyniki.</p>`;

  drawChart("ab-chart", "bar", {
    labels: variants.map((row) => `${row.variant} - ${row.label}`),
    datasets: [
      { label: "lubie", data: variants.map((row) => row.likes), backgroundColor: "#10b981" },
      { label: "nie lubie", data: variants.map((row) => row.dislikes), backgroundColor: "#ef4444" },
    ],
  });
}

/* --------------------------------------------------------------------- metryki */
function drawChart(canvasId, type, data, options = {}) {
  if (typeof Chart === "undefined") return;
  const canvas = $(canvasId);
  if (!canvas) return;
  if (state.charts[canvasId]) state.charts[canvasId].destroy();
  state.charts[canvasId] = new Chart(canvas, {
    type,
    data,
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: "#94a3b8" } } },
      scales: {
        x: { ticks: { color: "#94a3b8" }, grid: { color: "#273149" } },
        y: { ticks: { color: "#94a3b8" }, grid: { color: "#273149" }, beginAtZero: true },
      },
      ...options,
    },
  });
}

let metricsLoaded = false;
async function loadMetrics() {
  if (metricsLoaded) return;
  let data;
  try {
    data = await api("/api/metrics");
  } catch (error) {
    $("split-info").textContent = `${error.message} (uruchom: python eval.py)`;
    return;
  }
  metricsLoaded = true;

  const split = data.split || {};
  $("split-info").textContent =
    `Podzial po czasie 80/20: trening ${split.train_ratings} ocen (${split.train_from} - ${split.train_to}), ` +
    `test ${split.test_ratings} ocen (${split.test_from} - ${split.test_to}), ` +
    `${split.evaluable_users} uzytkownikow w ewaluacji. Film uznajemy za trafiony od oceny ${data.relevant_from}.`;

  const full = (data.ablation || []).find((row) => row.variant === "full") || {};
  const kpis = [
    ["precision@5", full["precision@5"]],
    ["recall@5", full["recall@5"]],
    ["nDCG@5", full["ndcg@5"]],
    ["pokrycie katalogu", full.catalog_coverage],
    ["waga CF", data.params ? data.params.weight : "-"],
    ["sasiedzi k", data.params ? data.params.k : "-"],
  ];
  $("kpis").innerHTML = kpis
    .map(([label, value]) => `<div class="kpi"><div class="value">${value ?? "-"}</div><div class="label">${label}</div></div>`)
    .join("");

  const body = document.querySelector("#ablation-table tbody");
  body.innerHTML = (data.ablation || [])
    .map((row) => {
      const delta = row.delta_precision;
      const cls = delta > 0 ? "pos" : delta < 0 ? "neg" : "";
      const sign = delta > 0 ? "+" : "";
      return `<tr class="${row.variant === "full" ? "full" : ""}">
        <td>${row.label}</td><td>${row["precision@5"]}</td><td>${row["recall@5"]}</td>
        <td>${row["ndcg@5"]}</td><td class="${cls}">${delta === null ? "-" : sign + delta.toFixed(4)}</td>
        <td>${row.catalog_coverage}</td></tr>`;
    })
    .join("");

  const sweep = data.weight_sweep || [];
  drawChart("weight-chart", "line", {
    labels: sweep.map((row) => row.weight.toFixed(1)),
    datasets: [
      { label: "precision@5", data: sweep.map((r) => r["precision@5"]), borderColor: "#3b82f6", tension: 0.3 },
      { label: "recall@5", data: sweep.map((r) => r["recall@5"]), borderColor: "#f59e0b", tension: 0.3 },
      { label: "nDCG@5", data: sweep.map((r) => r["ndcg@5"]), borderColor: "#10b981", tension: 0.3 },
    ],
  });

  const kSweep = data.k_sweep || [];
  drawChart("k-chart", "line", {
    labels: kSweep.map((row) => row.k),
    datasets: [
      { label: "precision@5", data: kSweep.map((r) => r["precision@5"]), borderColor: "#3b82f6", tension: 0.3 },
    ],
  });

  const cold = data.cold_start;
  if (cold) {
    drawChart("cold-chart", "bar", {
      labels: ["precision@5", "recall@5", "nDCG@5"],
      datasets: [
        {
          label: "pelna historia",
          data: [cold.warm["precision@5"], cold.warm["recall@5"], cold.warm["ndcg@5"]],
          backgroundColor: "#3b82f6",
        },
        {
          label: `cold start (${cold.picks} filmy)`,
          data: [cold.cold["precision@5"], cold.cold["recall@5"], cold.cold["ndcg@5"]],
          backgroundColor: "#f59e0b",
        },
      ],
    });
    $("cold-note").textContent =
      `Nowy uzytkownik po wskazaniu ${cold.picks} filmow osiaga ` +
      `${(cold.relative_precision * 100).toFixed(0)}% precision@5 uzytkownika z pelna historia ocen.`;
  }
}

/* ----------------------------------------------------------------------- start */
async function init() {
  initTabs();
  initControls();
  initAb();

  try {
    const health = await api("/api/health");
    const meta = health.model || {};
    $("model-meta").innerHTML =
      `model: ${meta.movies} filmow, ${meta.ratings} ocen, ${meta.users} uzytkownikow<br>` +
      `TF-IDF: ${meta.tfidf_features} cech &middot; k=${meta.k} &middot; trening ${meta.trained_at}`;
  } catch (error) {
    $("model-meta").textContent = error.message;
  }

  const users = await api("/api/users");
  const options = users.users
    .map((row) => `<option value="${row.userId}">uzytkownik ${row.userId} (${row.ratings} ocen)</option>`)
    .join("");
  $("user-select").innerHTML = options;
  $("ab-user").innerHTML = options;

  const movies = await api("/api/movies");
  state.movies = movies.movies;
  initColdStart();

  await loadRecommendations();
}

document.addEventListener("DOMContentLoaded", init);
