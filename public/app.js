const els = {
  statusDot: document.getElementById("statusDot"),
  statusText: document.getElementById("statusText"),
  askForm: document.getElementById("askForm"),
  queryInput: document.getElementById("queryInput"),
  askBtn: document.getElementById("askBtn"),
  loadingBanner: document.getElementById("loadingBanner"),
  resultsWorkspace: document.getElementById("resultsWorkspace"),
  featuredVideo: document.getElementById("featuredVideo"),
  featuredFallback: document.getElementById("featuredFallback"),
  featuredFallbackText: document.getElementById("featuredFallbackText"),
  theaterTitle: document.getElementById("theaterTitle"),
  theaterBadge: document.getElementById("theaterBadge"),
  theaterCaption: document.getElementById("theaterCaption"),
  timelineTrack: document.getElementById("timelineTrack"),
  timelineWindow: document.getElementById("timelineWindow"),
  timelinePlayhead: document.getElementById("timelinePlayhead"),
  jumpMatchBtn: document.getElementById("jumpMatchBtn"),
  replayBtn: document.getElementById("replayBtn"),
  loopBtn: document.getElementById("loopBtn"),
  speedSelect: document.getElementById("speedSelect"),
  copyCitationBtn: document.getElementById("copyCitationBtn"),
  answerBoxText: document.getElementById("answerBoxText"),
  latencyPill: document.getElementById("latencyPill"),
  matchesList: document.getElementById("matchesList"),
  recentRow: document.getElementById("recentRow"),
  recentChips: document.getElementById("recentChips"),
  libraryGrid: document.getElementById("libraryGrid"),
  libraryFilter: document.getElementById("libraryFilter"),
  librarySort: document.getElementById("librarySort"),
  categoryBar: document.getElementById("categoryBar"),
  statVideos: document.getElementById("statVideos"),
  statChunks: document.getElementById("statChunks"),
  statMode: document.getElementById("statMode"),
  statLastLatency: document.getElementById("statLastLatency"),
  localProcessBox: document.getElementById("localProcessBox"),
  reindexBtn: document.getElementById("reindexBtn"),
  reindexStatus: document.getElementById("reindexStatus"),
  pipeDetailBox: document.getElementById("pipeDetailBox"),
  videoModal: document.getElementById("videoModal"),
  modalTitle: document.getElementById("modalTitle"),
  modalVideo: document.getElementById("modalVideo"),
  modalFallback: document.getElementById("modalFallback"),
  modalSegments: document.getElementById("modalSegments"),
  modalAskBtn: document.getElementById("modalAskBtn"),
  closeModalBtn: document.getElementById("closeModalBtn"),
  toast: document.getElementById("toast"),
};

const PIPELINE_INFO = {
  1: {
    title: "Step 1 — FFmpeg Audio Extraction (process_videos.py)",
    detail: "Scans video/*.mp4 sorted alphabetically and invokes FFmpeg to strip video frames into compact MP3 audio streams inside audios/ so transcription stays lightweight.",
  },
  2: {
    title: "Step 2 — OpenAI Whisper Speech-to-Text (create_chunks.py)",
    detail: "Runs Whisper over audios/*.mp3 to emit timestamped transcript segments ({number, title, start, end, text}) inside jsons/*.mp3.json.",
  },
  3: {
    title: "Step 3 — Dense Vector Embeddings (read_chunks.py)",
    detail: "Encodes cleaned video titles paired with transcript text using BAAI/bge-small-en-v1.5 normalized vectors into embeddings.joblib and exports api/chunks.json.",
  },
  4: {
    title: "Step 4 — Cosine Retrieval & Grounded Video Playback",
    detail: "Matches user questions against chunk vectors (or TF-IDF on serverless cloud), applies out-of-topic thresholds, and seeks the HTML5 <video> player to #t=start,end.",
  },
};

let allVideos = [];
let activeCategory = "All";
let currentMatches = [];
let selectedMatch = null;
let loopSegment = false;
let modalActiveVideo = null;
let backendMode = "cloud";

function showToast(msg) {
  els.toast.textContent = msg;
  els.toast.classList.add("show");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => els.toast.classList.remove("show"), 2400);
}

/* Tab switching */
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`view-${btn.dataset.tab}`).classList.add("active");
  });
});

/* Keyboard shortcuts */
document.addEventListener("keydown", (e) => {
  if ((e.key === "/" || (e.ctrlKey && e.key.toLowerCase() === "k")) && document.activeElement !== els.queryInput) {
    if (!els.videoModal.classList.contains("open")) {
      e.preventDefault();
      document.querySelector('[data-tab="ask"]').click();
      els.queryInput.focus();
    }
  } else if (e.key === "Escape" && els.videoModal.classList.contains("open")) {
    closeVideoModal();
  }
});

/* Recent queries persisted in localStorage */
function getRecentQueries() {
  try {
    return JSON.parse(localStorage.getItem("videorag_recent") || "[]");
  } catch {
    return [];
  }
}

function saveRecentQuery(q) {
  const prev = getRecentQueries().filter((item) => item.toLowerCase() !== q.toLowerCase());
  const next = [q, ...prev].slice(0, 6);
  localStorage.setItem("videorag_recent", JSON.stringify(next));
  renderRecentQueries();
}

function renderRecentQueries() {
  const items = getRecentQueries();
  if (!items.length) {
    els.recentRow.style.display = "none";
    return;
  }
  els.recentRow.style.display = "flex";
  els.recentChips.innerHTML = "";
  items.forEach((q) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "chip";
    b.textContent = q;
    b.addEventListener("click", () => {
      els.queryInput.value = q;
      els.askForm.requestSubmit();
    });
    els.recentChips.appendChild(b);
  });
}

/* Health check */
async function checkHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    backendMode = data.mode || "cloud";
    els.statVideos.textContent = data.videos ?? 30;
    els.statChunks.textContent = data.chunks ?? "--";
    els.statMode.textContent = backendMode === "local" ? "Local AI (Fast Vector)" : "Cloud API (Vercel)";
    if (backendMode === "local") {
      els.localProcessBox.style.display = "block";
    }
    if (data.ready) {
      els.statusDot.classList.add("ready");
      els.statusText.textContent = `Ready • ${data.videos || 30} Videos • ${data.chunks} Chunks`;
      return;
    }
    els.statusText.textContent = `Warming up (${data.chunks} chunks)...`;
  } catch {
    els.statusText.textContent = "Server unavailable";
    return;
  }
  setTimeout(checkHealth, 1500);
}

/* Featured Video Theater */
function loadMatchIntoTheater(match, autoPlay = false) {
  selectedMatch = match;
  document.querySelectorAll(".match-card").forEach((c, idx) => {
    c.classList.toggle("selected", currentMatches[idx] === match);
  });

  if (!match) return;

  const duration = 10.0;
  const startPct = Math.max(0, Math.min(100, (match.start / duration) * 100));
  const widthPct = Math.max(6, Math.min(100 - startPct, ((match.end - match.start) / duration) * 100));

  els.theaterTitle.textContent = `Video #${match.number} — ${match.title.replace(/_/g, " ")}`;
  els.theaterBadge.textContent = `${match.start.toFixed(1)}s – ${match.end.toFixed(1)}s`;
  els.theaterCaption.textContent = `"${match.text}"`;
  els.timelineWindow.style.left = `${startPct}%`;
  els.timelineWindow.style.width = `${widthPct}%`;

  const videoUrl = match.video_url;
  els.featuredFallback.classList.remove("visible");

  if (!videoUrl) {
    els.featuredVideo.removeAttribute("src");
    els.featuredVideo.load();
    els.featuredFallbackText.textContent = "Video stream URL unavailable for this clip.";
    els.featuredFallback.classList.add("visible");
    return;
  }

  const targetSrc = `${videoUrl}#t=${match.start},${match.end}`;
  if (els.featuredVideo.dataset.baseUrl !== videoUrl) {
    els.featuredVideo.dataset.baseUrl = videoUrl;
    els.featuredVideo.src = targetSrc;
    els.featuredVideo.playbackRate = parseFloat(els.speedSelect.value || "1");
    els.featuredVideo.load();
  } else {
    els.featuredVideo.currentTime = match.start;
  }

  if (autoPlay) {
    els.featuredVideo.play().catch(() => {});
  }
}

els.featuredVideo.addEventListener("error", () => {
  els.featuredFallbackText.textContent =
    backendMode === "local"
      ? "Could not load local MP4 stream. Check that the file exists in video/."
      : "Video stream could not be reached from remote CDN right now. Run app.py locally or push video/ to GitHub to enable cloud MP4 streaming.";
  els.featuredFallback.classList.add("visible");
});

els.featuredVideo.addEventListener("timeupdate", () => {
  const dur = els.featuredVideo.duration || 10;
  const pct = Math.max(0, Math.min(100, (els.featuredVideo.currentTime / dur) * 100));
  els.timelinePlayhead.style.left = `${pct}%`;

  if (loopSegment && selectedMatch && els.featuredVideo.currentTime >= selectedMatch.end) {
    els.featuredVideo.currentTime = selectedMatch.start;
    els.featuredVideo.play().catch(() => {});
  }
});

els.timelineTrack.addEventListener("click", (e) => {
  const rect = els.timelineTrack.getBoundingClientRect();
  const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
  const dur = els.featuredVideo.duration || 10;
  els.featuredVideo.currentTime = ratio * dur;
  els.featuredVideo.play().catch(() => {});
});

els.jumpMatchBtn.addEventListener("click", () => {
  if (!selectedMatch) return;
  els.featuredVideo.currentTime = selectedMatch.start;
  els.featuredVideo.play().catch(() => {});
});

els.replayBtn.addEventListener("click", () => {
  if (!selectedMatch) return;
  els.featuredVideo.currentTime = selectedMatch.start;
  els.featuredVideo.play().catch(() => {});
});

els.loopBtn.addEventListener("click", () => {
  loopSegment = !loopSegment;
  els.loopBtn.classList.toggle("active", loopSegment);
  els.loopBtn.textContent = loopSegment ? "Looping Match: ON" : "Loop Segment";
});

els.speedSelect.addEventListener("change", () => {
  els.featuredVideo.playbackRate = parseFloat(els.speedSelect.value || "1");
});

els.copyCitationBtn.addEventListener("click", async () => {
  if (!selectedMatch) return;
  const citation = `Video #${selectedMatch.number} (${selectedMatch.title}) [${selectedMatch.start}s–${selectedMatch.end}s]: "${selectedMatch.text}"`;
  try {
    await navigator.clipboard.writeText(citation);
    showToast("Timestamp citation copied to clipboard!");
  } catch {
    showToast("Citation ready: " + citation.slice(0, 60));
  }
});

/* Ask AI Query Submit */
document.querySelectorAll(".sample-chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    els.queryInput.value = chip.dataset.q;
    els.askForm.requestSubmit();
  });
});

els.askForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const query = els.queryInput.value.trim();
  if (!query) return;

  saveRecentQuery(query);
  els.askBtn.disabled = true;
  els.loadingBanner.classList.add("visible");
  els.resultsWorkspace.classList.remove("visible");

  try {
    const res = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query }),
    });
    const data = await res.json();
    currentMatches = data.matches || [];

    els.answerBoxText.textContent = data.answer || "No answer returned.";
    els.latencyPill.textContent = data.latency_ms ? `${data.latency_ms} ms` : "Done";
    if (data.latency_ms) {
      els.statLastLatency.textContent = `${data.latency_ms} ms`;
    }

    els.matchesList.innerHTML = "";
    if (currentMatches.length > 0) {
      currentMatches.forEach((m, index) => {
        const pct = Math.min(100, Math.max(5, Math.round(m.similarity * 100)));
        const card = document.createElement("div");
        card.className = "match-card" + (index === 0 ? " selected" : "");

        const thumb = document.createElement("div");
        thumb.className = "match-thumb";
        if (m.video_url) {
          const vid = document.createElement("video");
          vid.muted = true;
          vid.preload = "metadata";
          vid.playsInline = true;
          vid.src = `${m.video_url}#t=${m.start}`;
          thumb.appendChild(vid);
        }
        const badge = document.createElement("span");
        badge.className = "thumb-badge";
        badge.textContent = `${m.start.toFixed(1)}s`;
        thumb.appendChild(badge);

        const body = document.createElement("div");
        const head = document.createElement("div");
        head.className = "match-head";
        const titleEl = document.createElement("span");
        titleEl.className = "match-title";
        titleEl.textContent = `Video #${m.number} • ${m.title.replace(/_/g, " ")}`;
        const scoreEl = document.createElement("span");
        scoreEl.className = "match-score";
        scoreEl.textContent = `${(m.similarity * 100).toFixed(1)}% match`;
        head.appendChild(titleEl);
        head.appendChild(scoreEl);

        const bar = document.createElement("div");
        bar.className = "sim-bar";
        const fill = document.createElement("div");
        fill.className = "sim-fill";
        fill.style.width = `${pct}%`;
        bar.appendChild(fill);

        const snippet = document.createElement("p");
        snippet.className = "match-snippet";
        snippet.textContent = `"${m.text}"`;

        const watchBtn = document.createElement("button");
        watchBtn.type = "button";
        watchBtn.className = "btn-secondary";
        watchBtn.textContent = "Watch Segment in Theater";
        watchBtn.addEventListener("click", (ev) => {
          ev.stopPropagation();
          loadMatchIntoTheater(m, true);
        });

        body.appendChild(head);
        body.appendChild(bar);
        body.appendChild(snippet);
        body.appendChild(watchBtn);

        card.appendChild(thumb);
        card.appendChild(body);
        card.addEventListener("click", () => loadMatchIntoTheater(m, true));
        els.matchesList.appendChild(card);
      });

      document.querySelector(".theater-card").style.display = "block";
      loadMatchIntoTheater(currentMatches[0], false);
    } else {
      document.querySelector(".theater-card").style.display = "none";
      const emptyNote = document.createElement("div");
      emptyNote.className = "glass-card";
      emptyNote.style.color = "var(--muted)";
      emptyNote.textContent = "No video segments met the similarity threshold for this question. Try asking about Python, HTML/CSS, Docker, RAG, Whisper, or Bay 3.";
      els.matchesList.appendChild(emptyNote);
    }

    els.resultsWorkspace.classList.add("visible");
  } catch (err) {
    els.answerBoxText.textContent = "Error querying the RAG API: " + err.message;
    els.resultsWorkspace.classList.add("visible");
  } finally {
    els.askBtn.disabled = false;
    els.loadingBanner.classList.remove("visible");
  }
});

/* 30-Video Library + Interactive Modal Theater */
function renderCategoryPills(videos) {
  const counts = { All: videos.length };
  videos.forEach((v) => {
    const cat = v.category || "AI & ML";
    counts[cat] = (counts[cat] || 0) + 1;
  });

  els.categoryBar.innerHTML = "";
  Object.entries(counts).forEach(([cat, count]) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "chip" + (activeCategory === cat ? " active" : "");
    btn.textContent = `${cat} (${count})`;
    btn.addEventListener("click", () => {
      activeCategory = cat;
      renderCategoryPills(allVideos);
      applyLibraryFilters();
    });
    els.categoryBar.appendChild(btn);
  });
}

function applyLibraryFilters() {
  const q = els.libraryFilter.value.trim().toLowerCase();
  const sortMode = els.librarySort.value;

  let filtered = allVideos.filter((v) => {
    const catOk = activeCategory === "All" || (v.category || "AI & ML") === activeCategory;
    if (!catOk) return false;
    if (!q) return true;
    return (
      v.display_title.toLowerCase().includes(q) ||
      v.title.toLowerCase().includes(q) ||
      (v.transcript || "").toLowerCase().includes(q)
    );
  });

  filtered = [...filtered].sort((a, b) => {
    if (sortMode === "title") return a.display_title.localeCompare(b.display_title);
    if (sortMode === "spoken") return (b.transcript ? 1 : 0) - (a.transcript ? 1 : 0) || a.number - b.number;
    return a.number - b.number;
  });

  renderLibrary(filtered);
}

function renderLibrary(videos) {
  els.libraryGrid.innerHTML = "";
  videos.forEach((v) => {
    const card = document.createElement("article");
    card.className = "video-card";

    const preview = document.createElement("div");
    preview.className = "card-preview";
    if (v.video_url) {
      const vid = document.createElement("video");
      vid.muted = true;
      vid.preload = "metadata";
      vid.playsInline = true;
      vid.src = `${v.video_url}#t=0.8`;
      preview.addEventListener("mouseenter", () => {
        vid.currentTime = 0;
        vid.play().catch(() => {});
      });
      preview.addEventListener("mouseleave", () => {
        vid.pause();
        vid.currentTime = 0.8;
      });
      preview.appendChild(vid);
    }

    const overlay = document.createElement("div");
    overlay.className = "preview-overlay";
    overlay.innerHTML = `
      <div class="preview-top">
        <span class="video-num-pill">Video #${v.number}</span>
        <span class="cat-pill">${v.category || "AI & ML"}</span>
      </div>
      <div class="play-fab">&#9654;</div>
      <div class="preview-bottom"><span class="duration-tag">0:10</span></div>
    `;
    preview.appendChild(overlay);
    preview.addEventListener("click", () => openVideoModal(v));

    const body = document.createElement("div");
    body.className = "card-body";
    const h3 = document.createElement("h3");
    h3.textContent = v.display_title;
    const p = document.createElement("p");
    p.className = "card-transcript";
    p.textContent = v.transcript || "(Ambient visual clip — no spoken dialogue detected)";
    body.appendChild(h3);
    body.appendChild(p);

    const actions = document.createElement("div");
    actions.className = "card-actions";

    const watchBtn = document.createElement("button");
    watchBtn.type = "button";
    watchBtn.className = "btn-secondary";
    watchBtn.textContent = "Watch Video";
    watchBtn.addEventListener("click", () => openVideoModal(v));

    const askBtn = document.createElement("button");
    askBtn.type = "button";
    askBtn.className = "btn-secondary";
    askBtn.textContent = "Ask AI";
    askBtn.addEventListener("click", () => {
      document.querySelector('[data-tab="ask"]').click();
      els.queryInput.value = `Explain ${v.display_title}`;
      els.askForm.requestSubmit();
    });

    actions.appendChild(watchBtn);
    actions.appendChild(askBtn);

    card.appendChild(preview);
    card.appendChild(body);
    card.appendChild(actions);
    els.libraryGrid.appendChild(card);
  });
}

function openVideoModal(video) {
  modalActiveVideo = video;
  els.modalTitle.textContent = `Video #${video.number} — ${video.display_title}`;
  els.modalFallback.classList.remove("visible");

  if (video.video_url) {
    els.modalVideo.src = video.video_url;
    els.modalVideo.load();
    els.modalVideo.play().catch(() => {});
  } else {
    els.modalVideo.removeAttribute("src");
    els.modalFallback.classList.add("visible");
  }

  els.modalSegments.innerHTML = "";
  const chunks = video.chunks && video.chunks.length
    ? video.chunks
    : [{ start: 0, end: 10, text: video.transcript || "(Ambient visual clip — no spoken speech)" }];

  chunks.forEach((seg) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "segment-btn";
    btn.innerHTML = `<span>"${seg.text}"</span><span class="time-badge">${seg.start.toFixed(1)}s – ${seg.end.toFixed(1)}s</span>`;
    btn.addEventListener("click", () => {
      els.modalVideo.currentTime = seg.start;
      els.modalVideo.play().catch(() => {});
    });
    els.modalSegments.appendChild(btn);
  });

  els.videoModal.classList.add("open");
}

function closeVideoModal() {
  els.modalVideo.pause();
  els.videoModal.classList.remove("open");
}

els.modalVideo.addEventListener("error", () => {
  els.modalFallback.classList.add("visible");
});

els.closeModalBtn.addEventListener("click", closeVideoModal);
els.videoModal.addEventListener("click", (e) => {
  if (e.target === els.videoModal) closeVideoModal();
});
els.modalAskBtn.addEventListener("click", () => {
  if (!modalActiveVideo) return;
  closeVideoModal();
  document.querySelector('[data-tab="ask"]').click();
  els.queryInput.value = `Explain ${modalActiveVideo.display_title}`;
  els.askForm.requestSubmit();
});

async function loadVideos() {
  try {
    const res = await fetch("/api/videos");
    const data = await res.json();
    allVideos = data.videos || [];
    renderCategoryPills(allVideos);
    applyLibraryFilters();
  } catch {}
}

els.libraryFilter.addEventListener("input", applyLibraryFilters);
els.librarySort.addEventListener("change", applyLibraryFilters);

/* Pipeline step inspector + local reindex */
document.querySelectorAll(".pipe-card").forEach((card) => {
  card.addEventListener("click", () => {
    document.querySelectorAll(".pipe-card").forEach((c) => c.classList.remove("active"));
    card.classList.add("active");
    const info = PIPELINE_INFO[card.dataset.step];
    if (info) {
      els.pipeDetailBox.innerHTML = `<h3 style="margin:0 0 0.35rem;">${info.title}</h3><p style="margin:0;color:var(--muted);">${info.detail}</p>`;
    }
  });
});

if (els.reindexBtn) {
  els.reindexBtn.addEventListener("click", async () => {
    els.reindexBtn.disabled = true;
    els.reindexStatus.style.display = "block";
    els.reindexStatus.textContent = "Running backend pipeline (process_videos -> create_chunks -> read_chunks)...";
    try {
      const res = await fetch("/api/process", { method: "POST" });
      const data = await res.json();
      els.reindexStatus.textContent = data.message || "Pipeline finished!";
      await checkHealth();
      await loadVideos();
      showToast("All videos re-indexed!");
    } catch (err) {
      els.reindexStatus.textContent = "Pipeline error: " + err.message;
    } finally {
      els.reindexBtn.disabled = false;
    }
  });
}

renderRecentQueries();
checkHealth();
loadVideos();
