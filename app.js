// RAG Scraper — fully client-side retrieval-augmented QA.
import { pipeline, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.0.2";
import * as pdfjs from "https://cdn.jsdelivr.net/npm/pdfjs-dist@4.4.168/build/pdf.min.mjs";
pdfjs.GlobalWorkerOptions.workerSrc = "https://cdn.jsdelivr.net/npm/pdfjs-dist@4.4.168/build/pdf.worker.min.mjs";
env.allowLocalModels = false;

const $ = (id) => document.getElementById(id);
const status = (t) => ($("status").textContent = t);
const bar = (p) => { $("bar").style.display = p == null ? "none" : "block"; $("bar").firstElementChild.style.width = `${p || 0}%`; };
const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

let embedder, reader;
let chunks = [], vectors = [], docName = "";

// ---------- tabs ----------
document.querySelectorAll(".tabs button").forEach((b) => (b.onclick = () => {
  document.querySelectorAll(".tabs button").forEach((x) => x.classList.toggle("on", x === b));
  ["url", "pdf", "text"].forEach((t) => ($(`src-${t}`).style.display = t === b.dataset.t ? (t === "url" ? "flex" : "block") : "none"));
}));

try { $("key").value = localStorage.getItem("groq_key") || ""; } catch {}
$("key").onchange = () => { try { localStorage.setItem("groq_key", $("key").value.trim()); } catch {} };

// ---------- models ----------
function progress(label) {
  const files = {};
  return (e) => {
    if (e.status === "progress" && e.total) {
      files[e.file] = [e.loaded, e.total];
      const [l, t] = Object.values(files).reduce((a, [x, y]) => [a[0] + x, a[1] + y], [0, 0]);
      bar((100 * l) / t); status(`Downloading ${label}… ${Math.round(l / 1e6)} / ${Math.round(t / 1e6)} MB`);
    }
  };
}
async function loadEmbedder() {
  if (!embedder) embedder = await pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2", { progress_callback: progress("embedding model") });
  return embedder;
}
async function loadReader() {
  if (!reader) reader = await pipeline("question-answering", "Xenova/distilbert-base-cased-distilled-squad", { progress_callback: progress("QA model") });
  return reader;
}

// ---------- loaders ----------
async function fromUrl(url) {
  // r.jina.ai returns readable markdown for any page and allows browser (CORS) access.
  const r = await fetch(`https://r.jina.ai/${url}`, { headers: { Accept: "text/plain" } });
  if (!r.ok) throw new Error(`Could not fetch page (${r.status})`);
  let t = await r.text();
  t = t.replace(/!\[[^\]]*\]\([^)]*\)/g, "").replace(/\[([^\]]*)\]\([^)]*\)/g, "$1").replace(/[#*_>`|]+/g, " ");
  return t;
}
async function fromPdf(file) {
  const doc = await pdfjs.getDocument({ data: await file.arrayBuffer() }).promise;
  const pages = [];
  for (let i = 1; i <= doc.numPages; i++) {
    status(`Reading PDF page ${i}/${doc.numPages}…`); bar((100 * i) / doc.numPages);
    const c = await (await doc.getPage(i)).getTextContent();
    pages.push(c.items.map((x) => x.str).join(" "));
  }
  return pages.join("\n\n");
}

function chunk(text, size = 120, overlap = 30) {
  const words = text.replace(/\s+/g, " ").trim().split(" ").filter(Boolean);
  const out = [];
  for (let i = 0; i < words.length; i += size - overlap) {
    const c = words.slice(i, i + size).join(" ");
    if (c.split(" ").length > 15) out.push(c);
    if (i + size >= words.length) break;
  }
  return out.slice(0, 600);
}

async function index(text, name) {
  docName = name;
  chunks = chunk(text);
  if (!chunks.length) throw new Error("No readable text found.");
  const emb = await loadEmbedder();
  vectors = [];
  for (let i = 0; i < chunks.length; i += 16) {
    const batch = chunks.slice(i, i + 16);
    const t = await emb(batch, { pooling: "mean", normalize: true });
    const d = t.dims[1];
    for (let j = 0; j < batch.length; j++) vectors.push(t.data.slice(j * d, (j + 1) * d));
    bar((100 * Math.min(i + 16, chunks.length)) / chunks.length);
    status(`Embedding passages ${Math.min(i + 16, chunks.length)}/${chunks.length}…`);
  }
  bar(null);
  status(`Indexed “${name}” — ${chunks.length} passages. Ask away.`);
  $("q").disabled = $("ask").disabled = false; $("q").focus();
  suggest();
}

function suggest() {
  const qs = ["What is this about?", "What are the key facts?", "Who is involved?", "When did it happen?"];
  $("chips").innerHTML = qs.map((q) => `<button>${q}</button>`).join("");
  $("chips").querySelectorAll("button").forEach((b) => (b.onclick = () => { $("q").value = b.textContent; ask(); }));
}

async function guard(fn) {
  document.querySelectorAll("button").forEach((b) => (b.disabled = true));
  try { await fn(); } catch (e) { console.error(e); status(`Error: ${e.message}`); bar(null); }
  finally { document.querySelectorAll("button").forEach((b) => (b.disabled = false)); if (!chunks.length) $("ask").disabled = true; }
}

$("loadUrl").onclick = () => guard(async () => {
  let u = $("url").value.trim(); if (!u) return;
  if (!/^https?:\/\//.test(u)) u = "https://" + u;
  status("Fetching page…"); const t = await fromUrl(u); await index(t, new URL(u).hostname + new URL(u).pathname);
});
$("url").addEventListener("keydown", (e) => e.key === "Enter" && $("loadUrl").click());
$("pdf").onchange = () => guard(async () => { const f = $("pdf").files[0]; if (f) await index(await fromPdf(f), f.name); });
$("loadTxt").onclick = () => guard(async () => { const t = $("txt").value; if (t.trim()) await index(t, "pasted text"); });

document.querySelectorAll(".samples button").forEach((b) => (b.onclick = () => {
  document.querySelector('.tabs button[data-t="url"]').click();
  $("url").value = b.dataset.u; $("loadUrl").click();
}));

// ---------- retrieval + answer ----------
function topK(qv, k) {
  return vectors.map((v, i) => { let s = 0; for (let j = 0; j < v.length; j++) s += v[j] * qv[j]; return [s, i]; })
    .sort((a, b) => b[0] - a[0]).slice(0, k);
}

async function ask() {
  const q = $("q").value.trim(); if (!q || !chunks.length) return;
  await guard(async () => {
    status("Retrieving relevant passages…");
    const qt = await (await loadEmbedder())(q, { pooling: "mean", normalize: true });
    const hits = topK(qt.data, 4);
    const key = $("key").value.trim();
    let answer, best = hits[0][1], span = null;
    if (key) {
      status("Asking Llama 3 via Groq…");
      const ctx = hits.map(([, i], n) => `[${n + 1}] ${chunks[i]}`).join("\n\n");
      const r = await fetch("https://api.groq.com/openai/v1/chat/completions", {
        method: "POST", headers: { "Content-Type": "application/json", Authorization: `Bearer ${key}` },
        body: JSON.stringify({ model: "llama-3.3-70b-versatile", temperature: 0.2, messages: [
          { role: "system", content: "Answer only from the numbered context. Cite passages like [1]. If the answer is not in the context, say so." },
          { role: "user", content: `Context:\n${ctx}\n\nQuestion: ${q}` } ] }),
      });
      if (!r.ok) throw new Error(`Groq ${r.status} — check the key`);
      answer = (await r.json()).choices[0].message.content;
    } else {
      const qa = await loadReader();
      status("Reading passages for the answer…");
      let top = { score: -1 };
      for (const [, i] of hits.slice(0, 3)) {
        const res = await qa(q, chunks[i]);
        if (res.score > top.score) top = { ...res, i };
      }
      best = top.i; span = top.answer;
      const clean = (a) => a.replace(/(\d), (\d{3})/g, "$1,$2").replace(/\s+([.,;:%])/g, "$1");
      answer = top.score < 0.05 ? `Not clearly stated. Closest match: “${clean(top.answer)}”` : clean(top.answer);
    }
    bar(null);
    const srcHtml = hits.map(([s, i], n) => {
      let t = esc(chunks[i]);
      if (i === best && span) t = t.replace(esc(span), `<mark>${esc(span)}</mark>`);
      return `<div class="src"><small>[${n + 1}] relevance ${(s * 100).toFixed(0)}%</small>${t}</div>`;
    }).join("");
    $("out").innerHTML = `<div class="answer">${esc(answer)}</div><p style="color:var(--muted);font-size:13px;margin:14px 0 0">Retrieved from ${esc(docName)}:</p>${srcHtml}`;
    status("Done.");
  });
}
$("ask").onclick = ask;
$("q").addEventListener("keydown", (e) => e.key === "Enter" && ask());
