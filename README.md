# RAG Scraper — Web

**Live demo:** https://rag-scraper-ananya.onrender.com

Ask questions about any web page, PDF or pasted text. The whole retrieval-augmented generation pipeline runs **in the browser**, with no server and no API key required.

## Pipeline
1. **Load:** web pages are fetched as clean text through the `r.jina.ai` reader. PDFs are parsed client-side with pdf.js.
2. **Chunk:** text is split into overlapping passages of about 120 words.
3. **Embed & retrieve:** passages are embedded with `all-MiniLM-L6-v2` (transformers.js / ONNX in the browser), and the top passages are found by cosine similarity.
4. **Answer:**
   - default: extractive QA with `distilbert-base-cased-distilled-squad`. The answer is highlighted inside its source passage, so it can't hallucinate.
   - optional: paste your own free Groq key for generative answers from Llama 3.3 70B, with passage citations. The key is stored only in your browser.

The models download once (~90 MB) and are then cached by the browser.

## Credits
This is a web rewrite of the original Ollama/Tkinter desktop app by [TufayelLUS](https://github.com/TufayelLUS/RAG-Scraper-AI-GUI). The original desktop code (`RAG Scraper.py`, `build/`) is still in this repo.

## Run locally
```bash
python -m http.server 8000
```
